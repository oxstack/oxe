//! Synchronous image kernels. No FastRPC imports or integer-dot requirements.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "image_metal.rs"]
pub mod metal;
use super::*;
use half::{f16, slice::HalfFloatSliceExt};

pub(super) const VAE_ATTN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vae_attn.spv"));
const ATTN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/image_attn.spv"));
const ATTN_HALF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/image_attn_half.spv"));
const CONV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/conv.spv"));
const QCOOP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qcoop.spv"));
const QTILE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qtile.spv"));
const TILE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tile.spv"));
const COOP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/coop.spv"));

const TILED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/conv_tiled.spv"));

#[cfg(test)]
pub(super) fn probe_kernel(code: &[u8]) -> bool {
    code == TILED || code == CONV
}

#[cfg(test)]
fn dispatch_ms(q: &Queue) -> f64 {
    assert_ne!(
        q.stamps,
        vk::QueryPool::null(),
        "device timestamps unavailable"
    );
    let mut ticks = [0u64; 2];
    // SAFETY: the dispatch fence completed and both query indices belong to this queue.
    unsafe {
        q.device
            .get_query_pool_results(q.stamps, 0, &mut ticks, vk::QueryResultFlags::TYPE_64)
            .unwrap();
        let i = &q.owner.context.instance;
        let bits = i.get_physical_device_queue_family_properties(q.owner.pd)
            [q.owner.family as usize]
            .timestamp_valid_bits;
        let delta = ticks[1].wrapping_sub(ticks[0]) & (u64::MAX >> (64 - bits));
        delta as f64
            * i.get_physical_device_properties(q.owner.pd)
                .limits
                .timestamp_period as f64
            / 1e6
    }
}

pub fn explicit() -> bool {
    std::env::var("OXE_IMAGE_VULKAN").as_deref() == Ok("on")
}
pub fn enabled() -> bool {
    matches!(
        std::env::var("OXE_IMAGE_VULKAN").as_deref(),
        Err(std::env::VarError::NotPresent) | Ok("auto" | "on")
    )
}

// SAFETY: the extension and its feature are checked before querying its shapes.
unsafe fn supports_coop(ctx: &Context, p: vk::PhysicalDevice, arithmetic: bool) -> bool {
    use vk::ComponentTypeKHR as T;
    let i = &ctx.instance;
    if !i.enumerate_device_extension_properties(p).is_ok_and(|ext| {
        ext.iter()
            .any(|e| e.extension_name_as_c_str().ok() == Some(khr::cooperative_matrix::NAME))
    }) {
        return false;
    }
    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
    let mut stages = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    i.get_physical_device_properties2(
        p,
        &mut vk::PhysicalDeviceProperties2::default()
            .push_next(&mut sub)
            .push_next(&mut stages),
    );
    let mut f = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    i.get_physical_device_features2(
        p,
        &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f),
    );
    sub.subgroup_size == 32
        && (!arithmetic
            || sub
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::ARITHMETIC))
        && stages
            .cooperative_matrix_supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        && f.cooperative_matrix != 0
        && khr::cooperative_matrix::Instance::new(&ctx._entry, i)
            .get_physical_device_cooperative_matrix_properties(p)
            .is_ok_and(|props| {
                props.iter().any(|s| {
                    (s.m_size, s.n_size, s.k_size) == (8, 8, 8)
                        && s.scope == vk::ScopeKHR::SUBGROUP
                        && s.saturating_accumulation == 0
                        && (s.a_type, s.b_type, s.c_type, s.result_type)
                            == (T::FLOAT16, T::FLOAT16, T::FLOAT32, T::FLOAT32)
                })
            })
}

fn open(code: &'static [u8], lengths: [usize; 3], groups: [u32; 2]) -> Option<Queue> {
    if code.is_empty() || groups.iter().any(|&v| v == 0 || v > 65535) {
        return None;
    }
    open_compute(
        code,
        lengths,
        Some(groups),
        code != CONV && code != ATTN,
        code == COOP || code == QCOOP,
    )
}

pub(super) fn open_compute(
    code: &'static [u8],
    lengths: [usize; 3],
    groups: Option<[u32; 2]>,
    fp16: bool,
    cooperative: bool,
) -> Option<Queue> {
    if code.is_empty() {
        return None;
    }
    // SAFETY: each private caller checks the exact shader layout and dispatch
    // bounds. Context owns the loader until after Queue's device teardown.
    unsafe {
        // Avoid a loader search for every layer on a CPU-only host.
        static LOADER: std::sync::OnceLock<Option<Entry>> = std::sync::OnceLock::new();
        let entry = LOADER.get_or_init(|| Entry::load().ok()).clone()?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
            .ok()?;
        let ctx = Context {
            _entry: entry,
            instance,
        };
        let i = &ctx.instance;
        let (p, family) = i
            .enumerate_physical_devices()
            .ok()?
            .into_iter()
            .find_map(|p| {
                let prop = i.get_physical_device_properties(p);
                if prop.api_version < vk::API_VERSION_1_2
                    || prop.device_type == vk::PhysicalDeviceType::CPU
                    || lengths
                        .iter()
                        .any(|&l| l > prop.limits.max_storage_buffer_range as usize)
                {
                    return None;
                }
                if code == VAE_ATTN && prop.limits.max_compute_shared_memory_size < 32768 {
                    return None;
                }
                if code == ATTN || code == ATTN_HALF || code == VAE_ATTN {
                    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
                    i.get_physical_device_properties2(
                        p,
                        &mut vk::PhysicalDeviceProperties2::default().push_next(&mut sub),
                    );
                    if !matches!(sub.subgroup_size, 32 | 64 | 128)
                        || !sub.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
                        || !sub
                            .supported_operations
                            .contains(vk::SubgroupFeatureFlags::SHUFFLE)
                    {
                        return None;
                    }
                }
                i.get_physical_device_queue_family_properties(p)
                    .iter()
                    .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .map(|q| (p, q as u32))
            })?;
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.])];
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        let mut storage =
            vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(true);
        let mut fp = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
        let mut coop =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        // SPIR-V cooperative matrix modules use the Vulkan memory model.
        let mut memory_model =
            vk::PhysicalDeviceVulkanMemoryModelFeatures::default().vulkan_memory_model(true);
        let exts = [khr::cooperative_matrix::NAME.as_ptr()];
        if fp16 {
            info = info.push_next(&mut storage).push_next(&mut fp);
        }
        if cooperative {
            if !supports_coop(&ctx, p, groups.is_none()) {
                return None;
            }
            info = info
                .push_next(&mut coop)
                .push_next(&mut memory_model)
                .enabled_extension_names(&exts);
        }
        let device = i.create_device(p, &info, None).ok()?;
        Queue::from_device(
            ctx,
            device,
            p,
            family,
            None,
            Kernel {
                lengths,
                code,
                groups,
                cache_readback: true,
                ffn: groups.is_none(),
            },
            #[cfg(feature = "hyperdrive")]
            false,
        )
        .ok()
    }
}

impl Queue {
    // SAFETY: internal callers use only plain numeric types. All mappings
    // start aligned and are exclusively borrowed between fence waits.
    pub(super) unsafe fn mapped<T>(&mut self, index: usize) -> &mut [T] {
        let b = &self.buffers[index];
        std::slice::from_raw_parts_mut(
            b.mapped.unwrap().as_ptr().cast(),
            b.len / std::mem::size_of::<T>(),
        )
    }
    fn shape(&mut self, shape: [usize; 4]) {
        // SAFETY: both shaders reserve 16 bytes before the activation data.
        unsafe {
            self.mapped::<u32>(0)[..4].copy_from_slice(&shape.map(|v| v as u32));
        }
    }
    pub(super) fn read(&mut self, offset: usize, out: &mut [f32]) {
        // SAFETY: called only after a successful fence wait.
        unsafe {
            out.copy_from_slice(&self.mapped::<f32>(2)[offset..offset + out.len()]);
        }
    }
}

// Queue owns the instance, device, descriptors, staging buffers and
// prerecorded dispatch. Keep one high-water allocation across calls. Shape
// headers bound the active workgroups when a smaller dispatch follows.
struct Resident {
    shader: &'static [u8],
    groups: [u32; 2],
    lengths: [usize; 3],
    queue: Queue,
}

fn resident() -> std::sync::MutexGuard<'static, Option<Resident>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Option<Resident>>> =
        std::sync::OnceLock::new();
    CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Release the shared image queue and its high-water buffers.
pub fn evict() {
    *resident() = None;
}

fn acquire<'a>(
    slot: &'a mut Option<Resident>,
    shader: &'static [u8],
    coop: Option<&'static [u8]>,
    mut lengths: [usize; 3],
    mut groups: [u32; 2],
) -> Option<&'a mut Queue> {
    if let Some(old) = slot
        .as_ref()
        .filter(|r| r.shader == shader && !r.queue.failed)
    {
        for (x, y) in lengths.iter_mut().zip(old.lengths) {
            *x = (*x).max(y);
        }
        for (x, y) in groups.iter_mut().zip(old.groups) {
            *x = (*x).max(y);
        }
        if lengths == old.lengths && groups == old.groups {
            return Some(&mut slot.as_mut()?.queue);
        }
    }
    // Drop before replacement to keep simultaneous mappings bounded.
    *slot = None;
    let queue = coop
        .and_then(|c| open(c, lengths, groups))
        .or_else(|| open(shader, lengths, groups))?;
    Some(
        &mut slot
            .insert(Resident {
                shader,
                groups,
                lengths,
                queue,
            })
            .queue,
    )
}

/// A failed dispatch disables the remainder of this decode.
#[derive(Default)]
pub struct Convolver {
    half_inputs: bool,
    #[cfg(test)]
    tiled: bool,
    #[cfg(test)]
    device_ms: Option<f64>,
    unavailable: bool,
    pub calls: usize,
}
impl Convolver {
    pub fn packed_half() -> Self {
        Self {
            half_inputs: true,
            ..Default::default()
        }
    }
    /// CPU-packed 3x3 weights, 16 output channels per block.
    pub fn run(
        &mut self,
        x: &[f32],
        w: usize,
        k: usize,
        weights: &[f32],
        bias: &[f32],
        out: &mut [f32],
    ) -> bool {
        let n = bias.len();
        if self.unavailable
            || !(4..=8192).contains(&w)
            || !w.is_multiple_of(4)
            || !(4..=512).contains(&k)
            || !k.is_multiple_of(4)
            || !(16..=512).contains(&n)
            || !n.is_multiple_of(16)
            || weights.len() != 9 * k * n
            || !x.len().is_multiple_of(w * k)
        {
            return false;
        }
        let h = x.len() / (w * k);
        if !(1..=8192).contains(&h) || out.len() != h * w * n {
            return false;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if metal::forced() && metal::conv([h, w, k, n], x, weights, bias, out) {
            self.calls += 1;
            return true;
        }
        // At most 32 MiB per plane including the two halo rows.
        let rows = ((32 << 20) / (4 * w * k.max(n))).min(64);
        if rows < 3 {
            return false;
        }
        let bytes = if self.half_inputs { 2 } else { 4 };
        let lengths = [
            16 + bytes * rows * w * k,
            bytes * (weights.len() + n),
            4 * rows * w * n,
        ];
        // A single channel block preserves the tap-major FMA order. Larger
        // K changes the reduction order in the shared-memory shader.
        #[cfg(not(test))]
        let tiled = k == 32 && sched::is_snapdragon();
        #[cfg(test)]
        let tiled = self.tiled;
        let kernel = if tiled
            && self.half_inputs
            && w.is_multiple_of(8)
            && k.is_multiple_of(32)
            && n.is_multiple_of(32)
        {
            (TILED, w / 8 * rows.div_ceil(8))
        } else {
            (CONV, (w * rows).div_ceil(32))
        };
        let mut slot = resident();
        let Some(q) = acquire(
            &mut slot,
            kernel.0,
            None,
            lengths,
            [n.div_ceil(32) as u32, kernel.1 as u32],
        ) else {
            self.unavailable = true;
            return false;
        };
        // SAFETY: exact lengths checked above. No dispatch is pending.
        unsafe {
            if self.half_inputs {
                let b = q.mapped::<f16>(1);
                b[..n].convert_from_f32_slice(bias);
                b[n..n + weights.len()].convert_from_f32_slice(weights);
            } else {
                let b = q.mapped::<f32>(1);
                b[..n].copy_from_slice(bias);
                b[n..n + weights.len()].copy_from_slice(weights);
            }
        }
        for start in (0..h).step_by(rows - 2) {
            let end = (start + rows - 2).min(h);
            let lo = start.saturating_sub(1);
            let hi = (end + 1).min(h);
            // The shader decodes the last header word as a signed int.
            let channels = if self.half_inputs {
                (-(n as i32)) as u32 as usize
            } else {
                n
            };
            q.shape([hi - lo, w, k, channels]);
            // SAFETY: hi-lo <= rows, after the four-word header.
            unsafe {
                let band = &x[lo * w * k..hi * w * k];
                if self.half_inputs {
                    q.mapped::<f16>(0)[8..8 + band.len()].convert_from_f32_slice(band);
                } else {
                    q.mapped::<f32>(0)[4..4 + band.len()].copy_from_slice(band);
                }
            }
            if q.dispatch().is_err() {
                *slot = None;
                self.unavailable = true;
                sched::forbid_fallback("Vulkan convolution dispatch");
                return false;
            }
            #[cfg(test)]
            if let Some(ms) = &mut self.device_ms {
                *ms += dispatch_ms(q);
            }
            q.read((start - lo) * w * n, &mut out[start * w * n..end * w * n]);
        }
        self.calls += 1;
        true
    }
}

/// One Klein QK panel. Inputs use the CPU 8-row by 8-channel packed
/// layout. Signed bytes and all partial sums (128 * 128² at most) are
/// exactly representable in FP16 operands and FP32 accumulators respectively.
/// Leave row scaling to the calling CPU kernel.
pub fn klein_qk(qcodes: &[u8], kcodes: &[u8], out: &mut [f32]) -> Option<std::time::Duration> {
    const M: usize = 128;
    const N: usize = 4608;
    const D: usize = 128;
    if qcodes.len() != M * D || kcodes.len() != N * D || out.len() != M * N {
        return None;
    }
    let mut slot = resident();
    let q = acquire(
        &mut slot,
        TILE,
        None,
        [16 + M * D * 2, N * D * 2, M * N * 4],
        [(N / 32) as u32, (M / 32) as u32],
    )?;
    q.shape([M, D, N, 0]);
    for (binding, src) in [qcodes, kcodes].into_iter().enumerate() {
        // SAFETY: the checked binding lengths include the shape header.
        let dst = unsafe {
            &mut q.mapped::<f16>(binding)[if binding == 0 { 8 } else { 0 }..][..src.len()]
        };
        for (g, rows) in dst.as_chunks_mut::<{ 8 * D }>().0.iter_mut().enumerate() {
            for (r, row) in rows.as_chunks_mut::<D>().0.iter_mut().enumerate() {
                for (i, v) in row.iter_mut().enumerate() {
                    let offset = g * 8 * D + i / 8 * 64 + r * 8 + i % 8;
                    *v = f16::from_f32(src[offset] as i8 as f32);
                }
            }
        }
    }
    let start = std::time::Instant::now();
    if q.dispatch().is_err() {
        *slot = None;
        sched::forbid_fallback("Klein Vulkan QK dispatch");
        return None;
    }
    let elapsed = start.elapsed();
    // A completed dispatch remains usable after a scheduling delay.
    q.read(0, out);
    out.iter().all(|v| v.is_finite()).then_some(elapsed)
}

/// A projection is split along M. The same packed weights serve every panel.
pub fn project(x: &[f32], weights: &[f32], k: usize, n: usize) -> Option<Vec<f32>> {
    if !enabled() || k.checked_mul(n)? != weights.len() {
        return None;
    }
    gemm(x, k, n, 0, |q| {
        // SAFETY: exactly k*n half values, before submission.
        unsafe {
            q.mapped::<f16>(1)[..weights.len()].convert_from_f32_slice(weights);
        }
    })
}

/// Borrowed GGML rows in output-major order.
#[derive(Clone, Copy)]
pub enum Quantized<'a> {
    Q4K(&'a [u8]),
    Q8(&'a [u8]),
}

pub fn project_quantized(
    x: &[f32],
    weights: Quantized<'_>,
    k: usize,
    n: usize,
) -> Option<Vec<f32>> {
    let (format, bytes, block, size) = match weights {
        Quantized::Q4K(b) => (4, b, 256, 144),
        Quantized::Q8(b) => (8, b, 32, 34),
    };
    if !enabled()
        || !k.is_multiple_of(block)
        || bytes.len() != (k / block).checked_mul(n)?.checked_mul(size)?
    {
        return None;
    }
    gemm(x, k, n, format, |q| q.write(1, bytes))
}

fn gemm(
    x: &[f32],
    k: usize,
    n: usize,
    format: usize,
    pack: impl FnOnce(&mut Queue),
) -> Option<Vec<f32>> {
    if !(32..=16384).contains(&k)
        || !(32..=16384).contains(&n)
        || !k.is_multiple_of(32)
        || !n.is_multiple_of(32)
        || !x.len().is_multiple_of(k)
        || k * n > 64 << 20
    {
        return None;
    }
    let m = x.len() / k;
    if !(256..=131072).contains(&m) || m * n > 512 << 20 {
        return None;
    }
    let rows = m.next_multiple_of(32).min(2048);
    let (coop, tile, len) = match format {
        4 => (QCOOP, QTILE, k * n / 256 * 144),
        8 => (QCOOP, QTILE, k * n / 32 * 34),
        _ => (COOP, TILE, 2 * k * n),
    };
    let lengths = [16 + 2 * rows * k, len, 4 * rows * n];
    let groups = [(n / 32) as u32, (rows / 32) as u32];
    let mut slot = resident();
    let q = acquire(&mut slot, tile, Some(coop), lengths, groups)?;
    pack(q);
    let mut out = Vec::new();
    out.try_reserve_exact(m * n).ok()?;
    out.resize(m * n, 0.);
    for (input, output) in x.chunks(rows * k).zip(out.chunks_mut(rows * n)) {
        q.shape([(input.len() / k).next_multiple_of(32), k, n, format]);
        // SAFETY: binding 0 holds rows*k halves after a 16-byte header.
        let a = unsafe { &mut q.mapped::<f16>(0)[8..] };
        a[..input.len()].convert_from_f32_slice(input);
        a[input.len()..input.len().next_multiple_of(32 * k)].fill(f16::ZERO);
        if q.dispatch().is_err() {
            *slot = None;
            sched::forbid_fallback("Vulkan image GEMM dispatch");
            return None;
        }
        q.read(0, output);
        if output.iter().any(|v| !v.is_finite()) {
            return None;
        }
    }
    Some(out)
}

/// Non-causal attention with scaled Q. Input is [Q/K/V,head,token,128],
/// output is [token,head,128]. The caller owns CPU fallback.
pub fn attention128(
    qkv: &[f32],
    heads: usize,
    n: usize,
    half: bool,
    out: &mut [f32],
) -> Option<()> {
    attention128_profiled(qkv, heads, n, half, out).map(|_| ())
}

/// Returns peak wall time from submit through fence wait.
pub fn attention128_profiled(
    qkv: &[f32],
    heads: usize,
    n: usize,
    half: bool,
    out: &mut [f32],
) -> Option<std::time::Duration> {
    if !(1..=24).contains(&heads) || !(32..=4608).contains(&n) || !n.is_multiple_of(32) {
        return None;
    }
    let len = heads * n * 128;
    if qkv.len() != 3 * len || out.len() != len {
        return None;
    }
    attention_panels(qkv, heads, n, half, out, false)
}

/// Single 512-channel head. The input contains a 256-row query panel
/// (pre-scaled) followed by all 16384 keys and values, position-major.
pub fn vae_attention(qkv: &[f32], out: &mut [f32]) -> Option<std::time::Duration> {
    if out.len() != 256 * 512 || qkv.len() != out.len() + 2 * 16384 * 512 {
        return None;
    }
    attention_panels(qkv, 1, 16384, true, out, true)
}

fn attention_panels(
    qkv: &[f32],
    heads: usize,
    n: usize,
    half: bool,
    out: &mut [f32],
    vae: bool,
) -> Option<std::time::Duration> {
    let len = out.len();
    let rows = if vae { 256 } else { 128 };
    let bytes = len * if half { 2 } else { 4 };
    let mut slot = resident();
    let q = acquire(
        &mut slot,
        if vae {
            VAE_ATTN
        } else if half {
            ATTN_HALF
        } else {
            ATTN
        },
        None,
        [
            16 + bytes,
            if vae { 4 * n * 512 } else { 2 * bytes },
            4 * len + if vae { 16 * rows } else { 0 },
        ],
        [if vae { 32 } else { (n / 32).min(4) as u32 }, 1],
    )?;

    for (i, src) in [&qkv[..len], &qkv[len..]].into_iter().enumerate() {
        let offset = if i == 0 { 16 } else { 0 };
        // SAFETY: the checked layout above includes the binding zero header.
        unsafe {
            if half {
                q.mapped::<f16>(i)[offset / 2..][..src.len()].convert_from_f32_slice(src);
            } else {
                q.mapped::<f32>(i)[offset / 4..][..src.len()].copy_from_slice(src);
            }
        }
    }
    let mut peak = std::time::Duration::ZERO;
    // Limit each submit to one head and a bounded panel of query rows.
    let panels = if vae { n / 1024 } else { heads };
    let queries = if vae { rows } else { n };
    let mut over_budget = 0;
    for panel in 0..panels {
        for base in (0..queries).step_by(rows) {
            q.shape([n, heads, if vae { panel * 1024 } else { panel }, base]);
            let start = std::time::Instant::now();
            if q.dispatch().is_err() {
                *slot = None;
                sched::forbid_fallback("Vulkan dispatch failed");
                return None;
            }
            let elapsed = start.elapsed();
            peak = peak.max(elapsed);
            over_budget = if elapsed >= std::time::Duration::from_millis(15) {
                over_budget + 1
            } else {
                0
            };
            if over_budget >= 3 {
                sched::forbid_fallback("Vulkan attention exceeded three consecutive panel budgets");
                eprintln!("Vulkan attention stopped at {peak:?}");
                return None;
            }
        }
    }
    q.read(0, out);
    out.iter().all(|x| x.is_finite()).then_some(peak)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires hardware Vulkan with FP16 storage"]
    fn klein_qk_exact() {
        let codes = |n| {
            (0..n * 128)
                .map(|i| (i * 79 + i / 71) as u8)
                .collect::<Vec<_>>()
        };
        let q = codes(128);
        let k = codes(4608);
        let mut out = vec![0.; 128 * 4608];
        let peak = klein_qk(&q, &k, &mut out).unwrap();
        eprintln!("Klein QK peak={peak:?}");
        let at = |data: &[u8], r: usize, i: usize| {
            data[r / 8 * 1024 + i / 8 * 64 + r % 8 * 8 + i % 8] as i8 as i32
        };
        for row in 0..128 {
            for col in 0..4608 {
                let expected: i32 = (0..128).map(|i| at(&q, row, i) * at(&k, col, i)).sum();
                assert_eq!(out[row * 4608 + col], expected as f32);
            }
        }
    }

    #[test]
    fn attention_shape_guards() {
        assert!(vae_attention(&[], &mut []).is_none());
        assert!(attention128(&[], 1, 4608, true, &mut []).is_none());
        assert!(attention128(&[], 1, 33, true, &mut []).is_none());
    }

    #[test]
    #[ignore = "requires hardware Vulkan with FP16 storage"]
    fn vae_uniform_attention() {
        let len = 256 * 512;
        let kv = 16384 * 512;
        let mut x = vec![0.; len + 2 * kv];
        for (i, v) in x[len + kv..].iter_mut().enumerate() {
            *v = (i % 512) as f32 / 512. + (i / 512 % 2) as f32;
        }
        let mut out = vec![f32::NAN; len];
        let peak = vae_attention(&x, &mut out).unwrap();
        eprintln!("VAE uniform attention peak={peak:?}");
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, (i % 512) as f32 / 512. + 0.5);
        }
    }

    #[test]
    #[ignore = "requires hardware Vulkan with FP16 storage"]
    fn vae_panel_rescales_mass() {
        let len = 256 * 512;
        let kv = 16384 * 512;
        let mut x = vec![0.; len + 2 * kv];
        // Only the last channel contributes to the score. The second
        // half raises the running maximum for every other query.
        for row in 0..256 {
            x[row * 512 + 511] = if row % 2 == 0 { 1. } else { -1. };
        }
        for key in 8192..16384 {
            x[len + key * 512 + 511] = 2.;
            x[len + kv + key * 512..][..512].fill(1.);
        }
        let mut out = vec![f32::NAN; len];
        vae_attention(&x, &mut out).unwrap();
        for (i, &y) in out.iter().enumerate() {
            let expected = 1.
                / (1.
                    + if i / 512 % 2 == 0 {
                        (-2f32).exp()
                    } else {
                        2f32.exp()
                    });
            assert!((y - expected).abs() < 0.0002);
        }
    }

    #[test]
    #[ignore = "requires hardware Vulkan and 2 GiB RAM"]
    fn up3_probe() {
        use std::time::Instant;
        let (w, k) = (1024, 128);
        let values = |len: usize, m: usize| {
            (0..len)
                .map(|i| ((i * 73 + i / 127) % m) as f32 / 128. - 0.5)
                .collect::<Vec<_>>()
        };
        let mut x = values(w * w * k, 131);
        let mut weights = values(9 * k * k, 137);
        let mut bias = values(k, 139);
        let mut out = vec![0.; x.len()];
        let mut reference = vec![0.; x.len()];
        for uniform in [false, true] {
            if uniform {
                x.fill(1.);
                weights.fill(1.);
                bias.fill(0.);
            }
            for tiled in [true, false] {
                let mut conv = Convolver {
                    tiled,
                    ..Convolver::packed_half()
                };
                assert!(conv.run(
                    &x[..w * k * 9],
                    w,
                    k,
                    &weights,
                    &bias,
                    &mut out[..w * k * 9]
                ));
                {
                    let slot = resident();
                    let owner = &slot.as_ref().unwrap().queue.owner;
                    // SAFETY: the resident queue owns this instance and physical device.
                    let coop = unsafe { supports_coop(&owner.context, owner.pd, false) };
                    eprintln!("8x8x8 FP16 cooperative matrix available={coop}");
                }
                conv.device_ms = Some(0.);
                let start = Instant::now();
                assert!(conv.run(&x, w, k, &weights, &bias, &mut out));
                eprintln!(
                    "tiled={tiled} elapsed={:?} device_ms={:?}",
                    start.elapsed(),
                    conv.device_ms
                );
                if tiled {
                    reference.copy_from_slice(&out);
                } else {
                    assert!(out
                        .iter()
                        .zip(&reference)
                        .all(|(a, b)| (a - b).abs() < 0.001));
                }
            }
            if uniform {
                for (i, px) in out.chunks_exact(k).enumerate() {
                    let taps = |v| if v == 0 || v == w - 1 { 2 } else { 3 };
                    let expected = (taps(i / w) * taps(i % w) * k) as f32;
                    assert!(px.iter().all(|v| *v == expected));
                }
            }
        }
    }

    #[test]
    #[ignore = "requires Vulkan subgroup shuffle"]
    fn bidirectional_attention() {
        for half in [false, true] {
            for n in [96, 32] {
                let len = 2 * n * 128;
                let x: Vec<_> = (0..3 * len)
                    .map(|i| ((i as f32) * 0.031).sin() * 0.3)
                    .collect();
                let mut out = vec![0.; len];
                attention128(&x, 2, n, half, &mut out).unwrap();
                let mut worst = 0f32;
                for h in 0..2 {
                    for t in 0..n {
                        let q = &x[(h * n + t) * 128..][..128];
                        let weights: Vec<_> = (0..n)
                            .map(|j| {
                                q.iter()
                                    .zip(&x[len + (h * n + j) * 128..])
                                    .map(|(a, b)| a * b)
                                    .sum::<f32>()
                                    .exp()
                            })
                            .collect();
                        let sum = weights.iter().sum::<f32>();
                        for d in 0..128 {
                            let expected = weights
                                .iter()
                                .enumerate()
                                .map(|(j, w)| w * x[2 * len + (h * n + j) * 128 + d])
                                .sum::<f32>()
                                / sum;
                            worst = worst.max((expected - out[(t * 2 + h) * 128 + d]).abs());
                        }
                    }
                }
                eprintln!("attention n={n} half={half} max_error={worst}");
                assert!(worst < if half { 0.0005 } else { 0.00001 });
            }
        }
        evict();
    }

    #[test]
    fn invalid_shapes_fall_back_before_upload() {
        assert!(project(&[], &[], usize::MAX, 32).is_none());
        assert!(project(&[0.; 32 * 255], &[0.; 32 * 32], 32, 32).is_none());
        assert!(project_quantized(&[], Quantized::Q4K(&[0; 144]), 256, 32).is_none());
        assert!(project_quantized(&[], Quantized::Q8(&[]), 0, usize::MAX).is_none());
        assert!(!Convolver::default().run(&[], usize::MAX, 4, &[], &[], &mut []));
    }

    #[test]
    #[ignore = "requires hardware Vulkan FP16"]
    fn reuse_across_shapes_and_weight_changes() {
        for (m, k, n, w) in [
            (545, 512, 256, 0.25),
            (257, 256, 64, 0.125),
            (257, 256, 64, -0.25),
        ] {
            let result = project(&vec![0.5; m * k], &vec![w; k * n], k, n).unwrap();
            assert!(result.iter().all(|&y| y == 0.5 * w * k as f32));
        }
    }

    #[test]
    #[ignore = "requires hardware Vulkan"]
    fn packed_conv_single_block_bits() {
        let values = |len: usize| {
            (0..len)
                .map(|i| ((i * 73 + i / 7) % 151) as f32 / 137.0 - 0.5)
                .collect::<Vec<_>>()
        };
        for (w, h, n) in [(8, 1, 32), (24, 67, 64), (64, 127, 32)] {
            let x = values(w * h * 32);
            let weights = values(9 * 32 * n);
            let bias = values(n);
            let run = |tiled| {
                let mut conv = Convolver {
                    tiled,
                    ..Convolver::packed_half()
                };
                let mut out = vec![f32::NAN; w * h * n];
                assert!(conv.run(&x, w, 32, &weights, &bias, &mut out));
                assert!(out.iter().all(|x| x.is_finite()));
                out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            assert!(run(true) == run(false));
        }
    }

    #[test]
    #[ignore = "requires hardware Vulkan"]
    fn convolution_transitions() {
        for mut conv in [
            Convolver::default(),
            Convolver::packed_half(),
            Convolver::default(),
        ] {
            for (w, k, n) in [(64, 64, 64), (32, 32, 32), (128, 32, 16)] {
                let mut out = vec![0.; w * 67 * n];
                assert!(conv.run(
                    &vec![0.5; w * 67 * k],
                    w,
                    k,
                    &vec![0.25; 9 * k * n],
                    &vec![1.; n],
                    &mut out
                ));
                for (i, px) in out.chunks_exact(n).enumerate() {
                    let taps = (if i % w == 0 || i % w == w - 1 { 2 } else { 3 })
                        * (if i / w == 0 || i / w == 66 { 2 } else { 3 });
                    assert!(px.iter().all(|&v| v == 1. + (k * taps) as f32 / 8.));
                }
            }
        }
    }

    #[test]
    #[ignore = "requires cooperative matrix and tiled Vulkan"]
    fn packed_projections() {
        check_projections(QCOOP);
        check_projections(QTILE);
    }

    #[test]
    #[ignore = "requires tiled Vulkan"]
    fn tiled_projections() {
        check_projections(QTILE);
    }

    fn check_projections(shader: &'static [u8]) {
        // Identity input exposes each scale, minimum and code independently.
        let (m, k, n) = (256, 256, 32);
        for format in [4, 8] {
            let mut bytes = vec![];
            let mut expected = vec![0.; m * n];
            for col in 0..n {
                if format == 4 {
                    bytes.extend([0, 0x3c, 0, 0x38]);
                    // scales 1,2,3,4,21,38,55,8 and minima 5,6,7,8,25,42,59,12
                    bytes.extend([65, 130, 195, 4, 69, 134, 199, 8, 0x95, 0xa6, 0xb7, 0xc8]);
                    bytes.extend((0..128).map(|i| (i + col * 7) as u8));
                    for r in 0..k {
                        let g = r / 32;
                        let packed = (r / 64 * 32 + r % 32 + col * 7) as u8;
                        let code = (packed >> (4 * (g % 2))) & 15;
                        expected[r * n + col] = f32::from(code)
                            * [1., 2., 3., 4., 21., 38., 55., 8.][g]
                            - 0.5 * [5., 6., 7., 8., 25., 42., 59., 12.][g];
                    }
                } else {
                    for r in 0..k {
                        if r % 32 == 0 {
                            bytes.extend([0, 0x38]);
                        }
                        let code = (r + col) as u8;
                        bytes.push(code);
                        expected[r * n + col] = f32::from(code as i8) * 0.5;
                    }
                }
            }
            {
                let mut q = open(shader, [16 + 2 * m * k, bytes.len(), 4 * m * n], [1, 8]).unwrap();
                q.shape([m, k, n, format]);
                q.write(1, &bytes);
                // SAFETY: first upload to binding 0 after the header.
                let input = unsafe { &mut q.mapped::<f16>(0)[8..] };
                input.fill(f16::ZERO);
                for r in 0..k {
                    input[r * k + r] = f16::ONE;
                }
                q.dispatch().unwrap();
                let mut out = vec![0.; m * n];
                q.read(0, &mut out);
                for (i, (a, b)) in out.iter().zip(&expected).enumerate() {
                    assert_eq!(a, b, "format={format}, index={i}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires hardware Vulkan FP16"]
    fn throughput() {
        measure("tile", TILE);
        measure("coop", COOP);
    }

    #[test]
    #[ignore = "requires hardware Vulkan FP16"]
    fn tiled_throughput() {
        measure("tile", TILE);
    }

    fn measure(name: &str, code: &'static [u8]) {
        let (m, k, n) = (1152, 4608, 4608);
        {
            let mut q = open(
                code,
                [16 + 2 * m * k, 2 * k * n, 4 * m * n],
                [(n / 32) as u32, (m / 32) as u32],
            )
            .expect(name);
            q.shape([m, k, n, 0]);
            // SAFETY: fill both coherent inputs before the first submit.
            unsafe {
                q.mapped::<f16>(0)[8..].fill(f16::from_f32(0.125));
                q.mapped::<f16>(1).fill(f16::from_f32(0.25));
            }
            q.dispatch().unwrap();
            let start = std::time::Instant::now();
            for _ in 0..5 {
                q.dispatch().unwrap();
            }
            let secs = start.elapsed().as_secs_f64() / 5.;
            let mut y = vec![0.; m * n];
            q.read(0, &mut y);
            eprintln!(
                "{name} {} ms {} TFLOP/s sample {}",
                secs * 1000.,
                2. * (m * k * n) as f64 / secs / 1e12,
                y[0]
            );
            assert!(y.iter().all(|&v| v == 144.));
        }
    }
}
