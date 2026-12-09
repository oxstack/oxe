//! Opt-in Hexagon HMX dense prefill offload for Qwen4-35B-A3B via `oxn::linear`.
//!
//! Only large dense 2-D trunk projections (`blk.0..39.*`, `K >= 2048`, `O >= 2048`,
//! `O * K >= 2048 * 4096`, both dimensions multiples of 32) are placed on the NPU; routed experts,
//! embeddings, and decode (`T < min_tokens`) always run on CPU. Any backend error latches permanent
//! CPU fallback for the lifetime of the context (never retries, never crashes).

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use gguf::{GgmlType, TensorInfo};
use kernels_sys::QType;
use oxn::linear::{NpuConfig, NpuCtx, NpuLinear, WeightRows};
use oxn::wfmt::WFmt;
use oxn::Backend;

/// Default minimum ubatch width for offloading dense prefill projections to the NPU.
pub const DEFAULT_MIN_TOKENS: usize = 64;

/// Maximum per-PD DMA-heap reservation (matches `oxn_host.c` `OXN_HOST_WINDOW_MAX` = 3.5 GiB).
const MAX_PD_BYTES: usize = 7usize << 29;

/// Weight budget inside one PD (leaves headroom for act/out buffers and slab slack).
const DEFAULT_WEIGHT_BUDGET: usize = 2560 << 20;

struct BoundedBackend {
    inner: Box<dyn Backend>,
    reserved: Vec<usize>,
}

impl Backend for BoundedBackend {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn sessions(&self) -> usize {
        self.inner.sessions()
    }
    fn vtcm_bytes(&self) -> u32 {
        self.inner.vtcm_bytes()
    }
    fn alloc(&mut self, s: usize, bytes: usize) -> Result<oxn::Buf, String> {
        let used = *self
            .reserved
            .get(s)
            .ok_or("qwen4-npu: bad allocation session")?;
        let next = used
            .checked_add(bytes)
            .ok_or("qwen4-npu: reserved capacity overflow")?;
        if next > MAX_PD_BYTES {
            return Err("qwen4-npu: exceeded 3.5 GiB per-PD reserved-capacity bound".into());
        }
        let b = self.inner.alloc(s, bytes)?;
        self.reserved[s] = next;
        Ok(b)
    }
    fn gemm(&mut self, s: usize, a: &oxn::GemmArgs) -> Result<oxn::GemmStats, String> {
        self.inner.gemm(s, a)
    }
}

struct GgufWeightRows<'a> {
    data: &'a [u8],
    ty: QType,
    o: usize,
    k: usize,
    row_bytes: usize,
}

impl<'a> GgufWeightRows<'a> {
    fn new(tensor: &TensorInfo, data: &'a [u8]) -> Result<Self, String> {
        let ty = match tensor.ty {
            GgmlType::Q8_0 => QType::Q8_0,
            GgmlType::Q4_K => QType::Q4K,
            GgmlType::Q5_K => QType::Q5K,
            GgmlType::Q6_K => QType::Q6K,
            _ => {
                return Err(format!(
                    "qwen4-npu: unsupported source quant {:?} for {}",
                    tensor.ty, tensor.name
                ))
            }
        };
        if tensor.shape.len() != 2 {
            return Err("qwen4-npu: source tensor must be 2-D".into());
        }
        let k = usize::try_from(tensor.shape[0]).map_err(|_| "qwen4-npu: K overflow")?;
        let o = usize::try_from(tensor.shape[1]).map_err(|_| "qwen4-npu: O overflow")?;
        if k == 0 || o == 0 || !k.is_multiple_of(ty.qk()) {
            return Err("qwen4-npu: invalid quantized row shape".into());
        }
        let row_bytes = (k / ty.qk())
            .checked_mul(ty.block_bytes())
            .ok_or("qwen4-npu: row size overflow")?;
        let bytes = row_bytes
            .checked_mul(o)
            .ok_or("qwen4-npu: tensor size overflow")?;
        if bytes != data.len() {
            return Err("qwen4-npu: source byte length mismatch".into());
        }
        Ok(Self {
            data,
            ty,
            o,
            k,
            row_bytes,
        })
    }
}

impl WeightRows for GgufWeightRows<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.o, self.k)
    }
    fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        if row >= self.o || dst.len() != self.k {
            return Err("qwen4-npu: row index or output size mismatch".into());
        }
        let start = row * self.row_bytes;
        kernels_sys::dequantize_row(self.ty, &self.data[start..start + self.row_bytes], dst);
        Ok(())
    }
}

/// Whether a 2-D dense trunk tensor should be offloaded to the NPU during prefill.
/// Restricts offload to large projections (`>= 8.4M` params: `attn_qkv`, `attn_gate`,
/// `ssm_out`, `attn_q`, `attn_output`) where HMX compute dominates FastRPC and pack/unpack
/// overhead, keeping smaller `hc_*`/`shexp`/`attn_k,v` matrices on CPU and preserving
/// RAM headroom for the routed-expert LFU cache.
pub fn is_candidate_tensor(t: &TensorInfo) -> bool {
    if t.shape.len() != 2 || !t.name.starts_with("blk.") {
        return false;
    }
    if t.name.contains("_exps.") || t.name.contains("_inject.") {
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
    k >= 2048
        && o >= 2048
        && k.is_multiple_of(32)
        && o.is_multiple_of(32)
        && k.saturating_mul(o) >= 2048 * 4096
}

pub struct Qwen4NpuPrefill {
    ctx: Mutex<NpuCtx>,
    linears: HashMap<String, NpuLinear>,
    failed: AtomicBool,
    calls: AtomicU64,
    rows: AtomicU64,
    pub min_tokens: usize,
    pub fmt: WFmt,
    pub placed_bytes: usize,
    pack_threads: usize,
}

impl Qwen4NpuPrefill {
    /// Open an `oxn` backend (`"emu"` or `"device"`, optionally suffixed with `:fp16` or `:w8`)
    /// and pack eligible Qwen4-35B-A3B dense trunk matrices for prefill offload.
    pub fn open(
        weights: &gguf::qwen4::Weights,
        mode: &str,
        min_tokens: usize,
    ) -> Result<Box<Self>, String> {
        let (backend_mode, fmt_override) = match mode.split_once(':') {
            Some((m, f)) => (m, Some(f)),
            None => (mode, None),
        };
        let backend: Box<dyn Backend> = match backend_mode {
            "emu" => Box::new(oxn::emu::Emu::new(8 << 20, 1)),
            "device" => open_device_backend()?,
            other => {
                return Err(format!(
                    "qwen4-npu: unsupported mode {other:?} (expected emu or device)"
                ))
            }
        };

        let candidates: Vec<(usize, &TensorInfo)> = weights
            .tensors
            .iter()
            .filter(|(_, t)| is_candidate_tensor(t))
            .map(|(s, t)| (*s, t))
            .collect();
        if candidates.is_empty() {
            return Err("qwen4-npu: no eligible dense trunk tensors found".into());
        }

        let all_q8_0 = candidates.iter().all(|(_, t)| t.ty == GgmlType::Q8_0);
        let fmt = match fmt_override {
            Some("fp16") => WFmt::Fp16,
            Some("w8") => {
                if !all_q8_0 {
                    return Err("qwen4-npu: :w8 requires Q8_0 dense trunk tensors".into());
                }
                WFmt::W8
            }
            Some(other) => {
                return Err(format!(
                    "qwen4-npu: unsupported format {other:?} (expected w8 or fp16)"
                ))
            }
            None => {
                if all_q8_0 {
                    WFmt::W8
                } else {
                    WFmt::Fp16
                }
            }
        };

        let pack_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8);
        let budget_bytes = if fmt == WFmt::Fp16 {
            3072 << 20
        } else {
            DEFAULT_WEIGHT_BUDGET
        };

        Self::from_backend_and_weights(
            weights,
            &candidates,
            backend,
            fmt,
            budget_bytes,
            min_tokens,
            pack_threads,
        )
    }

    fn from_backend_and_weights(
        weights: &gguf::qwen4::Weights,
        candidates: &[(usize, &TensorInfo)],
        backend: Box<dyn Backend>,
        fmt: WFmt,
        budget_bytes: usize,
        min_tokens: usize,
        pack_threads: usize,
    ) -> Result<Box<Self>, String> {
        let ns = backend.sessions();
        let bounded = Box::new(BoundedBackend {
            inner: backend,
            reserved: vec![0; ns],
        });
        let mut ctx = NpuCtx::new(
            bounded,
            NpuConfig {
                budget_bytes,
                kc_max: 0,
                ycol: true,
                pack_threads,
                cpu_rows_pct: 0,
                weights: fmt,
                max_blob_bytes: 128 << 20,
                audit: false,
            },
        )?;

        use std::os::unix::fs::FileExt;
        use std::os::unix::io::AsRawFd;

        let mut linears = HashMap::with_capacity(candidates.len());
        let mut placed_bytes = 0usize;
        let mut raw = Vec::<u8>::new();
        for &(shard, t) in candidates {
            let nbytes = t.bytes() as usize;
            if raw.len() < nbytes {
                raw.resize(nbytes, 0);
            }
            let f = weights.files[shard].file();
            let file_off = weights.files[shard].header.data_offset + t.offset;
            f.read_exact_at(&mut raw[..nbytes], file_off)
                .map_err(|e| format!("qwen4-npu: read {}: {e}", t.name))?;
            // SAFETY: advisory syscall on owned shard fd.
            unsafe {
                libc::posix_fadvise(
                    f.as_raw_fd(),
                    file_off as i64,
                    nbytes as i64,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
            let k = t.shape[0] as usize;
            let o = t.shape[1] as usize;
            let placed = if fmt == WFmt::W8 {
                ctx.add_linear(&t.name, &raw[..nbytes], o, k, None)?
            } else {
                let rows = GgufWeightRows::new(t, &raw[..nbytes])?;
                ctx.add_linear_rows(&t.name, &rows)?
            };
            if let Some(lin) = placed {
                let strip = fmt.strip_bytes(lin.kc);
                placed_bytes += (lin.k / lin.kc) * (lin.o / 32) * strip;
                linears.insert(t.name.clone(), lin);
            }
        }
        if linears.is_empty() {
            return Err("qwen4-npu: zero dense linears fit within NPU weight budget".into());
        }

        Ok(Box::new(Self {
            ctx: Mutex::new(ctx),
            linears,
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            min_tokens: min_tokens.max(1),
            fmt,
            placed_bytes,
            pack_threads,
        }))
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
        npu_mm_cb
    }

    fn eval(
        &self,
        name: &str,
        k: usize,
        o: usize,
        t: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), String> {
        if self.failed.load(Ordering::Acquire) {
            return Err("qwen4-npu: fault latched".into());
        }
        let Some(lin) = self.linears.get(name) else {
            return Err(format!("qwen4-npu: unplaced tensor {name}"));
        };
        if lin.k != k || lin.o != o || x.len() != t * k || y.len() != t * o {
            return Err(format!(
                "qwen4-npu: shape mismatch for {name} (got {k}x{o}x{t}, placed {}x{})",
                lin.k, lin.o
            ));
        }
        let ctx = self.ctx.lock().map_err(|_| "qwen4-npu: mutex poisoned")?;
        let act = ctx.act(lin.session, 0, t, lin.k, lin.kc)?;

        let bad_in = AtomicBool::new(false);
        let n_full = t / 32;
        if n_full >= 2 && self.pack_threads > 1 {
            let n_workers = self.pack_threads.min(n_full);
            let next = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|sc| {
                for _ in 0..n_workers {
                    sc.spawn(|| loop {
                        let rt = next.fetch_add(1, Ordering::Relaxed);
                        if rt >= n_full {
                            break;
                        }
                        let sl = &x[rt * 32 * k..(rt + 1) * 32 * k];
                        if sl.iter().any(|v| !v.is_finite() || v.abs() > 65504.0) {
                            bad_in.store(true, Ordering::Relaxed);
                            continue;
                        }
                        // SAFETY: disjoint 32-token row tiles in `act`.
                        unsafe {
                            act.put_tile_rows(rt, 0, k, sl);
                        }
                    });
                }
            });
        } else {
            for rt in 0..n_full {
                let sl = &x[rt * 32 * k..(rt + 1) * 32 * k];
                if sl.iter().any(|v| !v.is_finite() || v.abs() > 65504.0) {
                    bad_in.store(true, Ordering::Relaxed);
                    break;
                }
                // SAFETY: disjoint 32-token row tiles in `act`.
                unsafe {
                    act.put_tile_rows(rt, 0, k, sl);
                }
            }
        }
        for row in n_full * 32..t {
            let sl = &x[row * k..(row + 1) * k];
            if sl.iter().any(|v| !v.is_finite() || v.abs() > 65504.0) {
                bad_in.store(true, Ordering::Relaxed);
                break;
            }
            // SAFETY: padding tokens were zeroed by `ctx.act`; row is within bounds.
            unsafe {
                act.put(row, 0, sl);
            }
        }
        if bad_in.load(Ordering::Relaxed) {
            return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
        }

        let out = ctx.run(lin, &act)?;

        let bad_out = AtomicBool::new(false);
        if n_full >= 2 && self.pack_threads > 1 {
            let full_out = &mut y[..n_full * 32 * o];
            let chunk_elems = 32 * o;
            let n_workers = self.pack_threads.min(n_full);
            let tiles_per_worker = n_full.div_ceil(n_workers);
            std::thread::scope(|sc| {
                for (wi, chunk) in full_out
                    .chunks_mut(tiles_per_worker * chunk_elems)
                    .enumerate()
                {
                    let rt0 = wi * tiles_per_worker;
                    let bad_out = &bad_out;
                    sc.spawn(move || {
                        for (di, tile_dst) in chunk.chunks_exact_mut(chunk_elems).enumerate() {
                            // SAFETY: `out` is immutable until next `ctx.run`, `rt0 + di < n_full`.
                            unsafe {
                                out.tile_rows(rt0 + di, 0, o, tile_dst);
                            }
                            if tile_dst.iter().any(|v| !v.is_finite()) {
                                bad_out.store(true, Ordering::Relaxed);
                            }
                        }
                    });
                }
            });
        } else {
            for rt in 0..n_full {
                let dst = &mut y[rt * 32 * o..(rt + 1) * 32 * o];
                // SAFETY: `out` is valid for the duration of the lock.
                unsafe {
                    out.tile_rows(rt, 0, o, dst);
                }
                if dst.iter().any(|v| !v.is_finite()) {
                    bad_out.store(true, Ordering::Relaxed);
                }
            }
        }
        for row in n_full * 32..t {
            let dst = &mut y[row * o..(row + 1) * o];
            // SAFETY: `out` is valid for the duration of the lock.
            unsafe {
                out.row(row, 0, dst);
            }
            if dst.iter().any(|v| !v.is_finite()) {
                bad_out.store(true, Ordering::Relaxed);
            }
        }

        if bad_out.load(Ordering::Relaxed) {
            return Err("qwen4-npu: nonfinite output".into());
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.rows.fetch_add(t as u64, Ordering::Relaxed);
        Ok(())
    }
}

#[cfg(feature = "npu-device")]
fn open_device_backend() -> Result<Box<dyn Backend>, String> {
    Ok(Box::new(oxn::device::Device::open(1)?))
}

#[cfg(not(feature = "npu-device"))]
fn open_device_backend() -> Result<Box<dyn Backend>, String> {
    Err(
        "qwen4-npu: device mode requires building with --features flash-npu-device and FASTRPC_INC"
            .into(),
    )
}

unsafe extern "C" fn npu_mm_cb(
    w_name: *const c_char,
    k: i64,
    o: i64,
    t: i64,
    x: *const f32,
    y: *mut f32,
    ud: *mut c_void,
) -> c_int {
    if w_name.is_null() || x.is_null() || y.is_null() || ud.is_null() || k <= 0 || o <= 0 || t <= 0
    {
        return -1;
    }
    let npu = &*(ud as *const Qwen4NpuPrefill);
    if npu.failed.load(Ordering::Acquire) {
        return -1;
    }
    let Ok(name) = CStr::from_ptr(w_name).to_str() else {
        npu.failed.store(true, Ordering::Release);
        return -1;
    };
    let (ku, ou, tu) = (k as usize, o as usize, t as usize);
    let xs = std::slice::from_raw_parts(x, tu * ku);
    let ys = std::slice::from_raw_parts_mut(y, tu * ou);
    match npu.eval(name, ku, ou, tu, xs, ys) {
        Ok(()) => 0,
        Err(e) => {
            if !npu.failed.swap(true, Ordering::AcqRel) {
                eprintln!("qwen4-npu: disabled after error ({e}); falling back to CPU");
            }
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_q8_0_matrix(o: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
        };
        let nb = k / 32;
        let mut raw = vec![0u8; o * nb * 34];
        let mut f32_w = vec![0.0f32; o * k];
        for r in 0..o {
            for b in 0..nb {
                let scale = 0.01 + (b % 5) as f32 * 0.002;
                let sh = oxn::tiles::f32_to_half(scale);
                let d_f32 = oxn::tiles::half_to_f32(sh);
                let off = (r * nb + b) * 34;
                raw[off..off + 2].copy_from_slice(&sh.to_le_bytes());
                for j in 0..32 {
                    let q = (rnd() * 60.0).round().clamp(-127.0, 127.0) as i8;
                    raw[off + 2 + j] = q as u8;
                    f32_w[r * k + b * 32 + j] = q as f32 * d_f32;
                }
            }
        }
        (raw, f32_w)
    }

    #[test]
    fn qwen4_npu_prefill_emu_matches_f32_and_fault_latches() {
        let (k, o, t) = (256usize, 128usize, 67usize);
        let (raw, f32_w) = make_q8_0_matrix(o, k);
        let backend: Box<dyn Backend> = Box::new(oxn::emu::Emu::new(8 << 20, 1));
        let mut ctx = NpuCtx::new(
            backend,
            NpuConfig {
                budget_bytes: 64 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 2,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
            },
        )
        .unwrap();
        let lin = ctx
            .add_linear("blk.0.attn_qkv.weight", &raw, o, k, None)
            .unwrap()
            .unwrap();
        let mut linears = HashMap::new();
        linears.insert("blk.0.attn_qkv.weight".to_string(), lin);
        let npu = Qwen4NpuPrefill {
            ctx: Mutex::new(ctx),
            linears,
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            min_tokens: 64,
            fmt: WFmt::W8,
            placed_bytes: o * k,
            pack_threads: 2,
        };

        let mut x = vec![0.0f32; t * k];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 17) % 97) as f32 * 0.01 - 0.48;
        }
        let mut y = vec![0.0f32; t * o];
        npu.eval("blk.0.attn_qkv.weight", k, o, t, &x, &mut y)
            .unwrap();

        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for row in 0..t {
            for col in 0..o {
                let mut ref_v = 0.0f64;
                for j in 0..k {
                    ref_v += x[row * k + j] as f64 * f32_w[col * k + j] as f64;
                }
                let diff = y[row * o + col] as f64 - ref_v;
                sq_err += diff * diff;
                sq_ref += ref_v * ref_v;
            }
        }
        let rel_rmse = (sq_err / sq_ref).sqrt();
        assert!(rel_rmse < 2e-3, "W8 Emu rel_rmse too high: {rel_rmse:.3e}");
        assert_eq!(npu.calls(), 1);
        assert_eq!(npu.rows(), t as u64);

        // Nonfinite input must fail cleanly and latch fallback via callback.
        x[0] = f32::NAN;
        let cname = std::ffi::CString::new("blk.0.attn_qkv.weight").unwrap();
        let rc = unsafe {
            npu_mm_cb(
                cname.as_ptr(),
                k as i64,
                o as i64,
                t as i64,
                x.as_ptr(),
                y.as_mut_ptr(),
                (&npu as *const Qwen4NpuPrefill).cast_mut().cast(),
            )
        };
        assert_ne!(rc, 0);
        assert!(npu.failed.load(Ordering::Acquire));
    }
}
