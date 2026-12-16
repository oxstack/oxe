//! Linux H14 projection setup shared by draft and isolated prefill trials.
use gguf::{GgmlType, Gguf, TensorInfo};
use oxe_ane::{
    drm::{Device, Projection},
    f16, Chip,
};
use std::io;

static LOAD: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) fn load(g: &Gguf, ti: &TensorInfo, block: usize) -> io::Result<Projection> {
    let invalid = || io::Error::from(io::ErrorKind::InvalidInput);
    let [a, b] = ti.shape[..] else {
        return Err(invalid());
    };
    let k = usize::try_from(a).map_err(|_| invalid())?;
    let n = usize::try_from(b).map_err(|_| invalid())?;
    if !Projection::supports(k, n) {
        return Err(invalid());
    }
    // Parallel draft loaders must not each spend the same available RAM.
    // Allow for host conversion, padded BOs and firmware sections.
    let _guard = LOAD.lock().unwrap();
    if crate::weights::mem_available_bytes().unwrap_or(0) < (2 << 30) + 8 * (k * n) as u64 {
        return Err(io::ErrorKind::OutOfMemory.into());
    }
    let device = Device::open(Chip::H14)?;
    let w = convert(g, ti, k, n)?;
    Projection::load(&device, block, k, n, &w)
}

fn convert(g: &Gguf, ti: &TensorInfo, k: usize, n: usize) -> io::Result<Vec<f16>> {
    let invalid = || io::Error::from(io::ErrorKind::InvalidInput);
    let src = g.tensor_data(ti);
    let mut w = vec![f16::ZERO; k * n];
    if ti.ty == GgmlType(30) && src.len() == 2 * k * n {
        for (v, &bytes) in w.iter_mut().zip(src.as_chunks::<2>().0) {
            *v = f16::from_f32(f32::from_bits(u32::from(u16::from_le_bytes(bytes)) << 16));
        }
    } else {
        let q = crate::desc::qtype(ti.ty).ok_or_else(invalid)?;
        if !k.is_multiple_of(q.qk()) || src.len() != n * q.row_bytes(k) {
            return Err(invalid());
        }
        let mut tmp = vec![0.; k];
        for (row, out) in src.chunks_exact(q.row_bytes(k)).zip(w.chunks_exact_mut(k)) {
            kernels_sys::dequantize_row(q, row, &mut tmp);
            for (v, &x) in out.iter_mut().zip(&tmp) {
                *v = f16::from_f32(x);
            }
        }
    }
    Ok(w)
}

/// Interleave gate and up by output panel. A single activation stage now
/// feeds both halves of each 3072-column H14 program on Nanbeige.
#[cfg(feature = "llm-vulkan")]
pub(crate) fn gate_up(
    g: &Gguf,
    gate: &TensorInfo,
    up: &TensorInfo,
    block: usize,
) -> io::Result<Vec<Projection>> {
    let invalid = || io::Error::from(io::ErrorKind::InvalidInput);
    let [k, n] = gate.shape[..] else {
        return Err(invalid());
    };
    let k = usize::try_from(k).map_err(|_| invalid())?;
    let n = usize::try_from(n).map_err(|_| invalid())?;
    if up.shape != gate.shape || !Projection::supports(k, n) {
        return Err(invalid());
    }
    let width = if n.is_multiple_of(1536) { 1536 } else { 2048 };
    if !n.is_multiple_of(width) {
        return Err(invalid());
    }
    let _guard = LOAD.lock().unwrap();
    if crate::weights::mem_available_bytes().unwrap_or(0) < (2 << 30) + 16 * (k * n) as u64 {
        return Err(io::ErrorKind::OutOfMemory.into());
    }
    let device = Device::open(Chip::H14)?;
    let a = convert(g, gate, k, n)?;
    let b = convert(g, up, k, n)?;
    let mut w = Vec::with_capacity(2 * k * width);
    a.chunks_exact(k * width)
        .zip(b.chunks_exact(k * width))
        .map(|(a, b)| {
            w.clear();
            w.extend_from_slice(a);
            w.extend_from_slice(b);
            Projection::load(&device, block, k, 2 * width, &w)
        })
        .collect()
}

use oxe_ane::drm::DraftFfn;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Mutex,
};

pub(crate) struct DraftLayer {
    programs: Mutex<Option<Programs>>,
    ok: AtomicBool,
    pub bytes: usize,
    staged: usize,
}
pub(crate) struct Programs {
    projection: Projection,
    joined: Vec<f32>,
    pub ffn: DraftFfn,
    d: usize,
    q: usize,
    kv: usize,
}

impl DraftLayer {
    // Only worker zero accesses the accelerator and output scratch. All
    // workers must see the same success flag before deciding on CPU replay.
    pub fn execute(
        &self,
        ctx: &mut sched::Ctx,
        run: impl FnOnce(&mut Programs) -> io::Result<()>,
    ) -> bool {
        if ctx.tid == 0 {
            let mut slot = self.programs.lock().unwrap();
            let ok = slot.as_mut().is_some_and(|p| match run(p) {
                Ok(()) => true,
                Err(e) => {
                    eprintln!("H14 draft layer disabled: {e}");
                    false
                }
            });
            if !ok {
                *slot = None;
            }
            self.ok.store(ok, Ordering::Release);
        }
        ctx.barrier();
        self.ok.load(Ordering::Acquire)
    }
}
impl Programs {
    pub fn qkv(
        &mut self,
        x: &[f32],
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
    ) -> io::Result<()> {
        let rows = x.len() / self.d;
        if !(1..=8).contains(&rows)
            || x.len() != rows * self.d
            || q.len() != rows * self.q
            || k.len() != rows * self.kv
            || v.len() != k.len()
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let n = self.q + 2 * self.kv;
        let joined = &mut self.joined[..rows * n];
        self.projection.run(x, joined)?;
        for (i, row) in joined.chunks_exact(n).enumerate() {
            let (qr, rest) = row.split_at(self.q);
            let (kr, vr) = rest.split_at(self.kv);
            q[i * self.q..][..self.q].copy_from_slice(qr);
            k[i * self.kv..][..self.kv].copy_from_slice(kr);
            v[i * self.kv..][..self.kv].copy_from_slice(vr);
        }
        Ok(())
    }
}

/// Only transient proposal rows use these weights. Feature injection and
/// the persisted KV projection identity continue to use the original CPU path.
pub(crate) fn draft(g: &Gguf, layers: usize, d: usize, h: usize) -> std::vec::IntoIter<DraftLayer> {
    if std::env::var("OXE_M2_ANE_DRAFT").as_deref() != Ok("1") || oxe_ane::enabled() || layers != 5
    {
        return Vec::new().into_iter();
    }
    let (q, kv) = match (d, h) {
        (2048, 8192) => (4096, 256),
        (3072, 10752) => (6144, 1024),
        _ => return Vec::new().into_iter(),
    };
    let _guard = LOAD.lock().unwrap();
    let n = q + 2 * kv;
    let load = || -> io::Result<Vec<DraftLayer>> {
        // Account for resident FP16 weights, BO padding, the largest
        // conversion workspace and headroom for the CPU fallback.
        let reserve = (2u64 << 30) + (layers * 3 * d * (n + 3 * h) + 8 * d * h) as u64;
        if crate::weights::mem_available_bytes().unwrap_or(0) < reserve {
            return Err(io::ErrorKind::OutOfMemory.into());
        }
        let device = Device::open(Chip::H14)?;
        (0..layers)
            .map(|l| {
                let read = |name: &str, k: usize, m: usize| {
                    let t = g
                        .header
                        .tensor(&format!("blk.{l}.{name}.weight"))
                        .ok_or(io::ErrorKind::InvalidInput)?;
                    if t.shape != [k as u64, m as u64] {
                        return Err(io::ErrorKind::InvalidInput.into());
                    }
                    convert(g, t, k, m)
                };
                let mut weights = Vec::with_capacity(n * d);
                for (name, m) in [("attn_q", q), ("attn_k", kv), ("attn_v", kv)] {
                    weights.extend(read(name, d, m)?);
                }
                let projection = Projection::load(&device, 8, d, n, &weights)?;
                drop(weights);
                let ffn = DraftFfn::load(
                    &device,
                    d,
                    h,
                    [
                        &read("ffn_gate", d, h)?,
                        &read("ffn_up", d, h)?,
                        &read("ffn_down", h, d)?,
                    ],
                )?;
                let staged = ffn.staged_bytes();
                let bytes = projection.mapped_bytes() + ffn.mapped_bytes() + staged;
                let programs = Programs {
                    projection,
                    ffn,
                    joined: vec![0.; 8 * n],
                    d,
                    q,
                    kv,
                };
                Ok(DraftLayer {
                    bytes,
                    staged,
                    programs: Mutex::new(Some(programs)),
                    ok: AtomicBool::new(false),
                })
            })
            .collect()
    };
    match load() {
        Ok(v) => {
            eprintln!(
                "H14 draft: {} QKV + SwiGLU layers, {} mapped bytes, {} staged bytes",
                v.len(),
                v.iter().map(|l| l.bytes - l.staged).sum::<usize>(),
                v.iter().map(|l| l.staged).sum::<usize>()
            );
            v.into_iter()
        }
        Err(e) => {
            eprintln!("H14 draft CPU fallback: {e}");
            Vec::new().into_iter()
        }
    }
}
