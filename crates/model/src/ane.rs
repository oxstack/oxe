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
