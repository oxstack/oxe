//! Linux H14 projection setup shared by draft and isolated prefill trials.
use gguf::{GgmlType, Gguf, TensorInfo};
use oxe_ane::{
    drm::{Device, Projection},
    f16, Chip,
};
use std::io;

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
    static LOAD: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOAD.lock().unwrap();
    if crate::weights::mem_available_bytes().unwrap_or(0) < (2 << 30) + 8 * (k * n) as u64 {
        return Err(io::ErrorKind::OutOfMemory.into());
    }
    let device = Device::open(Chip::H14)?;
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
    Projection::load(&device, block, k, n, &w)
}
