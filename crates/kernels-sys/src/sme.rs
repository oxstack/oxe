//! Experimental GGUF SMOPA tiles. Qualification only until packing plus
//! extraction beats the existing kernels under multiworker contention.
use crate::{metal::Projection, QType};

unsafe extern "C" {
    fn oxe_m4_quant(
        q: i32,
        lanes: i32,
        m: i32,
        k: i32,
        n: i32,
        w: *const u8,
        a: *const u8,
        out: *mut f32,
        scratch: *mut i32,
    ) -> i32;
}

/// Accept packed mat4 activations. For Q4_K lanes use the GEMV fold.
/// On failure the caller must discard the output.
pub fn project(rows: usize, lanes: bool, op: &mut Projection<'_>) -> bool {
    let q = match op.q {
        QType::Q4K => 4,
        QType::Q6K => 6,
        QType::Q8_0 => 8,
        _ => return false,
    };
    let k = op.k;
    if !crate::sme_enabled()
        || !(4..=128).contains(&rows)
        || !rows.is_multiple_of(4)
        || !(256..=8192).contains(&k)
        || !k.is_multiple_of(256)
    {
        return false;
    }
    let n = op.output.len() / rows;
    if !(16..=16384).contains(&n)
        || !n.is_multiple_of(16)
        || n * rows != op.output.len()
        || op.weights.len() != n * op.q.row_bytes(k)
        || op.activations.len() != rows * op.q.act().bytes(k)
    {
        return false;
    }
    let mut scratch = vec![0i32; 6144];
    // SAFETY: k covers complete 256-code slabs and n whole 16-channel tiles.
    // At most 128*8192 activation codes and 16384*8192 weight codes. Scratch
    // holds 4096 partial sums and two packed 4096-byte panels.
    unsafe {
        oxe_m4_quant(
            q,
            lanes.into(),
            rows as i32,
            k as i32,
            n as i32,
            op.weights.as_ptr(),
            op.activations.as_ptr(),
            op.output.as_mut_ptr(),
            scratch.as_mut_ptr(),
        ) == 1
    }
}
