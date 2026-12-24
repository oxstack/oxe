//! Experimental GGUF SMOPA tiles. Qualification only until packing plus
//! extraction beats the existing kernels under multiworker contention.
use crate::{metal::Projection, QType};
pub use int8_gemm::sme_forced as forced;

/// Outputs are staging buffers. Discard the entire group on failure.
pub fn execute(rows: usize, lanes: bool, ops: &mut [Projection<'_>]) -> bool {
    if !(4..=512).contains(&rows) || !rows.is_multiple_of(4) || ops.is_empty() {
        return false;
    }
    for op in ops {
        if !op.output.len().is_multiple_of(rows) || !op.activations.len().is_multiple_of(rows) {
            return false;
        }
        let n = op.output.len() / rows;
        let rb = op.activations.len() / rows;
        for start in (0..rows).step_by(128) {
            let end = (start + 128).min(rows);
            if !project(
                end - start,
                lanes,
                &mut Projection {
                    q: op.q,
                    k: op.k,
                    weights: op.weights,
                    activations: &op.activations[start * rb..end * rb],
                    output: &mut op.output[start * n..end * n],
                },
            ) {
                return false;
            }
        }
    }
    static LOG: std::sync::Once = std::sync::Once::new();
    LOG.call_once(|| {
        if std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1") {
            eprintln!("oxe SMOPA: first quantized group, {rows} rows");
        }
    });
    true
}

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
    // The assembly overwrites every live tile before extraction. Give each
    // worker its own aligned storage and reject recursive use.
    #[repr(align(64))]
    struct Scratch([i32; 43008]);
    thread_local! {
        static WORK: std::cell::RefCell<Scratch> = const {
            std::cell::RefCell::new(Scratch([0; 43008]))
        };
    }
    WORK.with(|work| {
        let Ok(mut scratch) = work.try_borrow_mut() else {
            return false;
        };
        // SAFETY: k covers complete 256-code slabs and n whole 16-channel tiles.
        // At most 128*8192 activation codes and 16384*8192 weight codes. Scratch
        // holds 32768 partials, 1024 weight words, 8192 activation words and
        // 1024 Q4 sums. The final 16-token panel is zero padded.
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
                scratch.0.as_mut_ptr(),
            ) == 1
        }
    })
}
