//! Synchronous Metal panels for CPU-owned verify lanes and routed experts.
use super::*;
use kernels_sys::metal::{execute, Projection};

/// SAFETY: caller owns the listed output ranges and supplies complete,
/// immutable activation rows for this packed expert until return.
pub(super) unsafe fn lanes(
    w: &WeightRef,
    e: usize,
    rows: Range<usize>,
    acts: &[*const u8],
    outs: &[*mut f32],
) -> bool {
    if acts.is_empty()
        || acts.len() != outs.len()
        || acts.len() > 32
        || rows.is_empty()
        || rows.end > w.rows
        || e >= w.n_expert
        || w.k > 16384
        || rows.len() > 32768
    {
        return false;
    }
    let crate::weights::Layout::Packed(q) = w.layout else {
        return false;
    };
    if !matches!(q, QType::Q4K | QType::Q6K | QType::Q8_0)
        || !rows.start.is_multiple_of(q.nr())
        || !rows.len().is_multiple_of(q.nr())
    {
        return false;
    }
    let m = if acts.len() == 1 {
        1
    } else {
        acts.len().next_multiple_of(4)
    };
    let rb = q.act().bytes(w.k);
    let mut packed = vec![0u8; m * rb];
    let mut y = vec![0.; m * rows.len()];
    // SAFETY: last group duplicates a live input. Only real rows are
    // scattered, in original route order, after successful completion.
    unsafe {
        let a = if m == 1 {
            std::slice::from_raw_parts(acts[0], rb)
        } else {
            for t in (0..m).step_by(4) {
                let src = std::array::from_fn(|i| acts[(t + i).min(acts.len() - 1)]);
                kernels_sys::interleave_rows4_raw(
                    q.act(),
                    &src,
                    packed.as_mut_ptr().add(t * rb),
                    w.k,
                );
            }
            &packed
        };
        let weights =
            std::slice::from_raw_parts(w.rows_ptr(e, rows.start), q.row_bytes(w.k) * rows.len());
        if !execute(
            m,
            true,
            &mut [Projection {
                q,
                k: w.k,
                weights,
                activations: a,
                output: &mut y,
            }],
        ) {
            return false;
        }
        for (&out, row) in outs.iter().zip(y.chunks_exact(rows.len())) {
            std::ptr::copy_nonoverlapping(row.as_ptr(), out, row.len());
        }
    }
    true
}
