//! Graphs keep the queue alive. Expert callbacks and the C++ head borrow it
//! only for synchronous calls, without holding the registry lock across Vulkan.
use kernels_sys::QType;
use model::QwenTarget;
use std::sync::{Arc, Mutex, Weak};

static QUEUE: Mutex<Weak<QwenTarget>> = Mutex::new(Weak::new());

pub(crate) fn attach() -> Option<Arc<QwenTarget>> {
    let mut slot = QUEUE.lock().ok()?;
    if let Some(existing) = slot.upgrade() {
        return Some(existing);
    }
    let target = Arc::new(QwenTarget::open()?);
    *slot = Arc::downgrade(&target);
    Some(target)
}

pub(crate) fn queue() -> Option<Arc<QwenTarget>> {
    QUEUE.try_lock().ok()?.upgrade()
}

// Only the first vocabulary worker calls this. The C++ owner keeps a
// contiguous Q8_K buffer and disjoint output strips alive across the call.
#[no_mangle]
unsafe extern "C" fn fg_qwen_mixed_head(
    bits: i32,
    weights: *const u8,
    x: *const u8,
    y: *mut f32,
    stride: usize,
    rows: usize,
    lanes: usize,
) -> usize {
    let ty = match bits {
        4 => QType::Q4K,
        6 => QType::Q6K,
        _ => return 0,
    };
    let Some(target) = queue() else { return 0 };
    // SAFETY: C++ supplies a checked graph strip and live packed weights.
    unsafe {
        head_tile(x, y, stride, rows, lanes, |acts, outs| {
            target.project(true, ty, rows, weights, acts, outs)
        })
    }
}

// The first group of active lanes can have either full vocabulary stride
// or a smaller, padded strip stride. A zero return keeps the CPU range intact.
unsafe fn head_tile(
    x: *const u8,
    y: *mut f32,
    stride: usize,
    rows: usize,
    lanes: usize,
    submit: impl FnOnce(&[*const u8], &[*mut f32]) -> bool,
) -> usize {
    if !(1..=16).contains(&lanes)
        || !(8..=248320).contains(&stride)
        || rows == 0
        || rows > 512
        || !rows.is_multiple_of(8)
        || rows > stride
        || x.is_null()
        || y.is_null()
    {
        return 0;
    }
    let mut acts = [std::ptr::null(); 16];
    let mut outs = [std::ptr::null_mut(); 16];
    for i in 0..lanes {
        // SAFETY: graph verified K=2048, eight complete Q8_K blocks per
        // lane, and owns rows floats at each output stride.
        acts[i] = unsafe { x.add(i * 8 * kernels_sys::Q8K_BLOCK_BYTES) };
        outs[i] = unsafe { y.add(i * stride) };
    }
    if submit(&acts[..lanes], &outs[..lanes]) {
        rows
    } else {
        0
    }
}

// The graph keeps the boxed target and dense arena alive through the final
// worker barrier. A failed submission leaves the C++ worker its entire strip.
#[no_mangle]
unsafe extern "C" fn fg_qwen_prefill_strip(
    target: *const QwenTarget,
    bits: i32,
    wp: *const u8,
    x: *const u8,
    y: *mut f32,
    stride: usize,
    cols: usize,
    m: usize,
) -> bool {
    let ty = match bits {
        4 => QType::Q4K,
        6 => QType::Q6K,
        _ => return false,
    };
    // SAFETY: repack_mm_op supplies a graph-owned target and complete
    // interleaved groups. Worker zero owns the first cols output columns.
    unsafe { (*target).prefill_strip(ty, wp, x, y, stride, cols, m) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_merge_keeps_lane_stride_and_cpu_tail() {
        let rb = 8 * kernels_sys::Q8K_BLOCK_BYTES;
        for m in [1, 8, 16, 64] {
            let mut x = vec![0u8; m * rb];
            for (i, row) in x.chunks_exact_mut(rb).enumerate() {
                row[0] = i as u8;
            }
            for stride in [256, 2048, 248320] {
                let rows = stride.min(512);
                let lanes = m.min(16);
                let mut y = vec![f32::NAN; stride * m];
                let score = |i: usize, r: usize| ((i * stride + r) as f32) * -0.25;
                // SAFETY: m contiguous input and output lanes, each with
                // at least the checked row count. Simulate worker zero.
                let prefix = unsafe {
                    head_tile(
                        x.as_ptr(),
                        y.as_mut_ptr(),
                        stride,
                        rows,
                        lanes,
                        |acts, outs| {
                            for (&act, &out) in acts.iter().zip(outs) {
                                for r in 0..rows {
                                    out.add(r).write(score(*act as usize, r));
                                }
                            }
                            true
                        },
                    )
                };
                assert_eq!(prefix, rows);
                for (i, lane) in y.chunks_exact_mut(stride).enumerate() {
                    let skip = if i < lanes { prefix } else { 0 };
                    for (r, v) in lane.iter_mut().enumerate() {
                        if r >= skip {
                            assert!(v.is_nan());
                            *v = score(i, r);
                        }
                        assert_eq!(v.to_bits(), score(i, r).to_bits());
                    }
                }
            }
        }
    }
}
