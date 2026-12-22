//! Ordered gate/up projections. Fall back before touching either output on
//! unsupported layouts or when the reference contracts its block correction.
#![cfg_attr(not(draft_asm), allow(unused_variables))]
use crate::QType;

#[cfg(draft_asm)]
unsafe extern "C" {
    fn oxe_w9_gu4(g: *const u8, u: *const u8, a: *const u8, y: *mut f32, groups: i32, blocks: i32);
    fn oxe_w9_gu6(g: *const u8, u: *const u8, a: *const u8, y: *mut f32, groups: i32, blocks: i32);
    fn oxe_w9_v2_pair4(
        g: *const u8,
        u: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
        groups: i32,
        blocks: i32,
    );
    fn oxe_w9_v2_gu6(
        g: *const u8,
        u: *const u8,
        a: *const u8,
        y: *mut f32,
        groups: i32,
        blocks: i32,
    );
}

/// Single-route fast path for 512 × 2048 resident or cached 8x8 panels.
///
/// # Safety
/// Both panels must span the complete repacked matrix of the given type.
/// The activation must hold eight Q8_K blocks. Output must exclusively
/// own 512 floats disjoint from all three inputs.
#[inline]
pub unsafe fn expert(
    ty: QType,
    gate: *const u8,
    up: *const u8,
    act: *const u8,
    out: *mut f32,
) -> bool {
    // SAFETY: this entry always receives the complete expert.
    unsafe { expert_slice(ty, gate, up, act, out, 512) }
}

/// Paired gate/up and SwiGLU for a slice of a 512 × 2048 expert.
///
/// # Safety
/// Both packed inputs and the exclusive float output cover `rows` rows
/// starting at a panel boundary. The activation holds eight Q8_K blocks.
pub unsafe fn expert_slice(
    ty: QType,
    gate: *const u8,
    up: *const u8,
    act: *const u8,
    out: *mut f32,
    rows: usize,
) -> bool {
    #[cfg(draft_asm)]
    if (8..=512).contains(&rows)
        && rows.is_multiple_of(8)
        && crate::fused::enabled()
        && crate::split_quant_supported()
    {
        let kernel = match ty {
            QType::Q4K => oxe_w9_gu4,
            QType::Q6K => oxe_w9_gu6,
            _ => return false,
        };
        // SAFETY: fixed dimensions and caller-provided complete spans.
        unsafe { kernel(gate, up, act, out, (rows / 8) as i32, 8) };
        return true;
    }
    false
}

/// Direct mapped v2 panels. Reject legacy expanded Q6 and sparse rows.
pub fn dense(
    g: &gguf::oxe2::Chunk<'_>,
    u: &gguf::oxe2::Chunk<'_>,
    acts: &[&[u8]],
    outs: &mut [&mut [f32]],
) -> bool {
    #[cfg(draft_asm)]
    if crate::fused::enabled() && crate::split_quant_supported() {
        let size = match (g.panel_bytes(), acts.len()) {
            (Some(148), 2) => 148,
            (Some(210), 1) => 210,
            _ => return false,
        };
        let n = g.rows.len();
        if n == 0
            || !n.is_multiple_of(4)
            || acts.len() != outs.len()
            || acts.iter().any(|a| a.len() != 8 * 292)
            || outs.iter().any(|y| y.len() != n)
        {
            return false;
        }
        let Some(bytes) = n.checked_mul(8 * size) else {
            return false;
        };
        let Ok(groups) = i32::try_from(n / 4) else {
            return false;
        };
        for panel in [g, u] {
            if panel.blocks_per_row != 8
                || panel.panel_bytes() != Some(size)
                || panel.rows != g.rows
                || panel.high.decoded_len() != 0
                || panel.cold.decoded_len() != 0
                || panel.low.raw().is_none_or(|v| v.len() != bytes)
            {
                return false;
            }
        }
        let gate = g.low.raw().unwrap().as_ptr();
        let up = u.low.raw().unwrap().as_ptr();
        // SAFETY: each four-row group spans 8 complete panels. Each
        // destination is exclusive and the input slices cover every load.
        unsafe {
            if size == 148 {
                let a = [acts[0].as_ptr(), acts[1].as_ptr()];
                let y = [outs[0].as_mut_ptr(), outs[1].as_mut_ptr()];
                oxe_w9_v2_pair4(gate, up, a.as_ptr(), y.as_ptr(), groups, 8);
            } else {
                oxe_w9_v2_gu6(gate, up, acts[0].as_ptr(), outs[0].as_mut_ptr(), groups, 8);
            }
        }
        return true;
    }
    false
}
