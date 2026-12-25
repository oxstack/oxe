//! 256 or 512 × 2048 repacked expert projections with direct Q8_K output.
#![cfg_attr(not(draft_asm), allow(unused_variables))]
use crate::QType;

#[cfg(draft_asm)]
unsafe extern "C" {
    fn oxe_w10_gu4(
        g: *const u8,
        u: *const u8,
        a: *const u8,
        tile: *mut f32,
        dst: *mut u8,
        groups: i32,
    );
    #[cfg(target_os = "linux")]
    fn oxe_w13_gu4(
        g: *const u8,
        u: *const u8,
        a: *const u8,
        tile: *mut f32,
        dst: *mut u8,
        groups: i32,
    );
    fn oxe_w10_gu6(
        g: *const u8,
        u: *const u8,
        a: *const u8,
        tile: *mut f32,
        dst: *mut u8,
        groups: i32,
    );
    #[cfg(target_os = "linux")]
    fn oxe_w10_gu6_base(
        g: *const u8,
        u: *const u8,
        a: *const u8,
        tile: *mut f32,
        dst: *mut u8,
        groups: i32,
    );
    fn oxe_w10_lanes(
        ty: i32,
        gate: *const u8,
        up: *const u8,
        a: *const *const u8,
        g: *const *mut f32,
        u: *const *mut f32,
        dst: *const *mut u8,
        m: i32,
        blocks: i32,
    );
}

/// Return false without writing anything for an unsupported dispatch.
///
/// # Safety
/// Both weights must be complete ROWS × 2048 8x8 panels of the specified type. Each
/// input spans eight Q8_K blocks. Each scratch pointer owns 256 floats,
/// and each destination owns ROWS / 256 Q8_K blocks. All writable spans must be
/// disjoint from one another and from inputs.
#[inline]
pub unsafe fn expert<const ROWS: usize>(
    ty: QType,
    gate: *const u8,
    up: *const u8,
    acts: &[*const u8],
    g: &[*mut f32],
    u: &[*mut f32],
    dst: &[*mut u8],
) -> bool {
    // SAFETY: same panel contract.
    unsafe { packed::<ROWS>(ty, gate, up, acts, g, u, dst) }
}

/// Native packed projection shared by the expert and direct panel entry points.
/// # Safety
/// See [expert].
pub unsafe fn packed<const ROWS: usize>(
    ty: QType,
    gate: *const u8,
    up: *const u8,
    acts: &[*const u8],
    g: &[*mut f32],
    u: &[*mut f32],
    dst: &[*mut u8],
) -> bool {
    #[cfg(draft_asm)]
    {
        let m = acts.len();
        if !matches!(ROWS, 256 | 512)
            || !(1..=16).contains(&m)
            || g.len() != m
            || u.len() != m
            || dst.len() != m
            || !crate::fused::enabled()
            || !crate::split_quant_supported()
        {
            return false;
        }
        let code = match ty {
            QType::Q4K => 4,
            QType::Q6K => 6,
            _ => return false,
        };
        // SAFETY: the lengths above bound the pair index and every pointer
        // table. Fixed weight, scratch and output spans are caller-validated.
        unsafe {
            if m == 1 {
                let single = if code == 4 { oxe_w10_gu4 } else { oxe_w10_gu6 };
                #[cfg(target_os = "linux")]
                let single = if code == 6 && (sched::is_snapdragon() || !crate::wave14_range()) {
                    oxe_w10_gu6_base
                } else {
                    single
                };
                #[cfg(target_os = "linux")]
                let single =
                    if code == 4 && ROWS == 512 && crate::wave14_range() && !sched::is_snapdragon()
                    {
                        oxe_w13_gu4
                    } else {
                        single
                    };
                single(gate, up, acts[0], g[0], dst[0], (ROWS / 8) as i32);
            } else {
                oxe_w10_lanes(
                    code,
                    gate,
                    up,
                    acts.as_ptr(),
                    g.as_ptr(),
                    u.as_ptr(),
                    dst.as_ptr(),
                    m as i32,
                    (ROWS / 256) as i32,
                );
            }
        }
        true
    }
    #[cfg(not(draft_asm))]
    false
}
