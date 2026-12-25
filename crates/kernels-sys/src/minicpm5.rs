//! Strict fixed-shape MiniCPM5 expert and normalization kernels.
#![cfg_attr(not(draft_asm), allow(unused_variables))]
use crate::QType;

#[cfg(draft_asm)]
unsafe extern "C" {
    fn oxe_cpm5_down_q4k_k512_1(w: *const u8, a: *const u8, y: *mut f32, groups: u32);
    fn oxe_cpm5_down_q6k_k512_1(w: *const u8, a: *const u8, y: *mut f32, groups: u32);
    fn oxe_cpm5_down_q4k_k512_np(w: *const u8, a: *const *const u8, y: *const *mut f32, m: usize);
    fn oxe_cpm5_down_q6k_k512_np(w: *const u8, a: *const *const u8, y: *const *mut f32, m: usize);
    fn oxe_cpm5_exp_q444_1(
        g: *const u8,
        u: *const u8,
        d: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
    );
    fn oxe_cpm5_exp_q446_1(
        g: *const u8,
        u: *const u8,
        d: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
    );
    fn oxe_cpm5_exp_q444_2(
        g: *const u8,
        u: *const u8,
        d: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
    );
    fn oxe_cpm5_exp_q446_2(
        g: *const u8,
        u: *const u8,
        d: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
    );
    #[cfg(target_os = "linux")]
    fn oxe_cpm5_down_q4k_k512_1_oryon(w: *const u8, a: *const u8, y: *mut f32, groups: u32);
    #[cfg(target_os = "linux")]
    fn oxe_cpm5_down_q6k_k512_1_oryon(w: *const u8, a: *const u8, y: *mut f32, groups: u32);
    #[cfg(target_os = "linux")]
    fn oxe_cpm5_down_q4k_k512_np_oryon(
        w: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
        m: usize,
    );
    #[cfg(target_os = "linux")]
    fn oxe_cpm5_down_q6k_k512_np_oryon(
        w: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
        m: usize,
    );
    #[cfg(target_os = "linux")]
    fn oxe_cpm5_exp_q444_1_oryon(
        g: *const u8,
        u: *const u8,
        d: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
    );
    #[cfg(target_os = "linux")]
    fn oxe_cpm5_exp_q446_1_oryon(
        g: *const u8,
        u: *const u8,
        d: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
    );
    #[cfg(target_os = "linux")]
    fn oxe_cpm5_exp_q444_2_oryon(
        g: *const u8,
        u: *const u8,
        d: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
    );
    #[cfg(target_os = "linux")]
    fn oxe_cpm5_exp_q446_2_oryon(
        g: *const u8,
        u: *const u8,
        d: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
    );
    fn oxe_cpm5_res_rms_q8k_1(
        x: *const f32,
        r: *const f32,
        w: *const f32,
        q: *mut u8,
        y: *mut f32,
        t: *mut f32,
        n: usize,
        eps: f32,
    );
    fn oxe_cpm5_res_rms_q8k_row(
        x: *const f32,
        r: *const f32,
        w: *const f32,
        q: *mut u8,
        y: *mut f32,
        t: *mut f32,
        n: usize,
        eps: f32,
    );
    fn oxe_cpm5_moe_reduce_rms_q8k_1(
        ep: *const f32,
        x: *const f32,
        p: *const f32,
        k: usize,
        sg: f32,
        w: *const f32,
        q: *mut u8,
        y: *mut f32,
        t: *mut f32,
        eps: f32,
        stride_bytes: usize,
    );
    fn oxe_cpm5_moe_reduce_rms_q8k_row(
        ep: *const f32,
        x: *const f32,
        p: *const f32,
        k: usize,
        sg: f32,
        w: *const f32,
        q: *mut u8,
        y: *mut f32,
        t: *mut f32,
        eps: f32,
        stride_bytes: usize,
    );
}

pub fn supported() -> bool {
    crate::fused::enabled() && crate::split_quant_supported()
}

pub fn expert_supported() -> bool {
    #[cfg(all(draft_asm, target_arch = "aarch64"))]
    return supported() && std::arch::is_aarch64_feature_detected!("i8mm");
    #[cfg(not(all(draft_asm, target_arch = "aarch64")))]
    false
}

/// # Safety
/// w and y cover rows in complete eight-row panels and a holds two Q8_K blocks.
#[cfg(all(draft_asm, target_os = "linux"))]
pub(crate) unsafe fn down_1lane_slice(
    ty: QType,
    w: *const u8,
    a: *const u8,
    y: *mut f32,
    rows: usize,
) -> bool {
    let oryon = sched::is_snapdragon();
    let leaf = match ty {
        QType::Q4K if oryon => oxe_cpm5_down_q4k_k512_1_oryon,
        QType::Q6K if oryon => oxe_cpm5_down_q6k_k512_1_oryon,
        QType::Q4K => oxe_cpm5_down_q4k_k512_1,
        QType::Q6K => oxe_cpm5_down_q6k_k512_1,
        _ => return false,
    };
    if rows < 8 || !rows.is_multiple_of(8) || !expert_supported() {
        return false;
    }
    let Ok(groups) = u32::try_from(rows / 8) else {
        return false;
    };
    // SAFETY: the caller supplies complete panels and a two-block activation.
    unsafe { leaf(w, a, y, groups) };
    true
}

/// # Safety
/// w is a complete packed 2048x512 panel of ty. Each input covers two
/// Q8_K blocks. Outputs own disjoint 2048-float rows separate from inputs.
pub unsafe fn down(ty: QType, w: *const u8, a: &[*const u8], y: &[*mut f32]) -> bool {
    #[cfg(draft_asm)]
    if expert_supported() && a.len() == y.len() && (1..=16).contains(&a.len()) {
        #[cfg(target_os = "linux")]
        let oryon = sched::is_snapdragon();
        #[cfg(not(target_os = "linux"))]
        let oryon = false;
        // SAFETY: validated pointer counts and caller-provided complete rows.
        unsafe {
            match (ty, a.len()) {
                #[cfg(target_os = "linux")]
                (QType::Q4K, 1) if oryon => oxe_cpm5_down_q4k_k512_1_oryon(w, a[0], y[0], 256),
                #[cfg(target_os = "linux")]
                (QType::Q6K, 1) if oryon => oxe_cpm5_down_q6k_k512_1_oryon(w, a[0], y[0], 256),
                #[cfg(target_os = "linux")]
                (QType::Q4K, m) if oryon => {
                    oxe_cpm5_down_q4k_k512_np_oryon(w, a.as_ptr(), y.as_ptr(), m)
                }
                #[cfg(target_os = "linux")]
                (QType::Q6K, m) if oryon => {
                    oxe_cpm5_down_q6k_k512_np_oryon(w, a.as_ptr(), y.as_ptr(), m)
                }
                (QType::Q4K, 1) => oxe_cpm5_down_q4k_k512_1(w, a[0], y[0], 256),
                (QType::Q6K, 1) => oxe_cpm5_down_q6k_k512_1(w, a[0], y[0], 256),
                (QType::Q4K, m) => oxe_cpm5_down_q4k_k512_np(w, a.as_ptr(), y.as_ptr(), m),
                (QType::Q6K, m) => oxe_cpm5_down_q6k_k512_np(w, a.as_ptr(), y.as_ptr(), m),
                _ => return false,
            }
        }
        return true;
    }
    false
}

/// # Safety
/// g and u are packed Q4_K 512x2048 panels. d and y satisfy [down].
/// Each input covers eight Q8_K blocks and is disjoint from outputs.
pub unsafe fn expert(
    ty: QType,
    g: *const u8,
    u: *const u8,
    d: *const u8,
    a: &[*const u8],
    y: &[*mut f32],
) -> bool {
    #[cfg(draft_asm)]
    if expert_supported() && a.len() == y.len() {
        #[cfg(target_os = "linux")]
        let oryon = sched::is_snapdragon();
        #[cfg(not(target_os = "linux"))]
        let oryon = false;
        let leaf = match (ty, a.len()) {
            #[cfg(target_os = "linux")]
            (QType::Q4K, 1) if oryon => oxe_cpm5_exp_q444_1_oryon,
            #[cfg(target_os = "linux")]
            (QType::Q6K, 1) if oryon => oxe_cpm5_exp_q446_1_oryon,
            #[cfg(target_os = "linux")]
            (QType::Q4K, 2) if oryon => oxe_cpm5_exp_q444_2_oryon,
            #[cfg(target_os = "linux")]
            (QType::Q6K, 2) if oryon => oxe_cpm5_exp_q446_2_oryon,
            (QType::Q4K, 1) => oxe_cpm5_exp_q444_1,
            (QType::Q6K, 1) => oxe_cpm5_exp_q446_1,
            (QType::Q4K, 2) => oxe_cpm5_exp_q444_2,
            (QType::Q6K, 2) => oxe_cpm5_exp_q446_2,
            _ => return false,
        };
        // SAFETY: the selected leaf receives exactly its lane count.
        unsafe { leaf(g, u, d, a.as_ptr(), y.as_ptr()) };
        return true;
    }
    false
}

/// Add into x, optionally retaining all normalized floats for the router.
pub fn residual(
    x: &mut [f32],
    r: Option<&[f32]>,
    w: &[f32],
    q: &mut [u8],
    tile: &mut [f32],
    eps: f32,
) -> bool {
    #[cfg(draft_asm)]
    if supported()
        && x.len() == 2048
        && r.is_none_or(|r| r.len() >= 2048)
        && w.len() >= 2048
        && q.len() >= 2336
        && tile.len() >= 256
    {
        let f = if tile.len() >= 2048 {
            oxe_cpm5_res_rms_q8k_row
        } else {
            oxe_cpm5_res_rms_q8k_1
        };
        let ptr = x.as_mut_ptr();
        // SAFETY: full spans checked. The leaf loads before overwriting x.
        unsafe {
            f(
                ptr,
                r.map_or(std::ptr::null(), |r| r.as_ptr()),
                w.as_ptr(),
                q.as_mut_ptr(),
                ptr,
                tile.as_mut_ptr(),
                2048,
                eps,
            )
        };
        return true;
    }
    false
}

/// The shared expert occupies slot 16 independently of the active count.
/// None uses the previous residual already stored in y.
#[allow(clippy::too_many_arguments)]
pub fn reduce(
    ep: &[f32],
    stride: usize,
    retain: bool,
    x: Option<&[f32]>,
    p: &[f32],
    sg: f32,
    w: &[f32],
    q: &mut [u8],
    y: &mut [f32],
    tile: &mut [f32],
    eps: f32,
) -> bool {
    #[cfg(draft_asm)]
    if supported()
        && matches!(stride, 2048 | 2064)
        && ep.len() >= 17 * stride
        && x.is_none_or(|v| v.len() >= 2048)
        && (1..=16).contains(&p.len())
        && w.len() >= 2048
        && q.len() >= 2336
        && y.len() >= 2048
        && tile.len() >= if retain { 2048 } else { 256 }
    {
        let ptr = y.as_mut_ptr();
        let kernel = if retain {
            oxe_cpm5_moe_reduce_rms_q8k_row
        } else {
            oxe_cpm5_moe_reduce_rms_q8k_1
        };
        // SAFETY: all row lengths bounded above, y supports in-place residual.
        unsafe {
            kernel(
                ep.as_ptr(),
                x.map_or(ptr.cast_const(), |v| v.as_ptr()),
                p.as_ptr(),
                p.len(),
                sg,
                w.as_ptr(),
                q.as_mut_ptr(),
                ptr,
                tile.as_mut_ptr(),
                eps,
                stride * 4,
            )
        };
        return true;
    }
    false
}
