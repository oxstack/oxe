//! Checked dispatch for the Oryon cross-op leaves. An unavailable leaf returns
//! false so callers can run their original path, including trace consumers.
#![cfg_attr(not(draft_asm), allow(unused_variables))]
#[cfg(draft_asm)]
use crate::{ActType, QK_K};

#[cfg(draft_asm)]
unsafe extern "C" {
    fn oxe_w4_lanes(
        x: *const *const f32,
        w: *const f32,
        y: *const *mut u8,
        n: usize,
        tile: *mut f32,
        eps: f32,
    );
    fn oxe_w4_rms4(
        x: *mut f32,
        w: *const f32,
        y: *mut u8,
        n: usize,
        tile: *mut f32,
        add: *const f32,
        eps: f32,
    );
    fn oxe_w4_gdn_gate(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        n: usize,
        z: *const f32,
        eps: f32,
    );
    fn oxe_w4_gate(g: *const f32, u: *const f32, y: *mut u8, n: usize, tile: *mut f32);
    fn oxe_w4_gate4(g: *const f32, u: *const f32, y: *mut u8, n: usize, tile: *mut f32);
    fn oxe_w4_neox_f16(x: *const f32, y: *mut u16, c: *const f32, n: usize, mirror: *mut f32);
    fn oxe_w4_pair_f16(x: *const f32, y: *mut u16, c: *const f32, n: usize, mirror: *mut f32);
    fn oxe_w4_neox_q80(x: *const f32, y: *mut u8, c: *const f32, n: usize);
    fn oxe_w4_pair_q80(x: *const f32, y: *mut u8, c: *const f32, n: usize);
    fn oxe_w4_router(
        x: *const f32,
        tmp: *mut f32,
        ids: *mut i32,
        w: *mut f32,
        n: usize,
        k: usize,
    ) -> i32;
}

#[inline]
pub fn enabled() -> bool {
    #[cfg(draft_asm)]
    {
        crate::draft::enabled()
    }
    #[cfg(not(draft_asm))]
    {
        false
    }
}

/// MiniCPM5 selection. Keep normalization in the caller so both gating
/// policies retain the original ordered sum and unmodified probabilities.
pub fn sigmoid_top16(x: &[f32], bias: Option<&[f32]>, prob: &mut [f32], ids: &mut [i32]) -> bool {
    #[cfg(not(all(draft_asm, target_os = "linux")))]
    {
        let _ = (x, bias, prob, ids);
        false
    }
    #[cfg(all(draft_asm, target_os = "linux"))]
    {
        if !enabled()
            || x.len() != 160
            || bias.is_some_and(|b| b.len() != 160)
            || prob.len() < 160
            || ids.len() != 16
        {
            return false;
        }
        unsafe extern "C" {
            fn oxe_sigmoid_top16(x: *const f32, bias: *const f32, prob: *mut f32, ids: *mut i32);
        }
        // SAFETY: distinct output spans and all fixed input lengths checked above.
        unsafe {
            oxe_sigmoid_top16(
                x.as_ptr(),
                bias.map_or(std::ptr::null(), |b| b.as_ptr()),
                prob.as_mut_ptr(),
                ids.as_mut_ptr(),
            );
        }
        true
    }
}

/// Four independent verify lanes, each with GEMV rounding and layout.
pub fn lanes(x: [&[f32]; 4], w: &[f32], out: [&mut [u8]; 4], tile: &mut [f32], eps: f32) -> bool {
    #[cfg(draft_asm)]
    if enabled() {
        let n = x[0].len();
        assert!(n > 0 && n.is_multiple_of(QK_K) && w.len() >= n && tile.len() >= QK_K);
        assert!(x.iter().all(|row| row.len() == n));
        assert!(out.iter().all(|row| row.len() >= ActType::Q8K.bytes(n)));
        let src = x.map(|row| row.as_ptr());
        let dst = out.map(|row| row.as_mut_ptr());
        // SAFETY: all four disjoint lane buffers span the checked block counts.
        unsafe {
            oxe_w4_lanes(
                src.as_ptr(),
                w.as_ptr(),
                dst.as_ptr(),
                n,
                tile.as_mut_ptr(),
                eps,
            )
        };
        return true;
    }
    false
}

/// Four consecutive rows. If present, add the residual in place before normalization.
pub fn rms4(
    x: &mut [f32],
    w: &[f32],
    out: &mut [u8],
    tile: &mut [f32],
    add: Option<&[f32]>,
    eps: f32,
) -> bool {
    #[cfg(draft_asm)]
    if enabled() {
        assert!(!x.is_empty() && x.len().is_multiple_of(4 * QK_K));
        let n = x.len() / 4;
        assert!(w.len() >= n && out.len() >= ActType::Q8K.bytes(x.len()) && tile.len() >= QK_K);
        let residual = add.map_or(std::ptr::null(), |a| {
            assert_eq!(a.len(), x.len());
            a.as_ptr()
        });
        // SAFETY: four complete rows and a disjoint single-block scratch tile.
        unsafe {
            oxe_w4_rms4(
                x.as_mut_ptr(),
                w.as_ptr(),
                out.as_mut_ptr(),
                n,
                tile.as_mut_ptr(),
                residual,
                eps,
            )
        };
        return true;
    }
    false
}

/// One GEMV row or four interleaved GEMM rows of Q8_K.
pub fn gate(g: &[f32], u: &[f32], out: &mut [u8], tile: &mut [f32], mat4: bool) -> bool {
    #[cfg(draft_asm)]
    if enabled() {
        let rows = if mat4 { 4 } else { 1 };
        if g.is_empty() || !g.len().is_multiple_of(rows * QK_K) {
            return false;
        }
        assert_eq!(g.len(), u.len());
        assert!(out.len() >= ActType::Q8K.bytes(g.len()) && tile.len() >= QK_K);
        let f = if mat4 { oxe_w4_gate4 } else { oxe_w4_gate };
        // SAFETY: disjoint output and scratch, full rows as checked above.
        unsafe {
            f(
                g.as_ptr(),
                u.as_ptr(),
                out.as_mut_ptr(),
                g.len() / rows,
                tile.as_mut_ptr(),
            )
        };
        return true;
    }
    false
}

pub fn rope_f16(
    x: &[f32],
    cache: &[f32],
    n: usize,
    split: bool,
    out: &mut [u16],
    mirror: Option<&mut [f32]>,
) -> bool {
    #[cfg(draft_asm)]
    if enabled() && n > 0 && n.is_multiple_of(8) {
        assert!(n <= x.len() && cache.len() >= n && out.len() >= x.len());
        let dst = mirror.map_or(std::ptr::null_mut(), |m| {
            assert!(m.len() >= x.len());
            m[n..x.len()].copy_from_slice(&x[n..]);
            m.as_mut_ptr()
        });
        let f = if split {
            oxe_w4_neox_f16
        } else {
            oxe_w4_pair_f16
        };
        // SAFETY: whole pairs, n outputs and optional mirror checked above.
        unsafe { f(x.as_ptr(), out.as_mut_ptr(), cache.as_ptr(), n, dst) };
        if n < x.len() {
            crate::f32_to_f16(&x[n..], &mut out[n..]);
        }
        return true;
    }
    false
}

pub fn rope_q80(x: &[f32], cache: &[f32], n: usize, split: bool, out: &mut [u8]) -> bool {
    #[cfg(draft_asm)]
    if enabled() && n > 0 && n.is_multiple_of(if split { 64 } else { 32 }) {
        let at = ActType::Q8_0;
        assert!(
            n <= x.len()
                && cache.len() >= n
                && x.len().is_multiple_of(32)
                && out.len() >= at.bytes(x.len())
        );
        let f = if split {
            oxe_w4_neox_q80
        } else {
            oxe_w4_pair_q80
        };
        // SAFETY: each rotated half (or interleaved row) contains whole Q8_0 blocks.
        unsafe { f(x.as_ptr(), out.as_mut_ptr(), cache.as_ptr(), n) };
        if n < x.len() {
            crate::quantize_act(at, &x[n..], &mut out[at.bytes(n)..]);
        }
        return true;
    }
    false
}

/// On a tie or NaN, discard partial results and re-run the original sort.
pub fn router(x: &[f32], tmp: &mut [f32], ids: &mut [i32], w: &mut [f32]) -> bool {
    #[cfg(draft_asm)]
    if enabled() && x.len().is_multiple_of(4) && !ids.is_empty() && ids.len() <= x.len() {
        assert!(x.len() <= i32::MAX as usize && tmp.len() >= x.len() && w.len() >= ids.len());
        // SAFETY: n scratch floats, k indices and k weights, distinct from logits.
        return unsafe {
            oxe_w4_router(
                x.as_ptr(),
                tmp.as_mut_ptr(),
                ids.as_mut_ptr(),
                w.as_mut_ptr(),
                x.len(),
                ids.len(),
            ) != 0
        };
    }
    false
}

/// Exact gated delta network output before the mixer projection.
pub fn gdn_gate(x: &[f32], w: &[f32], z: &[f32], out: &mut [f32], eps: f32) -> bool {
    #[cfg(draft_asm)]
    if enabled() && !x.is_empty() && x.len().is_multiple_of(4) {
        assert!(z.len() >= x.len() && w.len() >= x.len() && out.len() >= x.len());
        // SAFETY: one full value head, four floats per iteration.
        unsafe {
            oxe_w4_gdn_gate(
                x.as_ptr(),
                w.as_ptr(),
                out.as_mut_ptr(),
                x.len(),
                z.as_ptr(),
                eps,
            )
        };
        return true;
    }
    false
}

/// Full four-row groups use GEMM packing. One to three tail rows use GEMV.
pub fn gate_group(g: &[f32], u: &[f32], out: &mut [u8], tile: &mut [f32], rows: usize) {
    assert!((1..=4).contains(&rows) && g.len().is_multiple_of(rows));
    assert_eq!(g.len(), u.len());
    let n = g.len() / rows;
    let rb = crate::ActType::Q8K.bytes(n);
    assert_eq!(out.len(), rows * rb);
    if rows == 4 {
        assert!(gate(g, u, out, tile, true));
    } else {
        for i in 0..rows {
            assert!(gate(
                &g[i * n..(i + 1) * n],
                &u[i * n..(i + 1) * n],
                &mut out[i * rb..(i + 1) * rb],
                tile,
                false
            ));
        }
    }
}
