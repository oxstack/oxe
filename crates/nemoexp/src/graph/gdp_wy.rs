//! Chunkwise WY prefill scan for Nano's rank-3 GDP recurrence (`DK = 128`, `DV = 64`).
//! Uses handwritten bare-metal ARM64 NEON `.S` kernels (`gdp_wy.S`) with zero silent
//! fallbacks on real Nano shapes (`s.dk == 128 && s.dv == 64`).
//!
//! Algebraic W-free / T-free formulation:
//!   1. `A = tril(K K^T) * (beta_s * G_{r->s})`, `Q_K = causal(Q K^T) * (G_{r->t} / sqrt(DK))`
//!   2. Single fused `KQ_S0 = [K; Q] * S_0` (reads `S_0` once!)
//!   3. `V_res = beta * (V - g_col * (K * S_0))`, `O = (g_col / sqrt(DK)) * (Q * S_0)`
//!   4. Direct NEON forward substitution `(I + A) D = V_res` (`nemo_gdp_wy_solve64`, four rows by 16 columns)
//!   5. `O += Q_K * D` (fused `mode = 4`)
//!   6. `S_next = g_chunk * S_0 + K_tail^T * D` (`nemo_gdp_wy_atb_8x8`)

use super::*;

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "macos"),
    target_endian = "little"
))]
mod asm {
    #[cfg(target_os = "macos")]
    std::arch::global_asm!(".set OXE_DARWIN, 1");
    std::arch::global_asm!(include_str!("gdp_wy.S"), options(raw));

    unsafe extern "C" {
        pub(super) fn nemo_gdp_wy_gemm_8x8(
            a: *const f32,
            b: *const f32,
            c: *mut f32,
            m: usize,
            k: usize,
            n: usize,
            mode: usize,
        );
        pub(super) fn nemo_gdp_wy_atb_8x8(
            a: *const f32,
            b: *const f32,
            c: *mut f32,
            m: usize,
            k: usize,
            n: usize,
            alpha: f32,
        );
        pub(super) fn nemo_gdp_wy_nt_4x4(
            a: *const f32,
            b: *const f32,
            c: *mut f32,
            m_a: usize,
            m_b: usize,
            k: usize,
            tri: usize,
        );
        pub(super) fn nemo_gdp_wy_solve64(a: *const f32, rhs: *const f32, d: *mut f32, m: usize);
    }
}

#[inline]
fn gemm_8x8(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, mode: usize) {
    debug_assert!(m > 0 && m.is_multiple_of(8));
    debug_assert!(k > 0 && k.is_multiple_of(4));
    debug_assert!(n > 0 && n.is_multiple_of(8));
    debug_assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    // SAFETY: Dimensions checked above (m % 8 == 0, k % 4 == 0, n % 8 == 0, slices cover m*k, k*n, m*n).
    unsafe {
        asm::nemo_gdp_wy_gemm_8x8(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m, k, n, mode);
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    {
        let sub = mode & 1 != 0;
        let tri = mode & 2 != 0;
        let add = mode & 4 != 0;
        for r in 0..m {
            let k_eff = if tri { (r / 8 * 8 + 8).min(k) } else { k };
            for col in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k_eff {
                    acc = a[r * k + kk].mul_add(b[kk * n + col], acc);
                }
                let dst = &mut c[r * n + col];
                *dst = if sub {
                    *dst - acc
                } else if add {
                    *dst + acc
                } else {
                    acc
                };
            }
        }
    }
}

#[inline]
fn atb_8x8(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, alpha: f32) {
    debug_assert!(m > 0 && m.is_multiple_of(8));
    debug_assert!(k > 0);
    debug_assert!(n > 0 && n.is_multiple_of(8));
    debug_assert!(a.len() >= k * m && b.len() >= k * n && c.len() >= m * n);
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    // SAFETY: Dimensions checked above (m % 8 == 0, k >= 1, n % 8 == 0, slices cover k*m, k*n, m*n).
    unsafe {
        asm::nemo_gdp_wy_atb_8x8(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m, k, n, alpha);
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    {
        for r in 0..m {
            for col in 0..n {
                let mut acc = c[r * n + col] * alpha;
                for kk in 0..k {
                    acc = a[kk * m + r].mul_add(b[kk * n + col], acc);
                }
                c[r * n + col] = acc;
            }
        }
    }
}

#[inline]
fn nt_4x4(a: &[f32], b: &[f32], c: &mut [f32], m_a: usize, m_b: usize, k: usize, tri: bool) {
    debug_assert!(m_a > 0 && m_a.is_multiple_of(4));
    debug_assert!(m_b > 0 && m_b.is_multiple_of(4));
    debug_assert!(k > 0 && k.is_multiple_of(4));
    debug_assert!(a.len() >= m_a * k && b.len() >= m_b * k && c.len() >= m_a * m_b);
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    // SAFETY: Dimensions checked above (m_a % 4 == 0, m_b % 4 == 0, k % 4 == 0).
    unsafe {
        asm::nemo_gdp_wy_nt_4x4(
            a.as_ptr(),
            b.as_ptr(),
            c.as_mut_ptr(),
            m_a,
            m_b,
            k,
            usize::from(tri),
        );
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    {
        for r in 0..m_a {
            for col in 0..m_b {
                if tri && col > r {
                    continue;
                }
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc = a[r * k + kk].mul_add(b[col * k + kk], acc);
                }
                c[r * m_b + col] = acc;
            }
        }
    }
}

#[inline]
fn solve64_inplace(a: &[f32], d: &mut [f32], m: usize) {
    debug_assert!(m > 0 && a.len() >= m * m && d.len() >= m * DV);
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    // SAFETY: `a` holds m*m floats, `d` holds m*64 floats; `nemo_gdp_wy_solve64` explicitly supports in-place rhs == d.
    unsafe {
        asm::nemo_gdp_wy_solve64(a.as_ptr(), d.as_ptr(), d.as_mut_ptr(), m);
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    {
        for s in 0..m {
            for r in 0..s {
                let a_sr = a[s * m + r];
                for c in 0..DV {
                    d[s * DV + c] -= a_sr * d[r * DV + c];
                }
            }
        }
    }
}

const DK: usize = crate::NANO.dk; // 128
const DV: usize = crate::NANO.dv; // 64

/// Compact L1-hot per-head scratchpad (W-free, T-free!).
/// For `C=8, M=24`: total ~38 KiB (vs 32 KiB `S_0` -> 70 KiB total inside 128 KiB L1D!).
struct WyBuf<const C: usize, const M: usize> {
    kq: Vec<f32>,     // [M + C, DK] = [K; Q]
    k_tail: Vec<f32>, // [M, DK] = G_{r -> s_end} * K
    v: Vec<f32>,      // [M, DV]
    kq_s0: Vec<f32>,  // [M + C, DV] = [K; Q] * S_0
    a_mat: Vec<f32>,  // [M, M]
    qk: Vec<f32>,     // [C, M]
}

impl<const C: usize, const M: usize> WyBuf<C, M> {
    fn new() -> Self {
        Self {
            kq: vec![0.0; (M + C) * DK],
            k_tail: vec![0.0; M * DK],
            v: vec![0.0; M * DV],
            kq_s0: vec![0.0; (M + C) * DV],
            a_mat: vec![0.0; M * M],
            qk: vec![0.0; C * M],
        }
    }
}

/// Chunkwise WY scan for Nano (`DK=128, DV=64`). `C` must be a multiple of 8 (`M = 3 * C`).
pub(super) fn scan_wy<const C: usize, const M: usize>(
    s: Shape,
    state: &mut [f32],
    heads: &mut [f32],
    mixed: &[f32],
    alpha: &Batch,
    beta: &Batch,
) {
    assert_eq!(s.dk, DK);
    assert_eq!(s.dv, DV);
    assert_eq!(M, 3 * C);
    assert!(C >= 8 && C.is_multiple_of(8));

    let rows = alpha.len();
    let inv_sqrt_dk = (DK as f32).sqrt().recip();
    let n = s.heads * (4 * DK + 3 * DV);
    static_heads(state, heads, s.heads, [], None, |h, state, output, _, _| {
        let mut buf = WyBuf::<C, M>::new();
        let mut decay_tbl = vec![0.0f32; C * C];
        let mut g_col = vec![0.0f32; C];
        let mut betas = vec![0.0f32; M];
        let mut t0 = 0usize;
        while t0 + C <= rows {
            // 1. Normalize keys/queries directly into contiguous `kq = [K; Q]` & gather `v`.
            for t in 0..C {
                let row = &mixed[(t0 + t) * n..][..n];
                let (qk_src, val_src) = row.split_at(4 * s.heads * DK);
                let src = [1, 2, 3, 0].map(|i| &qk_src[(i * s.heads + h) * DK..][..DK]);
                #[cfg(target_arch = "aarch64")]
                let sums = neon::squares(src);
                #[cfg(not(target_arch = "aarch64"))]
                let sums = src.map(|x| dot(x, x));
                for j in 0..3 {
                    let s_idx = t * 3 + j;
                    let r = (sums[j] + 1e-6).sqrt().recip();
                    let dst = &mut buf.kq[s_idx * DK..(s_idx + 1) * DK];
                    for (y, &x) in dst.iter_mut().zip(src[j]) {
                        *y = x * r;
                    }
                    let vj = (j * s.heads + h) * DV;
                    buf.v[s_idx * DV..(s_idx + 1) * DV].copy_from_slice(&val_src[vj..vj + DV]);
                    betas[s_idx] = beta[t0 + t][j * s.heads + h];
                }
                let rq = (sums[3] + 1e-6).sqrt().recip();
                let dst_q = &mut buf.kq[(M + t) * DK..(M + t + 1) * DK];
                for (y, &x) in dst_q.iter_mut().zip(src[3]) {
                    *y = x * rq;
                }
            }

            // 2. Pairwise decay table decay_tbl[tr, ts] = prod_{u=tr+1..=ts} alpha[t0+u] (no division!).
            for tr in 0..C {
                let mut prod = 1.0f32;
                decay_tbl[tr * C + tr] = 1.0;
                for ts in (tr + 1)..C {
                    prod *= alpha[t0 + ts][h];
                    decay_tbl[tr * C + ts] = prod;
                }
            }
            let mut prod = 1.0f32;
            for t in 0..C {
                prod *= alpha[t0 + t][h];
                g_col[t] = prod;
            }
            let g_chunk = prod;

            // 3. Gram matrices via bare-metal NEON 4x4 kernel.
            nt_4x4(
                &buf.kq[..M * DK],
                &buf.kq[..M * DK],
                &mut buf.a_mat,
                M,
                M,
                DK,
                true,
            );
            nt_4x4(
                &buf.kq[M * DK..],
                &buf.kq[..M * DK],
                &mut buf.qk,
                C,
                M,
                DK,
                false,
            );

            // 4. Single fused `KQ_S0 = [K; Q] * S_0` (reads S_0 only once per chunk!).
            gemm_8x8(&buf.kq, state, &mut buf.kq_s0, M + C, DK, DV, 0);

            // 5. Scale A, Q_K, and K_tail (decay[tr, C-1] * K).
            for s_idx in 0..M {
                let ts = s_idx / 3;
                let b_s = betas[s_idx];
                let a_row = &mut buf.a_mat[s_idx * M..(s_idx + 1) * M];
                for (r_idx, a_val) in a_row.iter_mut().enumerate().take(s_idx) {
                    let tr = r_idx / 3;
                    *a_val *= b_s * decay_tbl[tr * C + ts];
                }
                a_row[s_idx..].fill(0.0);

                let gt = decay_tbl[ts * C + (C - 1)];
                let src = &buf.kq[s_idx * DK..(s_idx + 1) * DK];
                let dst = &mut buf.k_tail[s_idx * DK..(s_idx + 1) * DK];
                for j in 0..DK {
                    dst[j] = src[j] * gt;
                }
            }
            for t in 0..C {
                let qk_row = &mut buf.qk[t * M..(t + 1) * M];
                let limit = t * 3 + 3;
                for (r_idx, v) in qk_row[..limit].iter_mut().enumerate() {
                    let tr = r_idx / 3;
                    *v *= decay_tbl[tr * C + t] * inv_sqrt_dk;
                }
                qk_row[limit..].fill(0.0);
            }

            // 6. V_res = beta * (V - g_col * (K * S_0)) in-place inside `buf.v`,
            //    and initialize out_chunk = (g_col / sqrt(DK)) * (Q * S_0).
            for s_idx in 0..M {
                let gc = g_col[s_idx / 3];
                let b_s = betas[s_idx];
                let ks = &buf.kq_s0[s_idx * DV..(s_idx + 1) * DV];
                let dst = &mut buf.v[s_idx * DV..(s_idx + 1) * DV];
                for j in 0..DV {
                    dst[j] = (dst[j] - gc * ks[j]) * b_s;
                }
            }
            let out_chunk = &mut output[t0 * DV..(t0 + C) * DV];
            for t in 0..C {
                let scale = g_col[t] * inv_sqrt_dk;
                let qs = &buf.kq_s0[(M + t) * DV..(M + t + 1) * DV];
                let dst = &mut out_chunk[t * DV..(t + 1) * DV];
                for j in 0..DV {
                    dst[j] = qs[j] * scale;
                }
            }

            // 7. Direct NEON forward substitution `(I + A) D = V_res` (four rows by 16 columns).
            solve64_inplace(&buf.a_mat, &mut buf.v, M);

            // 8. Accumulate O += Q_K * D directly into out_chunk (`mode = 4`).
            gemm_8x8(&buf.qk, &buf.v, out_chunk, C, M, DV, 4);

            // 9. Update state: S_next = g_chunk * S_0 + K_tail^T * D.
            atb_8x8(&buf.k_tail, &buf.v, state, DK, M, DV, g_chunk);

            t0 += C;
        }

        // Exact tail for rows % C tokens (0..C-1 tokens).
        if t0 < rows {
            for (t, (row, out)) in mixed[t0 * n..]
                .chunks_exact(n)
                .zip(output[t0 * DV..].as_chunks_mut::<DV>().0)
                .enumerate()
            {
                let (qk_src, val_src) = row.split_at(4 * s.heads * DK);
                let keys = normalized_keys(s, qk_src, h);
                decay_project(state, alpha[t0 + t][h], &keys[0], out);
                let mut diff = [0.0f32; DV];
                for i in 0..3 {
                    let j = i * s.heads + h;
                    for ((d, &p), v) in diff.iter_mut().zip(out.iter()).zip(&val_src[j * DV..]) {
                        *d = (v - p) * beta[t0 + t][j];
                    }
                    reflect_project(state, &keys[i], &diff, &keys[i + 1], out);
                }
                for x in out {
                    *x *= inv_sqrt_dk;
                }
            }
        }
    });
}
