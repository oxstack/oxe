//! FFI-vs-C-reference tests on small synthetic shapes (single-threaded).
use super::*;

pub(crate) struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn f16_bits(v: f32) -> [u8; 2] {
    let mut h = [0u16];
    f32_to_f16(&[v], &mut h);
    h[0].to_le_bytes()
}

/// Random but valid row-major blocks: random quant bytes, small positive f16 scales.
pub(crate) fn random_rows(ty: QType, nrows: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let bb = ty.block_bytes();
    let mut v: Vec<u8> = (0..nrows * ty.row_bytes(k))
        .map(|_| rng.next_u64() as u8)
        .collect();
    for blk in v.chunks_mut(bb) {
        let d = f16_bits(0.001 + 0.02 * rng.f32());
        match ty {
            QType::Q4K | QType::Q5K => {
                blk[0..2].copy_from_slice(&d);
                let m = f16_bits(0.001 + 0.01 * rng.f32());
                blk[2..4].copy_from_slice(&m);
            }
            QType::Q3K => blk[108..110].copy_from_slice(&d),
            QType::Q6K => blk[208..210].copy_from_slice(&d),
            QType::Q2K => {
                blk[80..82].copy_from_slice(&d);
                blk[82..84].copy_from_slice(&d);
            }
            _ => blk[0..2].copy_from_slice(&d),
        }
    }
    v
}

fn random_act(at: ActType, k: usize, rng: &mut Rng) -> Vec<u8> {
    let x: Vec<f32> = (0..k).map(|_| rng.f32() * 2.0 - 1.0).collect();
    let mut q = vec![0u8; at.bytes(k)];
    quantize_act(at, &x, &mut q);
    q
}

fn close(a: f32, b: f32, scale: f32, rel: f32) -> bool {
    (a - b).abs() <= rel * scale.max(1e-6)
}

#[test]
fn block_sizes_match_c() {
    unsafe {
        assert_eq!(
            ffi::oxe_sizeof_block_q8_K(),
            std::mem::size_of::<BlockQ8K>()
        );
        assert_eq!(ffi::oxe_sizeof_block_q3_K(), QType::Q3K.block_bytes());
        assert_eq!(ffi::oxe_sizeof_block_q4_K(), QType::Q4K.block_bytes());
        assert_eq!(ffi::oxe_sizeof_block_q6_K(), QType::Q6K.block_bytes());
        assert_eq!(ffi::oxe_sizeof_block_q3_Kx8(), QType::Q3K.block_x_bytes());
        assert_eq!(ffi::oxe_sizeof_block_q4_Kx8(), QType::Q4K.block_x_bytes());
        assert_eq!(ffi::oxe_sizeof_block_q6_Kx8(), QType::Q6K.block_x_bytes());
        assert_eq!(ffi::oxe_sizeof_block_q5_K(), QType::Q5K.block_bytes());
        assert_eq!(ffi::oxe_sizeof_block_q5_Kx8(), QType::Q5K.block_x_bytes());
        assert_eq!(ffi::oxe_sizeof_block_q8_0(), QType::Q8_0.block_bytes());
        assert_eq!(ffi::oxe_sizeof_block_q8_0x4(), QType::Q8_0.block_x_bytes());
        assert_eq!(ffi::oxe_sizeof_block_q8_K(), Q8K_BLOCK_BYTES);
    }
    assert_eq!(std::mem::size_of::<BlockQ8K>(), 292);
}

fn check_type(ty: QType, nrows: usize, k: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    let rows = random_rows(ty, nrows, k, &mut rng);
    let mut packed = vec![0u8; rows.len()];
    repack(ty, &rows, &mut packed, nrows, k);
    let act = random_act(ty.act(), k, &mut rng);

    let mut neon = vec![0f32; nrows];
    let mut generic = vec![0f32; nrows];
    gemv(ty, k, &mut neon, &packed, &act);
    gemv_generic(ty, k, &mut generic, &packed, &act);

    let scale = generic.iter().fold(0f32, |m, v| m.max(v.abs()));
    let mut exact = 0;
    for r in 0..nrows {
        // the row-major reference also checks the repack (layout) itself
        let reference = vec_dot_generic(ty, k, &rows[r * ty.row_bytes(k)..], &act);
        assert!(
            close(neon[r], generic[r], scale, 1e-5),
            "{} row {r}: neon {} generic {}",
            ty.name(),
            neon[r],
            generic[r]
        );
        assert!(
            close(neon[r], reference, scale, 1e-4),
            "{} row {r}: neon {} vec_dot {}",
            ty.name(),
            neon[r],
            reference
        );
        exact += (neon[r].to_bits() == generic[r].to_bits()) as usize;
    }
    eprintln!(
        "{}: {nrows}x{k}: {exact}/{nrows} rows bit-identical NEON vs generic, max |y| {scale:.3}",
        ty.name()
    );

    // row-range call (what each worker does): rows [8, nrows-8) via the group offset
    let (r0, r1) = (8, nrows - 8);
    let mut part = vec![0f32; r1 - r0];
    let off = ty.group_offset(r0, k);
    gemv(ty, k, &mut part, &packed[off..], &act);
    assert_eq!(
        &part[..],
        &neon[r0..r1],
        "{} row-range call differs",
        ty.name()
    );
}

#[test]
fn q4k_gemv_matches_references() {
    check_type(QType::Q4K, 32, 2048, 1);
    check_type(QType::Q4K, 24, 512, 2);
}

#[test]
fn q3k_gemv_matches_references() {
    check_type(QType::Q3K, 32, 2048, 3);
    check_type(QType::Q3K, 24, 512, 4);
}

#[test]
fn q6k_gemv_matches_references() {
    check_type(QType::Q6K, 32, 2048, 5);
    check_type(QType::Q6K, 24, 512, 6);
}

#[test]
fn q5k_gemv_matches_references() {
    check_type(QType::Q5K, 32, 2048, 8);
    check_type(QType::Q5K, 24, 512, 9);
}

#[test]
fn q8_0_gemv_matches_references() {
    check_type(QType::Q8_0, 32, 2048, 10);
    check_type(QType::Q8_0, 24, 512, 11);
}

#[test]
fn ops_basic_sanity() {
    let x: Vec<f32> = (0..256).map(|i| (i as f32 - 100.0) * 0.01).collect();
    let mut y = vec![0f32; 256];
    ops::rms_norm(&x, &mut y, 1e-6);
    let ms: f32 = y.iter().map(|v| v * v).sum::<f32>() / 256.0;
    assert!((ms - 1.0).abs() < 1e-4);
    let mut p = vec![0f32; 256];
    let mut wp = vec![0f32; 256];
    ops::soft_max(&x, &mut p, &mut wp);
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    let mut ids = [0i32; 8];
    let mut scr = vec![0i32; 256];
    ops::argsort_top_k(&x, 8, &mut ids, &mut scr);
    assert_eq!(ids, [255, 254, 253, 252, 251, 250, 249, 248]);
    // ties: falls back to std::sort, still a valid descending top-k
    let t = vec![1.0f32; 256];
    ops::argsort_top_k(&t, 8, &mut ids, &mut scr);
    assert!(ids.iter().all(|&i| (0..256).contains(&i)));
    assert!((ops::sigmoid1(0.0) - 0.5).abs() < 1e-7);
}

/// OXE-TOPK-EQ-N: k == n is the full descending order (all experts routed), on the selection
/// fast path (distinct values) and on the std::sort path (ties); same as ggml_argsort_top_k.
#[test]
fn argsort_top_k_k_equals_n() {
    for n in [1usize, 2, 8, 16] {
        let x: Vec<f32> = (0..n)
            .map(|i| ((i * 5 + 3) % n) as f32 * 0.25 - 1.0)
            .collect();
        let mut ids = vec![-1i32; n];
        let mut scr = vec![0i32; n];
        ops::argsort_top_k(&x, n, &mut ids, &mut scr);
        let mut want: Vec<i32> = (0..n as i32).collect();
        want.sort_by(|&a, &b| x[b as usize].partial_cmp(&x[a as usize]).unwrap());
        assert_eq!(ids, want, "n {n}");
        // ties: every index exactly once, values non-increasing
        let t: Vec<f32> = (0..n).map(|i| (i % 3) as f32).collect();
        ops::argsort_top_k(&t, n, &mut ids, &mut scr);
        let mut seen = ids.clone();
        seen.sort();
        assert_eq!(
            seen,
            (0..n as i32).collect::<Vec<_>>(),
            "n {n}: a permutation"
        );
        assert!(
            ids.windows(2).all(|w| t[w[0] as usize] >= t[w[1] as usize]),
            "n {n}: descending"
        );
    }
}

/// k > n is refused (a loader bug if it ever reaches the kernel), never an out-of-range read.
#[test]
#[should_panic(expected = "argsort_top_k: k 9 > n 8")]
fn argsort_top_k_k_above_n_panics_cleanly() {
    let x = [0.5f32; 8];
    let mut ids = [0i32; 9];
    let mut scr = [0i32; 9];
    ops::argsort_top_k(&x, 9, &mut ids, &mut scr);
}

#[test]
fn quantize_q8k_roundtrip_is_sane() {
    let mut rng = Rng::new(7);
    let x: Vec<f32> = (0..512).map(|_| rng.f32() * 4.0 - 2.0).collect();
    let mut q = vec![BlockQ8K::default(); 2];
    quantize_q8k(&x, &mut q);
    for (b, blk) in q.iter().enumerate() {
        for i in 0..QK_K {
            let back = blk.qs[i] as f32 * blk.d;
            assert!((back - x[b * QK_K + i]).abs() <= blk.d.abs() * 0.51 + 1e-6);
        }
        for g in 0..16 {
            let s: i32 = blk.qs[g * 16..g * 16 + 16].iter().map(|&v| v as i32).sum();
            assert_eq!(s, blk.bsums[g] as i32);
        }
    }
}

// ---------------------------------------------------------------- M3.2 prefill kernels

/// `nrows_act` activation rows laid out as llama.cpp's forward_mul_mat wdata: the first
/// nrows_act - nrows_act % 4 rows as 4-row interleaved groups, the rest as from_float rows.
fn mat_act(at: ActType, x: &[f32], nrows_act: usize, k: usize) -> Vec<u8> {
    let rb = at.bytes(k);
    let mut out = vec![0u8; nrows_act * rb];
    let full = nrows_act - nrows_act % 4;
    for g in (0..full).step_by(4) {
        unsafe { quantize_mat4_raw(at, x[g * k..].as_ptr(), out[g * rb..].as_mut_ptr(), k) };
    }
    for r in full..nrows_act {
        unsafe { quantize_row_raw(at, x[r * k..].as_ptr(), out[r * rb..].as_mut_ptr(), k) };
    }
    out
}

fn check_gemm(ty: QType, ncols: usize, k: usize, nact: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    let rows = random_rows(ty, ncols, k, &mut rng);
    let mut packed = vec![0u8; rows.len()];
    repack(ty, &rows, &mut packed, ncols, k);
    let at = ty.act();
    let x: Vec<f32> = (0..nact * k).map(|_| rng.f32() * 2.0 - 1.0).collect();
    let act = mat_act(at, &x, nact, k);
    let mut neon = vec![0f32; nact * ncols];
    let mut generic = vec![0f32; nact * ncols];
    unsafe {
        gemm_raw(
            ty,
            k,
            neon.as_mut_ptr(),
            ncols,
            packed.as_ptr(),
            act.as_ptr(),
            nact - nact % 4,
            ncols,
        );
        gemm_generic_raw(
            ty,
            k,
            generic.as_mut_ptr(),
            ncols,
            packed.as_ptr(),
            act.as_ptr(),
            nact - nact % 4,
            ncols,
        );
    }
    // per-row reference: the same rows quantised with from_float, gemv
    let mut gv = vec![0f32; nact * ncols];
    for r in 0..nact {
        let mut qa = vec![0u8; at.bytes(k)];
        quantize_act(at, &x[r * k..(r + 1) * k], &mut qa);
        gemv(ty, k, &mut gv[r * ncols..(r + 1) * ncols], &packed, &qa);
    }
    let scale = generic.iter().fold(0f32, |m, v| m.max(v.abs()));
    for i in 0..(nact - nact % 4) * ncols {
        assert!(
            close(neon[i], generic[i], scale, 1e-5),
            "{ty:?} gemm vs generic at {i}: {} {}",
            neon[i],
            generic[i]
        );
        assert!(
            close(neon[i], gv[i], scale, 1e-4),
            "{ty:?} gemm vs gemv at {i}: {} {}",
            neon[i],
            gv[i]
        );
    }
    // MUL_MAT_ID gemm: from_float rows interleaved into tiles must equal gemv bit for bit
    // for every type the models use (llama.cpp's GGML_CPU_MOE_GEMM "exact" list).
    let rb = at.bytes(k);
    let mut rowq = vec![0u8; nact * rb];
    for r in 0..nact {
        quantize_act(at, &x[r * k..(r + 1) * k], &mut rowq[r * rb..(r + 1) * rb]);
    }
    let mut tile = vec![0u8; 4 * rb];
    let mut out = vec![0f32; 4 * ncols];
    for g in (0..nact - nact % 4).step_by(4) {
        let rp: [*const u8; 4] = std::array::from_fn(|j| rowq[(g + j) * rb..].as_ptr());
        unsafe {
            interleave_rows4_raw(at, &rp, tile.as_mut_ptr(), k);
            gemm_mmid_raw(
                ty,
                k,
                out.as_mut_ptr(),
                ncols,
                packed.as_ptr(),
                tile.as_ptr(),
                4,
                ncols,
            );
        }
        for j in 0..4 {
            for c in 0..ncols {
                assert_eq!(
                    out[j * ncols + c].to_bits(),
                    gv[(g + j) * ncols + c].to_bits(),
                    "{ty:?} mmid gemm != gemv row {} col {c}",
                    g + j
                );
            }
        }
    }
    // remainder rows padded into a tile with copies of the last row (prefill.rs mmid_unit)
    for rem in 1..4usize.min(nact) {
        let rp: [*const u8; 4] = std::array::from_fn(|j| rowq[j.min(rem - 1) * rb..].as_ptr());
        unsafe {
            interleave_rows4_raw(at, &rp, tile.as_mut_ptr(), k);
            gemm_mmid_raw(
                ty,
                k,
                out.as_mut_ptr(),
                ncols,
                packed.as_ptr(),
                tile.as_ptr(),
                4,
                ncols,
            );
        }
        for j in 0..rem {
            for c in 0..ncols {
                assert_eq!(
                    out[j * ncols + c].to_bits(),
                    gv[j * ncols + c].to_bits(),
                    "{ty:?} padded tile row {j} col {c}"
                );
            }
        }
    }
}

#[test]
fn gemm_kernels_vs_generic_and_gemv() {
    assert_eq!(
        unsafe { ffi::oxe_sizeof_block_q8_Kx4() },
        4 * Q8K_BLOCK_BYTES
    );
    for (i, ty) in QType::ALL.into_iter().enumerate() {
        check_gemm(ty, 32, 512, 9, 100 + i as u64);
        check_gemm(ty, 16, 256, 4, 200 + i as u64);
    }
}

#[test]
fn quantize_mat4_matches_rows() {
    // the interleaved 4-row quantisers produce the same per-row values as from_float
    let mut rng = Rng::new(7);
    for at in [ActType::Q8K, ActType::Q8_0] {
        let k = 512;
        let x: Vec<f32> = (0..4 * k).map(|_| rng.f32() * 4.0 - 2.0).collect();
        let rb = at.bytes(k);
        let mut tile = vec![0u8; 4 * rb];
        unsafe { quantize_mat4_raw(at, x.as_ptr(), tile.as_mut_ptr(), k) };
        let mut rows = vec![0u8; 4 * rb];
        for r in 0..4 {
            quantize_act(at, &x[r * k..(r + 1) * k], &mut rows[r * rb..(r + 1) * rb]);
        }
        let rp: [*const u8; 4] = std::array::from_fn(|j| rows[j * rb..].as_ptr());
        let mut tile2 = vec![0u8; 4 * rb];
        unsafe { interleave_rows4_raw(at, &rp, tile2.as_mut_ptr(), k) };
        assert!(
            tile == tile2,
            "{at:?}: quantize_mat_4x8 differs from interleaved from_float rows"
        );
    }
}

// ------------------------------------------------------------------ M3-ATTN kernels

fn h16(v: f32) -> u16 {
    let mut h = [0u16];
    ops::fp32_to_fp16(&[v], &mut h);
    h[0]
}

fn padded_n_kv(pos: usize, n_ctx: usize) -> usize {
    n_ctx.min(256usize.max((pos + 1).div_ceil(256) * 256))
}

/// The tiled K^T q / softmax-row / tiled V^T p path equals `oxe_attn_head_f16` bit for bit
/// (scores, f16 probabilities and the output) for every position class: below / at / across
/// 4-, 32- and 256-boundaries, at the end of the context.
#[test]
fn attn_tiled_matches_attn_head() {
    let (hd, n_ctx, nh) = (256usize, 2048usize, 8usize);
    let mut rng = Rng::new(77);
    let mut sym = |s: f32| (rng.f32() * 2.0 - 1.0) * s;
    let k: Vec<u16> = (0..n_ctx * hd).map(|_| h16(sym(2.0))).collect();
    let vt: Vec<u16> = (0..hd * n_ctx).map(|_| h16(sym(1.5))).collect();
    let q: Vec<f32> = (0..nh * hd).map(|_| sym(1.0)).collect();
    let scale = 1.0 / (hd as f32).sqrt();
    let mut q16 = vec![0u16; nh * hd];
    ops::fp32_to_fp16(&q, &mut q16);
    for &pos in &[
        0usize, 1, 2, 3, 4, 30, 31, 32, 33, 254, 255, 256, 257, 300, 511, 1000, 1023, 1500, 2046,
        2047,
    ] {
        let n_kv = padded_n_kv(pos, n_ctx);
        let n32 = (pos + 1).div_ceil(32) * 32;
        // reference: one head at a time over the padded n_kv
        let mut ref_out = vec![0f32; nh * hd];
        let mut ref_p16 = vec![0u16; nh * n_ctx];
        for h in 0..nh {
            let (mut tq, mut kq, mut mask, mut wp) = (
                vec![0u16; hd],
                vec![0f32; n_ctx],
                vec![0f32; n_ctx],
                vec![0f32; n_ctx],
            );
            unsafe {
                ffi::oxe_attn_head_f16(
                    q[h * hd..].as_ptr(),
                    k.as_ptr(),
                    hd as i64,
                    k[pos * hd..].as_ptr(),
                    vt.as_ptr(),
                    n_ctx as i64,
                    n_kv as i32,
                    pos as i32,
                    hd as i32,
                    scale,
                    tq.as_mut_ptr(),
                    kq.as_mut_ptr(),
                    mask.as_mut_ptr(),
                    wp.as_mut_ptr(),
                    ref_p16[h * n_ctx..].as_mut_ptr(),
                    ref_out[h * hd..].as_mut_ptr(),
                    0,
                    0.,
                );
            }
        }
        // tiled: scores of rows 0..=pos x 8 heads, one softmax row per head, then V^T rows x 8 heads
        let mut kq = vec![0f32; nh * n_ctx];
        let mut p16 = vec![0xFFFFu16; nh * n_ctx];
        let mut out = vec![0f32; nh * hd];
        let (mut wp, mut dp) = (vec![0f32; n_ctx], vec![0f32; n_ctx]);
        let nf = vec![n_kv as i32; nh];
        unsafe {
            ffi::oxe_dot_f16_tile(
                hd as i32,
                k.as_ptr(),
                hd as i64,
                (pos + 1) as i32,
                q16.as_ptr(),
                hd as i64,
                nh as i32,
                kq.as_mut_ptr(),
                1,
                n_ctx as i64,
                std::ptr::null(),
            );
            for h in 0..nh {
                ffi::oxe_attn_softmax_row_f16(
                    kq[h * n_ctx..].as_ptr(),
                    pos as i32,
                    n_kv as i32,
                    scale,
                    wp.as_mut_ptr(),
                    dp.as_mut_ptr(),
                    p16[h * n_ctx..].as_mut_ptr(),
                    n_kv as i32,
                );
            }
            ffi::oxe_dot_f16_tile(
                n32 as i32,
                vt.as_ptr(),
                n_ctx as i64,
                hd as i32,
                p16.as_ptr(),
                n_ctx as i64,
                nh as i32,
                out.as_mut_ptr(),
                1,
                hd as i64,
                nf.as_ptr(),
            );
        }
        for h in 0..nh {
            assert_eq!(
                &p16[h * n_ctx..h * n_ctx + n_kv],
                &ref_p16[h * n_ctx..h * n_ctx + n_kv],
                "p16 pos {pos} head {h}"
            );
        }
        let a: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
        let b: Vec<u32> = ref_out.iter().map(|v| v.to_bits()).collect();
        assert_eq!(a, b, "attention output at pos {pos}");
    }
}

/// Element-wise: every tile shape (1-4 rows x 1-70 columns, multi-block n) equals ggml_vec_dot_f16.
#[test]
fn dot_f16_tile_matches_vec_dot() {
    let mut rng = Rng::new(5);
    for &(n, nx, ny) in &[
        (32usize, 1usize, 1usize),
        (256, 4, 8),
        (288, 3, 5),
        (544, 7, 70),
        (1024, 9, 3),
        (40, 2, 3),
    ] {
        let x: Vec<u16> = (0..n * nx).map(|_| h16(rng.f32() * 4.0 - 2.0)).collect();
        let y: Vec<u16> = (0..n * ny).map(|_| h16(rng.f32() * 4.0 - 2.0)).collect();
        let mut out = vec![0f32; nx * ny];
        unsafe {
            ffi::oxe_dot_f16_tile(
                n as i32,
                x.as_ptr(),
                n as i64,
                nx as i32,
                y.as_ptr(),
                n as i64,
                ny as i32,
                out.as_mut_ptr(),
                ny as i64,
                1,
                std::ptr::null(),
            )
        };
        for r in 0..nx {
            for c in 0..ny {
                let e = unsafe {
                    ffi::oxe_vec_dot_f16(n as i32, x[r * n..].as_ptr(), y[c * n..].as_ptr())
                };
                assert_eq!(out[r * ny + c].to_bits(), e.to_bits(), "n {n} r {r} c {c}");
            }
        }
    }
}

/// Tail rule: stopping at n < n_full (y = +0 beyond n) equals the full-length dot, including
/// accumulator lanes that hold -0 at step n (tiny negative products rounding to -0) followed by
/// positive, zero or negative x in the tail.
#[test]
fn dot_f16_tile_tail_rule() {
    let (n, n_full) = (64usize, 256usize);
    let tiny = 0x0001u16; // smallest f16 subnormal, 2^-24
    for (case, tail_x) in [h16(0.5), 0u16, h16(-0.75), 0x8000u16]
        .into_iter()
        .enumerate()
    {
        let mut x = vec![h16(-0.3); n_full];
        for v in x[n..].iter_mut() {
            *v = tail_x;
        }
        // column 0: every product rounds to -0 (all lanes -0); column 1: mixed lanes;
        // column 2: ordinary values
        let mut y = vec![0u16; 3 * n_full];
        for i in 0..n {
            y[i] = tiny;
            y[n_full + i] = if i % 3 == 0 { tiny } else { h16(0.25) };
            y[2 * n_full + i] = h16(0.125 * (i as f32 % 7.0) - 0.3);
        }
        x[5] = h16(0.0);
        let mut out = vec![0f32; 3];
        let nf = [n_full as i32; 3];
        unsafe {
            ffi::oxe_dot_f16_tile(
                n as i32,
                x.as_ptr(),
                0,
                1,
                y.as_ptr(),
                n_full as i64,
                3,
                out.as_mut_ptr(),
                0,
                1,
                nf.as_ptr(),
            )
        };
        for c in 0..3 {
            let e = unsafe {
                ffi::oxe_vec_dot_f16(n_full as i32, x.as_ptr(), y[c * n_full..].as_ptr())
            };
            assert_eq!(
                out[c].to_bits(),
                e.to_bits(),
                "case {case} column {c}: {} vs {}",
                out[c],
                e
            );
        }
        // moe-prefill: the position-blocked kernel follows the same tail rule
        let mut out_pb = vec![0f32; 3];
        let mut st = vec![0u128; 3 * 4];
        unsafe {
            ffi::oxe_dot_f16_tile_pb(
                n as i32,
                x.as_ptr(),
                0,
                1,
                y.as_ptr(),
                n_full as i64,
                3,
                out_pb.as_mut_ptr(),
                0,
                1,
                nf.as_ptr(),
                32,
                st.as_mut_ptr() as *mut u8,
            )
        };
        for c in 0..3 {
            assert_eq!(
                out_pb[c].to_bits(),
                out[c].to_bits(),
                "pb case {case} column {c}"
            );
        }
        if case == 0 {
            // the check matters: without the tail the all -0 column would come out as -0.0
            let mut o2 = [0f32; 1];
            unsafe {
                ffi::oxe_dot_f16_tile(
                    n as i32,
                    x.as_ptr(),
                    0,
                    1,
                    y.as_ptr(),
                    0,
                    1,
                    o2.as_mut_ptr(),
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            assert_eq!(o2[0].to_bits(), 0x8000_0000);
            assert_eq!(out[0].to_bits(), 0);
        }
    }
}

// ---------------------------------------------------------------- moe-prefill tile kernels

/// Activation rows for the tile tests: random rows plus the extremes (all +max, all -max, zero,
/// alternating) so the bsum high/low byte split sees +4064, -4064 and 0.
fn tile_x(nact: usize, k: usize, rng: &mut Rng) -> Vec<f32> {
    let mut x: Vec<f32> = (0..nact * k).map(|_| rng.f32() * 2.0 - 1.0).collect();
    for r in 0..nact {
        let row = &mut x[r * k..(r + 1) * k];
        match r % 7 {
            1 => row.fill(1.0),
            2 => row.fill(-1.0),
            3 => row.fill(0.0),
            4 => row
                .iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = if (i / 32) % 2 == 0 { -1.0 } else { 1.0 }),
            _ => {}
        }
    }
    x
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
fn m2_softmax_row_matches_masked_reference() {
    if !sched::is_linux_m2() {
        return;
    }
    for len in [1usize, 2, 3, 4, 5, 15, 16, 31, 64, 257, 4095, 4096] {
        for pos in len.saturating_sub(5)..len {
            // Poison masked scores to catch any dependence on future positions.
            let mut scores = vec![f32::NAN; len];
            for (i, x) in scores[..=pos].iter_mut().enumerate() {
                *x = ((i * 71 % 245) as f32 - 124.0) * 0.75;
            }
            for out in [len, len.next_multiple_of(16), pos + 1] {
                let mut want = vec![0xffffu16; out + 1];
                let mut got = want.clone();
                for (func, dest) in [
                    (
                        ffi::oxe_attn_softmax_row_f16
                            as unsafe extern "C" fn(_, _, _, _, _, _, _, _),
                        &mut want,
                    ),
                    (ffi::oxe_m2_softmax_row_f16, &mut got),
                ] {
                    let mut w = vec![0f32; len];
                    let mut d = vec![0f32; len];
                    // SAFETY: Both scratch rows cover len and the output holds out elements.
                    unsafe {
                        func(
                            scores.as_ptr(),
                            pos as i32,
                            len as i32,
                            0.088388346,
                            w.as_mut_ptr(),
                            d.as_mut_ptr(),
                            dest.as_mut_ptr(),
                            out as i32,
                        );
                    }
                }
                assert_eq!(got, want, "len={len} pos={pos} out={out}");
                assert_eq!(got[out], 0xffff);
            }
        }
    }
}

/// The multi-token tile GEMM must equal the vendored reference GEMM bit for bit, for token
/// counts and row counts that cross the kernel's token block / row chunk and leave an odd
/// 4-token group.
#[test]
fn pf_tile_dense_bitwise() {
    for ty in [QType::Q4K, QType::Q5K, QType::Q6K] {
        assert!(gemm_tile_has(ty), "{ty:?}: no tile kernel in this build");
        let mut seed = 7000u64;
        for &(ncols, k, nact) in &[
            (8usize, 256usize, 4usize),
            (8, 256, 8),
            (16, 512, 12),
            (72, 512, 68),
            (136, 2048, 132),
            (64, 1024, 64),
            (64, 2048, 256),
            (72, 3072, 260),
            (16, 10_752, 264),
            (200, 768, 60),
        ] {
            seed += 1;
            let mut rng = Rng::new(seed);
            let mut rows = random_rows(ty, ncols, k, &mut rng);
            // extreme sub-block scales / mins and quants in the first rows
            let rbw = ty.row_bytes(k);
            // (keep the f16 d fields: Q4_K bytes 0..4, Q5_K bytes 0..4, Q6_K bytes 208..210)
            let (lo, hi) = match ty {
                QType::Q6K => (0, 208),
                QType::Q5K => (4, 176),
                _ => (4, 144),
            };
            rows[lo..hi].fill(0xff);
            if ncols > 8 {
                rows[rbw + lo..rbw + hi].fill(0x00);
            }
            let mut packed = vec![0u8; rows.len()];
            repack(ty, &rows, &mut packed, ncols, k);
            let x = tile_x(nact, k, &mut rng);
            let act = mat_act(ty.act(), &x, nact, k);
            let bs = ncols + 3; // a stride larger than the row
            let mut want = vec![f32::NAN; nact * bs];
            let mut got = vec![f32::NAN; nact * bs];
            unsafe {
                gemm_raw(
                    ty,
                    k,
                    want.as_mut_ptr(),
                    bs,
                    packed.as_ptr(),
                    act.as_ptr(),
                    nact,
                    ncols,
                );
                gemm_tile_raw(
                    ty,
                    k,
                    got.as_mut_ptr(),
                    bs,
                    packed.as_ptr(),
                    act.as_ptr(),
                    nact,
                    ncols,
                );
            }
            let mut nonzero = 0;
            for t in 0..nact {
                for c in 0..ncols {
                    let (a, b) = (want[t * bs + c], got[t * bs + c]);
                    assert!(
                        a.is_finite(),
                        "{ty:?} reference not finite at token {t} col {c}"
                    );
                    assert_eq!(a.to_bits(), b.to_bits(), "{ty:?} tile != gemm: shape ({ncols}, {k}, {nact}) token {t} col {c}: {a} {b}");
                    nonzero += (a != 0.0) as usize;
                }
                for c in ncols..bs {
                    assert!(
                        got[t * bs + c].is_nan(),
                        "{ty:?} tile wrote past the row at token {t}"
                    );
                }
            }
            assert!(nonzero > nact * ncols / 2);
        }
    }
}

/// Model-free kernel timing (DEV windows only; not authoritative):
/// `taskset -c 4 cargo test --release -p kernels-sys -- --ignored kbench --nocapture`.
/// Prints GMAC/s of one thread for the reference kernels and the tiles on prefill shapes.
#[test]
#[ignore]
fn kbench() {
    use std::time::Instant;
    let best = |f: &mut dyn FnMut()| -> f64 {
        f();
        let mut b = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            f();
            b = b.min(t.elapsed().as_secs_f64());
        }
        b
    };
    println!(
        "{:<34} {:>6} {:>5} {:>5} {:>9} {:>9}",
        "kernel", "k", "rows", "toks", "ms", "GMAC/s"
    );
    // dense shapes: one 64-row unit (prefill.rs CU) x a 256-token ubatch, and a 512-row slab
    for ty in QType::ALL {
        for &(ncols, k, nact) in &[
            (64usize, 2048usize, 256usize),
            (512, 2048, 256),
            (64, 4096, 256),
            (512, 2048, 64),
        ] {
            let mut rng = Rng::new(1);
            let rows = random_rows(ty, ncols, k, &mut rng);
            let mut packed = vec![0u8; rows.len()];
            repack(ty, &rows, &mut packed, ncols, k);
            let x: Vec<f32> = (0..nact * k).map(|_| rng.f32() * 2.0 - 1.0).collect();
            let act = mat_act(ty.act(), &x, nact, k);
            let mut out = vec![0f32; nact * ncols];
            let mac = (ncols * k * nact) as f64;
            let reps = (2.0e9 / mac).ceil() as usize; // ~2 GMAC per timed sample
            let t = best(&mut || unsafe {
                for _ in 0..reps {
                    gemm_raw(
                        ty,
                        k,
                        out.as_mut_ptr(),
                        ncols,
                        packed.as_ptr(),
                        act.as_ptr(),
                        nact,
                        ncols,
                    )
                }
            }) / reps as f64;
            println!(
                "{:<34} {:>6} {:>5} {:>5} {:>9.3} {:>9.1}",
                format!("gemm {}", ty.name()),
                k,
                ncols,
                nact,
                t * 1e3,
                mac / t / 1e9
            );
            if gemm_tile_has(ty) {
                let mut out2 = vec![0f32; nact * ncols];
                let t2 = best(&mut || unsafe {
                    for _ in 0..reps {
                        gemm_tile_raw(
                            ty,
                            k,
                            out2.as_mut_ptr(),
                            ncols,
                            packed.as_ptr(),
                            act.as_ptr(),
                            nact,
                            ncols,
                        )
                    }
                }) / reps as f64;
                assert!(out
                    .iter()
                    .zip(&out2)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                println!(
                    "{:<34} {:>6} {:>5} {:>5} {:>9.3} {:>9.1}  x{:.2}",
                    format!("tile {}", ty.name()),
                    k,
                    ncols,
                    nact,
                    t2 * 1e3,
                    mac / t2 / 1e9,
                    t / t2
                );
            }
        }
    }
    // MUL_MAT_ID shapes: one expert (gate/up: k 2048 x 512 rows; down: k 512 x 2048 rows), `cnt`
    // routed rows in 4-row tiles incl. the interleave (prefill.rs mmid_unit), and the GEMV
    for ty in QType::ALL {
        for &(ncols, k) in &[(512usize, 2048usize), (2048, 512)] {
            let mut rng = Rng::new(2);
            let rows = random_rows(ty, ncols, k, &mut rng);
            let mut packed = vec![0u8; rows.len()];
            repack(ty, &rows, &mut packed, ncols, k);
            let at = ty.act();
            let rb = at.bytes(k);
            let cnt = 8usize;
            let mut rowq = vec![0u8; cnt * rb];
            for r in 0..cnt {
                let x: Vec<f32> = (0..k).map(|_| rng.f32() * 2.0 - 1.0).collect();
                quantize_act(at, &x, &mut rowq[r * rb..(r + 1) * rb]);
            }
            let mut tile = vec![0u8; 4 * rb];
            let mut out = vec![0f32; cnt * ncols];
            let mac = (ncols * k * cnt) as f64;
            let reps = (5.0e8 / mac).ceil() as usize;
            let t = best(&mut || unsafe {
                for _ in 0..reps {
                    for g in (0..cnt).step_by(4) {
                        let rp: [*const u8; 4] =
                            std::array::from_fn(|j| rowq[(g + j) * rb..].as_ptr());
                        interleave_rows4_raw(at, &rp, tile.as_mut_ptr(), k);
                        let mut cc = 0;
                        while cc < ncols {
                            let nc = 256.min(ncols - cc);
                            gemm_mmid_raw(
                                ty,
                                k,
                                out.as_mut_ptr().add(g * ncols + cc),
                                ncols,
                                packed.as_ptr().add(ty.group_offset(cc, k)),
                                tile.as_ptr(),
                                4,
                                nc,
                            );
                            cc += nc;
                        }
                    }
                }
            }) / reps as f64;
            println!(
                "{:<34} {:>6} {:>5} {:>5} {:>9.3} {:>9.1}",
                format!("mmid 4-row tiles {}", ty.name()),
                k,
                ncols,
                cnt,
                t * 1e3,
                mac / t / 1e9
            );
            let tv = best(&mut || unsafe {
                for _ in 0..reps {
                    for r in 0..cnt {
                        gemv_raw(
                            ty,
                            k,
                            out.as_mut_ptr().add(r * ncols),
                            packed.as_ptr(),
                            rowq.as_ptr().add(r * rb),
                            ncols,
                        );
                    }
                }
            }) / reps as f64;
            println!(
                "{:<34} {:>6} {:>5} {:>5} {:>9.3} {:>9.1}",
                format!("gemv {}", ty.name()),
                k,
                ncols,
                cnt,
                tv * 1e3,
                mac / tv / 1e9
            );
        }
    }
}

/// Model-free timing of the prefill attention tile on long-prefix shapes (DEV windows only):
/// `taskset -c 4 cargo test --release -p kernels-sys -- --ignored kbench_attn --nocapture`.
/// One (KV head, 4 tokens) unit = 32 query columns: scores K[P x 256] . q[32 x 256] and outputs
/// V^T[256 x P] . p[32 x P], with the scratch column stride of the engine (n_ctx) and a padded
/// stride (tests L1 set aliasing of the 32 column streams).
#[test]
#[ignore]
fn kbench_attn() {
    use std::time::Instant;
    let hd = 256usize;
    // KB_NCOL=64: 8 tokens per unit (PF_ATTN_TT8)
    let ncol = std::env::var("KB_NCOL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32usize);
    println!(
        "{:<44} {:>6} {:>7} {:>9} {:>9}",
        "kernel", "P", "n_ctx", "ms", "GFMA/s"
    );
    for &(p, n_ctx) in &[
        (2048usize, 16384usize),
        (8192, 16384),
        (8192, 8448),
        (14336, 16384),
        (14336, 32768),
    ] {
        let mut rng = Rng::new(3);
        let mut h = |n: usize| -> Vec<u16> {
            let x: Vec<f32> = (0..n).map(|_| rng.f32() * 0.5 - 0.25).collect();
            let mut y = vec![0u16; n];
            f32_to_f16(&x, &mut y);
            y
        };
        let kc = h(p * hd); // K rows [pos][256]
                            // KB_VPAD=32: V^T rows one cache line off the n_ctx stride (OXE_KV_VPAD)
        let vs = n_ctx
            + std::env::var("KB_VPAD")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0usize);
        let vt = h(hd * vs); // V^T rows [dim][vs]
        let q = h(ncol * hd);
        for &pad in &[0usize, 104] {
            let ys = n_ctx + pad;
            let pr = h(ncol * ys);
            let mut kq = vec![0f32; ncol * ys];
            let mut out = vec![0f32; hd * ncol];
            let mut best = [f64::MAX; 2];
            for _ in 0..4 {
                let t = Instant::now();
                unsafe {
                    ffi::oxe_dot_f16_tile(
                        hd as c_int,
                        kc.as_ptr(),
                        hd as i64,
                        p as c_int,
                        q.as_ptr(),
                        hd as i64,
                        ncol as c_int,
                        kq.as_mut_ptr(),
                        1,
                        ys as i64,
                        std::ptr::null(),
                    )
                };
                best[0] = best[0].min(t.elapsed().as_secs_f64());
                let t = Instant::now();
                unsafe {
                    ffi::oxe_dot_f16_tile(
                        p as c_int,
                        vt.as_ptr(),
                        vs as i64,
                        hd as c_int,
                        pr.as_ptr(),
                        ys as i64,
                        ncol as c_int,
                        out.as_mut_ptr(),
                        ncol as i64,
                        1,
                        std::ptr::null(),
                    )
                };
                best[1] = best[1].min(t.elapsed().as_secs_f64());
            }
            let mut st = vec![0u128; hd * ncol * 4];
            let mut out2 = vec![0f32; hd * ncol];
            for &pb in &[256usize, 512, 1024, 2048] {
                let mut bt = f64::MAX;
                for _ in 0..4 {
                    let t = Instant::now();
                    unsafe {
                        ffi::oxe_dot_f16_tile_pb(
                            p as c_int,
                            vt.as_ptr(),
                            vs as i64,
                            hd as c_int,
                            pr.as_ptr(),
                            ys as i64,
                            ncol as c_int,
                            out2.as_mut_ptr(),
                            ncol as i64,
                            1,
                            std::ptr::null(),
                            pb as c_int,
                            st.as_mut_ptr() as *mut u8,
                        )
                    };
                    bt = bt.min(t.elapsed().as_secs_f64());
                }
                assert!(out
                    .iter()
                    .zip(&out2)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                println!(
                    "{:<44} {:>6} {:>7} {:>9.3} {:>9.2}",
                    format!("outputs V^T.p pb {pb} (stride n_ctx+{pad})"),
                    p,
                    n_ctx,
                    bt * 1e3,
                    (p * hd * ncol) as f64 / bt / 1e9
                );
            }
            let fma = (p * hd * ncol) as f64;
            println!(
                "{:<44} {:>6} {:>7} {:>9.3} {:>9.2}",
                format!("scores K.q (col stride n_ctx+{pad})"),
                p,
                n_ctx,
                best[0] * 1e3,
                fma / best[0] / 1e9
            );
            println!(
                "{:<44} {:>6} {:>7} {:>9.3} {:>9.2}",
                format!("outputs V^T.p (col stride n_ctx+{pad})"),
                p,
                n_ctx,
                best[1] * 1e3,
                fma / best[1] / 1e9
            );
        }
    }
}

/// The position-blocked f16 dot tile must equal oxe_dot_f16_tile bit for bit (random data, odd
/// row / column counts, several block sizes, with and without the tail rule).
#[test]
fn pf_dot_f16_tile_pb_bitwise() {
    let mut rng = Rng::new(77);
    for &(n, nx, ny, pb) in &[
        (32usize, 1usize, 1usize, 32usize),
        (96, 5, 7, 32),
        (1024, 9, 32, 256),
        (2048, 13, 33, 512),
        (1504, 6, 64, 1024),
        (512, 3, 2, 4096),
    ] {
        let n_full = n + 64;
        let (xs, ys) = (n_full + 8, n_full + 40);
        let mut gen = |len: usize| -> Vec<u16> {
            let x: Vec<f32> = (0..len).map(|_| rng.f32() * 2.0 - 1.0).collect();
            let mut y = vec![0u16; len];
            f32_to_f16(&x, &mut y);
            y
        };
        let x = gen(nx * xs);
        let mut y = gen(ny * ys);
        for c in 0..ny {
            y[c * ys + n..c * ys + n_full].fill(0); // +0 beyond n (masked probabilities)
            if c % 3 == 1 {
                y[c * ys..c * ys + n].fill(0x0001); // tiny: products round to +-0
            }
        }
        for tail in [false, true] {
            let nf: Vec<i32> = (0..ny)
                .map(|c| if c % 2 == 0 { n_full as i32 } else { n as i32 })
                .collect();
            let nfp = if tail { nf.as_ptr() } else { std::ptr::null() };
            let mut want = vec![f32::NAN; nx * ny];
            let mut got = vec![f32::NAN; nx * ny];
            let mut st = vec![0u128; nx * ny * 4];
            unsafe {
                ffi::oxe_dot_f16_tile(
                    n as i32,
                    x.as_ptr(),
                    xs as i64,
                    nx as i32,
                    y.as_ptr(),
                    ys as i64,
                    ny as i32,
                    want.as_mut_ptr(),
                    ny as i64,
                    1,
                    nfp,
                );
                ffi::oxe_dot_f16_tile_pb(
                    n as i32,
                    x.as_ptr(),
                    xs as i64,
                    nx as i32,
                    y.as_ptr(),
                    ys as i64,
                    ny as i32,
                    got.as_mut_ptr(),
                    ny as i64,
                    1,
                    nfp,
                    pb as i32,
                    st.as_mut_ptr() as *mut u8,
                );
            }
            for i in 0..nx * ny {
                assert_eq!(
                    want[i].to_bits(),
                    got[i].to_bits(),
                    "shape ({n}, {nx}, {ny}, pb {pb}) tail {tail} element {i}: {} {}",
                    want[i],
                    got[i]
                );
            }
        }
    }
}

/// DEC-PB (v0.1.4): step [3] of the engine's tiled decode / verify attention (V^T . p, f16 V) through
/// `oxe_dot_f16_tile_pb` equals `oxe_dot_f16_tile` bit for bit at the decode shapes: head_dim 256,
/// 16 query heads / 2 KV heads (8 columns per lane and KV head), 1 and 2 lanes (plus 4 and 8 =
/// 64 columns, the pb kernel's limit), V^T rows at n_ctx + 32 (OXE_KV_VPAD), probability columns at
/// the engine's stride (n_ctx, and n_ctx + 104), the engine's thread split (V^T rows over 1 / 3 / 8
/// threads in 32-row tiles), n32 = round_up(last + 1, 32), the per-column tail rule at padded n_kv,
/// kv_len at 32- / 256- / 4096-boundaries +-1, non-multiples and the end of the context, and
/// several block sizes. Data: random scores through the real softmax row, outlier data (score
/// spikes that underflow most probabilities to +0, outlier V channels up to +-2000), and tiny
/// probability columns over negative V (accumulators at -0: the tail rule's slow path).
#[expect(clippy::manual_is_multiple_of)]
fn dec_pb_case(n_ctx: usize, lens: &[usize], lanes: &[usize], pbs: &[usize], seed: u64) {
    let (hd, nkv, group) = (256usize, 2usize, 8usize);
    let vs = n_ctx + 32;
    let mut rng = Rng::new(seed);
    for mode in ["random", "outlier", "tiny"] {
        // V^T [kvh][hd][vs]
        let mut v = vec![0f32; nkv * hd * vs];
        for (i, x) in v.iter_mut().enumerate() {
            let d = (i / vs) % hd;
            let mut y = (rng.f32() * 2.0 - 1.0) * 1.5;
            if mode == "outlier" && d % 16 == 5 {
                y *= 300.0;
            }
            if mode == "outlier" && rng.next_u64() % 4096 == 0 {
                y = if rng.f32() < 0.5 { -2000.0 } else { 2000.0 };
            }
            if mode == "tiny" && d % 2 == 0 {
                y = -y.abs() - 0.25; // negative: tiny products round to -0
            }
            *x = y;
        }
        let mut vt = vec![0u16; v.len()];
        f32_to_f16(&v, &mut vt);
        drop(v);
        for &nl in lanes {
            let ncol = nl * group;
            for &kv_len in lens {
                if kv_len > n_ctx || kv_len < nl {
                    continue;
                }
                let last = kv_len - 1;
                let pos0 = last + 1 - nl;
                let n32 = (last + 1).div_ceil(32) * 32;
                for &pad in &[0usize, 104] {
                    let acs = n_ctx + pad;
                    // probabilities [kvh][lane][g] columns at stride acs, from the real softmax row
                    let mut p16 = vec![0u16; nkv * ncol * acs];
                    let (mut kq, mut wp, mut dp) =
                        (vec![0f32; n_ctx], vec![0f32; n_ctx], vec![0f32; n_ctx]);
                    for c in 0..nkv * ncol {
                        let pos = pos0 + (c % ncol) / group;
                        for (i, x) in kq.iter_mut().enumerate().take(pos + 1) {
                            *x = (rng.f32() * 2.0 - 1.0) * 6.0;
                            if mode == "outlier" && (i * 7 + c) % 997 == 0 {
                                *x += 400.0 + 200.0 * rng.f32(); // spikes (x 1/16 scale = 25..37): the rest underflow to +0
                            }
                        }
                        let n_kv = padded_n_kv(pos, n_ctx);
                        unsafe {
                            ffi::oxe_attn_softmax_row_f16(
                                kq.as_ptr(),
                                pos as i32,
                                n_kv as i32,
                                1.0 / 16.0,
                                wp.as_mut_ptr(),
                                dp.as_mut_ptr(),
                                p16[c * acs..].as_mut_ptr(),
                                n32 as i32,
                            );
                        }
                        if mode == "tiny" && c % 3 == 1 {
                            p16[c * acs..c * acs + pos + 1].fill(0x0001); // smallest subnormal
                        }
                    }
                    let nf: Vec<i32> = (0..ncol)
                        .map(|c| padded_n_kv(pos0 + c / group, n_ctx) as i32)
                        .collect();
                    // the engine's split: V^T rows (kvh, dim) over nth threads, 32-row tiles
                    let run = |pb: usize, nth: usize| -> Vec<u32> {
                        let mut o = vec![0u32; nkv * ncol * hd]; // [kvh][col][dim]
                        let mut tmp = vec![0f32; 32 * ncol];
                        let mut st = vec![0u128; 32 * ncol * 4];
                        for tid in 0..nth {
                            let my = nkv * hd * tid / nth..nkv * hd * (tid + 1) / nth;
                            for kvh in 0..nkv {
                                let a = my.start.max(kvh * hd).min((kvh + 1) * hd) - kvh * hd;
                                let b = my.end.max(kvh * hd).min((kvh + 1) * hd) - kvh * hd;
                                let mut r = a;
                                while r < b {
                                    let re = (r + 32).min(b);
                                    tmp.fill(f32::NAN);
                                    let (x, y) = (
                                        vt[(kvh * hd + r) * vs..].as_ptr(),
                                        p16[kvh * ncol * acs..].as_ptr(),
                                    );
                                    unsafe {
                                        if pb == 0 {
                                            ffi::oxe_dot_f16_tile(
                                                n32 as i32,
                                                x,
                                                vs as i64,
                                                (re - r) as i32,
                                                y,
                                                acs as i64,
                                                ncol as i32,
                                                tmp.as_mut_ptr(),
                                                ncol as i64,
                                                1,
                                                nf.as_ptr(),
                                            );
                                        } else {
                                            ffi::oxe_dot_f16_tile_pb(
                                                n32 as i32,
                                                x,
                                                vs as i64,
                                                (re - r) as i32,
                                                y,
                                                acs as i64,
                                                ncol as i32,
                                                tmp.as_mut_ptr(),
                                                ncol as i64,
                                                1,
                                                nf.as_ptr(),
                                                pb as i32,
                                                st.as_mut_ptr() as *mut u8,
                                            );
                                        }
                                    }
                                    for dd in r..re {
                                        for col in 0..ncol {
                                            o[(kvh * ncol + col) * hd + dd] =
                                                tmp[(dd - r) * ncol + col].to_bits();
                                        }
                                    }
                                    r = re;
                                }
                            }
                        }
                        o
                    };
                    let want = run(0, 8);
                    for nth in [1usize, 3, 8] {
                        for &pb in pbs {
                            let got = run(pb, nth);
                            if let Some(i) = (0..want.len()).find(|&i| want[i] != got[i]) {
                                panic!(
                                    "DEC-PB {mode}: n_ctx {n_ctx} kv_len {kv_len} lanes {nl} pad {pad} threads {nth} pb {pb}: element {i} (kvh {}, col {}, dim {}) legacy {:#010x} pb {:#010x}",
                                    i / (ncol * hd),
                                    (i / hd) % ncol,
                                    i % hd,
                                    want[i],
                                    got[i]
                                );
                            }
                        }
                    }
                    if mode != "random" {
                        assert!(
                            want.iter().all(|&b| f32::from_bits(b).is_finite()),
                            "{mode}: non-finite reference output"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dec_pb_bitwise_decode_shapes() {
    let lens = [
        1usize, 2, 3, 31, 32, 33, 63, 64, 65, 255, 256, 257, 511, 512, 513, 1000, 1337, 2049, 4095,
        4096, 4097, 6000, 8191, 8192,
    ];
    dec_pb_case(
        8192,
        &lens,
        &[1, 2],
        &[32, 256, 512, 1024, 4096],
        0xdec_0001,
    );
    // 64 columns (8 lanes): the pb kernel's column limit
    dec_pb_case(8192, &[33, 257, 4097, 8192], &[4, 8], &[256], 0xdec_0002);
}

/// DEC-PB at the gate depths (16K / 32K / 48K / 64K tile boundaries +-1, the end of a 64K
/// context), plain and verify, the default block and its neighbours.
#[test]
fn dec_pb_bitwise_long_context() {
    let lens = [16383usize, 16384, 16385, 32769, 49152, 49153, 65535, 65536];
    dec_pb_case(65536, &lens, &[1, 2], &[256, 512], 0xdec_0003);
}

/// Routed-expert tiles: every (row, column) must equal the GEMV of that row bit for bit (which
/// is what gemm_mmid produces, see check_gemm), for 1..19 rows (pair tiles of 1-4 pairs, odd
/// counts) and column counts that cross the 64-row decode chunk.
#[test]
fn pf_tile_mmid_bitwise() {
    assert_eq!(unsafe { ffi::oxe_pf_xblk_bytes() }, PF_XBLK_BYTES);
    for ty in [QType::Q3K, QType::Q4K, QType::Q5K, QType::Q6K] {
        assert!(mmid_tile_has(ty));
        let mut seed = 9000u64;
        for &(ncols, k) in &[(8usize, 256usize), (72, 512), (136, 2048), (64, 768)] {
            seed += 1;
            let mut rng = Rng::new(seed);
            let mut rows = random_rows(ty, ncols, k, &mut rng);
            let rbw = ty.row_bytes(k);
            let bb = ty.block_bytes();
            // extreme scales / quants in row 0's first block, zeros in row 1's (keep the f16 d fields)
            let (lo, hi) = match ty {
                QType::Q3K => (0, 108),
                QType::Q6K => (0, 208),
                _ => (4, bb),
            };
            rows[lo..hi].fill(0xff);
            rows[rbw + lo..rbw + hi].fill(0x00);
            let mut packed = vec![0u8; rows.len()];
            repack(ty, &rows, &mut packed, ncols, k);
            let at = ty.act();
            let rb = at.bytes(k);
            let nmax = 19usize;
            let x = tile_x(nmax, k, &mut rng);
            let mut rowq = vec![0u8; nmax * rb];
            let mut gv = vec![0f32; nmax * ncols];
            for r in 0..nmax {
                quantize_act(at, &x[r * k..(r + 1) * k], &mut rowq[r * rb..(r + 1) * rb]);
                gemv(
                    ty,
                    k,
                    &mut gv[r * ncols..(r + 1) * ncols],
                    &packed,
                    &rowq[r * rb..(r + 1) * rb],
                );
            }
            for cnt in 1..=nmax {
                // rows in a scrambled order, as an expert's routed list
                let list: Vec<usize> = (0..cnt).map(|j| (j * 7 + 3) % nmax).collect();
                let rp: Vec<*const u8> = list.iter().map(|&r| rowq[r * rb..].as_ptr()).collect();
                let mut xq = vec![0u32; cnt.div_ceil(2) * (k / QK_K) * PF_XBLK_BYTES / 4];
                let mut out = vec![f32::NAN; cnt * (ncols + 1)];
                let orow: Vec<*mut f32> = (0..cnt)
                    .map(|j| out[j * (ncols + 1)..].as_mut_ptr())
                    .collect();
                unsafe {
                    mmid_tile_pack_raw(&rp, k, xq.as_mut_ptr() as *mut u8);
                    assert!(mmid_tile_raw(
                        ty,
                        k,
                        &orow,
                        packed.as_ptr(),
                        xq.as_ptr() as *const u8,
                        ncols
                    ));
                }
                for (j, &r) in list.iter().enumerate() {
                    for c in 0..ncols {
                        let (a, b) = (gv[r * ncols + c], out[j * (ncols + 1) + c]);
                        assert!(a.is_finite());
                        assert_eq!(a.to_bits(), b.to_bits(), "{ty:?} tile != gemv: ({ncols}, {k}) cnt {cnt} row {j} col {c}: {a} {b}");
                    }
                    assert!(
                        out[j * (ncols + 1) + ncols].is_nan(),
                        "{ty:?} wrote past row {j}"
                    );
                }
            }
        }
    }
}

/// Model-free timing of the routed-expert tiles against the 4-row gemm_mmid tiles (+ interleave)
/// for `cnt` routed rows of one expert (DEV windows only):
/// `taskset -c 4 cargo test --release -p kernels-sys -- --ignored kbench_mmid --nocapture`.
#[test]
#[ignore]
fn kbench_mmid() {
    use std::time::Instant;
    println!("{:<10} {:>6} {:>5} {:>4} {:>12} {:>12} {:>7}   (GMAC/s of the REAL rows; pack / interleave included)", "type", "k", "rows", "cnt", "mmid 4-row", "pair tiles", "x");
    for ty in [QType::Q3K, QType::Q4K, QType::Q5K, QType::Q6K] {
        for &(ncols, k) in &[(512usize, 2048usize), (2048, 512)] {
            let mut rng = Rng::new(4);
            let rows = random_rows(ty, ncols, k, &mut rng);
            let mut packed = vec![0u8; rows.len()];
            repack(ty, &rows, &mut packed, ncols, k);
            let at = ty.act();
            let rb = at.bytes(k);
            let nmax = 64usize;
            let mut rowq = vec![0u8; nmax * rb];
            for r in 0..nmax {
                let x: Vec<f32> = (0..k).map(|_| rng.f32() * 2.0 - 1.0).collect();
                quantize_act(at, &x, &mut rowq[r * rb..(r + 1) * rb]);
            }
            for &cnt in &[1usize, 2, 3, 4, 5, 6, 8, 12, 16, 32, 64] {
                let mut tile = vec![0u8; 4 * rb];
                let mut out = vec![0f32; cnt.div_ceil(4) * 4 * ncols];
                let mut out2 = vec![0f32; cnt * ncols];
                let mut xq = vec![0u32; cnt.div_ceil(2) * (k / QK_K) * PF_XBLK_BYTES / 4];
                let mac = (ncols * k * cnt) as f64;
                let reps = (3.0e8 / mac).ceil() as usize;
                let time = |f: &mut dyn FnMut()| -> f64 {
                    f();
                    let mut b = f64::MAX;
                    for _ in 0..5 {
                        let t = Instant::now();
                        for _ in 0..reps {
                            f();
                        }
                        b = b.min(t.elapsed().as_secs_f64() / reps as f64);
                    }
                    b
                };
                // today: 4-row tiles, the leftover padded with copies of the last row (prefill.rs mmid_unit)
                let t_ref = time(&mut || unsafe {
                    for g in (0..cnt).step_by(4) {
                        let rp: [*const u8; 4] =
                            std::array::from_fn(|j| rowq[(g + j).min(cnt - 1) * rb..].as_ptr());
                        interleave_rows4_raw(at, &rp, tile.as_mut_ptr(), k);
                        let mut cc = 0;
                        while cc < ncols {
                            let nc = 256.min(ncols - cc);
                            gemm_mmid_raw(
                                ty,
                                k,
                                out.as_mut_ptr().add(g * ncols + cc),
                                ncols,
                                packed.as_ptr().add(ty.group_offset(cc, k)),
                                tile.as_ptr(),
                                4,
                                nc,
                            );
                            cc += nc;
                        }
                    }
                });
                let rp: Vec<*const u8> = (0..cnt).map(|r| rowq[r * rb..].as_ptr()).collect();
                let orow: Vec<*mut f32> =
                    (0..cnt).map(|j| out2[j * ncols..].as_mut_ptr()).collect();
                let t_new = time(&mut || unsafe {
                    mmid_tile_pack_raw(&rp, k, xq.as_mut_ptr() as *mut u8);
                    mmid_tile_raw(
                        ty,
                        k,
                        &orow,
                        packed.as_ptr(),
                        xq.as_ptr() as *const u8,
                        ncols,
                    );
                });
                assert!(out[..cnt * ncols]
                    .iter()
                    .zip(&out2)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                println!(
                    "{:<10} {:>6} {:>5} {:>4} {:>12.1} {:>12.1} {:>7.2}",
                    ty.name(),
                    k,
                    ncols,
                    cnt,
                    mac / t_ref / 1e9,
                    mac / t_new / 1e9,
                    t_ref / t_new
                );
            }
        }
    }
}

/// The fused 4-row gated-delta-net step must equal the reference step bit for bit: state, delta
/// and output over a sequence of steps (the state feeds back), several head sizes.
#[test]
fn pf_gdn_step_x4_bitwise() {
    for &sv in &[16usize, 32, 48, 128] {
        let mut rng = Rng::new(500 + sv as u64);
        let mut s1: Vec<f32> = (0..sv * sv).map(|_| rng.f32() * 0.2 - 0.1).collect();
        let mut s2 = s1.clone();
        for step in 0..40 {
            let q: Vec<f32> = (0..sv)
                .map(|_| (rng.f32() * 2.0 - 1.0) / (sv as f32).sqrt())
                .collect();
            let k: Vec<f32> = (0..sv)
                .map(|_| (rng.f32() * 2.0 - 1.0) / (sv as f32).sqrt())
                .collect();
            let v: Vec<f32> = (0..sv).map(|_| rng.f32() * 4.0 - 2.0).collect();
            let g = -rng.f32() * 0.7;
            let beta = rng.f32();
            let (mut d1, mut d2) = (vec![0f32; sv], vec![0f32; sv]);
            let (mut a1, mut a2) = (vec![0f32; sv], vec![0f32; sv]);
            unsafe {
                ffi::oxe_gated_delta_net_step_f32(
                    s1.as_mut_ptr(),
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    g,
                    beta,
                    sv as i64,
                    d1.as_mut_ptr(),
                    a1.as_mut_ptr(),
                );
                ffi::oxe_gated_delta_net_step_f32_x4(
                    s2.as_mut_ptr(),
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    g,
                    beta,
                    sv as i64,
                    d2.as_mut_ptr(),
                    a2.as_mut_ptr(),
                );
            }
            let same =
                |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same(&a1, &a2), "S_v {sv} step {step}: output differs");
            assert!(same(&d1, &d2), "S_v {sv} step {step}: delta differs");
            assert!(same(&s1, &s2), "S_v {sv} step {step}: state differs");
            assert!(a1.iter().all(|x| x.is_finite()) && a1.iter().any(|&x| x != 0.0));
        }
    }
}

/// Model-free timing of the delta-net step (128 x 128 state in L1, DEV windows only):
/// `taskset -c 4 cargo test --release -p kernels-sys -- --ignored kbench_gdn --nocapture`.
#[test]
#[ignore]
fn kbench_gdn() {
    use std::time::Instant;
    let sv = 128usize;
    let mut rng = Rng::new(9);
    let q: Vec<f32> = (0..sv).map(|_| (rng.f32() * 2.0 - 1.0) / 11.3).collect();
    let k: Vec<f32> = (0..sv).map(|_| (rng.f32() * 2.0 - 1.0) / 11.3).collect();
    let v: Vec<f32> = (0..sv).map(|_| rng.f32() * 2.0 - 1.0).collect();
    let (mut d, mut a) = (vec![0f32; sv], vec![0f32; sv]);
    for x4 in [false, true] {
        let mut s: Vec<f32> = (0..sv * sv).map(|_| rng.f32() * 0.2 - 0.1).collect();
        let mut best = f64::MAX;
        for _ in 0..7 {
            let t = Instant::now();
            for _ in 0..2000 {
                unsafe {
                    if x4 {
                        ffi::oxe_gated_delta_net_step_f32_x4(
                            s.as_mut_ptr(),
                            q.as_ptr(),
                            k.as_ptr(),
                            v.as_ptr(),
                            -0.05,
                            0.5,
                            sv as i64,
                            d.as_mut_ptr(),
                            a.as_mut_ptr(),
                        );
                    } else {
                        ffi::oxe_gated_delta_net_step_f32(
                            s.as_mut_ptr(),
                            q.as_ptr(),
                            k.as_ptr(),
                            v.as_ptr(),
                            -0.05,
                            0.5,
                            sv as i64,
                            d.as_mut_ptr(),
                            a.as_mut_ptr(),
                        );
                    }
                }
            }
            best = best.min(t.elapsed().as_secs_f64() / 2000.0);
        }
        println!(
            "gdn step {:<10} {:>8.2} us per (token, head)",
            if x4 { "x4 fused" } else { "reference" },
            best * 1e6
        );
    }
}

/// Model-free timing of the two address-only fixes of the aliasing sweep at production shapes
/// (DEV windows only): `taskset -c 4 cargo test --release -p kernels-sys -- --ignored kbench_alias --nocapture`.
/// (a) the prefill V^T cache write of a thread's 22 tokens (512 rows of f16): token-outer vs
/// row-outer, row stride n_ctx vs n_ctx + 32; (b) the MoE weighted sum of prefill.rs step [7]
/// (8 expert rows + shared + residual -> x, n_embd 2048, 256 tokens) with the expert rows at a
/// stride of n_embd vs n_embd + 16 floats.
#[test]
#[ignore]
fn kbench_alias() {
    use std::time::Instant;
    let best = |f: &mut dyn FnMut()| -> f64 {
        f();
        let mut b = f64::MAX;
        for _ in 0..7 {
            let t = Instant::now();
            f();
            b = b.min(t.elapsed().as_secs_f64());
        }
        b
    };
    // (a) V write: 256 tokens of an ubatch, this thread owns 22 consecutive ones per layer; 10 layers
    let (kvw, ntok, layers) = (512usize, 22usize, 10usize);
    let vr: Vec<f32> = (0..ntok * kvw)
        .map(|i| (i % 97) as f32 * 0.01 - 0.4)
        .collect();
    for &n_ctx in &[16384usize, 32768] {
        for &pad in &[0usize, 32] {
            let vs = n_ctx + pad;
            let mut vc = vec![0u16; layers * kvw * vs];
            for row_outer in [false, true] {
                let t = best(&mut || {
                    for start in (4096..4096 + 2048).step_by(256) {
                        for l in 0..layers {
                            let base = l * kvw * vs;
                            let mut h = [0u16; 1];
                            if row_outer {
                                for r in 0..kvw {
                                    for i in 0..ntok {
                                        f32_to_f16(&[vr[i * kvw + r]], &mut h);
                                        vc[base + r * vs + start + i] = h[0];
                                    }
                                }
                            } else {
                                for i in 0..ntok {
                                    for r in 0..kvw {
                                        f32_to_f16(&[vr[i * kvw + r]], &mut h);
                                        vc[base + r * vs + start + i] = h[0];
                                    }
                                }
                            }
                        }
                    }
                });
                let per_tok = t / (8 * ntok) as f64;
                println!(
                    "V write   n_ctx {:>5} pad {:>2} {:<11} {:>8.2} us per token (10 layers)",
                    n_ctx,
                    pad,
                    if row_outer {
                        "row-outer"
                    } else {
                        "token-outer"
                    },
                    per_tok * 1e6
                );
            }
        }
    }
    // (b) weighted sum
    let (de, ku, n) = (2048usize, 8usize, 256usize);
    let w: Vec<f32> = (0..n * ku).map(|i| 0.05 + (i % 7) as f32 * 0.02).collect();
    for &pad in &[0usize, 16] {
        let ds = de + pad;
        let dn: Vec<f32> = (0..n * ku * ds)
            .map(|i| (i % 113) as f32 * 0.01 - 0.5)
            .collect();
        let sdn: Vec<f32> = (0..n * de).map(|i| (i % 89) as f32 * 0.01).collect();
        let x1: Vec<f32> = (0..n * de).map(|i| (i % 61) as f32 * 0.02).collect();
        let mut x = vec![0f32; n * de];
        let t = best(&mut || {
            for t in 0..n {
                let d = &dn[t * ku * ds..(t + 1) * ku * ds];
                let wt = &w[t * ku..(t + 1) * ku];
                let (s, r, o) = (
                    &sdn[t * de..(t + 1) * de],
                    &x1[t * de..(t + 1) * de],
                    &mut x[t * de..(t + 1) * de],
                );
                for c in 0..de {
                    let mut m = d[c] * wt[0];
                    for j in 1..ku {
                        m += d[j * ds + c] * wt[j];
                    }
                    o[c] = (m + s[c] * 0.5) + r[c];
                }
            }
        });
        println!("MoE sum   expert row stride n_embd + {:>2}: {:>8.2} us per token per layer (x 40 layers = {:.2} thread-ms per token)", pad, t / n as f64 * 1e6, t / n as f64 * 40.0 * 1e3);
    }
}

/// Routed experts as the prefill meets them: MANY experts, each used once per pass (weights come
/// from DRAM, not from L2 as in `kbench_mmid`, which reuses one expert). 96 experts of 512 x 2048
/// (gate-sized; ~43-84 MB of weights), `cnt` routed rows each, one pass over all experts per sample.
/// `taskset -c 4 cargo test --release -p kernels-sys -- --ignored kbench_mmid_cold --nocapture`
#[test]
#[ignore]
fn kbench_mmid_cold() {
    use std::time::Instant;
    let (ncols, k, ne) = (512usize, 2048usize, 96usize);
    println!("{:<6} {:>4} {:>14} {:>14} {:>7} {:>16}   GMAC/s of real rows, weights cold (96 experts per pass)", "type", "cnt", "4-row tiles", "pair tiles", "x", "hot pair tiles");
    for ty in [QType::Q3K, QType::Q4K, QType::Q5K, QType::Q6K] {
        let mut rng = Rng::new(11);
        let one = random_rows(ty, ncols, k, &mut rng);
        let ebytes = one.len();
        let mut packed = vec![0u8; ne * ebytes];
        for e in 0..ne {
            // distinct memory per expert (same values: the timing does not depend on them)
            repack(
                ty,
                &one,
                &mut packed[e * ebytes..(e + 1) * ebytes],
                ncols,
                k,
            );
        }
        let at = ty.act();
        let rb = at.bytes(k);
        let nmax = 32usize;
        let mut rowq = vec![0u8; nmax * rb];
        for r in 0..nmax {
            let x: Vec<f32> = (0..k).map(|_| rng.f32() * 2.0 - 1.0).collect();
            quantize_act(at, &x, &mut rowq[r * rb..(r + 1) * rb]);
        }
        for &cnt in &[2usize, 4, 8, 16, 32] {
            let mut tile = vec![0u8; 4 * rb];
            let mut out = vec![0f32; cnt.div_ceil(4) * 4 * ncols];
            let mut out2 = vec![0f32; cnt * ncols];
            let mut xq = vec![0u32; cnt.div_ceil(2) * (k / QK_K) * PF_XBLK_BYTES / 4];
            let mac = (ncols * k * cnt * ne) as f64;
            let best = |f: &mut dyn FnMut()| -> f64 {
                f();
                let mut b = f64::MAX;
                for _ in 0..3 {
                    let t = Instant::now();
                    f();
                    b = b.min(t.elapsed().as_secs_f64());
                }
                b
            };
            let t_ref = best(&mut || unsafe {
                for e in 0..ne {
                    let w = packed.as_ptr().add(e * ebytes);
                    for g in (0..cnt).step_by(4) {
                        let rp: [*const u8; 4] =
                            std::array::from_fn(|j| rowq[(g + j).min(cnt - 1) * rb..].as_ptr());
                        interleave_rows4_raw(at, &rp, tile.as_mut_ptr(), k);
                        let mut cc = 0;
                        while cc < ncols {
                            let nc = 256.min(ncols - cc);
                            gemm_mmid_raw(
                                ty,
                                k,
                                out.as_mut_ptr().add(g * ncols + cc),
                                ncols,
                                w.add(ty.group_offset(cc, k)),
                                tile.as_ptr(),
                                4,
                                nc,
                            );
                            cc += nc;
                        }
                    }
                }
            });
            let rp: Vec<*const u8> = (0..cnt).map(|r| rowq[r * rb..].as_ptr()).collect();
            let orow: Vec<*mut f32> = (0..cnt).map(|j| out2[j * ncols..].as_mut_ptr()).collect();
            let t_new = best(&mut || unsafe {
                for e in 0..ne {
                    mmid_tile_pack_raw(&rp, k, xq.as_mut_ptr() as *mut u8);
                    mmid_tile_raw(
                        ty,
                        k,
                        &orow,
                        packed.as_ptr().add(e * ebytes),
                        xq.as_ptr() as *const u8,
                        ncols,
                    );
                }
            });
            let t_hot = best(&mut || unsafe {
                for _ in 0..ne {
                    mmid_tile_pack_raw(&rp, k, xq.as_mut_ptr() as *mut u8);
                    mmid_tile_raw(
                        ty,
                        k,
                        &orow,
                        packed.as_ptr(),
                        xq.as_ptr() as *const u8,
                        ncols,
                    );
                }
            });
            println!(
                "{:<6} {:>4} {:>14.1} {:>14.1} {:>7.2} {:>16.1}",
                ty.name(),
                cnt,
                mac / t_ref / 1e9,
                mac / t_new / 1e9,
                t_ref / t_new,
                mac / t_hot / 1e9
            );
        }
    }
}

#[cfg(all(draft_asm, target_os = "linux"))]
#[test]
fn minicpm5_native_verify_shapes_bitwise() {
    let mut rng = Rng::new(0x2048_0512);
    for (ty, k, n) in [
        (QType::Q4K, 2048, 512),    // expert gate and up
        (QType::Q5K, 2048, 512),    // alternate K-quant on the same panels
        (QType::Q6K, 512, 2048),    // expert down
        (QType::Q8_0, 2048, 2048),  // width-2048 projection and Wave 14
        (QType::Q6K, 2048, 16_320), // 130,560-token head on eight workers
    ] {
        let source = random_rows(ty, n, k, &mut rng);
        let mut packed = vec![0; source.len()];
        repack(ty, &source, &mut packed, n, k);
        let acts: Vec<_> = (0..16).map(|_| random_act(ty.act(), k, &mut rng)).collect();
        let act_ptrs: Vec<_> = acts.iter().map(|a| a.as_ptr()).collect();
        let baseline: Vec<_> = acts
            .iter()
            .map(|a| {
                let mut row = vec![0.0; n];
                gemv(ty, k, &mut row, &packed, a);
                row
            })
            .collect();
        let mut out = vec![vec![f32::NAN; n + 1]; 16];
        let outs: Vec<_> = out.iter_mut().map(|o| o.as_mut_ptr()).collect();
        for width in 1..=16 {
            // SAFETY: full packed rows, one activation and disjoint n+1 outputs per lane.
            assert!(
                unsafe {
                    gemv_lanes_raw(
                        ty,
                        k,
                        &outs[..width],
                        packed.as_ptr(),
                        &act_ptrs[..width],
                        n,
                    )
                },
                "{ty:?} K={k} N={n} T={width} refused native dispatch"
            );
            for (got, want) in out.iter().zip(&baseline).take(width) {
                assert!(got[n].is_nan());
                assert!(
                    got[..n]
                        .iter()
                        .zip(want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{ty:?} K={k} N={n} T={width} differs from one-lane GEMV"
                );
            }
        }
    }
}

#[cfg(all(draft_asm, target_os = "linux", target_env = "gnu"))]
#[test]
fn minicpm5_native_fused_expert_bitwise() {
    // The fused kernel is specifically for the split-rounding reference.
    if !split_quant_supported() {
        eprintln!("skipping Wave 10 parity with a contracted reference");
        return;
    }
    let (k, n, ty) = (2048, 512, QType::Q4K);
    let mut rng = Rng::new(0x512_2048);
    let mut pack = || {
        let source = random_rows(ty, n, k, &mut rng);
        let mut packed = vec![0; source.len()];
        repack(ty, &source, &mut packed, n, k);
        packed
    };
    let (gate, up) = (pack(), pack());
    let acts: Vec<_> = (0..16).map(|_| random_act(ty.act(), k, &mut rng)).collect();
    let act_ptrs: Vec<_> = acts.iter().map(|a| a.as_ptr()).collect();
    let bytes = ActType::Q8K.bytes(n);
    let baseline: Vec<_> = acts
        .iter()
        .map(|a| {
            let (mut g, mut u, mut h) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let mut q = vec![0; bytes];
            gemv(ty, k, &mut g, &gate, a);
            gemv(ty, k, &mut u, &up, a);
            ops::swiglu(&g, &u, &mut h);
            quantize_act(ActType::Q8K, &h, &mut q);
            q
        })
        .collect();
    let mut gate_tmp = vec![[0.0; 256]; 16];
    let mut up_tmp = vec![[0.0; 256]; 16];
    let mut out = vec![vec![0; bytes + 1]; 16];
    let g: Vec<_> = gate_tmp.iter_mut().map(|x| x.as_mut_ptr()).collect();
    let u: Vec<_> = up_tmp.iter_mut().map(|x| x.as_mut_ptr()).collect();
    let dst: Vec<_> = out.iter_mut().map(|x| x.as_mut_ptr()).collect();
    for width in 1..=16 {
        // SAFETY: two complete 512x2048 panels, sixteen independent activation,
        // scratch and two-block destination spans, limited to the active lanes.
        assert!(
            unsafe {
                wave10::expert::<512>(
                    ty,
                    gate.as_ptr(),
                    up.as_ptr(),
                    &act_ptrs[..width],
                    &g[..width],
                    &u[..width],
                    &dst[..width],
                )
            },
            "MiniCPM5 expert gate/up refused T={width}"
        );
        for (got, want) in out.iter().zip(&baseline).take(width) {
            assert_eq!(got[bytes], 0);
            assert_eq!(&got[..bytes], want, "MiniCPM5 fused gate/up T={width}");
        }
    }
}

/// OD-6b: the verify-lane GEMVs (csrc/oxe_vl.inc) are bitwise the GEMV per lane, for every weight
/// type, 2-4 lanes, every assignment of lanes to pair slots, with extreme weight codes.
#[test]
fn vl_gemv_bitwise() {
    for ty in QType::ALL {
        assert!(gemv_lanes_has(ty), "{ty:?}: no lane GEMV in this build");
        let mut seed = 77_000u64;
        for &(ncols, k) in &[
            (8usize, 256usize),
            (72, 512),
            (136, 2048),
            (64, 768),
            (16, 4096),
            (8, 10240),
        ] {
            seed += 1;
            let mut rng = Rng::new(seed);
            let mut rows = random_rows(ty, ncols, k, &mut rng);
            let rbw = ty.row_bytes(k);
            let bb = ty.block_bytes();
            // extreme scales / quants in row 0's first block, zeros in row 1's (keep the f16 d fields)
            let (lo, hi) = match ty {
                QType::Q3K => (0, 108),
                QType::Q6K => (0, 208),
                QType::Q8_0 => (2, bb),
                _ => (4, bb),
            };
            rows[lo..hi].fill(0xff);
            rows[rbw + lo..rbw + hi].fill(0x00);
            let mut packed = vec![0u8; rows.len()];
            repack(ty, &rows, &mut packed, ncols, k);
            let at = ty.act();
            let rb = at.bytes(k);
            let nmax = VL_MAX_LANES + 1;
            let mut x = tile_x(nmax, k, &mut rng);
            // one lane of alternating +-max values (codes +-127 everywhere: the largest integer sums)
            for (i, v) in x[..k].iter_mut().enumerate() {
                *v = if i % 2 == 0 { 3.0 } else { -3.0 };
            }
            let mut rowq = vec![0u8; nmax * rb];
            let mut gv = vec![0f32; nmax * ncols];
            for r in 0..nmax {
                quantize_act(at, &x[r * k..(r + 1) * k], &mut rowq[r * rb..(r + 1) * rb]);
                gemv(
                    ty,
                    k,
                    &mut gv[r * ncols..(r + 1) * ncols],
                    &packed,
                    &rowq[r * rb..(r + 1) * rb],
                );
            }
            for nl in 1..=VL_MAX_LANES {
                for rot in 0..nmax {
                    let list: Vec<usize> = (0..nl).map(|j| (j * 5 + rot) % nmax).collect();
                    let acts: Vec<*const u8> =
                        list.iter().map(|&r| rowq[r * rb..].as_ptr()).collect();
                    let mut out = vec![f32::NAN; nl * (ncols + 1)];
                    let outs: Vec<*mut f32> = (0..nl)
                        .map(|j| out[j * (ncols + 1)..].as_mut_ptr())
                        .collect();
                    // SAFETY: packed holds ncols rows of k weights; every lane has rb activation bytes and ncols + 1 floats.
                    assert!(unsafe { gemv_lanes_raw(ty, k, &outs, packed.as_ptr(), &acts, ncols) });
                    for (j, &r) in list.iter().enumerate() {
                        for c in 0..ncols {
                            let (a, b) = (gv[r * ncols + c], out[j * (ncols + 1) + c]);
                            assert!(a.is_finite());
                            assert_eq!(a.to_bits(), b.to_bits(), "{ty:?} lane gemv != gemv: ({ncols}, {k}) nl {nl} rot {rot} lane {j} row {c}: {a} {b}");
                        }
                        assert!(
                            out[j * (ncols + 1) + ncols].is_nan(),
                            "{ty:?} wrote past lane {j}"
                        );
                    }
                }
            }
            // out of range lane counts: nothing written
            let oob = vl_max_lanes_for(ty) + 1;
            let mut o = vec![f32::NAN; oob * ncols];
            let outs: Vec<*mut f32> = (0..oob).map(|j| o[j * ncols..].as_mut_ptr()).collect();
            let acts: Vec<*const u8> = (0..oob).map(|j| rowq[(j % nmax) * rb..].as_ptr()).collect();
            assert!(!unsafe { gemv_lanes_raw(ty, k, &outs, packed.as_ptr(), &acts, ncols) });
            assert!(o.iter().all(|v| v.is_nan()));
        }
    }
}

/// OD-6b: the out-of-place delta-net steps (`_from`: old state read from another buffer) give the
/// bits of "copy the state, then step in place", for the reference and the fused 4-row step.
#[test]
fn gdn_step_from_bitwise() {
    for &sv in &[16usize, 20, 32, 48, 128] {
        let mut rng = Rng::new(900 + sv as u64);
        let mut s_ref: Vec<f32> = (0..sv * sv).map(|_| rng.f32() * 0.2 - 0.1).collect();
        for step in 0..24 {
            let q: Vec<f32> = (0..sv)
                .map(|_| (rng.f32() * 2.0 - 1.0) / (sv as f32).sqrt())
                .collect();
            let k: Vec<f32> = (0..sv)
                .map(|_| (rng.f32() * 2.0 - 1.0) / (sv as f32).sqrt())
                .collect();
            let v: Vec<f32> = (0..sv).map(|_| rng.f32() * 4.0 - 2.0).collect();
            let g = -rng.f32() * 0.7;
            let beta = rng.f32();
            let old = s_ref.clone();
            let (mut d0, mut a0) = (vec![0f32; sv], vec![0f32; sv]);
            unsafe {
                ffi::oxe_gated_delta_net_step_f32(
                    s_ref.as_mut_ptr(),
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    g,
                    beta,
                    sv as i64,
                    d0.as_mut_ptr(),
                    a0.as_mut_ptr(),
                )
            };
            let same =
                |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            for x4 in [false, true] {
                // out of place into a poisoned buffer, and "in place" through the same entry
                for inplace in [false, true] {
                    let mut dst = if inplace {
                        old.clone()
                    } else {
                        vec![f32::NAN; sv * sv]
                    };
                    let src = if inplace { dst.as_ptr() } else { old.as_ptr() };
                    let (mut d, mut a) = (vec![0f32; sv], vec![0f32; sv]);
                    let f = if x4 {
                        ffi::oxe_gated_delta_net_step_f32_x4_from
                    } else {
                        ffi::oxe_gated_delta_net_step_f32_from
                    };
                    unsafe {
                        f(
                            dst.as_mut_ptr(),
                            src,
                            q.as_ptr(),
                            k.as_ptr(),
                            v.as_ptr(),
                            g,
                            beta,
                            sv as i64,
                            d.as_mut_ptr(),
                            a.as_mut_ptr(),
                        )
                    };
                    assert!(
                        same(&dst, &s_ref),
                        "S_v {sv} step {step} x4 {x4} inplace {inplace}: state differs"
                    );
                    assert!(
                        same(&a, &a0),
                        "S_v {sv} step {step} x4 {x4} inplace {inplace}: output differs"
                    );
                    assert!(
                        same(&d, &d0),
                        "S_v {sv} step {step} x4 {x4} inplace {inplace}: delta differs"
                    );
                }
            }
        }
    }
}

/// P1a: dedicated 1-lane Q4_K 8x8 kernel (`oxe_vl_q4k_1lane`) is bit-identical to
/// `ggml_gemv_q4_K_8x8_q8_K` across K = 512, 2048, 4096, 8192 with negative and outlier inputs.
#[test]
fn q4k_1lane_bitwise_matches_ggml() {
    for &(ncols, k) in &[
        (8usize, 512usize),
        (64, 2048),
        (2048, 2048),
        (512, 2560),
        (256, 3072),
        (512, 4096),
        (32, 4096),
        (16, 8192),
        (16, 33 * 256),
        (16, 10240),
        (8, 64 * 256),
        (8, 65 * 256), // direct loads beyond the last intrinsics staging boundary
    ] {
        let mut rng = Rng::new(0x41a0_0000 ^ (k as u64) ^ ((ncols as u64) << 20));
        let mut rows = random_rows(QType::Q4K, ncols, k, &mut rng);
        let rbw = QType::Q4K.row_bytes(k);
        // Row 0: all-0xff quants/scales/mins (max positive codes + max min bias); row 1: all-0x00.
        rows[4..QType::Q4K.block_bytes()].fill(0xff);
        rows[rbw + 4..rbw + QType::Q4K.block_bytes()].fill(0x00);
        let mut packed = vec![0u8; rows.len()];
        repack(QType::Q4K, &rows, &mut packed, ncols, k);

        // Non-trivial negative + sharp outlier activations.
        let mut x: Vec<f32> = (0..k)
            .map(|i| {
                let v = rng.f32() * 6.0 - 3.5; // negative-biased
                if i % 97 == 0 {
                    -120.0
                } else if i % 131 == 0 {
                    95.0
                } else {
                    v
                }
            })
            .collect();
        // Also zero out one full super-block to test zero d_x / bsums.
        if k >= 512 {
            x[256..512].fill(0.0);
        }
        let mut act = vec![0u8; ActType::Q8K.bytes(k)];
        quantize_act(ActType::Q8K, &x, &mut act);

        let mut want = vec![f32::NAN; ncols];
        let mut got_direct = vec![f32::NAN; ncols];
        let mut got_vl = vec![f32::NAN; ncols];
        gemv(QType::Q4K, k, &mut want, &packed, &act);
        unsafe {
            ffi::oxe_vl_q4k_1lane(
                k as c_int,
                got_direct.as_mut_ptr(),
                packed.as_ptr(),
                act.as_ptr(),
                ncols as c_int,
            );
            assert!(gemv_lanes_raw(
                QType::Q4K,
                k,
                &[got_vl.as_mut_ptr()],
                packed.as_ptr(),
                &[act.as_ptr()],
                ncols
            ));
        }
        for c in 0..ncols {
            assert!(want[c].is_finite(), "k={k} c={c} non-finite");
            assert_eq!(
                got_direct[c].to_bits(),
                want[c].to_bits(),
                "oxe_vl_q4k_1lane mismatch at k={k} ncols={ncols} row={c}: {} vs {}",
                got_direct[c],
                want[c]
            );
            assert_eq!(
                got_vl[c].to_bits(),
                want[c].to_bits(),
                "oxe_vl_gemv(nl=1) Q4_K mismatch at k={k} ncols={ncols} row={c}"
            );
        }
    }
}

/// Dedicated 1-lane Q5_K 8x8 kernel (`oxe_vl_q5k_1lane`) is bit-identical to
/// `ggml_gemv_q5_K_8x8_q8_K` across K = 512, 2048, 4096, 8192, 10240 with negative and outlier inputs.
#[test]
fn q5k_1lane_bitwise_matches_ggml() {
    for &(ncols, k) in &[
        (8usize, 512usize),
        (64, 2048),
        (2048, 2048),
        (512, 2560),
        (256, 3072),
        (512, 4096),
        (32, 4096),
        (16, 8192),
        (16, 10240), // exercises !use_pre fallback (nb = 40 > 32)
    ] {
        let mut rng = Rng::new(0x51a0_0000 ^ (k as u64) ^ ((ncols as u64) << 20));
        let mut rows = random_rows(QType::Q5K, ncols, k, &mut rng);
        let rbw = QType::Q5K.row_bytes(k);
        // Row 0: all-0xff quants/qh/scales/mins (max positive 5-bit codes + max min bias); row 1: all-0x00.
        rows[4..QType::Q5K.block_bytes()].fill(0xff);
        rows[rbw + 4..rbw + QType::Q5K.block_bytes()].fill(0x00);
        let mut packed = vec![0u8; rows.len()];
        repack(QType::Q5K, &rows, &mut packed, ncols, k);

        let mut x: Vec<f32> = (0..k)
            .map(|i| {
                let v = rng.f32() * 6.0 - 3.5;
                if i % 97 == 0 {
                    -120.0
                } else if i % 131 == 0 {
                    95.0
                } else {
                    v
                }
            })
            .collect();
        if k >= 512 {
            x[256..512].fill(0.0);
        }
        let mut act = vec![0u8; ActType::Q8K.bytes(k)];
        quantize_act(ActType::Q8K, &x, &mut act);

        let mut want = vec![f32::NAN; ncols];
        let mut got_direct = vec![f32::NAN; ncols];
        let mut got_vl = vec![f32::NAN; ncols];
        gemv(QType::Q5K, k, &mut want, &packed, &act);
        unsafe {
            ffi::oxe_vl_q5k_1lane(
                k as c_int,
                got_direct.as_mut_ptr(),
                packed.as_ptr(),
                act.as_ptr(),
                ncols as c_int,
            );
            assert!(gemv_lanes_raw(
                QType::Q5K,
                k,
                &[got_vl.as_mut_ptr()],
                packed.as_ptr(),
                &[act.as_ptr()],
                ncols
            ));
        }
        for c in 0..ncols {
            assert!(want[c].is_finite(), "k={k} c={c} non-finite");
            assert_eq!(
                got_direct[c].to_bits(),
                want[c].to_bits(),
                "oxe_vl_q5k_1lane mismatch at k={k} ncols={ncols} row={c}: {} vs {}",
                got_direct[c],
                want[c]
            );
            assert_eq!(
                got_vl[c].to_bits(),
                want[c].to_bits(),
                "oxe_vl_gemv(nl=1) Q5_K mismatch at k={k} ncols={ncols} row={c}"
            );
        }
    }
}

/// Dedicated 1-lane Q6_K 8x8 kernel (`oxe_vl_q6k_1lane`) is bit-identical to
/// `ggml_gemv_q6_K_8x8_q8_K`.
#[test]
fn q6k_1lane_bitwise_matches_ggml() {
    for &(ncols, k) in &[
        (8usize, 512usize),
        (64, 2048),
        (2048, 2048),
        (512, 2560),
        (8, 3072),
        (24, 6144),
        (64, 10752),
        (768, 10752),
        (256, 3072),
        (512, 4096),
        (32, 4096),
    ] {
        let mut rng = Rng::new(0x61a0_0000 ^ (k as u64) ^ ((ncols as u64) << 20));
        let rows = random_rows(QType::Q6K, ncols, k, &mut rng);
        let mut packed = vec![0u8; rows.len()];
        repack(QType::Q6K, &rows, &mut packed, ncols, k);

        let x: Vec<f32> = (0..k).map(|_| rng.f32() * 6.0 - 3.0).collect();
        let mut act = vec![0u8; ActType::Q8K.bytes(k)];
        quantize_act(ActType::Q8K, &x, &mut act);

        let mut want = vec![f32::NAN; ncols];
        let mut got_direct = vec![f32::NAN; ncols];
        gemv(QType::Q6K, k, &mut want, &packed, &act);
        unsafe {
            ffi::oxe_vl_q6k_1lane(
                k as c_int,
                got_direct.as_mut_ptr(),
                packed.as_ptr(),
                act.as_ptr(),
                ncols as c_int,
            );
        }
        for c in 0..ncols {
            assert!(want[c].is_finite(), "k={k} c={c} non-finite");
            assert_eq!(
                got_direct[c].to_bits(),
                want[c].to_bits(),
                "oxe_vl_q6k_1lane mismatch at k={k} ncols={ncols} row={c}: {} vs {}",
                got_direct[c],
                want[c]
            );
        }
    }
}

/// Dedicated 1-lane Q8_0 4x8 kernel (`oxe_vl_q80_1lane`), `oxe_vl_q80_nlanes`,
/// `oxe_vl_q5k_nlanes`, and short-K (`nb = 1, 2, 3`) cross-row-group prefetch paths
/// are 100% bit-identical to the ggml reference GEMVs across both hoisted and unhoisted K.
#[test]
fn v052_oryon_microkernels_q80_1lane_nlanes_and_short_k_bitwise() {
    // 1. Q8_0 1-lane & n-lanes (covering nb <= 128 hoisted and nb > 128 unhoisted)
    for &(ncols, k) in &[
        (4usize, 64usize),
        (16, 256),
        (32, 2048),
        (2048, 2560),
        (2048, 3072),
        (2048, 4096),
        (12, 4608),
    ] {
        let mut rng = Rng::new(0x801a_0000 ^ (k as u64) ^ ((ncols as u64) << 20));
        let rows = random_rows(QType::Q8_0, ncols, k, &mut rng);
        let mut packed = vec![0u8; rows.len()];
        repack(QType::Q8_0, &rows, &mut packed, ncols, k);

        let nl = 7usize;
        let mut acts = Vec::with_capacity(nl);
        let mut refs = Vec::with_capacity(nl);
        for _ in 0..nl {
            let x: Vec<f32> = (0..k).map(|_| rng.f32() * 6.0 - 3.0).collect();
            let mut act = vec![0u8; ActType::Q8_0.bytes(k)];
            quantize_act(ActType::Q8_0, &x, &mut act);
            let mut want = vec![f32::NAN; ncols];
            gemv(QType::Q8_0, k, &mut want, &packed, &act);
            acts.push(act);
            refs.push(want);
        }

        // Direct oxe_vl_q80_1lane and gemv_1lane_raw
        let mut got1 = vec![f32::NAN; ncols];
        let mut got1_raw = vec![f32::NAN; ncols];
        unsafe {
            ffi::oxe_vl_q80_1lane(
                k as c_int,
                got1.as_mut_ptr(),
                packed.as_ptr(),
                acts[0].as_ptr(),
                ncols as c_int,
            );
            gemv_1lane_raw(
                QType::Q8_0,
                k,
                got1_raw.as_mut_ptr(),
                packed.as_ptr(),
                acts[0].as_ptr(),
                ncols,
            );
        }
        for c in 0..ncols {
            assert!(refs[0][c].is_finite());
            assert_eq!(
                got1[c].to_bits(),
                refs[0][c].to_bits(),
                "q80_1lane k={k} c={c}"
            );
            assert_eq!(
                got1_raw[c].to_bits(),
                refs[0][c].to_bits(),
                "gemv_1lane_raw Q8_0 k={k} c={c}"
            );
        }

        // Multi-lane oxe_vl_q80_nlanes (1..=7 lanes)
        for cur_nl in [1usize, 2, 3, 5, 7] {
            let mut outs_v: Vec<Vec<f32>> = (0..cur_nl).map(|_| vec![f32::NAN; ncols]).collect();
            let out_ptrs: Vec<*mut f32> = outs_v.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let act_ptrs: Vec<*const u8> = acts[..cur_nl].iter().map(|a| a.as_ptr()).collect();
            let ok = unsafe {
                ffi::oxe_vl_q80_nlanes(
                    k as c_int,
                    out_ptrs.as_ptr(),
                    packed.as_ptr(),
                    act_ptrs.as_ptr(),
                    cur_nl as c_int,
                    ncols as c_int,
                )
            };
            assert_eq!(ok, 1);
            for l in 0..cur_nl {
                for c in 0..ncols {
                    assert_eq!(
                        outs_v[l][c].to_bits(),
                        refs[l][c].to_bits(),
                        "q80_nlanes nl={cur_nl} k={k} l={l} c={c}"
                    );
                }
            }
        }
    }

    // 2. Short-K (nb=1, 2, 3) Q4_K / Q5_K / Q6_K 1-lane & n-lanes + oxe_vl_q5k_nlanes
    for ty in [QType::Q4K, QType::Q5K, QType::Q6K] {
        for &(ncols, k) in &[(8usize, 256usize), (24, 512), (32, 768), (16, 8704)] {
            let mut rng = Rng::new(0x5200_0000 ^ (ty as u64) ^ (k as u64) ^ ((ncols as u64) << 16));
            let rows = random_rows(ty, ncols, k, &mut rng);
            let mut packed = vec![0u8; rows.len()];
            repack(ty, &rows, &mut packed, ncols, k);

            let nl = 5usize;
            let mut acts = Vec::with_capacity(nl);
            let mut refs = Vec::with_capacity(nl);
            for _ in 0..nl {
                let x: Vec<f32> = (0..k).map(|_| rng.f32() * 6.0 - 3.0).collect();
                let mut act = vec![0u8; ActType::Q8K.bytes(k)];
                quantize_act(ActType::Q8K, &x, &mut act);
                let mut want = vec![f32::NAN; ncols];
                gemv(ty, k, &mut want, &packed, &act);
                acts.push(act);
                refs.push(want);
            }

            let mut got1 = vec![f32::NAN; ncols];
            unsafe {
                gemv_1lane_raw(
                    ty,
                    k,
                    got1.as_mut_ptr(),
                    packed.as_ptr(),
                    acts[0].as_ptr(),
                    ncols,
                );
            }
            for c in 0..ncols {
                assert_eq!(
                    got1[c].to_bits(),
                    refs[0][c].to_bits(),
                    "1-lane {ty:?} k={k} ncols={ncols} c={c}"
                );
            }

            let mut outs_v: Vec<Vec<f32>> = (0..nl).map(|_| vec![f32::NAN; ncols]).collect();
            let out_ptrs: Vec<*mut f32> = outs_v.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let act_ptrs: Vec<*const u8> = acts.iter().map(|a| a.as_ptr()).collect();
            if ty == QType::Q5K {
                let ok = unsafe {
                    ffi::oxe_vl_q5k_nlanes(
                        k as c_int,
                        out_ptrs.as_ptr(),
                        packed.as_ptr(),
                        act_ptrs.as_ptr(),
                        nl as c_int,
                        ncols as c_int,
                    )
                };
                assert_eq!(ok, 1);
            } else {
                assert!(unsafe {
                    gemv_lanes_raw(ty, k, &out_ptrs, packed.as_ptr(), &act_ptrs, ncols)
                });
            }
            for l in 0..nl {
                for c in 0..ncols {
                    assert_eq!(
                        outs_v[l][c].to_bits(),
                        refs[l][c].to_bits(),
                        "n-lane {ty:?} k={k} ncols={ncols} l={l} c={c}"
                    );
                }
            }
        }
    }
}

/// 2-pass `oxe_attn_fchunk_q8` and 3-CL prefetch `oxe_dot_q8_tile_hoist` match reference
/// `ggml_vec_dot_q8_0_q8_0_generic` + `oxe_pv_q8` bit-for-bit across odd `nvalid` tails.
#[test]
fn v052_kv8_dot_prefetch_and_2pass_fchunk_q8_bitwise() {
    let hd = 128usize;
    let rb = hd / QK8_0 * Q8_0_BLOCK_BYTES;
    let len = 256usize;
    let ncol = 6usize;
    let mut rng = Rng::new(0x052f_c801);

    let mut k_q8 = vec![0u8; len * rb];
    let mut v_q8 = vec![0u8; len * rb];
    let mut q_q8 = vec![0u8; ncol * rb];
    let mut tmp = vec![0.0f32; hd];
    for p in 0..len {
        for v in &mut tmp {
            *v = rng.f32() * 2.0 - 1.0;
        }
        quantize_act(ActType::Q8_0, &tmp, &mut k_q8[p * rb..(p + 1) * rb]);
        for v in &mut tmp {
            *v = rng.f32() * 2.0 - 1.0;
        }
        quantize_act(ActType::Q8_0, &tmp, &mut v_q8[p * rb..(p + 1) * rb]);
    }
    for c in 0..ncol {
        for v in &mut tmp {
            *v = rng.f32() * 2.0 - 1.0;
        }
        quantize_act(ActType::Q8_0, &tmp, &mut q_q8[c * rb..(c + 1) * rb]);
    }

    // 1. Verify oxe_dot_q8_tile_hoist (3-CL prefetch) == scalar generic dot bit-for-bit
    let mut scores = vec![0.0f32; ncol * len];
    unsafe {
        ffi::oxe_dot_q8_tile(
            hd as c_int,
            k_q8.as_ptr(),
            rb as i64,
            len as c_int,
            q_q8.as_ptr(),
            rb as i64,
            ncol as c_int,
            scores.as_mut_ptr(),
            1,
            len as i64,
        );
    }
    for c in 0..ncol {
        for p in 0..len {
            let want = vec_dot_generic(
                QType::Q8_0,
                hd,
                &k_q8[p * rb..(p + 1) * rb],
                &q_q8[c * rb..(c + 1) * rb],
            );
            assert_eq!(
                scores[c * len + p].to_bits(),
                want.to_bits(),
                "oxe_dot_q8_tile mismatch at c={c} p={p}"
            );
        }
    }

    // 2. Verify 2-pass oxe_attn_fchunk_q8 with odd & edge nvalid values (0, 1, 3, 17, 255, 256)
    let nvalid = [0i32, 1, 3, 17, 255, 256];
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut s_copy = scores.clone();
    let mut p16 = vec![0u16; ncol * len];
    let mut pv_scr = vec![0.0f32; 2 * len * ncol.div_ceil(4) * 4];
    let mut out = vec![f32::NAN; ncol * hd];
    let mut ml = vec![f32::NAN; 2 * ncol];
    unsafe {
        ffi::oxe_attn_fchunk_q8(
            s_copy.as_mut_ptr(),
            len as i64,
            ncol as c_int,
            nvalid.as_ptr(),
            len as c_int,
            scale,
            v_q8.as_ptr(),
            len as c_int,
            std::ptr::null(),
            0,
            0,
            rb as i64,
            hd as c_int,
            p16.as_mut_ptr(),
            pv_scr.as_mut_ptr(),
            out.as_mut_ptr(),
            ml.as_mut_ptr(),
        );
    }
    // s_copy must be unmodified by read-only 2-pass softmax, and oxe_pv_q8 on p16 must match out bit-for-bit!
    assert_eq!(s_copy, scores, "2-pass fchunk_q8 should not mutate scores");
    let mut out_ref = vec![0.0f32; ncol * hd];
    let mut ref_scr = vec![0.0f32; len * ncol.div_ceil(4) * 4];
    unsafe {
        ffi::oxe_pv_q8(
            hd as c_int,
            v_q8.as_ptr(),
            rb as i64,
            0,
            len as c_int,
            p16.as_ptr(),
            len as i64,
            ncol as c_int,
            out_ref.as_mut_ptr(),
            ref_scr.as_mut_ptr(),
        );
    }
    for i in 0..out.len() {
        assert_eq!(
            out[i].to_bits(),
            out_ref[i].to_bits(),
            "fchunk_q8 out[{i}] mismatch"
        );
    }
    assert_eq!(ml[0], f32::NEG_INFINITY);
    assert_eq!(ml[ncol], 0.0);
    for c in 1..ncol {
        assert!(ml[c].is_finite() && ml[ncol + c] > 0.0);
    }
}

/// P1a: 4-row tiled F32 GEMV (`oxe_gemv_f32_4r`) is bit-identical to `oxe_vec_dot_f32` per row.
#[test]
fn gemv_f32_4r_bitwise_matches_vec_dot() {
    for &(nrows, k) in &[
        (1usize, 16usize),
        (3, 63),
        (4, 256),
        (7, 513),
        (64, 2048),
        (128, 2048),
    ] {
        let mut rng = Rng::new(0xf320_0000 ^ ((nrows as u64) << 16) ^ k as u64);
        let w: Vec<f32> = (0..nrows * k).map(|_| rng.f32() * 4.0 - 2.0).collect();
        let x: Vec<f32> = (0..k).map(|_| rng.f32() * 4.0 - 2.0).collect();
        let mut want = vec![0f32; nrows];
        let mut got = vec![f32::NAN; nrows];
        unsafe {
            for r in 0..nrows {
                want[r] = ffi::oxe_vec_dot_f32(k as c_int, w[r * k..].as_ptr(), x.as_ptr());
            }
            ffi::oxe_gemv_f32_4r(
                k as c_int,
                nrows as c_int,
                w.as_ptr(),
                x.as_ptr(),
                got.as_mut_ptr(),
            );
        }
        for r in 0..nrows {
            assert_eq!(
                got[r].to_bits(),
                want[r].to_bits(),
                "oxe_gemv_f32_4r mismatch at nrows={nrows} k={k} r={r}: {} vs {}",
                got[r],
                want[r]
            );
        }
    }
}

#[test]
fn pv_q8_gqa6_full_and_tail_chunks_match_reference_bits() {
    let (hd, cols, start) = (128usize, 48usize, 256usize);
    let mut rng = Rng::new(0x0004_8256);
    let stride = QType::Q8_0.row_bytes(hd);
    let mut v = random_rows(QType::Q8_0, start + 256, hd, &mut rng);
    for block in v.as_chunks_mut::<34>().0.iter_mut().step_by(3) {
        block[1] |= 0x80;
    }
    let ps = start + 256 + 7;
    for len in [4, 32, 128, 252, 255, 256] {
        let mut probs = vec![0x7e00u16; ps * cols];
        for row in probs.chunks_exact_mut(ps) {
            for h in &mut row[start..start + len] {
                // Include subnormals and keep every position active.
                *h = 1 + (rng.next_u64() % 0x3c00) as u16;
            }
        }
        let mut reference = vec![f32::NAN; cols * hd];
        let mut actual = reference.clone();
        let mut scratch = vec![0.; 2 * len * cols];
        for (fast, out) in [(false, &mut reference), (true, &mut actual)] {
            let kernel = if fast {
                ffi::oxe_pv_q8_fast
            } else {
                ffi::oxe_pv_q8
            };
            scratch.fill(f32::NAN);
            // SAFETY: both kernels receive complete Q8 rows and padded
            // probability columns through start + len, and full fast scratch.
            unsafe {
                kernel(
                    hd as c_int,
                    v.as_ptr(),
                    stride as i64,
                    start as c_int,
                    (start + len) as c_int,
                    probs.as_ptr(),
                    ps as i64,
                    cols as c_int,
                    out.as_mut_ptr(),
                    scratch.as_mut_ptr(),
                )
            }
        }
        for (i, (&got, &want)) in actual.iter().zip(&reference).enumerate() {
            assert!(got.is_finite());
            assert_eq!(got.to_bits(), want.to_bits(), "len={len} i={i}");
        }
    }
}

/// P1c: `oxe_pv_q8_fast` with exact zero-probability position skipping matches `oxe_pv_q8`
/// bit-for-bit across all-zero, sparse (95% zero), mixed +0/-0, and dense probability chunks.
#[test]
fn pv_q8_fast_sparse_zero_skip_bitwise() {
    for &hd in &[64usize, 128, 256] {
        let rb = (hd / 32) * 34;
        let np = 256usize;
        let mut rng = Rng::new(0x7058_0000 ^ hd as u64);
        let mut v = vec![0u8; np * rb];
        let mut vf = vec![0f32; hd];
        for p in 0..np {
            for x in &mut vf {
                *x = rng.f32() * 4.0 - 2.0;
            }
            quantize_act(ActType::Q8_0, &vf, &mut v[p * rb..(p + 1) * rb]);
        }
        for &ncol in &[1usize, 3, 4, 8, 12, 16, 48] {
            let ps = np + 16;
            let nc4 = ncol.div_ceil(4) * 4;
            let mut scr_ref = vec![0f32; np * nc4];
            let mut scr_fast = vec![0f32; 2 * np * nc4];
            for mode in 0..4 {
                let mut probs = vec![0u16; ncol * ps];
                match mode {
                    0 => {} // all-zero chunk (n_active == 0)
                    1 => {
                        // sparse: ~5% active positions across random columns
                        for p in (0..np).step_by(23) {
                            let c = p % ncol;
                            let mut h = [0u16];
                            f32_to_f16(&[0.01 + rng.f32()], &mut h);
                            probs[c * ps + p] = h[0];
                        }
                    }
                    2 => {
                        // dense: every position active
                        for c in 0..ncol {
                            for p in 0..np {
                                let mut h = [0u16];
                                f32_to_f16(&[0.001 + rng.f32() * 0.1], &mut h);
                                probs[c * ps + p] = h[0];
                            }
                        }
                    }
                    _ => {
                        // sparse with -0.0 (0x8000) and +0.0 (0x0000)
                        probs[17] = 0x8000;
                        let mut h = [0u16];
                        f32_to_f16(&[0.25], &mut h);
                        probs[(ncol - 1) * ps + 100] = h[0];
                    }
                }
                let mut out_ref = vec![f32::NAN; ncol * hd];
                let mut out_fast = vec![f32::NAN; ncol * hd];
                unsafe {
                    ffi::oxe_pv_q8(
                        hd as c_int,
                        v.as_ptr(),
                        rb as i64,
                        0,
                        np as c_int,
                        probs.as_ptr(),
                        ps as i64,
                        ncol as c_int,
                        out_ref.as_mut_ptr(),
                        scr_ref.as_mut_ptr(),
                    );
                    ffi::oxe_pv_q8_fast(
                        hd as c_int,
                        v.as_ptr(),
                        rb as i64,
                        0,
                        np as c_int,
                        probs.as_ptr(),
                        ps as i64,
                        ncol as c_int,
                        out_fast.as_mut_ptr(),
                        scr_fast.as_mut_ptr(),
                    );
                }
                for i in 0..ncol * hd {
                    assert_eq!(
                        out_fast[i].to_bits(),
                        out_ref[i].to_bits(),
                        "oxe_pv_q8_fast mismatch hd={hd} ncol={ncol} mode={mode} idx={i}: {} vs {}",
                        out_fast[i],
                        out_ref[i]
                    );
                }
            }
        }
    }
}

/// v0.5.9 Track 5: split `noinline` large-K hoisted paths (`oxe_vl_q4k_run_large_k` up to
/// `nb = 64` / `K = 16384`, `oxe_vl_q80_run_large_k` up to `nb = 384` / `K = 12288`) plus
/// beyond-cap fallback (`nb = 65` / `nb = 392`) are 0-ULP bit-identical to `ggml_gemv`.
#[test]
fn v059_vl_large_k_noinline_hoist_bitwise() {
    // 1. Q4_K at K = 6144 (nb=24), 8192 (nb=32), 10752 (nb=42), 15360 (nb=60), and 16640 (nb=65 fallback)
    for &k in &[6144usize, 8192, 10752, 15360, 16640] {
        let ncols = 16usize;
        let mut rng = Rng::new(0x0594_0000 ^ (k as u64));
        let mut rows = random_rows(QType::Q4K, ncols, k, &mut rng);
        // Exercise extreme scales / nibbles in row 0 and zeros in row 1
        let rbw = QType::Q4K.row_bytes(k);
        let bb = QType::Q4K.block_bytes();
        rows[4..bb].fill(0xff);
        rows[rbw + 4..rbw + bb].fill(0x00);
        let mut packed = vec![0u8; rows.len()];
        repack(QType::Q4K, &rows, &mut packed, ncols, k);

        let max_nl = VL_MAX_LANES;
        let mut acts = Vec::with_capacity(max_nl);
        let mut refs = Vec::with_capacity(max_nl);
        for l in 0..max_nl {
            let x: Vec<f32> = if l == 0 {
                (0..k)
                    .map(|i| if i % 2 == 0 { 3.0 } else { -3.0 })
                    .collect()
            } else {
                (0..k).map(|_| rng.f32() * 6.0 - 3.0).collect()
            };
            let mut act = vec![0u8; ActType::Q8K.bytes(k)];
            quantize_act(ActType::Q8K, &x, &mut act);
            let mut want = vec![f32::NAN; ncols];
            gemv(QType::Q4K, k, &mut want, &packed, &act);
            acts.push(act);
            refs.push(want);
        }

        // Direct 1-lane FFI
        let mut got1 = vec![f32::NAN; ncols];
        unsafe {
            ffi::oxe_vl_q4k_1lane(
                k as c_int,
                got1.as_mut_ptr(),
                packed.as_ptr(),
                acts[0].as_ptr(),
                ncols as c_int,
            );
        }
        for c in 0..ncols {
            assert!(refs[0][c].is_finite());
            assert_eq!(
                got1[c].to_bits(),
                refs[0][c].to_bits(),
                "oxe_vl_q4k_1lane mismatch at k={k} c={c}: {} vs {}",
                got1[c],
                refs[0][c]
            );
        }

        // Multi-lane FFI (nl = 1, 2, 4, 6, 8)
        for nl in [1usize, 2, 4, 6, 8] {
            let mut outs_v: Vec<Vec<f32>> = (0..nl).map(|_| vec![f32::NAN; ncols + 1]).collect();
            let out_ptrs: Vec<*mut f32> = outs_v.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let act_ptrs: Vec<*const u8> = acts[..nl].iter().map(|a| a.as_ptr()).collect();
            assert!(unsafe {
                gemv_lanes_raw(QType::Q4K, k, &out_ptrs, packed.as_ptr(), &act_ptrs, ncols)
            });
            for l in 0..nl {
                for c in 0..ncols {
                    assert_eq!(
                        outs_v[l][c].to_bits(),
                        refs[l][c].to_bits(),
                        "Q4_K large-K mismatch k={k} nl={nl} lane={l} c={c}: {} vs {}",
                        outs_v[l][c],
                        refs[l][c]
                    );
                }
                assert!(
                    outs_v[l][ncols].is_nan(),
                    "Q4_K overwrote canary at k={k} nl={nl} lane={l}"
                );
            }
        }
    }

    // 2. Q8_0 at K = 6144 (nb=192), 10240 (nb=320), and 12544 (nb=392 fallback)
    for &k in &[6144usize, 10240, 12544] {
        let ncols = 16usize;
        let mut rng = Rng::new(0x0598_0000 ^ (k as u64));
        let mut rows = random_rows(QType::Q8_0, ncols, k, &mut rng);
        let rbw = QType::Q8_0.row_bytes(k);
        let bb = QType::Q8_0.block_bytes();
        rows[2..bb].fill(0x7f);
        rows[rbw + 2..rbw + bb].fill(0x00);
        let mut packed = vec![0u8; rows.len()];
        repack(QType::Q8_0, &rows, &mut packed, ncols, k);

        let max_nl = VL_MAX_LANES;
        let mut acts = Vec::with_capacity(max_nl);
        let mut refs = Vec::with_capacity(max_nl);
        for l in 0..max_nl {
            let x: Vec<f32> = if l == 0 {
                (0..k)
                    .map(|i| if i % 2 == 0 { 3.0 } else { -3.0 })
                    .collect()
            } else {
                (0..k).map(|_| rng.f32() * 6.0 - 3.0).collect()
            };
            let mut act = vec![0u8; ActType::Q8_0.bytes(k)];
            quantize_act(ActType::Q8_0, &x, &mut act);
            let mut want = vec![f32::NAN; ncols];
            gemv(QType::Q8_0, k, &mut want, &packed, &act);
            acts.push(act);
            refs.push(want);
        }

        // Direct 1-lane FFI
        let mut got1 = vec![f32::NAN; ncols];
        unsafe {
            ffi::oxe_vl_q80_1lane(
                k as c_int,
                got1.as_mut_ptr(),
                packed.as_ptr(),
                acts[0].as_ptr(),
                ncols as c_int,
            );
        }
        for c in 0..ncols {
            assert!(refs[0][c].is_finite());
            assert_eq!(
                got1[c].to_bits(),
                refs[0][c].to_bits(),
                "oxe_vl_q80_1lane mismatch at k={k} c={c}: {} vs {}",
                got1[c],
                refs[0][c]
            );
        }

        // Multi-lane FFI (nl = 1, 2, 4, 6, 8) via both gemv_lanes_raw and oxe_vl_q80_nlanes
        for nl in [1usize, 2, 4, 6, 8] {
            let mut outs_v: Vec<Vec<f32>> = (0..nl).map(|_| vec![f32::NAN; ncols + 1]).collect();
            let out_ptrs: Vec<*mut f32> = outs_v.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let act_ptrs: Vec<*const u8> = acts[..nl].iter().map(|a| a.as_ptr()).collect();
            assert!(unsafe {
                gemv_lanes_raw(QType::Q8_0, k, &out_ptrs, packed.as_ptr(), &act_ptrs, ncols)
            });
            for l in 0..nl {
                for c in 0..ncols {
                    assert_eq!(
                        outs_v[l][c].to_bits(),
                        refs[l][c].to_bits(),
                        "Q8_0 large-K mismatch k={k} nl={nl} lane={l} c={c}: {} vs {}",
                        outs_v[l][c],
                        refs[l][c]
                    );
                }
                assert!(
                    outs_v[l][ncols].is_nan(),
                    "Q8_0 overwrote canary at k={k} nl={nl} lane={l}"
                );
            }

            let mut outs_n: Vec<Vec<f32>> = (0..nl).map(|_| vec![f32::NAN; ncols]).collect();
            let out_n_ptrs: Vec<*mut f32> = outs_n.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let ok = unsafe {
                ffi::oxe_vl_q80_nlanes(
                    k as c_int,
                    out_n_ptrs.as_ptr(),
                    packed.as_ptr(),
                    act_ptrs.as_ptr(),
                    nl as c_int,
                    ncols as c_int,
                )
            };
            assert_eq!(ok, 1);
            for l in 0..nl {
                for c in 0..ncols {
                    assert_eq!(
                        outs_n[l][c].to_bits(),
                        refs[l][c].to_bits(),
                        "oxe_vl_q80_nlanes large-K mismatch k={k} nl={nl} lane={l} c={c}"
                    );
                }
            }
        }
    }
}

/// v0.5.11: Q6_K `(b, half, sb)` outer / `q=0..4` inner (`nl=2..8`) and single-unpack wide
/// fused kernel (`nl=9..16`) must match scalar `ggml_gemv_q6_K_8x8_q8_K_generic` bit-for-bit
/// (0 ULP) across `nl = 1..=16`, covering both hoisted `use_pre` (`nb <= 48`, Nanbeige shapes
/// `K = 256, 2048, 6144, 10752`) and fallback `!use_pre` (`nb > 48`, `K = 13312`).
#[test]
fn v0511_q6k_vl_nlanes_1_to_16_bit_exact_vs_scalar() {
    let ty = QType::Q6K;
    let at = ty.act();
    let mut seed = 0x5110_6666u64;
    for &(ncols, k) in &[
        (8usize, 256usize),
        (24, 512),
        (32, 2048),
        (72, 10_752), // M2 lane panels spanning multiple row slabs
        (16, 10_752), // Nanbeige ffn_down nb = 42 (<= MAX_PRE_NB)
        (16, 13_312), // nb = 52 (> MAX_PRE_NB -> exercises !use_pre fallback)
        (8, 16 * 256),
        (8, 17 * 256),
        (8, 48 * 256),
        (8, 49 * 256),
    ] {
        seed += 1;
        let mut rng = Rng::new(seed);
        let mut rows = random_rows(ty, ncols, k, &mut rng);
        let edge_scales = matches!(k / 256, 16 | 17 | 48 | 49);
        if edge_scales {
            let scales = [0x0001u16, 0x8001, 0x8000, 0x0000, 0xbc00, 0x83ff];
            for (b, block) in rows.chunks_exact_mut(ty.block_bytes()).enumerate() {
                if b % 2 == 0 {
                    block[208..210].copy_from_slice(&scales[(b / 2) % scales.len()].to_le_bytes());
                }
            }
        }
        let rbw = ty.row_bytes(k);
        // Extreme codes in rows 0 and 1 (keep f16 d field at bytes 208..210).
        rows[0..208].fill(0xff);
        rows[rbw..rbw + 208].fill(0x00);
        let mut packed = vec![0u8; rows.len()];
        repack(ty, &rows, &mut packed, ncols, k);

        let rb = at.bytes(k);
        let max_n = VL_Q6K_MAX_LANES;
        let mut x = tile_x(max_n, k, &mut rng);
        for (i, v) in x[..k].iter_mut().enumerate() {
            *v = if i % 2 == 0 { 3.0 } else { -3.0 };
        }
        let mut acts = vec![0u8; max_n * rb];
        let mut scalar_ref = vec![0f32; max_n * ncols];
        let mut gemv_ref = vec![0f32; max_n * ncols];
        for r in 0..max_n {
            quantize_act(at, &x[r * k..(r + 1) * k], &mut acts[r * rb..(r + 1) * rb]);
            if edge_scales && r < 4 {
                let scale = [1u32, 0x8000_0001, 0x8000_0000, 0xbf80_0000][r];
                for block in acts[r * rb..(r + 1) * rb].chunks_exact_mut(at.bytes(256)) {
                    block[..4].copy_from_slice(&scale.to_le_bytes());
                }
            }
            gemv_generic(
                ty,
                k,
                &mut scalar_ref[r * ncols..(r + 1) * ncols],
                &packed,
                &acts[r * rb..(r + 1) * rb],
            );
            gemv(
                ty,
                k,
                &mut gemv_ref[r * ncols..(r + 1) * ncols],
                &packed,
                &acts[r * rb..(r + 1) * rb],
            );
        }

        let scale = scalar_ref.iter().fold(0f32, |m, v| m.max(v.abs()));
        for nl in 1..=max_n {
            let mut out = vec![f32::NAN; nl * (ncols + 1)];
            let outs: Vec<*mut f32> = (0..nl)
                .map(|j| out[j * (ncols + 1)..].as_mut_ptr())
                .collect();
            let act_ptrs: Vec<*const u8> = (0..nl).map(|j| acts[j * rb..].as_ptr()).collect();
            assert!(
                unsafe { gemv_q6k_lanes_raw(k, &outs, packed.as_ptr(), &act_ptrs, ncols) },
                "gemv_q6k_lanes_raw returned false for nl={nl}"
            );
            for j in 0..nl {
                for c in 0..ncols {
                    let got = out[j * (ncols + 1) + c];
                    let ref_g = gemv_ref[j * ncols + c];
                    let ref_s = scalar_ref[j * ncols + c];
                    assert!(ref_g.is_finite());
                    assert_eq!(
                        got.to_bits(),
                        ref_g.to_bits(),
                        "Q6K nl={nl} (ncols={ncols}, k={k}) lane={j} row={c}: got={got} gemv={ref_g}"
                    );
                    assert!(
                        close(got, ref_s, scale, 1e-5),
                        "Q6K nl={nl} (ncols={ncols}, k={k}) lane={j} row={c}: got={got} scalar={ref_s}"
                    );
                }
                assert!(
                    out[j * (ncols + 1) + ncols].is_nan(),
                    "Q6K nl={nl} overwrote canary at lane={j}"
                );
            }
        }
        // Out of range nl = 17 returns false without writing.
        let oob = max_n + 1;
        let mut o = vec![f32::NAN; oob * ncols];
        let outs: Vec<*mut f32> = (0..oob).map(|j| o[j * ncols..].as_mut_ptr()).collect();
        let act_ptrs: Vec<*const u8> = (0..oob)
            .map(|j| acts[(j % max_n) * rb..].as_ptr())
            .collect();
        assert!(!unsafe { gemv_q6k_lanes_raw(k, &outs, packed.as_ptr(), &act_ptrs, ncols) });
        assert!(o.iter().all(|v| v.is_nan()));
    }
}

/// Compare every width with the single-lane reference at both staging boundaries.
/// Exercise signed zero, negative scales and subnormal f16/f32 scale products.
#[test]
fn vl_q4k_wide_9_to_16_lanes_bitwise() {
    let ty = QType::Q4K;
    let at = ty.act();
    let mut seed = 0x5150_0404u64;
    for &(ncols, k) in &[
        (24usize, 256usize),
        (8usize, 512usize),   // nb = 2 (MiniCPM5 down_exps)
        (16usize, 2048usize), // nb = 8 (MiniCPM5 gate/up_exps, attn_q)
        (16usize, 4096usize), // nb = 16 (MiniCPM5 attn_output)
        (8, 17 * 256),
        (8, 20 * 256),
        (16, 48 * 256),
        (8, 49 * 256),
    ] {
        seed += 1;
        let mut rng = Rng::new(seed);
        let mut rows = random_rows(ty, ncols, k, &mut rng);
        let scales = [0x0001u16, 0x8001, 0x8000, 0x0000, 0xbc00, 0x3c00, 0x83ff];
        for (b, block) in rows.chunks_exact_mut(ty.block_bytes()).enumerate() {
            if b % 3 != 2 {
                block[..2].copy_from_slice(&scales[b % scales.len()].to_le_bytes());
                block[2..4].copy_from_slice(&scales[(b + 4) % scales.len()].to_le_bytes());
            }
        }
        let rbw = ty.row_bytes(k);
        // Extreme codes in block 0 of rows 0 and 1 (keep f16 d/dmin at bytes 0..4 of each 144B block).
        rows[4..144].fill(0xff);
        rows[rbw + 4..rbw + 144].fill(0x00);
        let mut packed = vec![0u8; rows.len()];
        repack(ty, &rows, &mut packed, ncols, k);

        let rb = at.bytes(k);
        let max_n = VL_Q4K_MAX_LANES;
        let x = tile_x(max_n, k, &mut rng);
        let mut acts = vec![0u8; max_n * rb];
        let mut gemv_ref = vec![0f32; max_n * ncols];
        for r in 0..max_n {
            quantize_act(at, &x[r * k..(r + 1) * k], &mut acts[r * rb..(r + 1) * rb]);
            if r < 4 {
                let scale = [1u32, 0x8000_0001, 0x8000_0000, 0xbf80_0000][r];
                for block in acts[r * rb..(r + 1) * rb].chunks_exact_mut(at.bytes(256)) {
                    block[..4].copy_from_slice(&scale.to_le_bytes());
                }
            }
            gemv(
                ty,
                k,
                &mut gemv_ref[r * ncols..(r + 1) * ncols],
                &packed,
                &acts[r * rb..(r + 1) * rb],
            );
        }

        for nl in 1..=max_n {
            let mut out = vec![f32::NAN; nl * (ncols + 1)];
            let outs: Vec<*mut f32> = (0..nl)
                .map(|j| out[j * (ncols + 1)..].as_mut_ptr())
                .collect();
            let act_ptrs: Vec<*const u8> = (0..nl).map(|j| acts[j * rb..].as_ptr()).collect();
            assert!(
                unsafe { gemv_q4k_lanes_raw(k, &outs, packed.as_ptr(), &act_ptrs, ncols) },
                "gemv_q4k_lanes_raw returned false for nl={nl}"
            );
            for j in 0..nl {
                for c in 0..ncols {
                    let got = out[j * (ncols + 1) + c];
                    let ref_g = gemv_ref[j * ncols + c];
                    assert!(ref_g.is_finite());
                    assert_eq!(
                        got.to_bits(),
                        ref_g.to_bits(),
                        "Q4K nl={nl} (ncols={ncols}, k={k}) lane={j} row={c}: got={got} gemv={ref_g}"
                    );
                }
                assert!(
                    out[j * (ncols + 1) + ncols].is_nan(),
                    "Q4K nl={nl} overwrote canary at lane={j}"
                );
            }
        }
        let oob = max_n + 1;
        let mut o = vec![f32::NAN; oob * ncols];
        let outs: Vec<*mut f32> = (0..oob).map(|j| o[j * ncols..].as_mut_ptr()).collect();
        let act_ptrs: Vec<*const u8> = (0..oob)
            .map(|j| acts[(j % max_n) * rb..].as_ptr())
            .collect();
        assert!(!unsafe { gemv_q4k_lanes_raw(k, &outs, packed.as_ptr(), &act_ptrs, ncols) });
        assert!(o.iter().all(|v| v.is_nan()));
    }
}

/// All supported widths against single-row GEMV, including odd tails and canaries.
#[test]
fn vl_panel_all_types_bitwise() {
    let mut seed = 0x0517_1616u64;
    for ty in [QType::Q4K, QType::Q5K, QType::Q6K, QType::Q8_0, QType::Q3K] {
        let max_n = if ty == QType::Q3K { 16 } else { 128 };
        assert_eq!(vl_max_lanes_for(ty), max_n);
        let at = ty.act();
        let shapes: &[(usize, usize)] = match ty {
            QType::Q8_0 => &[
                (8, 512),   // nb = 16 (small)
                (8, 2048),  // nb = 64 (small)
                (8, 4096),  // nb = 128 (small boundary)
                (4, 5120),  // nb = 160 (large_k)
                (4, 10752), // nb = 336 (large_k)
                (4, 12800), // nb = 400 > 384 (fallback)
            ],
            QType::Q3K => &[(8, 512), (16, 2048)],
            _ => &[
                (2048, 512), // Qwen4 down, including the Wave 8 two-lane Q4_K leaf
                (8, 512),    // nb = 2 (small)
                (16, 2048),  // nb = 8 (small, Qwen4 lm_head K=2048)
                (16, 4096),  // nb = 16 (small boundary)
                (8, 5120),   // nb = 20 (large_k <= 48)
                (8, 10752),  // nb = 42 (large_k <= 48)
                (8, 12800),  // nb = 50 > 48 (fallback)
            ],
        };
        for &(ncols, k) in shapes {
            seed += 1;
            let mut rng = Rng::new(seed);
            let mut rows = random_rows(ty, ncols, k, &mut rng);
            let rbw = ty.row_bytes(k);
            let bb = ty.block_bytes();
            let (lo, hi) = match ty {
                QType::Q3K => (0, bb - 2),
                QType::Q6K => (0, 208),
                QType::Q8_0 => (2, bb),
                _ => (4, bb),
            };
            rows[lo..hi].fill(0xff);
            rows[rbw + lo..rbw + hi].fill(0x00);
            let mut packed = vec![0u8; rows.len()];
            repack(ty, &rows, &mut packed, ncols, k);

            let rb = at.bytes(k);

            // Q3_K accepts 16 lanes per call. Check every logical batch width,
            // including all short tails, without widening the kernel ABI.
            let batch = 128;
            let mut x = tile_x(batch, k, &mut rng);
            for (i, v) in x[..k].iter_mut().enumerate() {
                *v = if i % 2 == 0 { 3.0 } else { -3.0 };
            }
            let mut acts = vec![0u8; batch * rb];
            let mut gemv_ref = vec![0f32; batch * ncols];
            for r in 0..batch {
                quantize_act(at, &x[r * k..(r + 1) * k], &mut acts[r * rb..(r + 1) * rb]);
                gemv(
                    ty,
                    k,
                    &mut gemv_ref[r * ncols..(r + 1) * ncols],
                    &packed,
                    &acts[r * rb..(r + 1) * rb],
                );
            }

            for nl in 1..=batch {
                let mut out = vec![f32::NAN; nl * (ncols + 1)];
                let outs: Vec<*mut f32> = (0..nl)
                    .map(|j| out[j * (ncols + 1)..].as_mut_ptr())
                    .collect();
                let act_ptrs: Vec<*const u8> = (0..nl).map(|j| acts[j * rb..].as_ptr()).collect();
                for (dst, src) in outs.chunks(max_n).zip(act_ptrs.chunks(max_n)) {
                    assert!(
                        unsafe { gemv_lanes_raw(ty, k, dst, packed.as_ptr(), src, ncols) },
                        "gemv_lanes_raw({ty:?}) returned false for nl={nl} k={k}"
                    );
                }
                for j in 0..nl {
                    for c in 0..ncols {
                        let got = out[j * (ncols + 1) + c];
                        let r = gemv_ref[j * ncols + c];
                        assert!(r.is_finite());
                        assert_eq!(
                            got.to_bits(),
                            r.to_bits(),
                            "v0517 0-ULP mismatch {ty:?} k={k} ncols={ncols} nl={nl} lane={j} row={c}: got={got} ref={r}"
                        );
                    }
                    assert!(
                        out[j * (ncols + 1) + ncols].is_nan(),
                        "{ty:?} nl={nl} overwrote canary at lane={j}"
                    );
                }

                // Also test type-specific wide wrappers for Q4_K / Q5_K / Q6_K / Q8_0.
                if matches!(ty, QType::Q4K | QType::Q5K | QType::Q6K | QType::Q8_0) {
                    let mut out2 = vec![f32::NAN; nl * (ncols + 1)];
                    let outs2: Vec<*mut f32> = (0..nl)
                        .map(|j| out2[j * (ncols + 1)..].as_mut_ptr())
                        .collect();
                    let ok2 = unsafe {
                        match ty {
                            QType::Q4K => {
                                gemv_q4k_lanes_raw(k, &outs2, packed.as_ptr(), &act_ptrs, ncols)
                            }
                            QType::Q5K => {
                                gemv_q5k_lanes_raw(k, &outs2, packed.as_ptr(), &act_ptrs, ncols)
                            }
                            QType::Q6K => {
                                gemv_q6k_lanes_raw(k, &outs2, packed.as_ptr(), &act_ptrs, ncols)
                            }
                            QType::Q8_0 => {
                                gemv_q80_lanes_raw(k, &outs2, packed.as_ptr(), &act_ptrs, ncols)
                            }
                            _ => unreachable!(),
                        }
                    };
                    assert!(ok2, "typed lanes_raw({ty:?}) failed nl={nl} k={k}");
                    for j in 0..nl {
                        for c in 0..ncols {
                            assert_eq!(
                                out2[j * (ncols + 1) + c].to_bits(),
                                gemv_ref[j * ncols + c].to_bits(),
                                "typed 0-ULP mismatch {ty:?} k={k} nl={nl} lane={j} row={c}"
                            );
                        }
                    }
                }
            }

            // Excess width must return false and leave outputs untouched.
            let oob = max_n + 1;
            let mut o = vec![f32::NAN; oob * ncols];
            let outs: Vec<*mut f32> = (0..oob).map(|j| o[j * ncols..].as_mut_ptr()).collect();
            let act_ptrs: Vec<*const u8> = (0..oob)
                .map(|j| acts[(j % max_n) * rb..].as_ptr())
                .collect();
            assert!(!unsafe { gemv_lanes_raw(ty, k, &outs, packed.as_ptr(), &act_ptrs, ncols) });
            assert!(o.iter().all(|v| v.is_nan()));
        }
    }
}

#[test]
fn wave2_fused_head_and_rms() {
    let mut rng = Rng::new(421);
    let k = 512;
    let x = tile_x(16, k, &mut rng);
    let w = tile_x(1, k, &mut rng);
    for ty in [QType::Q4K, QType::Q6K, QType::Q8_0] {
        let n = 256 + ty.nr();
        let rows = random_rows(ty, n, k, &mut rng);
        let mut packed = vec![0; rows.len()];
        repack(ty, &rows, &mut packed, n, k);
        let mut quant = vec![vec![0u8; ty.act().bytes(k)]; 16];
        let mut expected = Vec::new();
        for (input, act) in x.chunks_exact(k).zip(&mut quant) {
            let mut norm = vec![0.; k];
            ops::rms_norm_mul(input, &w, &mut norm, 1e-5);
            quantize_act(ty.act(), &norm, act);
            if ty.act() == ActType::Q8K {
                let mut fused = vec![0; act.len()];
                ops::rms_norm_mul_q8k(input, &w, &mut fused, &mut [0.; QK_K], 1e-5);
                assert_eq!(&fused, act);
            }
            let mut logits = vec![0.; n];
            gemv(ty, k, &mut logits, &packed, act);
            let mut best = (0, f32::NEG_INFINITY);
            for (i, v) in logits.into_iter().enumerate() {
                if v > best.1 {
                    best = (i, v);
                }
            }
            expected.push(best);
        }
        let acts: Vec<_> = quant.iter().map(Vec::as_slice).collect();
        let mut scratch = vec![0.; 16 * 256];
        for nl in 1..=16 {
            let mut best = vec![(0, 0.); nl];
            assert!(gemv_lanes_top1(
                ty,
                k,
                &packed,
                &acts[..nl],
                &mut scratch,
                &mut best
            ));
            for (a, b) in best.iter().zip(&expected) {
                assert_eq!((a.0, a.1.to_bits()), (b.0, b.1.to_bits()));
            }
        }
        packed.fill(0);
        let mut best = [(1, 1.)];
        assert!(gemv_lanes_top1(
            ty,
            k,
            &packed,
            &acts[..1],
            &mut scratch,
            &mut best
        ));
        assert_eq!(best[0], (0, 0.));
    }
}

#[cfg(all(draft_asm, target_os = "linux"))]
#[test]
fn minicpm5_paired_q_gate_bitwise() {
    let (k, n, ty) = (2048, if wave14_range() { 8192 } else { 4096 }, QType::Q4K);
    let mut rng = Rng::new(0x2048_4096);
    let act = random_act(ty.act(), k, &mut rng);
    let mut pack = || {
        let source = random_rows(ty, n, k, &mut rng);
        let mut packed = vec![0; source.len()];
        repack(ty, &source, &mut packed, n, k);
        packed
    };
    let (q, gate) = (pack(), pack());
    let mut a = vec![f32::NAN; n];
    let mut b = a.clone();
    // Exercise nonuniform row partitions as well as the final panel.
    for r in [0..584, 584..n - 8, n - 8..n, 0..n] {
        let offset = r.start * ty.row_bytes(k);
        // SAFETY: disjoint whole panels, full input row and separate outputs.
        let used = unsafe {
            try_q_gate_q4(
                q[offset..].as_ptr(),
                gate[offset..].as_ptr(),
                act.as_ptr(),
                a[r.clone()].as_mut_ptr(),
                b[r.clone()].as_mut_ptr(),
                r.len(),
            )
        };
        assert_eq!(used, fused::enabled() && split_quant_supported());
        if !used {
            return;
        }
    }
    for (packed, actual) in [(q, a), (gate, b)] {
        let mut expected = vec![0.; n];
        gemv(ty, k, &mut expected, &packed, &act);
        for (x, y) in actual.iter().zip(expected) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}

#[test]
fn wave13_expert_dispatch_matches_ggml() {
    let mut rng = Rng::new(0x13_1d);
    for ty in [QType::Q4K, QType::Q5K, QType::Q6K] {
        for k in [512, 2048, 2560, 3072, 4096] {
            let act = random_act(ActType::Q8K, k, &mut rng);
            for n in [8, 64, 256, 512, 2048] {
                let rows = random_rows(ty, n, k, &mut rng);
                let mut packed = vec![0; rows.len()];
                repack(ty, &rows, &mut packed, n, k);
                let mut want = vec![0.0; n];
                let mut got = vec![f32::NAN; n];
                gemv(ty, k, &mut want, &packed, &act);
                // SAFETY: complete packed panels, one Q8_K activation and n outputs.
                unsafe {
                    gemv_expert_1lane_raw(
                        ty,
                        k,
                        got.as_mut_ptr(),
                        packed.as_ptr(),
                        act.as_ptr(),
                        n,
                    );
                }
                for (i, (a, b)) in got.iter().zip(want).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{ty:?} {k}x{n} row {i}");
                }
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires Apple GPU"]
fn metal_projections() {
    let mut rng = Rng::new(321);
    let (n, k) = (1024, 2048);
    for q in [QType::Q4K, QType::Q6K, QType::Q8_0] {
        let src = random_rows(q, n, k, &mut rng);
        let mut w = vec![0; src.len()];
        repack(q, &src, &mut w, n, k);
        for m in [1, 4, 16, 36, 128] {
            let x: Vec<_> = (0..m * k).map(|_| rng.f32() * 2. - 1.).collect();
            let mut a = vec![0; m * q.act().bytes(k)];
            let mut cpu = vec![0.; m * n];
            let mut gpu = cpu.clone();
            // SAFETY: contiguous inputs and outputs have exactly m complete rows.
            unsafe {
                if m == 1 {
                    quantize_row_raw(q.act(), x.as_ptr(), a.as_mut_ptr(), k);
                } else {
                    for t in (0..m).step_by(4) {
                        quantize_mat4_raw(
                            q.act(),
                            x.as_ptr().add(t * k),
                            a.as_mut_ptr().add(t * q.act().bytes(k)),
                            k,
                        );
                    }
                }
            }
            let now = std::time::Instant::now();
            unsafe {
                if m == 1 {
                    gemv_raw(q, k, cpu.as_mut_ptr(), w.as_ptr(), a.as_ptr(), n);
                } else {
                    gemm_raw(q, k, cpu.as_mut_ptr(), n, w.as_ptr(), a.as_ptr(), m, n);
                }
            }
            let elapsed = now.elapsed();
            let mut ops = [metal::Projection {
                q,
                k,
                weights: &w,
                activations: &a,
                output: &mut gpu,
            }];
            if m > 1 && sme_enabled() {
                let now = std::time::Instant::now();
                assert!(sme::project(m, false, &mut ops[0]));
                eprintln!("{q:?} M={m} SME {:?}", now.elapsed());
                assert!(cpu
                    .iter()
                    .zip(ops[0].output.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                ops[0].output.fill(f32::NAN);
            }
            assert!(metal::execute(m, false, &mut ops));
            let now = std::time::Instant::now();
            assert!(metal::execute(m, false, &mut ops));
            let duration = now.elapsed();
            let diff = cpu
                .iter()
                .zip(&gpu)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            eprintln!(
                "{q:?} M={m} CPU {elapsed:?} GPU {duration:?} mismatches {diff}, first {:?} {:?}",
                cpu[0], gpu[0]
            );
            assert_eq!(diff, 0);
            if m == 4 {
                // Routed and speculative rows are independently quantized
                // GEMVs. Q4_K has a different epilogue for dense GEMM.
                let acts: Vec<_> = (0..4).map(|_| random_act(q.act(), k, &mut rng)).collect();
                let ptrs = std::array::from_fn(|i| acts[i].as_ptr());
                // SAFETY: exactly four rows of each quantized type.
                unsafe {
                    interleave_rows4_raw(q.act(), &ptrs, a.as_mut_ptr(), k);
                    for (row, &act) in cpu.chunks_mut(n).zip(&ptrs) {
                        gemv_raw(q, k, row.as_mut_ptr(), w.as_ptr(), act, n);
                    }
                }
                let mut other = vec![0.; m * n];
                let mut pair = [
                    metal::Projection {
                        q,
                        k,
                        weights: &w,
                        activations: &a,
                        output: &mut gpu,
                    },
                    metal::Projection {
                        q,
                        k,
                        weights: &w,
                        activations: &a,
                        output: &mut other,
                    },
                ];
                if sme_enabled() {
                    assert!(sme::project(m, true, &mut pair[0]));
                    assert!(cpu
                        .iter()
                        .zip(pair[0].output.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    pair[0].output.fill(f32::NAN);
                }
                assert!(metal::execute(m, true, &mut pair));
                for y in [gpu, other] {
                    assert!(cpu.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires SME2"]
fn router_fmopa() {
    let mut rng = Rng::new(3421);
    for (m, n, k) in [
        (16, 16, 256),
        (64, 32, 1536),
        (256, 64, 2048),
        (256, 160, 2048),
        (256, 64, 4096),
    ] {
        let x: Vec<_> = (0..m * k).map(|_| rng.f32() * 2. - 1.).collect();
        let w: Vec<_> = (0..n * k).map(|_| rng.f32() * 2. - 1.).collect();
        let stride = n + 13;
        let mut cpu = vec![1.0; m * stride];
        let mut sme = cpu.clone();
        let start = std::time::Instant::now();
        // SAFETY: all row extents, stride padding and K are allocated above.
        unsafe {
            for _ in 0..10 {
                for t in 0..m {
                    for r in 0..n {
                        cpu[t * stride + r] = ffi::oxe_vec_dot_f32(
                            k as i32,
                            w.as_ptr().add(r * k),
                            x.as_ptr().add(t * k),
                        );
                    }
                }
            }
            let neon = start.elapsed();
            let start = std::time::Instant::now();
            for _ in 0..10 {
                assert!(sme_router(
                    x.as_ptr(),
                    w.as_ptr(),
                    sme.as_mut_ptr(),
                    stride,
                    m,
                    n,
                    k
                ));
            }
            eprintln!("{m}x{n}x{k}: NEON {neon:?}, FMOPA {:?}", start.elapsed());
        }
        assert!(cpu.iter().zip(sme).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "run separately with OXE_METAL=on and OXE_METAL=sme"]
fn expert_pair_tail() {
    const K: usize = 2048;
    const N: usize = 512;
    let mut rng = Rng::new(576);
    for ty in [QType::Q4K, QType::Q6K] {
        let [gate, up] = std::array::from_fn(|_| {
            let raw = random_rows(ty, N, K, &mut rng);
            let mut packed = vec![0; raw.len()];
            repack(ty, &raw, &mut packed, N, K);
            packed
        });
        for m in [9, 33] {
            let acts: Vec<_> = (0..m).map(|_| random_act(ty.act(), K, &mut rng)).collect();
            let inputs: Vec<_> = acts.iter().map(|x| x.as_ptr()).collect();
            let mut g = vec![f32::NAN; m * N];
            let mut u = g.clone();
            let ptrs = |v: &mut [f32]| {
                v.as_chunks_mut::<N>()
                    .0
                    .iter_mut()
                    .map(|x| x.as_mut_ptr())
                    .collect::<Vec<_>>()
            };
            // SAFETY: complete owned packed matrices, immutable input
            // vectors, and separate output storage for every lane.
            assert!(unsafe {
                metal::expert_pair(
                    ty,
                    gate.as_ptr(),
                    up.as_ptr(),
                    &inputs,
                    &ptrs(&mut g),
                    &ptrs(&mut u),
                )
            });
            for (w, y) in [(&gate, g), (&up, u)] {
                for (a, row) in acts.iter().zip(y.as_chunks::<N>().0) {
                    let mut expected = vec![0.; N];
                    gemv(ty, K, &mut expected, w, a);
                    assert!(
                        expected
                            .iter()
                            .zip(row)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{ty:?}, {m} lanes"
                    );
                }
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn sme_scaled_panels_match_neon() {
    if !sme_enabled() {
        return;
    }
    let mut rng = Rng::new(601);
    let (n, k) = (48, 3072);
    for q in [QType::Q4K, QType::Q6K, QType::Q8_0] {
        let src = random_rows(q, n, k, &mut rng);
        let mut weights = vec![0; src.len()];
        repack(q, &src, &mut weights, n, k);
        for m in [4, 8, 12, 16, 20, 32, 124, 128] {
            let x: Vec<_> = (0..m * k).map(|_| rng.f32() * 2. - 1.).collect();
            let mut activations = mat_act(q.act(), &x, m, k);
            let mut expected = vec![0.; m * n];
            let mut actual = vec![0.; m * n];
            // SAFETY: m complete mat4 rows and n packed columns, each k codes.
            unsafe {
                gemm_raw(
                    q,
                    k,
                    expected.as_mut_ptr(),
                    n,
                    weights.as_ptr(),
                    activations.as_ptr(),
                    m,
                    n,
                );
            }
            for lanes in [false, true] {
                if lanes {
                    let rb = q.act().bytes(k);
                    for (g, block) in activations.chunks_exact_mut(4 * rb).enumerate() {
                        let acts: [_; 4] =
                            std::array::from_fn(|_| random_act(q.act(), k, &mut rng));
                        for (i, a) in acts.iter().enumerate() {
                            let off = (4 * g + i) * n;
                            gemv(q, k, &mut expected[off..off + n], &weights, a);
                        }
                        let ptrs = acts.each_ref().map(|a| a.as_ptr());
                        // SAFETY: all four complete rows live through the copy.
                        unsafe {
                            interleave_rows4_raw(q.act(), &ptrs, block.as_mut_ptr(), k);
                        }
                    }
                }
                actual.fill(f32::NAN);
                assert!(sme::project(
                    m,
                    lanes,
                    &mut metal::Projection {
                        q,
                        k,
                        weights: &weights,
                        activations: &activations,
                        output: &mut actual
                    }
                ));
                for (j, (a, b)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{q:?} m={m} lanes={lanes} index={j}"
                    );
                }
            }
        }
    }
}

#[cfg(draft_asm)]
#[test]
fn minicpm5_down_expert_strict() {
    if !split_quant_supported() || !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    assert!(minicpm5::expert_supported());
    let mut rng = Rng::new(773);
    let mut panel = |ty: QType, n, k| {
        let mut src = random_rows(ty, n, k, &mut rng);
        if k == 512 {
            let off = if ty == QType::Q6K { 208 } else { 0 };
            for (b, d) in src
                .chunks_exact_mut(ty.block_bytes())
                .zip([0u16, 1, 0x8000, 0x7bff, 0x8400])
            {
                b[off..off + 2].copy_from_slice(&d.to_le_bytes());
            }
        }
        let mut p = vec![0; src.len()];
        repack(ty, &src, &mut p, n, k);
        p
    };
    let g = panel(QType::Q4K, 512, 2048);
    let u = panel(QType::Q4K, 512, 2048);
    let downs = [panel(QType::Q4K, 2048, 512), panel(QType::Q6K, 2048, 512)];
    let acts: Vec<_> = (0..16)
        .map(|_| random_act(ActType::Q8K, 2048, &mut rng))
        .collect();
    let a: Vec<_> = acts.iter().map(|x| x.as_ptr()).collect();
    let mut gate = vec![[0.; 256]; 16];
    let mut up = gate.clone();
    let mut q = vec![[0u8; 584]; 16];
    let gp: Vec<_> = gate.iter_mut().map(|x| x.as_mut_ptr()).collect();
    let uptr: Vec<_> = up.iter_mut().map(|x| x.as_mut_ptr()).collect();
    let qp: Vec<_> = q.iter_mut().map(|x| x.as_mut_ptr()).collect();
    let ap: Vec<_> = qp.iter().map(|x| x.cast_const()).collect();
    for (ty, d) in [QType::Q4K, QType::Q6K].into_iter().zip(downs) {
        for m in 1..=16 {
            let mut want = vec![[0.; 2048]; m];
            let mut got = vec![[f32::NAN; 2048]; m];
            let yp: Vec<_> = got.iter_mut().map(|x| x.as_mut_ptr()).collect();
            let wp: Vec<_> = want.iter_mut().map(|x| x.as_mut_ptr()).collect();
            // SAFETY: all pointer tables backed by independent full rows above.
            let reference = |inputs: &[*const u8]| unsafe {
                assert!(wave10::expert::<512>(
                    QType::Q4K,
                    g.as_ptr(),
                    u.as_ptr(),
                    inputs,
                    &gp[..m],
                    &uptr[..m],
                    &qp[..m]
                ));
                assert!(gemv_lanes_raw(ty, 512, &wp, d.as_ptr(), &ap[..m], 2048));
            };
            // SAFETY: same complete matrices and lane count as the reference.
            let native = |inputs: &[*const u8]| unsafe {
                if m <= 2 {
                    assert!(minicpm5::expert(
                        ty,
                        g.as_ptr(),
                        u.as_ptr(),
                        d.as_ptr(),
                        inputs,
                        &yp
                    ));
                } else {
                    assert!(wave10::expert::<512>(
                        QType::Q4K,
                        g.as_ptr(),
                        u.as_ptr(),
                        inputs,
                        &gp[..m],
                        &uptr[..m],
                        &qp[..m]
                    ));
                    assert!(minicpm5::down(ty, d.as_ptr(), &ap[..m], &yp));
                }
            };
            reference(&a[..m]);
            native(&a[..m]);
            // Also enter the standalone down ABI at T=1 and T=2.
            if m <= 2 {
                let mut single = [0.; 2048];
                for i in 0..m {
                    gemv(ty, 512, &mut single, &d, &q[i]);
                    assert!(single
                        .iter()
                        .zip(&got[i])
                        .all(|(x, y)| x.to_bits() == y.to_bits()));
                }
                // SAFETY: same complete Q8_K rows and disjoint outputs.
                assert!(unsafe { minicpm5::down(ty, d.as_ptr(), &ap[..m], &yp) });
            }
            for (i, (v, w)) in got.iter().flatten().zip(want.iter().flatten()).enumerate() {
                assert_eq!(v.to_bits(), w.to_bits(), "{ty:?} T={m} i={i} {v} {w}");
            }
            if m == 2 {
                // A zero block must clear only its own interleaved stripes and sums.
                let zero = [0u8; 2336];
                for inputs in [[zero.as_ptr(), a[1]], [a[0], zero.as_ptr()]] {
                    reference(&inputs);
                    native(&inputs);
                    for (v, w) in got.iter().flatten().zip(want.iter().flatten()) {
                        assert_eq!(v.to_bits(), w.to_bits());
                    }
                }
            }
            if !cfg!(debug_assertions) && m.is_power_of_two() {
                cpm5_times(
                    &format!("{ty:?} T={m}"),
                    || reference(&a[..m]),
                    || native(&a[..m]),
                    20,
                );
                // Compare one residual normalization feeding one complete expert.
                let mut row = || (0..2048).map(|_| rng.f32() * 2. - 1.).collect::<Vec<_>>();
                let w = row();
                let x: Vec<_> = (0..m).map(|_| row()).collect();
                let r: Vec<_> = (0..m).map(|_| row()).collect();
                let mut old = vec![[0u8; 2336]; m];
                let mut new = old.clone();
                let mut t = row();
                let mut norm = row();
                let mut out = row();
                let mut tile = [0.; 256];
                cpm5_times(
                    &format!("{ty:?}+norm T={m}"),
                    || {
                        let mut inputs = [std::ptr::null(); 16];
                        for i in 0..m {
                            for ((val, &left), &right) in t.iter_mut().zip(&x[i]).zip(&r[i]) {
                                *val = left + right;
                            }
                            ops::rms_norm_mul(&t, &w, &mut norm, 1e-5);
                            quantize_act(ActType::Q8K, &norm, &mut old[i]);
                            inputs[i] = old[i].as_ptr();
                        }
                        reference(&inputs[..m]);
                    },
                    || {
                        let mut inputs = [std::ptr::null(); 16];
                        for i in 0..m {
                            out.copy_from_slice(&x[i]);
                            assert!(minicpm5::residual(
                                &mut out,
                                Some(&r[i]),
                                &w,
                                &mut new[i],
                                &mut tile,
                                1e-5
                            ));
                            inputs[i] = new[i].as_ptr();
                        }
                        native(&inputs[..m]);
                    },
                    20,
                );
                assert_eq!(old, new);
                assert!(got
                    .iter()
                    .flatten()
                    .zip(want.iter().flatten())
                    .all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
    }
}

#[cfg(draft_asm)]
fn cpm5_times(name: &str, mut old: impl FnMut(), mut new: impl FnMut(), reps: u32) {
    let time = |f: &mut dyn FnMut()| {
        let start = std::time::Instant::now();
        for _ in 0..reps {
            f();
        }
        start.elapsed().as_secs_f64() * 1e6 / f64::from(reps)
    };
    let mut a = [0.; 7];
    let mut b = a;
    for i in 0..7 {
        a[i] = time(&mut old);
        b[i] = time(&mut new);
    }
    a.sort_by(f64::total_cmp);
    b.sort_by(f64::total_cmp);
    eprintln!("{name} {:.3} -> {:.3} us {:.3}x", a[3], b[3], a[3] / b[3]);
}

#[cfg(draft_asm)]
#[test]
fn minicpm5_norm_strict() {
    if !split_quant_supported() {
        return;
    }
    let mut rng = Rng::new(981);
    let mut random = |n| (0..n).map(|_| rng.f32() * 2. - 1.).collect::<Vec<_>>();
    let ep = random(17 * 2048);
    let p = random(16);
    let w = random(2048);
    let mut x = random(2048);
    let r = random(2048);
    let mut y = vec![0.; 2048];
    let mut tile = vec![0.; 2048];
    let mut want = [0u8; 2336];
    let mut got = want;
    let eps = 1e-5;
    for k in 1..=16 {
        let mut reference = || {
            for i in 0..2048 {
                let mut s = ep[i] * p[0];
                for j in 1..k {
                    s += ep[j * 2048 + i] * p[j];
                }
                y[i] = (s + ep[16 * 2048 + i] * 0.37) + x[i];
            }
            ops::rms_norm_mul_q8k(&y, &w, &mut want, &mut [0.; 256], eps);
        };
        let mut out = x.clone();
        let mut native = || {
            assert!(minicpm5::reduce(
                &ep,
                2048,
                false,
                Some(&x),
                &p[..k],
                0.37,
                &w,
                &mut got,
                &mut out,
                &mut tile,
                eps
            ))
        };
        reference();
        native();
        assert!(out.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(got, want);
        let mut padded = vec![f32::NAN; 17 * 2064];
        for (src, dst) in ep
            .as_chunks::<2048>()
            .0
            .iter()
            .zip(padded.as_chunks_mut::<2064>().0)
        {
            dst[..2048].copy_from_slice(src);
        }
        assert!(minicpm5::reduce(
            &padded,
            2064,
            true,
            Some(&x),
            &p[..k],
            0.37,
            &w,
            &mut got,
            &mut out,
            &mut tile,
            eps
        ));
        assert!(out.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(got, want);
    }
    for magnitude in [None, Some(0.), Some(1e-18), Some(1.), Some(1e18)] {
        let mut res = r.clone();
        if let Some(v) = magnitude {
            for (i, t) in x.iter_mut().enumerate() {
                *t = if i % 2 == 0 { -v } else { v };
            }
            res.fill(0.);
        }
        let w = if magnitude.is_some() {
            vec![1.; 2048]
        } else {
            w.clone()
        };
        let mut norm = vec![0.; 2048];
        for i in 0..2048 {
            y[i] = x[i] + res[i];
        }
        ops::rms_norm_mul(&y, &w, &mut norm, eps);
        quantize_act(ActType::Q8K, &norm, &mut want);
        // Route the same adversarial row through the final active slot,
        // with the residual already resident in the destination.
        let mut slots = vec![0.; 17 * 2048];
        slots[15 * 2048..16 * 2048].copy_from_slice(&x);
        let mut reduced = res.clone();
        got.fill(0x55);
        assert!(minicpm5::reduce(
            &slots,
            2048,
            true,
            None,
            &[1.; 16],
            1.,
            &w,
            &mut got,
            &mut reduced,
            &mut tile,
            eps
        ));
        assert!(tile
            .iter()
            .zip(&norm)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(reduced
            .iter()
            .zip(&y)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(got, want);
        for size in [256, 2048] {
            got.fill(0x55);
            let mut out = x.clone();
            assert!(minicpm5::residual(
                &mut out,
                Some(&res),
                &w,
                &mut got,
                &mut tile[..size],
                eps
            ));
            assert!(out.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
            if size == 2048 {
                assert!(tile
                    .iter()
                    .zip(&norm)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            assert_eq!(got, want);
        }
    }
}

#[cfg(draft_asm)]
#[test]
#[ignore = "native timing"]
fn minicpm5_norm_bench() {
    assert!(minicpm5::supported());
    let mut rng = Rng::new(77);
    let mut random = |n| (0..n).map(|_| rng.f32() * 2. - 1.).collect::<Vec<_>>();
    let x = random(2048);
    let r = random(2048);
    let w = random(2048);
    let mut y = vec![0.; 2048];
    let mut norm = y.clone();
    let mut tile = vec![0.; 256];
    let mut q = [0; 2336];
    let mut dst = q;
    let mut out = x.clone();
    let ep = random(17 * 2048);
    let p = random(16);
    let mut padded = vec![0.; 17 * 2064];
    for (src, dst) in ep
        .as_chunks::<2048>()
        .0
        .iter()
        .zip(padded.as_chunks_mut::<2064>().0)
    {
        dst[..2048].copy_from_slice(src);
    }
    cpm5_times(
        "reduce 8192 B vs 8256 B",
        || {
            assert!(minicpm5::reduce(
                &ep,
                2048,
                false,
                Some(&x),
                &p,
                1.,
                &w,
                &mut q,
                &mut y,
                &mut norm,
                1e-5
            ))
        },
        || {
            assert!(minicpm5::reduce(
                &padded,
                2064,
                false,
                Some(&x),
                &p,
                1.,
                &w,
                &mut dst,
                &mut out,
                &mut tile,
                1e-5
            ))
        },
        512,
    );
    assert_eq!(q, dst);
    for m in [1, 2, 4, 8, 16] {
        cpm5_times(
            &format!("norm T={m}"),
            || {
                for _ in 0..m {
                    for i in 0..2048 {
                        y[i] = x[i] + r[i];
                    }
                    ops::rms_norm_mul(&y, &w, &mut norm, 1e-5);
                    quantize_act(ActType::Q8K, &norm, &mut q);
                }
            },
            || {
                for _ in 0..m {
                    out.copy_from_slice(&x);
                    assert!(minicpm5::residual(
                        &mut out,
                        Some(&r),
                        &w,
                        &mut dst,
                        &mut tile,
                        1e-5
                    ));
                }
            },
            100,
        );
        assert_eq!(q, dst);
    }
}

#[cfg(target_os = "linux")]
mod tsunami {
    use super::*;

    #[cfg(draft_asm)]
    unsafe extern "C" {
        fn oxe_w14_slice(
            ty: i32,
            k: i32,
            out: *mut f32,
            w: *const u8,
            x: *const u8,
            n: i32,
        ) -> bool;
    }

    #[cfg(draft_asm)]
    #[test]
    fn apple_streaming_requires_explicit_opt_in() {
        let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") else {
            return;
        };
        let ids: Vec<_> = info
            .lines()
            .filter_map(|line| {
                let (key, value) = line.split_once(':')?;
                (key.trim() == "CPU implementer").then(|| value.trim())
            })
            .collect();
        if !ids.is_empty() && ids.iter().all(|id| *id == "0x61") {
            assert_eq!(
                wave14_range(),
                std::env::var("OXE_W14_RANGE").as_deref() == Ok("on")
            );
        }
    }

    fn weights(ty: QType, k: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
        let mut rng = Rng::new(321);
        let act = random_act(ty.act(), k, &mut rng);
        let rows = random_rows(ty, 64, k, &mut rng);
        let mut tile = vec![0; rows.len()];
        repack(ty, &rows, &mut tile, 64, k);
        (tile.repeat(n.div_ceil(64)), act)
    }

    fn slice_widths(k: usize) -> std::collections::BTreeSet<usize> {
        let mut widths = std::collections::BTreeSet::from([64, 8192, 296, 584, 592, 1168, 1176]);
        for workers in [6, 7, 8, 9, 10, 12] {
            for rows in [2048usize, 4096, 6144, 8192, 130560, 151936, 248320] {
                if rows > 8192 && k != 2048 {
                    continue;
                }
                widths.insert(rows / 8 / workers * 8);
                widths.insert((rows / 8).div_ceil(workers) * 8);
            }
        }
        widths
    }

    // Run twice in separate builds. Emit raw FP32 bits, including signed zero.
    #[test]
    #[ignore = "see tests/tsunami.sh"]
    fn portable_snapshot() {
        fn emit(values: &[f32]) {
            println!(
                "bits {:?}",
                values.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
        // Compare complete paired projections against the assembly-off
        // reference, including short K/V partitions and mixed V weights.
        for (n, vty) in [
            (16, QType::Q4K),
            (24, QType::Q6K),
            (256, QType::Q6K),
            (4096, QType::Q4K),
        ] {
            let (k, x) = weights(QType::Q4K, 2048, n);
            let (v, _) = weights(vty, 2048, n);
            let mut ko = vec![0.; n];
            let mut vo = vec![0.; n];
            if cfg!(draft_asm) && split_quant_supported() && fused::enabled() && wave14_range() {
                let kernel = if vty == QType::Q4K {
                    try_q_gate_q4
                } else {
                    try_k4_v6
                };
                // SAFETY: whole panels, one packed activation, disjoint destinations.
                assert!(unsafe {
                    kernel(
                        k.as_ptr(),
                        v.as_ptr(),
                        x.as_ptr(),
                        ko.as_mut_ptr(),
                        vo.as_mut_ptr(),
                        n,
                    )
                });
            } else {
                gemv(QType::Q4K, 2048, &mut ko, &k, &x);
                gemv(vty, 2048, &mut vo, &v, &x);
            }
            emit(&ko);
            emit(&vo);
        }
        for ty in [QType::Q4K, QType::Q6K] {
            let widths = slice_widths(2048);
            let (w, x) = weights(ty, 2048, *widths.last().unwrap());
            for n in widths {
                let mut out = vec![0.; n];
                // SAFETY: allocation covers the largest rounded panel count.
                unsafe {
                    gemv_1lane_raw(ty, 2048, out.as_mut_ptr(), w.as_ptr(), x.as_ptr(), n);
                }
                emit(&out);
            }
            if ty == QType::Q4K {
                let mut rng = Rng::new(1);
                let xs: Vec<_> = (0..16)
                    .map(|_| random_act(ty.act(), 2048, &mut rng))
                    .collect();
                let acts: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
                for t in 1..=16 {
                    let mut out = vec![0.; 584 * t];
                    let outs: Vec<_> = out
                        .as_chunks_mut::<584>()
                        .0
                        .iter_mut()
                        .map(|y| y.as_mut_ptr())
                        .collect();
                    // SAFETY: independent 584-row outputs and full activation rows.
                    assert!(unsafe {
                        gemv_lanes_raw(ty, 2048, &outs, w.as_ptr(), &acts[..t], 584)
                    });
                    emit(&out);
                }
            }
        }
    }

    #[cfg(draft_asm)]
    #[test]
    fn minicpm5_projection_slices_have_no_wave12_fallbacks() {
        if !wave14_range() || !minicpm5::expert_supported() {
            return;
        }
        let mut shapes = std::collections::BTreeSet::new();
        for (expert, k, rows) in [
            (false, 2048, 4096usize), // Q and gate
            (false, 2048, 256),       // K and V
            (false, 4096, 2048),      // O
            (true, 2048, 512),        // routed gate and up
            (true, 512, 2048),        // routed down
        ] {
            for nt in [7, 8, 10, 11, 12] {
                for tid in 0..nt {
                    let edge = |i| rows / 8 * i / nt;
                    shapes.insert((expert, k, 8 * (edge(tid + 1) - edge(tid))));
                }
            }
        }
        for nt in [7, 8, 10, 11, 12] {
            let rem = 16 % nt;
            for (k, expert_rows, group, experts) in
                [(2048usize, 512usize, 16usize, rem), (512, 2048, 8, rem + 1)]
            {
                let total = expert_rows * experts / group;
                for tid in 0..nt {
                    let start = total * tid / nt * group;
                    let end = total * (tid + 1) / nt * group;
                    for e in 0..rem {
                        let base = e * expert_rows;
                        let rows = (base + expert_rows)
                            .min(end)
                            .saturating_sub(base.max(start));
                        if rows != 0 {
                            shapes.insert((true, k, rows));
                        }
                    }
                }
            }
        }
        for nc in [8, 16, 24, 32] {
            shapes.insert((false, 2048, nc));
        }
        for nc in [8, 16, 24, 64, 256, 512, 2048] {
            shapes.insert((true, 2048, nc));
            shapes.insert((true, 512, nc));
        }
        let mut rng = Rng::new(0x0870_015b);
        for (expert, k, nc) in shapes {
            for (ty, code) in [(QType::Q4K, 4), (QType::Q6K, 6)] {
                let act = random_act(ActType::Q8K, k, &mut rng);
                let src = random_rows(ty, nc, k, &mut rng);
                let mut w = vec![0; src.len()];
                repack(ty, &src, &mut w, nc, k);
                let mut want = vec![0.; nc];
                gemv(ty, k, &mut want, &w, &act);
                let mut out = vec![f32::NAN; nc + 2];
                // SAFETY: exactly nc packed weight rows, one activation and
                // nc separate output floats between two sentinels.
                let used = unsafe {
                    let y = out[1..].as_mut_ptr();
                    if expert {
                        try_gemv_expert_1lane(ty, k, y, w.as_ptr(), act.as_ptr(), nc)
                    } else {
                        oxe_w14_slice(code, k as i32, y, w.as_ptr(), act.as_ptr(), nc as i32)
                    }
                };
                assert!(
                    used,
                    "missing native dispatch: {ty:?} {k}x{nc} expert={expert}"
                );
                assert!(out[0].is_nan() && out[nc + 1].is_nan());
                for (i, (a, b)) in out[1..=nc].iter().zip(want).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{ty:?} {k}x{nc} row {i}");
                }
            }
        }
    }

    #[cfg(draft_asm)]
    #[test]
    fn wave14_slices() {
        if !wave14_range() || !split_quant_supported() {
            return;
        }
        for (ty, code) in [(QType::Q4K, 4), (QType::Q6K, 6)] {
            for k in [2048, 2560, 3072, 4096] {
                let widths = slice_widths(k);
                let n = *widths.last().unwrap();
                let (w, x) = weights(ty, k, n);
                let mut expected = vec![0.; n];
                gemv(ty, k, &mut expected, &w, &x);
                for nc in widths {
                    let mut out = vec![f32::NAN; nc];
                    // SAFETY: whole panels, bounded by the largest tested span.
                    assert!(
                        unsafe {
                            oxe_w14_slice(
                                code,
                                k as i32,
                                out.as_mut_ptr(),
                                w.as_ptr(),
                                x.as_ptr(),
                                nc as i32,
                            )
                        },
                        "{ty:?} K={k} rows={nc}"
                    );
                    assert!(
                        out.iter()
                            .zip(&expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{ty:?} K={k} rows={nc}"
                    );
                }
            }
        }
    }

    #[cfg(draft_asm)]
    #[test]
    fn sigmoid_top16_bits() {
        let mut rng = Rng::new(160);
        for trial in 0..128 {
            let mut x = std::array::from_fn::<_, 160, _>(|_| rng.f32() * 20. - 10.);
            match trial {
                0 => x.fill(0.),
                1 => x[..24].fill(1000.),
                2 => x[..5].copy_from_slice(&[
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    -1000.,
                    -0.,
                ]),
                3 => x.fill(f32::NEG_INFINITY),
                _ => {}
            }
            let bias = std::array::from_fn::<_, 160, _>(|_| rng.f32() - 0.5);
            for b in [None, Some(bias.as_slice())] {
                let mut p = [0.; 160];
                let mut ids = [-1; 16];
                assert!(fused::sigmoid_top16(&x, b, &mut p, &mut ids));
                let mut reference = [0.; 160];
                ops::sigmoid(&x, &mut reference);
                assert_eq!(p.map(f32::to_bits), reference.map(f32::to_bits));
                if let Some(b) = b {
                    for i in 0..160 {
                        reference[i] += b[i];
                    }
                }
                let mut expected = [-1; 16];
                ops::argsort_top_k(&reference, 16, &mut expected, &mut [0; 160]);
                assert_eq!(ids, expected);
            }
        }
    }

    #[cfg(draft_asm)]
    #[test]
    #[ignore = "pin to one core and run with OXE_W14_RANGE=off and on"]
    fn bench_slices() {
        fn time(name: &str, n: u32, mut f: impl FnMut()) {
            let mut times = [0.; 11];
            for sample in &mut times {
                let start = std::time::Instant::now();
                for _ in 0..n {
                    f();
                }
                *sample = start.elapsed().as_secs_f64() * 1e6 / f64::from(n);
            }
            times.sort_by(f64::total_cmp);
            eprintln!("{name} {:.3} us", times[5]);
        }
        for (ty, n) in [(QType::Q4K, 584), (QType::Q6K, 18656), (QType::Q4K, 4096)] {
            let (w, x) = weights(ty, 2048, n);
            let gate = w.clone();
            let mut out = vec![0.; n];
            let mut g = out.clone();
            // SAFETY: fixed K and complete panels in separate allocations.
            time(
                &format!("{ty:?} {n}"),
                if n > 4096 { 12 } else { 100 },
                || unsafe {
                    if n == 4096 {
                        assert!(try_q_gate_q4(
                            w.as_ptr(),
                            gate.as_ptr(),
                            x.as_ptr(),
                            out.as_mut_ptr(),
                            g.as_mut_ptr(),
                            n
                        ));
                    } else {
                        gemv_1lane_raw(ty, 2048, out.as_mut_ptr(), w.as_ptr(), x.as_ptr(), n);
                    }
                },
            );
        }
        let mut rng = Rng::new(123);
        let x = std::array::from_fn::<_, 160, _>(|_| rng.f32() * 10. - 5.);
        let b = std::array::from_fn::<_, 160, _>(|_| rng.f32());
        let mut p = [0.; 160];
        let mut ids = [0; 16];
        time("router reference", 10000, || {
            ops::sigmoid(&x, &mut p);
            let scores = std::array::from_fn::<_, 160, _>(|i| p[i] + b[i]);
            ops::argsort_top_k(&scores, 16, &mut ids, &mut [0; 160]);
        });
        time("router native", 10000, || {
            assert!(fused::sigmoid_top16(&x, Some(&b), &mut p, &mut ids))
        });
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn pld_peaks_preserve_probability_bits() {
    let scores = [1., 4., 2., 3., 5., 8., 0., 0.];
    let (mut wp, mut dp) = ([0.; 8], [0.; 8]);
    let (mut plain, mut tapped) = ([0; 8], [0; 8]);
    let mut peaks = [-1; 3];
    // SAFETY: both rows and scratch buffers contain eight elements, peaks holds three indices.
    unsafe {
        ffi::oxe_attn_softmax_row_f16(
            scores.as_ptr(),
            5,
            8,
            0.5,
            wp.as_mut_ptr(),
            dp.as_mut_ptr(),
            plain.as_mut_ptr(),
            8,
        );
        ffi::oxe_attn_softmax_row_f16_peaks(
            scores.as_ptr(),
            5,
            8,
            0.5,
            wp.as_mut_ptr(),
            dp.as_mut_ptr(),
            tapped.as_mut_ptr(),
            8,
            peaks.as_mut_ptr(),
        );
    }
    assert_eq!(peaks, [4, 1, 3]);
    assert_eq!(plain, tapped);
}

#[cfg(draft_asm)]
#[path = "dspark_tests.rs"]
mod dspark;

#[test]
fn titan_verify_panel_tails() {
    let mut rng = Rng::new(0x715a);
    for ty in [QType::Q4K, QType::Q5K, QType::Q6K, QType::Q8_0] {
        for k in [512, 2048, 4096] {
            // Include the long-slice dispatch boundaries as well as an
            // incomplete last panel (Q8_0 works in whole groups of four).
            let rows = match ty {
                QType::Q4K => 256,
                QType::Q8_0 => 2048,
                _ => 24,
            };
            let source = random_rows(ty, rows, k, &mut rng);
            let mut packed = vec![0; source.len()];
            repack(ty, &source, &mut packed, rows, k);
            let acts: Vec<_> = (0..64).map(|_| random_act(ty.act(), k, &mut rng)).collect();
            let inputs: Vec<_> = acts.iter().map(|a| a.as_ptr()).collect();
            let mut expected = vec![vec![0.; rows]; 64];
            for (y, a) in expected.iter_mut().zip(&acts) {
                gemv(ty, k, y, &packed, a);
            }
            for m in (1..=16).chain([17, 24, 31, 32, 47, 48, 63, 64]) {
                for n in [rows, if ty == QType::Q8_0 { 20 } else { 19 }] {
                    let mut result = vec![vec![f32::NAN; rows + 1]; m];
                    let outs: Vec<_> = result.iter_mut().map(|r| r.as_mut_ptr()).collect();
                    // SAFETY: each input covers K, packed includes the final group
                    // and every distinct destination has space for n and a sentinel.
                    assert!(unsafe {
                        gemv_lanes_raw(ty, k, &outs, packed.as_ptr(), &inputs[..m], n)
                    });
                    for (out, reference) in result.iter().zip(&expected) {
                        for j in 0..n {
                            assert_eq!(
                                out[j].to_bits(),
                                reference[j].to_bits(),
                                "{ty:?} K={k} M={m} rows={n} j={j}"
                            );
                        }
                        assert!(out[n..].iter().all(|x| x.is_nan()));
                    }
                }
            }
        }
    }
}

// Exercise the contracted leaf even when this compiler emits a split minimum.
#[cfg(all(draft_asm, target_os = "linux"))]
#[test]
fn q5_fused_decode_matches_wide_minimum() {
    unsafe extern "C" {
        fn oxe_w14_q5_fused(k: i32, out: *mut f32, w: *const u8, a: *const u8, rows: i32);
        fn oxe_wide5_1(
            w: *const u8,
            a: *const u8,
            gather: *const u8,
            out: *mut f32,
            blocks: i32,
            groups: i32,
            fused: i32,
        );
    }
    let gather: [u8; 48] = [
        0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19, 8, 9, 10, 11, 8, 9, 10, 11, 20, 21,
        22, 23, 20, 21, 22, 23, 0, 0, 0, 0, 252, 252, 252, 252, 0, 0, 0, 0, 252, 252, 252, 252,
    ];
    let mut rng = Rng::new(7155);
    let ty = QType::Q5K;
    for k in [512, 768, 2048, 3072, 4096] {
        let rows = 264;
        let source = random_rows(ty, rows, k, &mut rng);
        let mut w = vec![0; source.len()];
        repack(ty, &source, &mut w, rows, k);
        let a = random_act(ty.act(), k, &mut rng);
        let mut reference = vec![0.; rows];
        let mut result = vec![f32::NAN; rows];
        // SAFETY: both leaves consume whole eight-row groups and K/256
        // blocks, the three gather vectors are complete and outputs disjoint.
        unsafe {
            oxe_wide5_1(
                w.as_ptr(),
                a.as_ptr(),
                gather.as_ptr(),
                reference.as_mut_ptr(),
                (k / 256) as i32,
                (rows / 8) as i32,
                1,
            );
            oxe_w14_q5_fused(
                k as i32,
                result.as_mut_ptr(),
                w.as_ptr(),
                a.as_ptr(),
                rows as i32,
            );
        }
        for (a, b) in reference.iter().zip(&result) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
