//! Thin FFI over the vendored ggml CPU kernels and the ported f32 ops
//! (see `vendor/ggml-subset/PROVENANCE.md` and `csrc/oxe_ops.cpp`).
//!
//! - Interleaved GEMVs: Q3_K / Q4_K / Q5_K / Q6_K (8 rows x 8-byte interleave, q8_K activations)
//!   and Q8_0 (4 rows x 8-byte interleave, q8_0 activations), plus their load-time repack.
//! - Activation quantisation (q8_K, q8_0) and embedding-row dequantisation.
//! - The ported decode ops (RMSNorm, softmax, delta-net step, conv, RoPE, attention, ...),
//!   which call ggml's own `vec.h`/`vec.cpp` helpers for bit-exactness with llama.cpp.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use int8_gemm::{sme_enabled, sme_router};

pub mod adaptive;
pub mod exact_delta;
pub mod forest;
pub mod forge;
pub mod glue;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod metal;
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
mod metal_policy;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod ordered;
pub mod packed_router;
pub mod router;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod sme;
pub mod witness;

use std::os::raw::c_int;

pub const QK_K: usize = 256;
pub const QK8_0: usize = 32;

/// Build flags the C/C++ subset was compiled with (recorded in reports).
pub const KERNEL_CFLAGS: &str = env!("OXE_KERNEL_CFLAGS");

/// `block_q8_K` from ggml-common.h.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}

impl Default for BlockQ8K {
    fn default() -> Self {
        BlockQ8K {
            d: 0.0,
            qs: [0; QK_K],
            bsums: [0; QK_K / 16],
        }
    }
}

pub const Q8K_BLOCK_BYTES: usize = 292;
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// The kernel entry points: `extern "C"` on aarch64 (the C/C++ objects built by build.rs); on any
/// other target (O-174: the stub-engine server for x86_64 CI) a Rust stub of the same signature
/// that panics if called, since no kernel exists there. The real model engine refuses to open on
/// such a target before any kernel could run (`model::load`).
macro_rules! ffi_decls {
    ($( $(#[$m:meta])* pub fn $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? ; )*) => {
        #[cfg(target_arch = "aarch64")]
        extern "C" {
            $( $(#[$m])* pub fn $name($($arg: $ty),*) $(-> $ret)?; )*
        }
        $(
            #[cfg(not(target_arch = "aarch64"))]
            // Stubs mirror the C symbol names, including quantization suffixes.
            #[allow(non_snake_case, unused_variables, clippy::missing_safety_doc, clippy::too_many_arguments)]
            $(#[$m])*
            pub unsafe fn $name($($arg: $ty),*) $(-> $ret)? {
                panic!("kernels-sys: {} is an aarch64 kernel; this build has none (stub engine only)", stringify!($name))
            }
        )*
    };
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct PlaneHit {
    pub score: f32,
    pub id: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlanePolicy {
    Off,
    Auto,
    On,
}

fn plane_policy(mode: Option<&str>) -> PlanePolicy {
    match mode
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "off" | "0" | "false" => PlanePolicy::Off,
        "on" => PlanePolicy::On,
        _ => PlanePolicy::Auto,
    }
}

fn plane_mode() -> PlanePolicy {
    static MODE: std::sync::OnceLock<PlanePolicy> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| plane_policy(std::env::var("OXE_PLANE_HEAD").ok().as_deref()))
}

/// Both engines read the process switch once, before the first conversion.
pub fn plane_head_enabled() -> bool {
    cfg!(all(
        target_arch = "aarch64",
        target_os = "linux",
        target_endian = "little"
    )) && plane_mode() != PlanePolicy::Off
}

/// Opt in to a joint MiniCPM5 plane scan even when wide Q6_K is available.
pub fn plane_head_joint() -> bool {
    plane_head_enabled() && plane_mode() == PlanePolicy::On
}

#[test]
fn plane_head_default_and_opt_out() {
    assert_eq!(plane_policy(None), PlanePolicy::Auto);
    assert_eq!(plane_policy(Some("auto")), PlanePolicy::Auto);
    assert_eq!(plane_policy(Some(" ON ")), PlanePolicy::On);
    for mode in ["off", " OFF ", "0", "false"] {
        assert_eq!(plane_policy(Some(mode)), PlanePolicy::Off);
    }
}

/// Apply the shared model policy once on the first eligible CPU head call.
///
/// # Safety
/// `packed` must point to `bytes` of immutable Q6_K 8x8 data. The caller owns
/// the returned mapping and must keep the source alive until closing it after all workers finish.
pub unsafe extern "C" fn open_plane_head(
    packed: *const u8,
    bytes: usize,
    rows: i32,
) -> *mut std::ffi::c_void {
    if !plane_head_enabled() {
        return std::ptr::null_mut();
    }
    // SAFETY: the source extent is guaranteed by the caller.
    unsafe { ffi::oxe_plane_open(packed, bytes, rows) }
}

pub mod ffi {
    use std::os::raw::c_int;
    ffi_decls! {
        pub fn oxe_plane_open(packed: *const u8, bytes: usize, rows: i32) -> *mut std::ffi::c_void;
        pub fn oxe_plane_top2_seeded(head: *const std::ffi::c_void, begin: i32, end: i32,
            acts: *const *const u8, hits: *mut super::PlaneHit, watch: *mut super::PlaneHit,
            parents: *const i32, nw: i32, seed: i32) -> bool;
        pub fn oxe_plane_close(head: *mut std::ffi::c_void);
        pub fn oxe_plane_topk(head: *const std::ffi::c_void, begin: i32, end: i32,
            acts: *const *const u8, nl: i32, k: i32, hits: *mut super::PlaneHit,
            watch: *mut super::PlaneHit, parents: *const i32, nw: i32) -> bool;
        /// Merge all vocabulary partitions for the same query before using the top k.
        pub fn oxe_plane_topk_global(head: *const std::ffi::c_void, begin: i32, end: i32,
            acts: *const *const u8, nl: i32, k: i32, hits: *mut super::PlaneHit,
            watch: *mut super::PlaneHit, parents: *const i32, nw: i32) -> bool;
        pub fn oxe_native_expert_tile(out: *mut u16, out_halfs: usize,
            src: *const u8, bytes: usize, kind: u32, k: u32, rows: u32,
            experts: u32, expert: u32, row0: u32, k0: u32) -> i32;

        pub fn oxe_sizeof_block_q8_K() -> usize;
        pub fn oxe_mixed_lanes(kind:u32,bytes:usize,k:usize,out:*const *mut f32,w:*const u8,a:*const *const u8,lanes:usize,rows:usize);
        pub fn oxe_mixed(kind:u32,bytes:usize,k:usize,out:*mut f32,stride:usize,w:*const u8,a:*const u8,lanes:usize,rows:usize);
        pub fn oxe_sizeof_block_q3_K() -> usize;
        pub fn oxe_sizeof_block_q4_K() -> usize;
        pub fn oxe_sizeof_block_q5_K() -> usize;
        pub fn oxe_sizeof_block_q6_K() -> usize;
        pub fn oxe_sizeof_block_q8_0() -> usize;
        pub fn oxe_sizeof_block_q3_Kx8() -> usize;
        pub fn oxe_sizeof_block_q4_Kx8() -> usize;
        pub fn oxe_sizeof_block_q5_Kx8() -> usize;
        pub fn oxe_sizeof_block_q6_Kx8() -> usize;
        pub fn oxe_sizeof_block_q8_0x4() -> usize;

        pub fn oxe_repack_q3_K_8x8(src: *const u8, dst: *mut u8, nrows: i64, k: i64) -> c_int;
        pub fn oxe_repack_q4_K_8x8(src: *const u8, dst: *mut u8, nrows: i64, k: i64) -> c_int;
        pub fn oxe_repack_q5_K_8x8(src: *const u8, dst: *mut u8, nrows: i64, k: i64) -> c_int;
        pub fn oxe_repack_q6_K_8x8(src: *const u8, dst: *mut u8, nrows: i64, k: i64) -> c_int;
        pub fn oxe_repack_q8_0_4x8(src: *const u8, dst: *mut u8, nrows: i64, k: i64) -> c_int;

        pub fn oxe_quantize_row_q8_K(x: *const f32, y: *mut u8, k: i64);
        pub fn quantize_row_q8_0(x: *const f32, y: *mut u8, k: i64);
        pub fn oxe_f32_to_f16(x: *const f32, y: *mut u16, n: i64);

        pub fn dequantize_row_q8_0(x: *const u8, y: *mut f32, k: i64);
        pub fn dequantize_row_q3_K(x: *const u8, y: *mut f32, k: i64);
        pub fn dequantize_row_q4_K(x: *const u8, y: *mut f32, k: i64);
        pub fn dequantize_row_q5_K(x: *const u8, y: *mut f32, k: i64);
        pub fn dequantize_row_q6_K(x: *const u8, y: *mut f32, k: i64);

        pub fn ggml_gemv_q3_K_8x8_q8_K(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemv_q4_K_8x8_q8_K(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemv_q5_K_8x8_q8_K(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemv_q6_K_8x8_q8_K(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemv_q8_0_4x8_q8_0(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemv_q3_K_8x8_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemv_q4_K_8x8_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemv_q5_K_8x8_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemv_q6_K_8x8_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemv_q8_0_4x8_q8_0_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);

        pub fn ggml_vec_dot_q3_K_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, bx: usize, vy: *const u8, by: usize, nrc: c_int);
        pub fn ggml_vec_dot_q4_K_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, bx: usize, vy: *const u8, by: usize, nrc: c_int);
        pub fn ggml_vec_dot_q5_K_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, bx: usize, vy: *const u8, by: usize, nrc: c_int);
        pub fn ggml_vec_dot_q6_K_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, bx: usize, vy: *const u8, by: usize, nrc: c_int);
        pub fn ggml_vec_dot_q8_0_q8_0_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, bx: usize, vy: *const u8, by: usize, nrc: c_int);

        // M3.2 batched prefill: 4-row activation quantisers, interleaved GEMMs, MUL_MAT_ID tiles
        pub fn ggml_quantize_mat_q8_K_4x8_generic(x: *const f32, vy: *mut u8, k: i64);
        pub fn oxe_quantize_mat_q4_0_4x8(x: *const f32, vy: *mut u8, k: i64);
        pub fn oxe_quantize_mat_q8_0_4x8(x: *const f32, vy: *mut u8, k: i64);
        pub fn ggml_quantize_mat_q8_0_4x8(x: *const f32, vy: *mut u8, k: i64);
        pub fn ggml_gemm_q3_K_8x8_q8_K(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemm_q4_K_8x8_q8_K(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemm_q5_K_8x8_q8_K(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemm_q6_K_8x8_q8_K(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemm_q8_0_4x8_q8_0(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemm_q4_K_8x8_q8_K_gemv_order(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemm_q5_K_8x8_q8_K_gemv_order(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemm_q3_K_8x8_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemm_q4_K_8x8_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemm_q5_K_8x8_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemm_q6_K_8x8_q8_K_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn ggml_gemm_q8_0_4x8_q8_0_generic(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn oxe_interleave_q8_K_rows_x4(rows: *const *const u8, out: *mut u8, n_per_row: i64);
        pub fn oxe_interleave_q8_0_rows_x4(rows: *const *const u8, out: *mut u8, n_per_row: i64);
        pub fn oxe_sizeof_block_q8_Kx4() -> usize;
        pub fn oxe_ref_quantize_mat_q8_K_4x8(x: *const f32, vy: *mut u8, k: i64);
        pub fn oxe_quantize_mat_q8_K_4x8(x: *const f32, vy: *mut u8, k: i64);
        pub fn oxe_pf_gemm_q4_K(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn oxe_pf_gemm_q5_K(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn oxe_pf_gemm_q6_K(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        #[cfg(all(target_os = "linux", draft_asm))]
        pub fn oxe_pf_gemm_q6_K_m2(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn oxe_pf_gemm_q8_0(n: c_int, s: *mut f32, bs: usize, vx: *const u8, vy: *const u8, nr: c_int, nc: c_int);
        pub fn oxe_pf_tiles_available() -> c_int;
        pub fn oxe_pf_xblk_bytes() -> usize;
        pub fn oxe_pf_pack_q8K_pairs(rows: *const *const u8, nr: c_int, n: c_int, out: *mut u8);
        pub fn oxe_pf_mmid_tile(ty: c_int, n: c_int, orow: *const *mut f32, vx: *const u8, xq: *const u8, nr: c_int, nc: c_int) -> c_int;
        // verify-lane GEMVs (csrc/oxe_vl.inc)
        pub fn oxe_vl_gemv(ty: c_int, n: c_int, s: *const *mut f32, vx: *const u8, y: *const *const u8, nl: c_int, nc: c_int) -> c_int;
        pub fn oxe_vl_q4k_1lane(n: c_int, s: *mut f32, vx: *const u8, vy: *const u8, nc: c_int);
        pub fn oxe_vl_q5k_1lane(n: c_int, s: *mut f32, vx: *const u8, vy: *const u8, nc: c_int);
        pub fn oxe_vl_q6k_1lane(n: c_int, s: *mut f32, vx: *const u8, vy: *const u8, nc: c_int);
        pub fn oxe_vl_q80_1lane(n: c_int, s: *mut f32, vx: *const u8, vy: *const u8, nc: c_int);
        pub fn oxe_vl_q4k_nlanes(n: c_int, s: *const *mut f32, vx: *const u8, y: *const *const u8, nl: c_int, nc: c_int) -> c_int;
        pub fn oxe_vl_q5k_nlanes(n: c_int, s: *const *mut f32, vx: *const u8, y: *const *const u8, nl: c_int, nc: c_int) -> c_int;
        pub fn oxe_vl_q6k_nlanes(n: c_int, s: *const *mut f32, vx: *const u8, y: *const *const u8, nl: c_int, nc: c_int) -> c_int;
        pub fn oxe_vl_q80_nlanes(n: c_int, s: *const *mut f32, vx: *const u8, y: *const *const u8, nl: c_int, nc: c_int) -> c_int;

        // csrc/oxe_shim.cpp
        pub fn oxe_rms_q8k(x: *const f32, w: *const f32, y: *mut u8, n: i64, tile: *mut f32, eps: f32);
        // csrc/oxe_ops.cpp
        pub fn oxe_argmax_first(x: *const f32, n: c_int) -> c_int;
        pub fn oxe_rms_norm_f32(x: *const f32, y: *mut f32, n: i64, eps: f32);
        pub fn oxe_rms_norm_mul_f32(x: *const f32, w: *const f32, y: *mut f32, n: i64, eps: f32);
        pub fn oxe_gdn_l2_norm_f32(x: *mut f32, n: i64, eps: f32);
        pub fn oxe_vec_scale_f32(n: c_int, y: *mut f32, v: f32);
        pub fn oxe_vec_dot_f32(n: c_int, x: *const f32, y: *const f32) -> f32;
        pub fn oxe_gemv_f32_4r(n: c_int, nrows: c_int, w: *const f32, x: *const f32, out: *mut f32);
        pub fn oxe_vec_dot_f16(n: c_int, x: *const u16, y: *const u16) -> f32;
        pub fn oxe_vec_dot_bf16_bf16(n: c_int, x: *const u16, y: *const u16) -> f32;
        pub fn oxe_vec_dot_bf16_f32(n: c_int, x: *const u16, y: *const f32) -> f32;
        pub fn oxe_fp32_to_fp16_row(x: *const f32, y: *mut u16, n: i64);
        pub fn oxe_silu_f32(n: c_int, y: *mut f32, x: *const f32);
        pub fn oxe_swiglu_f32(n: c_int, y: *mut f32, gate: *const f32, up: *const f32);
        pub fn oxe_sigmoid_f32(n: i64, y: *mut f32, x: *const f32);
        pub fn oxe_softplus_f32(n: i64, y: *mut f32, x: *const f32);
        pub fn oxe_expf(x: f32) -> f32;
        pub fn oxe_vec_sum_f32(n: c_int, x: *const f32) -> f32;
        pub fn oxe_soft_max_f32(n: c_int, dp: *mut f32, sp: *const f32, scale: f32, mask: *const f32, wp: *mut f32);
        pub fn oxe_argsort_top_k_f32(x: *const f32, n: c_int, k: c_int, out: *mut i32, scratch: *mut i32);
        pub fn oxe_ssm_conv_step_f32(state: *mut f32, x_new: *const f32, c: *const f32, nr: c_int, nc: c_int, out: *mut f32);
        pub fn oxe_gated_delta_net_step_f32(
            s: *mut f32,
            q: *const f32,
            k: *const f32,
            v: *const f32,
            g: f32,
            beta: f32,
            s_v: i64,
            delta: *mut f32,
            attn: *mut f32,
        );
        /// The same step, passes fused and 4 state rows interleaved; bitwise the same (S_v % 16 == 0).
        pub fn oxe_gated_delta_net_step_f32_x4(
            s: *mut f32,
            q: *const f32,
            k: *const f32,
            v: *const f32,
            g: f32,
            beta: f32,
            s_v: i64,
            delta: *mut f32,
            attn: *mut f32,
        );
        /// OD-6b: the step reading the old state from `s_in` and writing the new one to `s` (bitwise the
        /// in-place step on a copy of `s_in`; `s_in == s` allowed).
        pub fn oxe_gated_delta_net_step_f32_from(
            s: *mut f32,
            s_in: *const f32,
            q: *const f32,
            k: *const f32,
            v: *const f32,
            g: f32,
            beta: f32,
            s_v: i64,
            delta: *mut f32,
            attn: *mut f32,
        );
        /// The fused 4-row step, out of place as [`oxe_gated_delta_net_step_f32_from`].
        pub fn oxe_gated_delta_net_step_f32_x4_from(
            s: *mut f32,
            s_in: *const f32,
            q: *const f32,
            k: *const f32,
            v: *const f32,
            g: f32,
            beta: f32,
            s_v: i64,
            delta: *mut f32,
            attn: *mut f32,
        );
        pub fn oxe_mrope_cache_init(
            p: i64,
            sections: *const i32,
            is_imrope: c_int,
            n_dims: c_int,
            ne0: i64,
            freq_base: f32,
            freq_scale: f32,
            ext_factor: f32,
            attn_factor: f32,
            beta_fast: f32,
            beta_slow: f32,
            n_ctx_orig: c_int,
            truncate: c_int,
            cache: *mut f32,
        );
        pub fn oxe_rope_neox_inplace(x: *mut f32, n_dims: c_int, cache: *const f32);
        pub fn oxe_attn_head_f16(
            q: *const f32,
            k: *const u16,
            k_stride: i64,
            k_last: *const u16,
            vt: *const u16,
            v_stride: i64,
            n_kv: c_int,
            pos_last: c_int,
            head_dim: c_int,
            scale: f32,
            q16: *mut u16,
            kq: *mut f32,
            mask: *mut f32,
            wp: *mut f32,
            p16: *mut u16,
            out: *mut f32, window:c_int, cap:f32,
        );
        pub fn oxe_attn_head_f16_peaks(
            q: *const f32,
            k: *const u16,
            k_stride: i64,
            k_last: *const u16,
            vt: *const u16,
            v_stride: i64,
            n_kv: c_int,
            pos_last: c_int,
            head_dim: c_int,
            scale: f32,
            q16: *mut u16,
            kq: *mut f32,
            mask: *mut f32,
            wp: *mut f32,
            p16: *mut u16,
            out: *mut f32, window:c_int, cap:f32, peaks: *mut c_int);
        /// Same as `oxe_attn_head_f16`, accumulating KQ dot products in f32 (for models without QK-norm).
        pub fn oxe_attn_head_f16_f32(
            q: *const f32,
            k: *const u16,
            k_stride: i64,
            k_last: *const u16,
            vt: *const u16,
            v_stride: i64,
            n_kv: c_int,
            pos_last: c_int,
            head_dim: c_int,
            scale: f32,
            q16: *mut u16,
            kq: *mut f32,
            mask: *mut f32,
            wp: *mut f32,
            p16: *mut u16,
            out: *mut f32, window:c_int, cap:f32,
        );
        pub fn oxe_attn_head_f16_f32_peaks(
            q: *const f32,
            k: *const u16,
            k_stride: i64,
            k_last: *const u16,
            vt: *const u16,
            v_stride: i64,
            n_kv: c_int,
            pos_last: c_int,
            head_dim: c_int,
            scale: f32,
            q16: *mut u16,
            kq: *mut f32,
            mask: *mut f32,
            wp: *mut f32,
            p16: *mut u16,
            out: *mut f32, window:c_int, cap:f32, peaks: *mut c_int);
        /// One binary16 row against eight rows of n halves, n a positive multiple of 32.
        pub fn oxe_cohort_dot8_strided(x: *const u16, y: *const u16, n: c_int, stride: i64, out: *mut f32);
        pub fn oxe_cohort_dot8(x: *const u16, y: *const u16, n: c_int, out: *mut f32);
        /// Block of `ggml_vec_dot_f16` results, bit-identical per element (archived docs/lab-notes/M3-ATTN.md):
        /// out[r*ox + c*oy] = dot(n, x + r*xs, y + c*ys); optional per-column `n_full` tail rule.
        pub fn oxe_dot_f16_tile(
            n: c_int,
            x: *const u16,
            xs: i64,
            nx: c_int,
            y: *const u16,
            ys: i64,
            ny: c_int,
            out: *mut f32,
            ox: i64,
            oy: i64,
            n_full: *const c_int,
        );
        /// Same interface as `oxe_dot_f16_tile`, accumulating in f32 (for KQ scores without QK-norm).
        pub fn oxe_dot_f16_tile_f32(
            n: c_int,
            x: *const u16,
            xs: i64,
            nx: c_int,
            y: *const u16,
            ys: i64,
            ny: c_int,
            out: *mut f32,
            ox: i64,
            oy: i64,
            n_full: *const c_int,
        );
        /// One FA-off softmax row (causal mask at `pos`, n_kv padded) evaluated on round_up(pos+1, 4)
        /// entries; f16 probabilities to p16[0, n_out), +0 beyond pos.
        /// `oxe_dot_f16_tile` blocked by position (`pb` positions of all columns per pass);
        /// `st` = nx * ny * 64 bytes of 16-byte aligned scratch. Bitwise the same result.
        pub fn oxe_dot_f16_tile_pb(
            n: c_int,
            x: *const u16,
            xs: i64,
            nx: c_int,
            y: *const u16,
            ys: i64,
            ny: c_int,
            out: *mut f32,
            ox: i64,
            oy: i64,
            n_full: *const c_int,
            pb: c_int,
            st: *mut u8,
        );
        /// Zero `st` (`nx * ny * 64` bytes, 16-byte aligned) and accumulate shared prefix `[0, n)`
        /// (`n % 32 == 0`) of `nx` rows x `ny` columns into `st`. Bit-identical to `oxe_dot_f16_tile`.
        pub fn oxe_dot_f16_tile_init_acc(
            n: c_int,
            x: *const u16,
            xs: i64,
            nx: c_int,
            y: *const u16,
            ys: i64,
            ny: c_int,
            pb: c_int,
            st: *mut u8,
        );
        /// Continue accumulation over `tail_n` (`% 32 == 0`) tail positions into `st` (row stride
        /// `st_rs` `float16x8_t`s), apply exact `-0` tail rule up to `n_full_rem`, and reduce to `out`.
        pub fn oxe_dot_f16_tile_finish_acc(
            tail_n: c_int,
            x: *const u16,
            xs: i64,
            nx: c_int,
            y: *const u16,
            ys: i64,
            ny: c_int,
            st: *mut u8,
            st_rs: c_int,
            n_full_rem: c_int,
            tail_zero_x: c_int,
            out: *mut f32,
            ox: i64,
            oy: i64,
        );
        pub fn oxe_attn_softmax_row_f16(kq: *const f32, pos: c_int, n_kv: c_int, scale: f32, wp: *mut f32, dp: *mut f32, p16: *mut u16, n_out: c_int);
        #[cfg(target_os = "linux")]
        pub fn oxe_m2_softmax_row_f16(kq: *const f32, pos: c_int, n_kv: c_int, scale: f32, wp: *mut f32, dp: *mut f32, p16: *mut u16, n_out: c_int);
        pub fn oxe_attn_softmax_row_f16_peaks(kq: *const f32, pos: c_int, n_kv: c_int, scale: f32, wp: *mut f32, dp: *mut f32, p16: *mut u16, n_out: c_int, peaks: *mut c_int);
        /// O-70 fused attention, one (KV head, chunk) item: chunk-local softmax of the unscaled scores
        /// `s` ([col][ss], overwritten; column c valid on [0, nvalid[c])), f16 weights exp(x - m_c)
        /// into `p16` (ncol * len), partial out[c*hd + d] = V^T[d][0..len) . p (f16 accumulation),
        /// ml[c] = m_c (-inf if empty), ml[ncol + c] = sum of the f16 weights. len % 32 == 0; the dot
        /// equals the one of length `len_full` (tail rule; V^T readable and finite up to it).
        pub fn oxe_attn_fchunk_f16(
            s: *mut f32,
            ss: i64,
            ncol: c_int,
            nvalid: *const c_int,
            len: c_int,
            len_full: c_int,
            scale: f32,
            vt: *const u16,
            v_stride: i64,
            hd: c_int,
            p16: *mut u16,
            out: *mut f32,
            ml: *mut f32,
        );
        /// Single-pass Q8_0 fused attention chunk (matching `oxe_attn_fchunk_f16`):
        /// chunk-local softmax -> `oxe_pv_q8_fast` on cached V rows + local Q8_0 V rows.
        pub fn oxe_attn_fchunk_q8(
            s: *mut f32,
            ss: i64,
            ncol: c_int,
            nvalid: *const c_int,
            len: c_int,
            scale: f32,
            v_cached: *const u8,
            n_cached: c_int,
            v_local: *const *const u8,
            local_off: c_int,
            n_local: c_int,
            vs: i64,
            hd: c_int,
            p16: *mut u16,
            pv_scr: *mut f32,
            out: *mut f32,
            ml: *mut f32,
        );
        /// Extended single-pass Q8_0 fused attention chunk with selectable PV mode (`pv_bits`:
        /// 0 = lossless FP32 `oxe_pv_q8_fast`, 16 = i8mm USMMLA 16-bit, 8 = i8mm USMMLA 8-bit)
        /// and exact FP32 attention-sink (`pin_head`) + recency-tail (`pin_tail`) pinning.
        pub fn oxe_attn_fchunk_q8_ex(
            s: *mut f32,
            ss: i64,
            ncol: c_int,
            nvalid: *const c_int,
            len: c_int,
            scale: f32,
            v_cached: *const u8,
            n_cached: c_int,
            v_local: *const *const u8,
            local_off: c_int,
            n_local: c_int,
            vs: i64,
            hd: c_int,
            p16: *mut u16,
            pv_scr: *mut core::ffi::c_void,
            out: *mut f32,
            ml: *mut f32,
            pv_bits: c_int,
            pin_head: c_int,
            pin_tail: c_int,
        );
        /// v0.1.3 APPEND-PREFILL (fa2x): bytes of scratch for `oxe_pfa2x_unit` (ncol columns of hd
        /// dims, chunks of up to ch positions).
        pub fn oxe_pfa2x_scratch_bytes(hd: c_int, ncol: c_int, ch: c_int) -> i64;
        /// v0.1.3 APPEND-PREFILL (fa2x): one register-blocked flash-attention-2 prefill unit (8x16
        /// f16 FMLA micro-kernel, f16 chains of `fold` folded into f32; see csrc/oxe_pfa2x.cpp).
        /// Column c: token pos0 + c / group, query q16 + c*hd; K rows k + p*hd; V^T rows
        /// vt + d*v_stride (finite up to n_ctx); out[c*hd + d] normalised, ungated. Returns 0, or -1
        /// when a requirement fails (hd % 32, n_ctx % 32, ch % 32 <= 512, fold 8/16/32, ncol <= 256,
        /// scratch size).
        pub fn oxe_pfa2x_unit(
            hd: c_int,
            ncol: c_int,
            group: c_int,
            pos0: c_int,
            scale: f32,
            k: *const u16,
            vt: *const u16,
            v_stride: i64,
            n_ctx: c_int,
            q16: *const u16,
            ch: c_int,
            fold: c_int,
            scratch: *mut u8,
            scratch_bytes: i64,
            out: *mut f32,
        ) -> c_int;
        /// v0.1.4 PFG path A (pfg-f16): bytes of scratch for `oxe_pfg_unit` (ncol columns of hd
        /// dims, chunks of up to ch positions).
        pub fn oxe_pfg_scratch_bytes(hd: c_int, ncol: c_int, ch: c_int) -> i64;
        /// v0.1.4 PFG: ticks per second of the `prof` counters of `oxe_pfg_unit` (CNTFRQ_EL0).
        pub fn oxe_pfg_tick_hz() -> u64;
        /// v0.1.4 PFG path A (pfg-f16): one GEMM-shaped prefill attention unit (packed K / V^T
        /// panels, 8x16 f16 micro-kernel, f16 chains of fold_qk / fold_pv folded into f32, online
        /// softmax; see csrc/oxe_pfg.cpp). Column c: token pos0 + c / group, query q16 + c*hd; K rows
        /// k + p*hd and V^T rows vt + d*v_stride read for p <= last only; out[c*hd + d] normalised,
        /// ungated. mk 0 = LD1R, 1 = by element. prof: NULL or 5 tick counters (pack, QK, softmax,
        /// PV, out), accumulated. Returns 0, or -1 when a requirement fails (hd % 32, n_ctx % 32,
        /// ch % 32 <= 256, folds 16 / 32, mk, 1 <= ncol <= 256, scratch size).
        pub fn oxe_pfg_unit(
            hd: c_int,
            ncol: c_int,
            group: c_int,
            pos0: c_int,
            scale: f32,
            k: *const u16,
            vt: *const u16,
            v_stride: i64,
            n_ctx: c_int,
            q16: *const u16,
            ch: c_int,
            fold_qk: c_int,
            fold_pv: c_int,
            mk: c_int,
            scratch: *mut u8,
            scratch_bytes: i64,
            out: *mut f32,
            prof: *mut u64,
        ) -> c_int;
        /// Same as `oxe_pfg_unit`, using overflow-proof F32 accumulation for KQ scores
        /// (for architectures without QK-norm such as `minicpm5_moe`).
        pub fn oxe_pfg_unit_kq_f32(
            hd: c_int,
            ncol: c_int,
            group: c_int,
            pos0: c_int,
            scale: f32,
            k: *const u16,
            vt: *const u16,
            v_stride: i64,
            n_ctx: c_int,
            q16: *const u16,
            ch: c_int,
            fold_qk: c_int,
            fold_pv: c_int,
            mk: c_int,
            scratch: *mut u8,
            scratch_bytes: i64,
            out: *mut f32,
            prof: *mut u64,
        ) -> c_int;
        /// O-70: merge one column's chunk partials (part + ch*ps, m/l at ch*mls) for dims [d0, d1):
        /// out[d] = (sum_ch exp(m_ch - M) part[ch][d]) / (sum_ch exp(m_ch - M) l_ch) * gate[d], in
        /// chunk order (independent of the dim range and of trailing empty chunks).
        /// w: round_up(nch, 4) floats of scratch.
        pub fn oxe_attn_fmerge_f32(
            nch: c_int,
            part: *const f32,
            ps: i64,
            m: *const f32,
            l: *const f32,
            mls: i64,
            d0: c_int,
            d1: c_int,
            gate: *const f32,
            out: *mut f32,
            w: *mut f32,
        );
        /// O-13: Q8_0 rows x Q8_0 columns, each element bitwise `ggml_vec_dot_q8_0_q8_0_generic`:
        /// out[r*ox + c*oy] = dot(n, x + r*xs, y + c*ys) (strides in bytes).
        pub fn oxe_dot_q8_tile(n: c_int, x: *const u8, xs: i64, nx: c_int, y: *const u8, ys: i64, ny: c_int, out: *mut f32, ox: i64, oy: i64);
        /// O-13: out[c*hd + d] = fma chain over p in [p0, p1) of (q*d)(V[p])[d] * f32(prob[c*ps + p]);
        /// V rows `vs` bytes apart; pscr = (p1-p0) * round_up(ncol, 4) floats of scratch.
        pub fn oxe_pv_q8(hd: c_int, v: *const u8, vs: i64, p0: c_int, p1: c_int, prob: *const u16, ps: i64, ncol: c_int, out: *mut f32, pscr: *mut f32);
        /// OD-4d: `oxe_pv_q8` bit for bit, faster (8 dims x 8 columns in registers, weights d * prob
        /// formed once per block). scr = 2 * (p1-p0) * round_up(ncol, 4) floats.
        pub fn oxe_pv_q8_fast(hd: c_int, v: *const u8, vs: i64, p0: c_int, p1: c_int, prob: *const u16, ps: i64, ncol: c_int, out: *mut f32, scr: *mut f32);
        /// OD-4d: scratch BYTES of `oxe_pv_q8_int` for np positions and ncol columns.
        pub fn oxe_pv_q8_int_scratch(hd: c_int, np: c_int, ncol: c_int) -> i64;
        /// OD-4d, LOSSY (KLD gated): integer V . p. The weights d * prob are quantised per chunk and
        /// (block, column) to `bits` = 16 or 8 unsigned bits and summed against the int8 quants in
        /// int32 (usmmla). Needs prob >= 0, d >= 0, p1 - p0 <= 256; scr 4-aligned.
        pub fn oxe_pv_q8_int(hd: c_int, v: *const u8, vs: i64, p0: c_int, p1: c_int, prob: *const u16, ps: i64, ncol: c_int, out: *mut f32, scr: *mut core::ffi::c_void, bits: c_int);
        /// v0.5.14 Track D: integer `i8mm` (`vusmmlaq_s32`) V . p with exact FP32 pinning on the
        /// leading `pin_head` (attention sinks) and trailing `pin_tail` (recency tail) positions of
        /// `[p0, p1)`. Pinned rows are excluded from `pmax` and `dmax` so sink spikes never crush
        /// bulk quantization range. `scr` must hold `oxe_pv_q8_int_scratch(hd, p1 - p0, ncol)` bytes.
        pub fn oxe_pv_q8_int_pinned(hd: c_int, v: *const u8, vs: i64, p0: c_int, p1: c_int, prob: *const u16, ps: i64, ncol: c_int, out: *mut f32, scr: *mut core::ffi::c_void, bits: c_int, pin_head: c_int, pin_tail: c_int);

        // v0.1.4 ISA-ROOF (csrc/oxe_isa_roof.cpp, the `isa-roof` probe only; never the engine).
        /// Register-only loop `kind` (0..=14, see the C header) for `iters` iterations of 24
        /// instructions; 0, or -1 for an unknown kind. The caller must have detected the kind's
        /// CPU features (fp16 / fhm / bf16 / i8mm / dotprod): a missing one is SIGILL.
        pub fn oxe_isa_loop(kind: c_int, iters: u64) -> c_int;
        /// ggml_v_expf over 256 floats, `iters` times; a checksum.
        pub fn oxe_isa_exp(iters: u64) -> f32;
        /// GEMM tile (0 f16 8x16 by-element no fold, 1 fold 8, 2 fold 32, 3 LD1R fold 32, 4 bf16
        /// 8x8 BFMMLA), depth k, `panels` streamed B panels; NULL on a bad argument.
        pub fn oxe_isa_tile_new(kind: c_int, k: c_int, panels: c_int) -> *mut core::ffi::c_void;
        pub fn oxe_isa_tile_free(t: *mut core::ffi::c_void);
        /// Multiply-accumulates of one `oxe_isa_tile_run` repetition.
        pub fn oxe_isa_tile_fma(t: *mut core::ffi::c_void) -> f64;
        pub fn oxe_isa_tile_run(t: *mut core::ffi::c_void, reps: u64) -> f32;
        /// max |C - ref| / max |ref| against f64 on the same rounded inputs (-1: bad argument).
        pub fn oxe_isa_tile_selftest(kind: c_int, k: c_int) -> f64;
        /// perf_event_open cycles (user) of the calling thread: fd, or -errno.
        pub fn oxe_isa_cycles_open() -> c_int;
        pub fn oxe_isa_cycles_read(fd: c_int) -> i64;
        pub fn oxe_isa_cycles_close(fd: c_int);
        /// CNTFRQ_EL0 (the generic timer frequency, not the core clock).
        pub fn oxe_isa_cntfrq() -> u64;
    }
    #[allow(dead_code)]
    fn _unused(_: c_int) {}
}

/// Activation format a weight type's GEMV consumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActType {
    Q8K,
    Q8_0,
}

impl ActType {
    pub const fn bytes(self, k: usize) -> usize {
        match self {
            ActType::Q8K => k / QK_K * Q8K_BLOCK_BYTES,
            ActType::Q8_0 => k / QK8_0 * Q8_0_BLOCK_BYTES,
        }
    }
}

/// Quantise `x` into activation blocks of type `at` (`out` must hold `at.bytes(x.len())`).
#[expect(clippy::manual_is_multiple_of)]
pub fn quantize_act(at: ActType, x: &[f32], out: &mut [u8]) {
    let k = x.len();
    assert!(out.len() >= at.bytes(k));
    // SAFETY: sizes checked; the C code writes exactly at.bytes(k) bytes.
    unsafe {
        match at {
            ActType::Q8K => {
                assert!(k % QK_K == 0);
                ffi::oxe_quantize_row_q8_K(x.as_ptr(), out.as_mut_ptr(), k as i64)
            }
            ActType::Q8_0 => {
                assert!(k % QK8_0 == 0);
                ffi::quantize_row_q8_0(x.as_ptr(), out.as_mut_ptr(), k as i64)
            }
        }
    }
}

/// Pack four contiguous Q4_0 rows. Each group of 32 columns has four
/// little-endian half scales, then two groups of four 8-byte strings.
pub fn quantize_mat4_q4_0(x: &[f32], out: &mut [u8]) {
    assert_eq!(x.len() % 128, 0);
    let k = x.len() / 4;
    assert!(out.len() >= (k / 32) * 72);
    // SAFETY: four complete rows. Each 128 input floats produce 72 bytes.
    unsafe { ffi::oxe_quantize_mat_q4_0_4x8(x.as_ptr(), out.as_mut_ptr(), k as i64) }
}

/// The quantised weight types the engine's kernel set handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QType {
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    Q2K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq3S,
    Iq2S,
}

// Keep the row-major dispatch exhaustive as new formats are added.
macro_rules! row_formats {
    () => {
        QType::Q2K
            | QType::Iq2Xxs
            | QType::Iq2Xs
            | QType::Iq3Xxs
            | QType::Iq1S
            | QType::Iq3S
            | QType::Iq2S
    };
}
impl QType {
    /// These GGUF blocks retain their original byte order in the arena.
    pub const fn row_major(self) -> bool {
        self.mixed_id() != 0
    }
    const fn mixed_id(self) -> u32 {
        match self {
            Self::Q2K => 10,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            _ => 0,
        }
    }
    /// Append-only IDs in the packed weight cache.
    pub const STORAGE: [QType; 12] = [
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Q8_0,
        Self::Q2K,
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq3Xxs,
        Self::Iq1S,
        Self::Iq3S,
        Self::Iq2S,
    ];
    /// Formats with interleaved weight panels.
    pub const ALL: [QType; 5] = [QType::Q3K, QType::Q4K, QType::Q5K, QType::Q6K, QType::Q8_0];
    /// Values per block.
    pub const fn qk(self) -> usize {
        match self {
            QType::Q8_0 => QK8_0,
            _ => QK_K,
        }
    }
    /// Bytes of one block of one row (row-major ggml layout).
    pub const fn block_bytes(self) -> usize {
        match self {
            QType::Q3K => 110,
            Self::Q2K => 84,
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq3Xxs => 98,
            Self::Iq1S => 50,
            Self::Iq3S => 110,
            Self::Iq2S => 82,
            QType::Q4K => 144,
            QType::Q5K => 176,
            QType::Q6K => 210,
            QType::Q8_0 => 34,
        }
    }
    /// Rows interleaved per repacked block (8 for K-quants, 4 for q8_0_4x8, 1 for row-major).
    pub const fn nr(self) -> usize {
        if self.row_major() {
            1
        } else {
            match self {
                QType::Q8_0 => 4,
                _ => 8,
            }
        }
    }
    /// Bytes of one interleaved block (`block_<t>x8` / `block_q8_0x4`); all size-neutral.
    pub const fn block_x_bytes(self) -> usize {
        self.nr() * self.block_bytes()
    }
    pub const fn act(self) -> ActType {
        match self {
            QType::Q8_0 => ActType::Q8_0,
            _ => ActType::Q8K,
        }
    }
    pub const fn name(self) -> &'static str {
        match self {
            QType::Q3K => "Q3_K",
            Self::Q2K => "Q2_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            QType::Q4K => "Q4_K",
            QType::Q5K => "Q5_K",
            QType::Q6K => "Q6_K",
            QType::Q8_0 => "Q8_0",
        }
    }
    /// Bytes of one row of `k` columns.
    pub const fn row_bytes(self, k: usize) -> usize {
        (k / self.qk())
            .checked_mul(self.block_bytes())
            .expect("row size overflow")
    }
    /// Byte offset of interleaved row group containing `row` (a multiple of nr()).
    pub const fn group_offset(self, row: usize, k: usize) -> usize {
        (row / self.nr())
            .checked_mul(k / self.qk())
            .expect("group overflow")
            .checked_mul(self.block_x_bytes())
            .expect("group size overflow")
    }
}

/// Repack `nrows` row-major rows of length `k` into the interleaved layout the GEMV kernels
/// expect (exactly ggml's `repack_<t>_to_<t>_<n>_bl` loop).
#[expect(clippy::manual_is_multiple_of)]
pub fn repack(ty: QType, src: &[u8], dst: &mut [u8], nrows: usize, k: usize) {
    assert!(k > 0 && nrows > 0);
    let n = i64::try_from(nrows).expect("repack rows");
    let kk = i64::try_from(k).expect("repack columns");
    let bytes = nrows
        .checked_mul(ty.row_bytes(k))
        .expect("repack size overflow");
    assert!(
        nrows % ty.nr() == 0 && k % ty.qk() == 0,
        "repack needs nrows % {} == 0 and k % {} == 0",
        ty.nr(),
        ty.qk()
    );
    assert!(src.len() >= bytes && dst.len() >= bytes);
    // SAFETY: both buffers hold at least nrows*k worth of blocks (checked above).
    let rc = unsafe {
        let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
        match ty {
            row_formats!() => {
                dst[..bytes].copy_from_slice(&src[..bytes]);
                0
            }
            QType::Q3K => ffi::oxe_repack_q3_K_8x8(s, d, n, kk),
            QType::Q4K => ffi::oxe_repack_q4_K_8x8(s, d, n, kk),
            QType::Q5K => ffi::oxe_repack_q5_K_8x8(s, d, n, kk),
            QType::Q6K => ffi::oxe_repack_q6_K_8x8(s, d, n, kk),
            QType::Q8_0 => ffi::oxe_repack_q8_0_4x8(s, d, n, kk),
        }
    };
    assert_eq!(rc, 0);
}

/// Back-compat name used by the M0 code and tests.
pub fn repack_8x8(ty: QType, src: &[u8], dst: &mut [u8], nrows: usize, k: usize) {
    repack(ty, src, dst, nrows, k)
}

/// Quantise `x` (length multiple of 256) into q8_K blocks.
#[expect(clippy::manual_is_multiple_of)]
pub fn quantize_q8k(x: &[f32], y: &mut [BlockQ8K]) {
    assert!(x.len() % QK_K == 0 && y.len() >= x.len() / QK_K);
    // SAFETY: y has x.len()/256 blocks; the C code writes exactly that many.
    unsafe { ffi::oxe_quantize_row_q8_K(x.as_ptr(), y.as_mut_ptr() as *mut u8, x.len() as i64) }
}

/// Raw GEMV: `out[0..nc) = W . a` where `w` points at the first interleaved block of the
/// row range and `a` holds the activation blocks for `k` (`ty.act()` format).
///
/// # Safety
/// `w` must point at `nc/nr * k/qk` readable interleaved blocks, `a` at `ty.act().bytes(k)`
/// readable bytes and `out` at `nc` writable floats; `nc % nr == 0`, `k % qk == 0`.
#[inline]
#[expect(clippy::manual_is_multiple_of)]
pub unsafe fn gemv_raw(ty: QType, k: usize, out: *mut f32, w: *const u8, a: *const u8, nc: usize) {
    debug_assert!(nc % ty.nr() == 0 && k % ty.qk() == 0);
    if !ty.row_major() && ty != QType::Q3K && forge::run(ty, k, &[out], w, &[a], nc) {
        return;
    }
    let (k, nc) = (
        c_int::try_from(k).expect("columns"),
        c_int::try_from(nc).expect("rows"),
    );
    match ty {
        row_formats!() => ffi::oxe_mixed(
            ty.mixed_id(),
            ty.block_bytes(),
            k as usize,
            out,
            0,
            w,
            a,
            1,
            nc as usize,
        ),
        QType::Q3K => ffi::ggml_gemv_q3_K_8x8_q8_K(k, out, 0, w, a, 1, nc),
        QType::Q4K => ffi::ggml_gemv_q4_K_8x8_q8_K(k, out, 0, w, a, 1, nc),
        QType::Q5K => ffi::ggml_gemv_q5_K_8x8_q8_K(k, out, 0, w, a, 1, nc),
        QType::Q6K => ffi::ggml_gemv_q6_K_8x8_q8_K(k, out, 0, w, a, 1, nc),
        QType::Q8_0 => ffi::ggml_gemv_q8_0_4x8_q8_0(k, out, 0, w, a, 1, nc),
    }
}

/// Does the compiled ARM reference use separate multiply and add/subtract
/// for the Q6_K accumulation and Q4_K minimum correction?
pub fn split_quant_supported() -> bool {
    #[cfg(draft_asm)]
    {
        unsafe extern "C" {
            fn oxe_w6_split_quant() -> bool;
        }
        // SAFETY: the linked reference translation unit tests fixed constants.
        unsafe { oxe_w6_split_quant() }
    }
    #[cfg(not(draft_asm))]
    {
        false
    }
}

/// Whether Linux packed projections use the extended Wave 14 shape range.
pub fn wave14_range() -> bool {
    #[cfg(all(draft_asm, target_os = "linux"))]
    {
        unsafe extern "C" {
            fn oxe_w14_range() -> bool;
        }
        // SAFETY: immutable process setting with no arguments.
        unsafe { oxe_w14_range() }
    }
    #[cfg(not(all(draft_asm, target_os = "linux")))]
    {
        false
    }
}

// Only these shapes showed a repeatable gain over the existing assembly.
// Keep the original C entries available for direct A/B measurements.
#[cfg(draft_asm)]
#[inline]
unsafe fn wave6_decode(
    ty: QType,
    k: usize,
    out: *mut f32,
    w: *const u8,
    a: *const u8,
    nc: usize,
) -> bool {
    unsafe extern "C" {
        fn oxe_w6_q4k(
            n: i32,
            s: *const *mut f32,
            w: *const u8,
            a: *const *const u8,
            nl: i32,
            nc: i32,
        ) -> bool;
        fn oxe_w6_q80(
            n: i32,
            s: *const *mut f32,
            w: *const u8,
            a: *const *const u8,
            nl: i32,
            nc: i32,
        ) -> bool;
    }
    let kernel = match (ty, k, nc) {
        #[cfg(target_os = "linux")]
        (QType::Q4K, 2048, 8192 | 32768) if wave14_range() => return false,
        (QType::Q4K, 2048, 8192 | 32768) => oxe_w6_q4k,
        (QType::Q8_0, 512, 256) | (QType::Q8_0, 2048, 64) => oxe_w6_q80,
        _ => return false,
    };
    // SAFETY: same spans as gemv_1lane_raw. The whitelist bounds both casts.
    fused::enabled() && unsafe { kernel(k as i32, &out, w, &a, 1, nc as i32) }
}

/// Project one Q8_K activation through paired packed Q4_K attention panels.
/// Returns false without writing if this build or shape is unsupported.
///
/// # Safety
/// Each weight spans rows × 2048 packed elements, the activation spans eight
/// Q8_K blocks, and each disjoint output owns rows writable floats.
#[inline]
#[cfg_attr(not(all(draft_asm, target_os = "linux")), allow(unused_variables))]
pub unsafe fn try_q_gate_q4(
    q: *const u8,
    gate: *const u8,
    act: *const u8,
    out: *mut f32,
    gout: *mut f32,
    rows: usize,
) -> bool {
    #[cfg(all(draft_asm, target_os = "linux"))]
    if (8..=8192).contains(&rows)
        && (rows <= 4096 || wave14_range())
        && rows.is_multiple_of(8)
        && fused::enabled()
        && split_quant_supported()
    {
        unsafe extern "C" {
            fn oxe_q_gate_q4(
                q: *const u8,
                gate: *const u8,
                act: *const u8,
                out: *mut f32,
                panels: i32,
                blocks: i32,
                gout: *mut f32,
            );
            fn oxe_q_gate_q4_base(
                q: *const u8,
                gate: *const u8,
                act: *const u8,
                out: *mut f32,
                panels: i32,
                blocks: i32,
                gout: *mut f32,
            );
        }
        // SAFETY: complete eight-row panels, fixed eight blocks per row.
        let kernel = if wave14_range() && !sched::is_snapdragon() {
            oxe_q_gate_q4
        } else {
            oxe_q_gate_q4_base
        };
        unsafe { kernel(q, gate, act, out, (rows / 8) as i32, 8, gout) };
        return true;
    }
    false
}

/// Paired short MiniCPM5 projections on mixed Q4_K/Q6_K layers.
///
/// # Safety
/// Provide complete 8x8 interleaved K and V panels of width 2048, a packed
/// Q8_K activation and two disjoint writable outputs of at least rows floats.
#[cfg_attr(not(all(draft_asm, target_os = "linux")), allow(unused_variables))]
pub unsafe fn try_k4_v6(
    k: *const u8,
    v: *const u8,
    x: *const u8,
    ko: *mut f32,
    vo: *mut f32,
    rows: usize,
) -> bool {
    #[cfg(all(draft_asm, target_os = "linux"))]
    if (8..=256).contains(&rows)
        && rows.is_multiple_of(8)
        && fused::enabled()
        && wave14_range()
        && split_quant_supported()
    {
        unsafe extern "C" {
            fn oxe_k4_v6(
                k: *const u8,
                v: *const u8,
                x: *const u8,
                ko: *mut f32,
                vo: *mut f32,
                rows: i32,
            );
            fn oxe_k4_v6_keep(
                k: *const u8,
                v: *const u8,
                x: *const u8,
                ko: *mut f32,
                vo: *mut f32,
                rows: i32,
            );
        }
        // SAFETY: panel sizes checked above, storage guaranteed by caller.
        let kernel = if sched::is_snapdragon() {
            oxe_k4_v6_keep
        } else {
            oxe_k4_v6
        };
        unsafe { kernel(k, v, x, ko, vo, rows as i32) };
        return true;
    }
    false
}

/// Decode one routed expert using the narrow packed-panel kernel when supported.
/// Dense projections and shared experts use the general projection path.
///
/// # Safety
/// Same packed matrix, activation and output requirements as [`gemv_1lane_raw`].
#[inline]
pub unsafe fn gemv_expert_1lane_raw(
    ty: QType,
    k: usize,
    out: *mut f32,
    w: *const u8,
    a: *const u8,
    nc: usize,
) {
    #[cfg(draft_asm)]
    if !forge::multi_enabled() && unsafe { try_gemv_expert_1lane(ty, k, out, w, a, nc) } {
        return;
    }
    unsafe { gemv_1lane_raw(ty, k, out, w, a, nc) }
}

#[cfg(draft_asm)]
#[inline]
unsafe fn try_gemv_expert_1lane(
    ty: QType,
    k: usize,
    out: *mut f32,
    w: *const u8,
    a: *const u8,
    nc: usize,
) -> bool {
    #[cfg(target_os = "linux")]
    if !wave14_range() {
        return false;
    }
    #[cfg(target_os = "linux")]
    if k == 512 {
        return unsafe { minicpm5::down_1lane_slice(ty, w, a, out, nc) };
    }
    let Ok(rows) = i32::try_from(nc) else {
        return false;
    };
    let expert_slice = cfg!(target_os = "linux") && k == 2048 && nc >= 8 && nc.is_multiple_of(8);
    if (expert_slice || (matches!(k, 2048 | 2560 | 3072 | 4096) && matches!(nc, 64 | 256 | 2048)))
        && fused::enabled()
        && split_quant_supported()
    {
        unsafe extern "C" {
            fn oxe_w13_q4_4(k: i32, out: *mut f32, w: *const u8, a: *const u8, nc: i32);
            fn oxe_w13_q6_4(k: i32, out: *mut f32, w: *const u8, a: *const u8, nc: i32);
            #[cfg(target_os = "linux")]
            fn oxe_w13_q4_keep(k: i32, out: *mut f32, w: *const u8, a: *const u8, nc: i32);
            #[cfg(target_os = "linux")]
            fn oxe_w13_q6_keep(k: i32, out: *mut f32, w: *const u8, a: *const u8, nc: i32);
        }
        let kernel = match ty {
            #[cfg(target_os = "linux")]
            QType::Q4K if sched::is_snapdragon() => oxe_w13_q4_keep,
            #[cfg(target_os = "linux")]
            QType::Q6K
                if sched::is_snapdragon() && !matches!((k, nc), (2560, 256) | (4096, 2048)) =>
            {
                oxe_w13_q6_keep
            }
            QType::Q4K => oxe_w13_q4_4,
            // These two shapes beat v0.6.0 but trailed the Wave 12 schedule.
            QType::Q6K if !matches!((k, nc), (2560, 256) | (4096, 2048)) => oxe_w13_q6_4,
            _ => return false,
        };
        // SAFETY: both dimensions fit i32 and consist of complete blocks and panels.
        unsafe { kernel(k as i32, out, w, a, rows) };
        return true;
    }
    false
}

/// Fast single-lane GEMV: dispatches Q4_K / Q5_K / Q6_K / Q8_0 to the dedicated streaming-prefetch
/// 1-lane NEON kernels (`oxe_vl_q4k_1lane` / `oxe_vl_q5k_1lane` / `oxe_vl_q6k_1lane` /
/// `oxe_vl_q80_1lane`), and falls back to [`gemv_raw`] for other types. Bitwise equal to [`gemv_raw`].
///
/// # Safety
/// Same requirements as [`gemv_raw`].
#[inline]
#[expect(clippy::manual_is_multiple_of)]
pub unsafe fn gemv_1lane_raw(
    ty: QType,
    k: usize,
    out: *mut f32,
    w: *const u8,
    a: *const u8,
    nc: usize,
) {
    debug_assert!(nc % ty.nr() == 0 && k % ty.qk() == 0);
    if !ty.row_major()
        && ty != QType::Q3K
        && (forge::multi_enabled() || forge::tuned_q4(ty, k))
        && forge::run(ty, k, &[out], w, &[a], nc)
    {
        return;
    }
    #[cfg(draft_asm)]
    if wave6_decode(ty, k, out, w, a, nc) {
        return;
    }
    let (k_i, nc_i) = (
        c_int::try_from(k).expect("columns"),
        c_int::try_from(nc).expect("rows"),
    );
    match ty {
        QType::Q4K => ffi::oxe_vl_q4k_1lane(k_i, out, w, a, nc_i),
        QType::Q5K => ffi::oxe_vl_q5k_1lane(k_i, out, w, a, nc_i),
        QType::Q6K => ffi::oxe_vl_q6k_1lane(k_i, out, w, a, nc_i),
        QType::Q8_0 => ffi::oxe_vl_q80_1lane(k_i, out, w, a, nc_i),
        _ => gemv_raw(ty, k, out, w, a, nc),
    }
}

/// Quantise 4 contiguous rows of `k` floats (`x[r*k..]`) into one 4-row interleaved activation
/// group (`ggml_quantize_mat_t<INTER_SIZE, PARAM_TYPE>`: q8_K 4x8 generic, q8_0 4x8 NEON), which
/// occupies exactly `4 * at.bytes(k)` bytes.
///
/// # Safety
/// `x` must hold `4*k` floats and `out` `4 * at.bytes(k)` writable bytes.
#[inline]
pub unsafe fn quantize_mat4_raw(at: ActType, x: *const f32, out: *mut u8, k: usize) {
    match at {
        ActType::Q8K => ffi::oxe_quantize_mat_q8_K_4x8(x, out, k as i64),
        ActType::Q8_0 => ffi::oxe_quantize_mat_q8_0_4x8(x, out, k as i64),
    }
}

/// One activation row (`from_float` of the weight type's vec_dot type).
///
/// # Safety
/// `x` must hold `k` floats and `out` `at.bytes(k)` writable bytes.
#[inline]
pub unsafe fn quantize_row_raw(at: ActType, x: *const f32, out: *mut u8, k: usize) {
    match at {
        ActType::Q8K => ffi::oxe_quantize_row_q8_K(x, out, k as i64),
        ActType::Q8_0 => ffi::quantize_row_q8_0(x, out, k as i64),
    }
}

/// Interleave 4 activation rows (each `at.bytes(k)`) into one 4-row tile
/// (`ggml_repack_interleave_q8_rows_x4`, the MUL_MAT_ID gemm path).
///
/// # Safety
/// Each row pointer must hold `at.bytes(k)` bytes; `out` `4 * at.bytes(k)` writable bytes.
#[inline]
pub unsafe fn interleave_rows4_raw(at: ActType, rows: &[*const u8; 4], out: *mut u8, k: usize) {
    match at {
        ActType::Q8K => ffi::oxe_interleave_q8_K_rows_x4(rows.as_ptr(), out, k as i64),
        ActType::Q8_0 => ffi::oxe_interleave_q8_0_rows_x4(rows.as_ptr(), out, k as i64),
    }
}

/// Interleaved GEMM of repack's MUL_MAT (`gemm<BLOC, INTER, NB_COLS, PARAM>`):
/// `s[r*bs + c] = W[c] . a[r]` for r < nr (multiple of 4), c < nc (multiple of the row group).
///
/// # Safety
/// As [`gemv_raw`], with `a` holding `nr/4` 4-row interleaved groups and `s` `nr` rows of stride `bs`.
#[inline]
#[expect(clippy::manual_is_multiple_of, clippy::too_many_arguments)]
pub unsafe fn gemm_raw(
    ty: QType,
    k: usize,
    s: *mut f32,
    bs: usize,
    w: *const u8,
    a: *const u8,
    nr: usize,
    nc: usize,
) {
    debug_assert!(nr % 4 == 0 && nc % ty.nr() == 0 && k % ty.qk() == 0);
    #[cfg(forge_asm)]
    // SAFETY: the generated leaf uses the same buffers and stride as the reference.
    if !ty.row_major() && ty != QType::Q3K && unsafe { forge::gemm(ty, k, s, bs, w, a, nr, nc) } {
        return;
    }
    let (k, nr, nc) = (k as c_int, nr as c_int, nc as c_int);
    match ty {
        row_formats!() => ffi::oxe_mixed(
            ty.mixed_id(),
            ty.block_bytes(),
            k as usize,
            s,
            bs,
            w,
            a,
            nr as usize,
            nc as usize,
        ),
        QType::Q3K => ffi::ggml_gemm_q3_K_8x8_q8_K(k, s, bs, w, a, nr, nc),
        QType::Q4K => ffi::ggml_gemm_q4_K_8x8_q8_K(k, s, bs, w, a, nr, nc),
        QType::Q5K => ffi::ggml_gemm_q5_K_8x8_q8_K(k, s, bs, w, a, nr, nc),
        QType::Q6K => ffi::ggml_gemm_q6_K_8x8_q8_K(k, s, bs, w, a, nr, nc),
        QType::Q8_0 => ffi::ggml_gemm_q8_0_4x8_q8_0(k, s, bs, w, a, nr, nc),
    }
}

/// Whether [`gemm_tile_raw`] has a multi-token tile kernel for `ty` (moe-prefill; otherwise it
/// is the reference [`gemm_raw`]).
pub fn gemm_tile_has(ty: QType) -> bool {
    // SAFETY: no arguments.
    matches!(ty, QType::Q4K | QType::Q5K | QType::Q6K | QType::Q8_0)
        && unsafe { ffi::oxe_pf_tiles_available() } != 0
}

/// [`gemm_raw`] through the multi-token tile kernels (csrc/oxe_pf_tiles.inc): the weight rows
/// are decoded once and multiplied with all tokens in 8-token x 4-row SMMLA tiles. Bitwise
/// equal to [`gemm_raw`] (unit test `pf_tile_dense_bitwise`); types without a tile kernel use
/// the reference.
///
/// # Safety
/// As [`gemm_raw`].
#[inline]
#[expect(clippy::manual_is_multiple_of, clippy::too_many_arguments)]
pub unsafe fn gemm_tile_raw(
    ty: QType,
    k: usize,
    s: *mut f32,
    bs: usize,
    w: *const u8,
    a: *const u8,
    nr: usize,
    nc: usize,
) {
    debug_assert!(nr % 4 == 0 && nc % ty.nr() == 0 && k % ty.qk() == 0);
    #[cfg(forge_asm)]
    // SAFETY: same complete four-row groups as gemm_raw.
    if matches!(ty, QType::Q4K | QType::Q6K | QType::Q8_0)
        && unsafe { forge::gemm(ty, k, s, bs, w, a, nr, nc) }
    {
        return;
    }
    match ty {
        QType::Q4K => ffi::oxe_pf_gemm_q4_K(k as c_int, s, bs, w, a, nr as c_int, nc as c_int),
        QType::Q5K => ffi::oxe_pf_gemm_q5_K(k as c_int, s, bs, w, a, nr as c_int, nc as c_int),
        #[cfg(all(target_os = "linux", draft_asm))]
        QType::Q6K if nr >= 256 && sched::is_linux_m2() => {
            ffi::oxe_pf_gemm_q6_K_m2(k as c_int, s, bs, w, a, nr as c_int, nc as c_int)
        }
        QType::Q6K => ffi::oxe_pf_gemm_q6_K(k as c_int, s, bs, w, a, nr as c_int, nc as c_int),
        QType::Q8_0 => ffi::oxe_pf_gemm_q8_0(k as c_int, s, bs, w, a, nr as c_int, nc as c_int),
        _ => gemm_raw(ty, k, s, bs, w, a, nr, nc),
    }
}

/// Bytes of one packed pair block of the routed-expert tiles (`oxe_pf_xblk`: two from_float
/// q8_K rows, one 256-block).
pub const PF_XBLK_BYTES: usize = 688;

/// Whether [`mmid_tile_raw`] has a multi-token tile kernel for the MUL_MAT_ID of `ty`.
pub fn mmid_tile_has(ty: QType) -> bool {
    // SAFETY: no arguments.
    matches!(ty, QType::Q3K | QType::Q4K | QType::Q5K | QType::Q6K)
        && unsafe { ffi::oxe_pf_tiles_available() } != 0
}

/// Pack `rows.len()` from_float q8_K activation rows of `k` values into pairs for
/// [`mmid_tile_raw`]: `out` must hold `rows.len().div_ceil(2) * k / 256 * PF_XBLK_BYTES` bytes.
///
/// # Safety
/// Every row pointer must hold `ActType::Q8K.bytes(k)` readable bytes; `out` as stated, 4-aligned.
#[inline]
pub unsafe fn mmid_tile_pack_raw(rows: &[*const u8], k: usize, out: *mut u8) {
    ffi::oxe_pf_pack_q8K_pairs(rows.as_ptr(), rows.len() as c_int, k as c_int, out)
}

/// MUL_MAT_ID of one expert through the multi-token tiles: `orow[t][c] = W[c] . row t` for the
/// packed rows (csrc/oxe_pf_tiles.inc). Bitwise equal to [`gemm_mmid_raw`] and to the GEMV per
/// row (unit test `pf_tile_mmid_bitwise`). Returns false (nothing written) without a kernel.
///
/// # Safety
/// `w` as [`gemv_raw`] for `nc` rows; `xq` from [`mmid_tile_pack_raw`] with `orow.len()` rows;
/// each `orow[t]` must hold `nc` writable floats; `nc % 8 == 0`.
#[inline]
#[expect(clippy::manual_is_multiple_of)]
pub unsafe fn mmid_tile_raw(
    ty: QType,
    k: usize,
    orow: &[*mut f32],
    w: *const u8,
    xq: *const u8,
    nc: usize,
) -> bool {
    debug_assert!(nc % 8 == 0 && k % QK_K == 0);
    let t = match ty {
        QType::Q3K => 3,
        QType::Q4K => 4,
        QType::Q5K => 5,
        QType::Q6K => 6,
        _ => return false,
    };
    ffi::oxe_pf_mmid_tile(
        t,
        k as c_int,
        orow.as_ptr(),
        w,
        xq,
        orow.len() as c_int,
        nc as c_int,
    ) != 0
}

/// The MUL_MAT_ID gemm (`gemm_mmid`): the MUL_MAT gemm, except Q4_K/Q5_K 8x8 which use the
/// `_gemv_order` kernels (i8mm integer work, the gemv's float accumulation order).
///
/// # Safety
/// As [`gemm_raw`].
#[inline]
#[expect(clippy::manual_is_multiple_of, clippy::too_many_arguments)]
pub unsafe fn gemm_mmid_raw(
    ty: QType,
    k: usize,
    s: *mut f32,
    bs: usize,
    w: *const u8,
    a: *const u8,
    nr: usize,
    nc: usize,
) {
    debug_assert!(nr % 4 == 0 && nc % ty.nr() == 0 && k % ty.qk() == 0);
    match ty {
        QType::Q4K => ffi::ggml_gemm_q4_K_8x8_q8_K_gemv_order(
            k as c_int,
            s,
            bs,
            w,
            a,
            nr as c_int,
            nc as c_int,
        ),
        QType::Q5K => ffi::ggml_gemm_q5_K_8x8_q8_K_gemv_order(
            k as c_int,
            s,
            bs,
            w,
            a,
            nr as c_int,
            nc as c_int,
        ),
        _ => gemm_raw(ty, k, s, bs, w, a, nr, nc),
    }
}

/// The scalar `_generic` GEMM (reference for tests).
///
/// # Safety
/// As [`gemm_raw`].
#[expect(clippy::too_many_arguments)]
pub unsafe fn gemm_generic_raw(
    ty: QType,
    k: usize,
    s: *mut f32,
    bs: usize,
    w: *const u8,
    a: *const u8,
    nr: usize,
    nc: usize,
) {
    let (k, nr, nc) = (k as c_int, nr as c_int, nc as c_int);
    match ty {
        row_formats!() => ffi::oxe_mixed(
            ty.mixed_id(),
            ty.block_bytes(),
            k as usize,
            s,
            bs,
            w,
            a,
            nr as usize,
            nc as usize,
        ),
        QType::Q3K => ffi::ggml_gemm_q3_K_8x8_q8_K_generic(k, s, bs, w, a, nr, nc),
        QType::Q4K => ffi::ggml_gemm_q4_K_8x8_q8_K_generic(k, s, bs, w, a, nr, nc),
        QType::Q5K => ffi::ggml_gemm_q5_K_8x8_q8_K_generic(k, s, bs, w, a, nr, nc),
        QType::Q6K => ffi::ggml_gemm_q6_K_8x8_q8_K_generic(k, s, bs, w, a, nr, nc),
        QType::Q8_0 => ffi::ggml_gemm_q8_0_4x8_q8_0_generic(k, s, bs, w, a, nr, nc),
    }
}

/// Default Wave-A / legacy verify-lane width (8).
pub const VL_MAX_LANES: usize = 8;

/// Maximum single-unpack wide verify-lane width across `Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` (`1..=16`).
pub const VL_WIDE_MAX_LANES: usize = 16;

/// Maximum total lanes, processed in cache-resident panels of 16.
pub const VL_PANEL_MAX_LANES: usize = 128;

/// Most lanes one [`gemv_q4k_lanes_raw`] call takes (1..=128).
pub const VL_Q4K_MAX_LANES: usize = VL_PANEL_MAX_LANES;

/// Most lanes one [`gemv_q5k_lanes_raw`] call takes (1..=128).
pub const VL_Q5K_MAX_LANES: usize = VL_PANEL_MAX_LANES;

/// Most lanes one [`gemv_q6k_lanes_raw`] call takes (1..=128).
pub const VL_Q6K_MAX_LANES: usize = VL_PANEL_MAX_LANES;

/// Most lanes one [`gemv_q80_lanes_raw`] call takes (1..=128).
pub const VL_Q80_MAX_LANES: usize = VL_PANEL_MAX_LANES;

/// Maximum verify-lane width supported for weight quant type `ty`.
/// All repacked SMMLA lane kernels (`Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) support single-unpack
/// 16-lane SMMLA (`NP = 5..8`).
#[inline]
pub const fn vl_max_lanes_for(ty: QType) -> usize {
    match ty {
        QType::Q3K => VL_WIDE_MAX_LANES,
        row_formats!() => VL_PANEL_MAX_LANES,
        QType::Q4K => VL_Q4K_MAX_LANES,
        QType::Q5K => VL_Q5K_MAX_LANES,
        QType::Q6K => VL_Q6K_MAX_LANES,
        QType::Q8_0 => VL_Q80_MAX_LANES,
    }
}

/// Q4_K verify-lane GEMV for `1..=128` lanes (`oxe_vl_q4k.inc`).
/// For `9..=16` lanes, unpacks nibbles, 6-bit scales, and mins once per tile and runs SMMLA across all
/// lane pairs (`NP = 5..8`). Bitwise equal to [`gemv_raw`] per lane.
///
/// # Safety
/// Same contract as [`gemv_lanes_raw`], with `outs.len() == acts.len()` in `1..=128`.
#[inline]
#[expect(clippy::manual_is_multiple_of)]
pub unsafe fn gemv_q4k_lanes_raw(
    k: usize,
    outs: &[*mut f32],
    w: *const u8,
    acts: &[*const u8],
    nc: usize,
) -> bool {
    if nc % 8 != 0 {
        return gemv_lanes_raw(QType::Q4K, k, outs, w, acts, nc);
    }
    debug_assert!(outs.len() == acts.len() && k % QK_K == 0);
    if forge::run(QType::Q4K, k, outs, w, acts, nc) {
        return true;
    }
    let nl = outs.len();
    #[cfg(draft_asm)]
    if nl == 1 && wave6_decode(QType::Q4K, k, outs[0], w, acts[0], nc) {
        return true;
    }
    if !(1..=VL_Q4K_MAX_LANES).contains(&nl) || nc == 0 {
        return false;
    }
    ffi::oxe_vl_q4k_nlanes(
        k as c_int,
        outs.as_ptr(),
        w,
        acts.as_ptr(),
        nl as c_int,
        nc as c_int,
    ) != 0
}

/// Q5_K verify-lane GEMV for `1..=128` lanes (`oxe_vl_q5k.inc`).
/// For `9..=16` lanes, unpacks 5-bit weights, 6-bit scales, and mins once per tile and runs SMMLA across
/// all lane pairs (`NP = 5..8`). Bitwise equal to [`gemv_raw`] per lane.
///
/// # Safety
/// Same contract as [`gemv_lanes_raw`], with `outs.len() == acts.len()` in `1..=128`.
#[inline]
#[expect(clippy::manual_is_multiple_of)]
pub unsafe fn gemv_q5k_lanes_raw(
    k: usize,
    outs: &[*mut f32],
    w: *const u8,
    acts: &[*const u8],
    nc: usize,
) -> bool {
    if nc % 8 != 0 {
        return gemv_lanes_raw(QType::Q5K, k, outs, w, acts, nc);
    }
    debug_assert!(outs.len() == acts.len() && k % QK_K == 0);
    let nl = outs.len();
    if !(1..=VL_Q5K_MAX_LANES).contains(&nl) || nc == 0 {
        return false;
    }
    ffi::oxe_vl_q5k_nlanes(
        k as c_int,
        outs.as_ptr(),
        w,
        acts.as_ptr(),
        nl as c_int,
        nc as c_int,
    ) != 0
}

/// Q6_K verify-lane GEMV for `1..=128` lanes (`oxe_vl_q6k.inc`).
/// For `9..=16` lanes, unpacks `ql`/`qh`/`scales` once per tile and runs SMMLA against both lane halves
/// `[0..7]` and `[8..15]`. Bitwise equal to [`gemv_raw`] per lane.
///
/// # Safety
/// Same contract as [`gemv_lanes_raw`], with `outs.len() == acts.len()` in `1..=128`.
#[inline]
#[expect(clippy::manual_is_multiple_of)]
pub unsafe fn gemv_q6k_lanes_raw(
    k: usize,
    outs: &[*mut f32],
    w: *const u8,
    acts: &[*const u8],
    nc: usize,
) -> bool {
    if nc % 8 != 0 {
        return gemv_lanes_raw(QType::Q6K, k, outs, w, acts, nc);
    }
    debug_assert!(outs.len() == acts.len() && k % QK_K == 0);
    if forge::run(QType::Q6K, k, outs, w, acts, nc) {
        return true;
    }
    let nl = outs.len();
    if !(1..=VL_Q6K_MAX_LANES).contains(&nl) || nc == 0 {
        return false;
    }
    // On the M2 dense down projection, keep a 16-lane activation
    // panel live across all row slabs before advancing to the next one.
    if (17..=32).contains(&nl) && k == 10752 && (64..=768).contains(&nc) && sched::is_linux_m2() {
        return outs.chunks(16).zip(acts.chunks(16)).all(|(out, act)| {
            ffi::oxe_vl_q6k_nlanes(
                k as c_int,
                out.as_ptr(),
                w,
                act.as_ptr(),
                out.len() as c_int,
                nc as c_int,
            ) != 0
        });
    }
    ffi::oxe_vl_q6k_nlanes(
        k as c_int,
        outs.as_ptr(),
        w,
        acts.as_ptr(),
        nl as c_int,
        nc as c_int,
    ) != 0
}

/// Q8_0 verify-lane GEMV for `1..=128` lanes (`oxe_vl_q80.inc`).
/// Reads `block_q8_0x4` weights once per tile and runs SMMLA across all lane pairs (`NP = 1..8`).
/// Bitwise equal to [`gemv_raw`] per lane.
///
/// # Safety
/// Same contract as [`gemv_lanes_raw`], with `outs.len() == acts.len()` in `1..=128`.
#[inline]
#[expect(clippy::manual_is_multiple_of)]
pub unsafe fn gemv_q80_lanes_raw(
    k: usize,
    outs: &[*mut f32],
    w: *const u8,
    acts: &[*const u8],
    nc: usize,
) -> bool {
    debug_assert!(outs.len() == acts.len() && nc % QType::Q8_0.nr() == 0 && k % QK8_0 == 0);
    if forge::run(QType::Q8_0, k, outs, w, acts, nc) {
        return true;
    }
    let nl = outs.len();
    #[cfg(draft_asm)]
    if nl == 1 && wave6_decode(QType::Q8_0, k, outs[0], w, acts[0], nc) {
        return true;
    }
    if !(1..=VL_Q80_MAX_LANES).contains(&nl) || nc == 0 {
        return false;
    }
    ffi::oxe_vl_q80_nlanes(
        k as c_int,
        outs.as_ptr(),
        w,
        acts.as_ptr(),
        nl as c_int,
        nc as c_int,
    ) != 0
}

// The packed matrix includes a complete last group, while callers can
// request any number of output rows. Keep scratch out of the aligned path.
#[inline(never)]
unsafe fn gemv_partial_group(
    ty: QType,
    k: usize,
    outs: &[*mut f32],
    w: *const u8,
    acts: &[*const u8],
    nc: usize,
) -> bool {
    let rows = nc / 8 * 8;
    let mut scratch = [[0.0; 8]; 16];
    let mut dst = [std::ptr::null_mut(); 16];
    for (slot, row) in dst.iter_mut().zip(&mut scratch) {
        *slot = row.as_mut_ptr();
    }
    // SAFETY: the caller provides ceil(nc/8) packed groups. The offset
    // selects the last one, and only its live rows reach the outputs.
    unsafe {
        if rows != 0 && !gemv_lanes_raw(ty, k, outs, w, acts, rows) {
            return false;
        }
        let last = w.add(rows * ty.row_bytes(k));
        for (o, a) in outs.chunks(16).zip(acts.chunks(16)) {
            if !gemv_lanes_raw(ty, k, &dst[..o.len()], last, a, 8) {
                return false;
            }
            for (&out, src) in o.iter().zip(&scratch) {
                std::ptr::copy_nonoverlapping(src.as_ptr(), out.add(rows), nc - rows);
            }
        }
    }
    true
}

/// Verify-lane GEMV (csrc/oxe_vl.inc, OD-6b): `outs[l][0..nc) = W . acts[l]` for `1..=128` lanes
/// over the same weight rows. The rows are read and unpacked once per tile and dotted with the lanes in
/// pairs (SMMLA). Bitwise equal to [`gemv_raw`] called once per lane (unit test `vl_gemv_bitwise`).
/// Returns false, with nothing written, when there is no lane kernel for `ty` in this build or the
/// lane count is outside `1..=vl_max_lanes_for(ty)`; the caller then runs [`gemv_raw`] per lane.
///
/// # Safety
/// As [`gemv_raw`] for every lane: `w` at `nc` rows of `k` weights, every `acts[l]` at
/// `ty.act().bytes(k)` readable bytes, every `outs[l]` at `nc` writable floats (lanes must not
/// overlap); `outs.len() == acts.len()`. For Q4_K, Q5_K and Q6_K, partial
/// output groups require weights padded to the next multiple of eight rows.
#[inline]
#[expect(clippy::manual_is_multiple_of)]
pub unsafe fn gemv_lanes_raw(
    ty: QType,
    k: usize,
    outs: &[*mut f32],
    w: *const u8,
    acts: &[*const u8],
    nc: usize,
) -> bool {
    let nl = outs.len();
    if !ty.row_major() && ty != QType::Q3K && forge::run(ty, k, outs, w, acts, nc) {
        return true;
    }
    if !matches!(nl, 1..=VL_PANEL_MAX_LANES)
        || nl != acts.len()
        || nc == 0
        || nc > c_int::MAX as usize
        || k > c_int::MAX as usize
        || k % ty.qk() != 0
    {
        return false;
    }
    if nc % 8 != 0 && matches!(ty, QType::Q4K | QType::Q5K | QType::Q6K) {
        return gemv_partial_group(ty, k, outs, w, acts, nc);
    }
    debug_assert!(nc % ty.nr() == 0 && k % ty.qk() == 0);
    #[cfg(draft_asm)]
    if nl == 1 && wave6_decode(ty, k, outs[0], w, acts[0], nc) {
        return true;
    }
    if !(1..=vl_max_lanes_for(ty)).contains(&nl) || nc == 0 {
        return false;
    }
    let t = match ty {
        QType::Q3K => 3,
        QType::Q4K => 4,
        QType::Q5K => 5,
        QType::Q6K => 6,
        QType::Q8_0 => 80,
        row_formats!() => {
            // SAFETY: the validated pointer arrays cover nl complete rows, nl <= 128.
            ffi::oxe_mixed_lanes(
                ty.mixed_id(),
                ty.block_bytes(),
                k,
                outs.as_ptr(),
                w,
                acts.as_ptr(),
                nl,
                nc,
            );
            return true;
        }
    };
    ffi::oxe_vl_gemv(
        t,
        k as c_int,
        outs.as_ptr(),
        w,
        acts.as_ptr(),
        nl as c_int,
        nc as c_int,
    ) != 0
}

/// Whether [`gemv_lanes_raw`] has a kernel for `ty` in this build.
pub fn gemv_lanes_has(ty: QType) -> bool {
    let k = ty.qk() * 8;
    let w = vec![0u8; ty.block_x_bytes() * 8];
    let a = vec![0u8; ty.act().bytes(k)];
    let mut o = [[0f32; 8]; 2];
    let (o0, o1) = o.split_at_mut(1);
    // SAFETY: one zeroed row group of k weights, two zeroed activations, two 8-float outputs (>= nr).
    unsafe {
        gemv_lanes_raw(
            ty,
            k,
            &[o0[0].as_mut_ptr(), o1[0].as_mut_ptr()],
            w.as_ptr(),
            &[a.as_ptr(), a.as_ptr()],
            ty.nr(),
        )
    }
}

/// Greedy packed head, retaining only the first maximum per lane in row order.
/// The caller provides 256 floats per lane, reused across vocabulary tiles.
/// Returns false for unsupported lane counts or layouts.
#[expect(clippy::chunks_exact_to_as_chunks, clippy::manual_is_multiple_of)]
pub fn gemv_lanes_top1(
    ty: QType,
    k: usize,
    packed: &[u8],
    acts: &[&[u8]],
    scratch: &mut [f32],
    winners: &mut [(usize, f32)],
) -> bool {
    const TILE: usize = 256;
    let nl = acts.len();
    if !(1..=vl_max_lanes_for(ty)).contains(&nl)
        || k == 0
        || k > c_int::MAX as usize
        || k % ty.qk() != 0
        || scratch.len() < TILE * nl
        || winners.len() != nl
        || acts.iter().any(|a| a.len() < ty.act().bytes(k))
    {
        return false;
    }
    let rb = ty.row_bytes(k);
    if packed.is_empty() || packed.len() % (rb * ty.nr()) != 0 {
        return false;
    }
    let mut inputs = [std::ptr::null(); VL_PANEL_MAX_LANES];
    for (p, a) in inputs.iter_mut().zip(acts) {
        *p = a.as_ptr();
    }
    winners.fill((0, f32::NEG_INFINITY));
    for (tile, weights) in packed.chunks(TILE * rb).enumerate() {
        let n = weights.len() / rb;
        let mut outputs = [std::ptr::null_mut(); VL_PANEL_MAX_LANES];
        for (p, row) in outputs.iter_mut().zip(scratch.chunks_exact_mut(TILE)) {
            *p = row.as_mut_ptr();
        }
        // SAFETY: each tile contains complete row groups, every input covers k,
        // and the output slices are disjoint with capacity TILE >= n.
        if !unsafe { gemv_lanes_raw(ty, k, &outputs[..nl], weights.as_ptr(), &inputs[..nl], n) } {
            return false;
        }
        for (winner, row) in winners.iter_mut().zip(scratch.chunks_exact(TILE)) {
            // SAFETY: the kernel wrote n values and 0 < n <= TILE.
            let i = unsafe { ffi::oxe_argmax_first(row.as_ptr(), n as c_int) } as usize;
            if row[i] > winner.1 {
                *winner = (tile * TILE + i, row[i]);
            }
        }
    }
    true
}

/// Safe wrapper of [`gemv_raw`] over a repacked weight slice and activation bytes.
#[expect(clippy::manual_is_multiple_of)]
pub fn gemv(ty: QType, k: usize, out: &mut [f32], w: &[u8], a: &[u8]) {
    let nc = out.len();
    assert!(nc % ty.nr() == 0 && k % ty.qk() == 0);
    assert!(k > 0 && nc > 0 && c_int::try_from(k).is_ok() && c_int::try_from(nc).is_ok());
    let bytes = nc.checked_mul(ty.row_bytes(k)).expect("gemv size overflow");
    assert!(w.len() >= bytes && a.len() >= ty.act().bytes(k));
    // SAFETY: sizes checked above.
    unsafe { gemv_raw(ty, k, out.as_mut_ptr(), w.as_ptr(), a.as_ptr(), nc) }
}

/// The scalar `_generic` GEMV on the same interleaved layout (reference for tests).
#[expect(clippy::manual_is_multiple_of)]
pub fn gemv_generic(ty: QType, k: usize, out: &mut [f32], w: &[u8], a: &[u8]) {
    let nc = out.len();
    assert!(nc % ty.nr() == 0 && k % ty.qk() == 0);
    assert!(k > 0 && nc > 0 && c_int::try_from(k).is_ok() && c_int::try_from(nc).is_ok());
    let bytes = nc.checked_mul(ty.row_bytes(k)).expect("gemv size overflow");
    assert!(w.len() >= bytes && a.len() >= ty.act().bytes(k));
    let (kk, ncc) = (
        c_int::try_from(k).expect("columns"),
        c_int::try_from(nc).expect("rows"),
    );
    let (o, wp, ap) = (out.as_mut_ptr(), w.as_ptr(), a.as_ptr());
    // SAFETY: sizes checked above.
    unsafe {
        match ty {
            row_formats!() => {
                ffi::oxe_mixed(ty.mixed_id(), ty.block_bytes(), k, o, 0, wp, ap, 1, nc)
            }
            QType::Q3K => ffi::ggml_gemv_q3_K_8x8_q8_K_generic(kk, o, 0, wp, ap, 1, ncc),
            QType::Q4K => ffi::ggml_gemv_q4_K_8x8_q8_K_generic(kk, o, 0, wp, ap, 1, ncc),
            QType::Q5K => ffi::ggml_gemv_q5_K_8x8_q8_K_generic(kk, o, 0, wp, ap, 1, ncc),
            QType::Q6K => ffi::ggml_gemv_q6_K_8x8_q8_K_generic(kk, o, 0, wp, ap, 1, ncc),
            QType::Q8_0 => ffi::ggml_gemv_q8_0_4x8_q8_0_generic(kk, o, 0, wp, ap, 1, ncc),
        }
    }
}

/// Row-major reference: dot of one un-repacked weight row with an activation row.
#[expect(clippy::manual_is_multiple_of)]
pub fn vec_dot_generic(ty: QType, k: usize, row: &[u8], a: &[u8]) -> f32 {
    let kk = c_int::try_from(k).expect("columns");
    assert!(
        k > 0 && k % ty.qk() == 0 && row.len() >= ty.row_bytes(k) && a.len() >= ty.act().bytes(k)
    );
    let mut s = 0f32;
    let (r, ap) = (row.as_ptr(), a.as_ptr());
    // SAFETY: sizes checked above; nrc = 1 writes one float.
    unsafe {
        match ty {
            row_formats!() => {
                ffi::oxe_mixed(ty.mixed_id(), ty.block_bytes(), k, &mut s, 0, r, ap, 1, 1)
            }
            QType::Q3K => ffi::ggml_vec_dot_q3_K_q8_K_generic(kk, &mut s, 0, r, 0, ap, 0, 1),
            QType::Q4K => ffi::ggml_vec_dot_q4_K_q8_K_generic(kk, &mut s, 0, r, 0, ap, 0, 1),
            QType::Q5K => ffi::ggml_vec_dot_q5_K_q8_K_generic(kk, &mut s, 0, r, 0, ap, 0, 1),
            QType::Q6K => ffi::ggml_vec_dot_q6_K_q8_K_generic(kk, &mut s, 0, r, 0, ap, 0, 1),
            QType::Q8_0 => ffi::ggml_vec_dot_q8_0_q8_0_generic(kk, &mut s, 0, r, 0, ap, 0, 1),
        }
    }
    s
}

/// Dequantise one row (`ggml_get_rows` -> `to_float`) of a supported embedding type.
#[expect(clippy::manual_is_multiple_of)]
pub fn dequantize_row(ty: QType, src: &[u8], out: &mut [f32]) {
    let k = out.len();
    assert!(k % ty.qk() == 0 && src.len() >= ty.row_bytes(k));
    // SAFETY: sizes checked.
    unsafe {
        let (s, o, kk) = (src.as_ptr(), out.as_mut_ptr(), k as i64);
        match ty {
            QType::Q8_0 => ffi::dequantize_row_q8_0(s, o, kk),
            QType::Q4K => ffi::dequantize_row_q4_K(s, o, kk),
            QType::Q5K => ffi::dequantize_row_q5_K(s, o, kk),
            QType::Q6K => ffi::dequantize_row_q6_K(s, o, kk),
            row_formats!() => ffi::oxe_mixed(
                ty.mixed_id(),
                ty.block_bytes(),
                k,
                o,
                0,
                s,
                std::ptr::null(),
                1,
                1,
            ),
            QType::Q3K => ffi::dequantize_row_q3_K(s, o, kk),
        }
    }
}

/// f32 -> f16 bits.
pub fn f32_to_f16(x: &[f32], y: &mut [u16]) {
    assert!(y.len() >= x.len());
    // SAFETY: y has at least x.len() elements.
    unsafe { ffi::oxe_f32_to_f16(x.as_ptr(), y.as_mut_ptr(), x.len() as i64) }
}

pub mod draft;
pub mod fused;
pub mod minicpm5;
pub mod oxq3p;
pub mod wave10;
pub mod wave5;
pub mod wave9;

/// Safe wrappers of the ported ops (see csrc/oxe_ops.cpp for the upstream function each mirrors).
pub mod ops {
    use super::ffi;

    pub fn rms_norm(x: &[f32], y: &mut [f32], eps: f32) {
        assert!(y.len() >= x.len());
        unsafe { ffi::oxe_rms_norm_f32(x.as_ptr(), y.as_mut_ptr(), x.len() as i64, eps) }
    }
    /// y = rms_norm(x) * w (llama.cpp's fused RMS_NORM + MUL).
    pub fn rms_norm_mul(x: &[f32], w: &[f32], y: &mut [f32], eps: f32) {
        assert!(y.len() >= x.len() && w.len() >= x.len());
        unsafe {
            ffi::oxe_rms_norm_mul_f32(x.as_ptr(), w.as_ptr(), y.as_mut_ptr(), x.len() as i64, eps)
        }
    }
    /// Quantize weighted RMSNorm directly, staging one block in caller scratch.
    #[expect(clippy::manual_is_multiple_of)]
    pub fn rms_norm_mul_q8k(
        x: &[f32],
        w: &[f32],
        y: &mut [u8],
        tile: &mut [f32; super::QK_K],
        eps: f32,
    ) {
        let n = x.len();
        assert!(n > 0 && n % super::QK_K == 0 && w.len() >= n);
        assert!(y.len() >= super::ActType::Q8K.bytes(n));
        // SAFETY: complete input blocks, output capacity and scratch size checked above.
        unsafe {
            ffi::oxe_rms_q8k(
                x.as_ptr(),
                w.as_ptr(),
                y.as_mut_ptr(),
                n as i64,
                tile.as_mut_ptr(),
                eps,
            )
        }
    }
    pub fn gdn_l2_norm(x: &mut [f32], eps: f32) {
        unsafe { ffi::oxe_gdn_l2_norm_f32(x.as_mut_ptr(), x.len() as i64, eps) }
    }
    pub fn scale(y: &mut [f32], v: f32) {
        unsafe { ffi::oxe_vec_scale_f32(y.len() as i32, y.as_mut_ptr(), v) }
    }
    pub fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
        assert!(y.len() >= x.len());
        unsafe { ffi::oxe_vec_dot_f32(x.len() as i32, x.as_ptr(), y.as_ptr()) }
    }
    pub fn dot_bf16_bf16(x: &[u16], y: &[u16]) -> f32 {
        assert!(y.len() >= x.len());
        unsafe { ffi::oxe_vec_dot_bf16_bf16(x.len() as i32, x.as_ptr(), y.as_ptr()) }
    }
    pub fn dot_bf16_f32(x: &[u16], y: &[f32]) -> f32 {
        assert!(y.len() >= x.len());
        unsafe { ffi::oxe_vec_dot_bf16_f32(x.len() as i32, x.as_ptr(), y.as_ptr()) }
    }
    pub fn fp32_to_fp16(x: &[f32], y: &mut [u16]) {
        assert!(y.len() >= x.len());
        unsafe { ffi::oxe_fp32_to_fp16_row(x.as_ptr(), y.as_mut_ptr(), x.len() as i64) }
    }
    pub fn silu(x: &[f32], y: &mut [f32]) {
        assert!(y.len() >= x.len());
        unsafe { ffi::oxe_silu_f32(x.len() as i32, y.as_mut_ptr(), x.as_ptr()) }
    }
    pub fn swiglu(gate: &[f32], up: &[f32], y: &mut [f32]) {
        assert!(y.len() >= gate.len() && up.len() >= gate.len());
        unsafe {
            ffi::oxe_swiglu_f32(
                gate.len() as i32,
                y.as_mut_ptr(),
                gate.as_ptr(),
                up.as_ptr(),
            )
        }
    }
    /// # Safety
    /// Each y + i * stride must be writable and disjoint from x.
    pub unsafe fn half_strided(x: &[f32], y: *mut u16, stride: usize) {
        #[cfg(draft_asm)]
        {
            unsafe extern "C" {
                fn oxe_w2_half_strided(x: *const f32, y: *mut u16, n: usize, stride: usize);
            }
            unsafe { oxe_w2_half_strided(x.as_ptr(), y, x.len(), stride) }
        }
        #[cfg(not(draft_asm))]
        for i in 0..x.len() {
            unsafe { ffi::oxe_fp32_to_fp16_row(x.as_ptr().add(i), y.add(i * stride), 1) }
        }
    }

    pub fn fast_sigmoid(x: &[f32], y: &mut [f32]) {
        assert!(y.len() >= x.len());
        #[cfg(draft_asm)]
        if x.len() >= 8 && crate::draft::enabled() {
            unsafe extern "C" {
                fn oxe_w2_sigmoid_f32(x: *const f32, y: *mut f32, groups: usize);
            }
            // SAFETY: both spans cover all complete groups.
            unsafe { oxe_w2_sigmoid_f32(x.as_ptr(), y.as_mut_ptr(), x.len() / 8) };
            let end = x.len() / 8 * 8;
            if end < x.len() {
                sigmoid(&x[end..], &mut y[end..]);
            }
            return;
        }
        sigmoid(x, y);
    }

    pub fn sigmoid(x: &[f32], y: &mut [f32]) {
        assert!(y.len() >= x.len());
        unsafe { ffi::oxe_sigmoid_f32(x.len() as i64, y.as_mut_ptr(), x.as_ptr()) }
    }
    pub fn sigmoid1(x: f32) -> f32 {
        let mut y = 0f32;
        unsafe { ffi::oxe_sigmoid_f32(1, &mut y, &x) };
        y
    }
    pub fn softplus(x: &[f32], y: &mut [f32]) {
        assert!(y.len() >= x.len());
        unsafe { ffi::oxe_softplus_f32(x.len() as i64, y.as_mut_ptr(), x.as_ptr()) }
    }
    pub fn sum(x: &[f32]) -> f32 {
        unsafe { ffi::oxe_vec_sum_f32(x.len() as i32, x.as_ptr()) }
    }
    /// ggml_soft_max (scale 1, no mask) of one row; `wp` is scratch of x.len() floats.
    pub fn soft_max(x: &[f32], y: &mut [f32], wp: &mut [f32]) {
        let n = x.len();
        assert!(y.len() >= n && wp.len() >= n);
        unsafe {
            ffi::oxe_soft_max_f32(
                n as i32,
                y.as_mut_ptr(),
                x.as_ptr(),
                1.0,
                std::ptr::null(),
                wp.as_mut_ptr(),
            )
        }
    }
    /// ggml_argsort_top_k (descending, std::sort tie order); scratch >= x.len(). `k == x.len()`
    /// is the full descending order (an MoE that routes every token to all its experts,
    /// `expert_used_count == expert_count`, as ggml_argsort_top_k allows); `k > x.len()` is a
    /// caller bug (the model loader refuses such a GGUF with an error).
    pub fn argsort_top_k(x: &[f32], k: usize, out: &mut [i32], scratch: &mut [i32]) {
        assert!(
            out.len() >= k && scratch.len() >= x.len() && k <= x.len(),
            "argsort_top_k: k {k} > n {}",
            x.len()
        );
        unsafe {
            ffi::oxe_argsort_top_k_f32(
                x.as_ptr(),
                x.len() as i32,
                k as i32,
                out.as_mut_ptr(),
                scratch.as_mut_ptr(),
            )
        }
    }
}

#[cfg(test)]
mod tests;

/// Scalar correctness oracle: native packed expert -> one temporary HMX tile.
/// No allocation or resident format change. Not a performance implementation.
#[expect(clippy::too_many_arguments)]
pub fn native_expert_tile(
    ty: QType,
    src: &[u8],
    k: usize,
    rows: usize,
    experts: usize,
    expert: usize,
    row0: usize,
    k0: usize,
    out: &mut [u16; 1024],
) -> Result<(), &'static str> {
    let kind = match ty {
        QType::Q3K => 3,
        QType::Q4K => 4,
        _ => return Err("native expert type unsupported"),
    };
    let cv = |n| u32::try_from(n).map_err(|_| "native expert geometry exceeds protocol");
    let (k, rows, experts, expert, row0, k0) = (
        cv(k)?,
        cv(rows)?,
        cv(experts)?,
        cv(expert)?,
        cv(row0)?,
        cv(k0)?,
    );
    // SAFETY: source/output slices are disjoint and live; C validates all geometry,
    // source bounds and fixed tile capacity before indexing either slice.
    let rc = unsafe {
        ffi::oxe_native_expert_tile(
            out.as_mut_ptr(),
            1024,
            src.as_ptr(),
            src.len(),
            kind,
            k,
            rows,
            experts,
            expert,
            row0,
            k0,
        )
    };
    match rc {
        0 => Ok(()),
        -2 => Err("non-finite native expert tile"),
        _ => Err("native expert tile geometry/bounds"),
    }
}

#[cfg(test)]
mod native_expert_tests {
    use super::*;
    fn source(ty: QType, k: usize, rows: usize, experts: usize, seed: u32) -> Vec<u8> {
        let block = ty.block_bytes();
        let mut data = vec![0u8; ty.row_bytes(k) * rows * experts];
        let mut rng = seed;
        for b in data.chunks_exact_mut(block) {
            for v in b.iter_mut() {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (rng >> 24) as u8;
            }
            let put =
                |b: &mut [u8], at: usize, h: u16| b[at..at + 2].copy_from_slice(&h.to_le_bytes());
            // finite scales with varied mantissas/exponents, including subnormals
            let h = if rng & 7 == 0 {
                (rng as u16 & 0x03ff) | 1
            } else {
                0x1000 | (rng as u16 & 0x0fff)
            };
            if ty == QType::Q3K {
                put(b, 108, h);
            } else {
                put(b, 0, h);
                put(b, 2, 0x0c00 | (rng as u16 & 0x03ff));
            }
        }
        data
    }
    #[test]
    fn native_tiles_equal_original_row_dequantization_for_all_elements() {
        for ty in [QType::Q3K, QType::Q4K] {
            for (k, rows, experts, seed) in [(256, 32, 1, 1), (512, 64, 3, 29), (1024, 96, 2, 149)]
            {
                let raw = source(ty, k, rows, experts, seed);
                let mut packed = vec![0u8; raw.len()];
                repack(ty, &raw, &mut packed, rows * experts, k);
                let mut reference = vec![0f32; k * rows * experts];
                for (r, row) in reference.chunks_exact_mut(k).enumerate() {
                    let bytes = ty.row_bytes(k);
                    dequantize_row(ty, &raw[r * bytes..(r + 1) * bytes], row);
                }
                let mut expected = vec![0u16; reference.len()];
                f32_to_f16(&reference, &mut expected);
                for e in 0..experts {
                    for row0 in (0..rows).step_by(32) {
                        for k0 in (0..k).step_by(32) {
                            let mut tile = [0u16; 1024];
                            native_expert_tile(
                                ty, &packed, k, rows, experts, e, row0, k0, &mut tile,
                            )
                            .unwrap();
                            for n in 0..32 {
                                for c in 0..32 {
                                    let at = (c / 2) * 64 + 2 * n + c % 2;
                                    assert_eq!(
                                        tile[at],
                                        expected[(e * rows + row0 + n) * k + k0 + c],
                                        "{ty:?} e{e} row{} k{}",
                                        row0 + n,
                                        k0 + c
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn malformed_geometry_refused_without_output_write() {
        let src = vec![0u8; 3520];
        for (ty, k, rows, experts, e, r, c, len) in [
            (QType::Q5K, 256, 32, 1, 0, 0, 0, 3520),
            (QType::Q3K, 0, 32, 1, 0, 0, 0, 3520),
            (QType::Q3K, 256, 31, 1, 0, 0, 0, 3520),
            (QType::Q3K, 256, 32, 0, 0, 0, 0, 3520),
            (QType::Q3K, 256, 32, 1, 1, 0, 0, 3520),
            (QType::Q3K, 256, 32, 1, 0, 1, 0, 3520),
            (QType::Q3K, 256, 32, 1, 0, 0, 1, 3520),
            (QType::Q3K, 256, 32, 1, 0, 32, 0, 3520),
            (QType::Q3K, 256, 32, 1, 0, 0, 256, 3520),
            (QType::Q3K, 256, 32, 1, 0, 0, 0, 3519),
            (QType::Q3K, usize::MAX, 32, 1, 0, 0, 0, 3520),
        ] {
            let mut out = [0x2a2a; 1024];
            assert!(
                native_expert_tile(ty, &src[..len], k, rows, experts, e, r, c, &mut out).is_err()
            );
            assert_eq!(out, [0x2a2a; 1024]);
        }
    }

    #[test]
    fn q4_0_mat4_signed_ties_zero_and_nibbles() {
        let mut x = [0.; 128];
        for r in 0..3 {
            x[r * 32] = if r == 1 { -8. } else { 8. };
            x[r * 32 + 16] = -x[r * 32];
            x[r * 32 + 8] = 0.5;
        }
        let mut y = [0x55; 80];
        quantize_mat4_q4_0(&x, &mut y);
        assert_eq!(&y[..8], &[0, 188, 0, 60, 0, 188, 0, 128]);
        for r in 0..4 {
            assert_eq!(y[8 + 8 * r], if r == 3 { 0x88 } else { 0xf0 });
            assert_eq!(y[40 + 8 * r], if r == 1 { 0x89 } else { 0x88 });
        }
        assert_eq!(&y[72..], &[0x55; 8]);
    }

    #[test]
    #[expect(clippy::identity_op, clippy::needless_range_loop)]
    fn neon_quantize_mat_q8k_4x8_matches_generic_bitwise() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };
        for &k in &[256usize, 512, 2048] {
            let mut x = vec![0f32; 4 * k];
            for v in &mut x {
                *v = next_f32() * 7.5;
            }
            // Exercise edge cases: all-zero block, signed amax tie (+v then -v, -v then +v), half-way rounding ties.
            for j in 0..256 {
                x[j] = 0.0;
            }
            x[k + 7] = 12.0;
            x[k + 19] = -12.0;
            x[2 * k + 3] = -12.0;
            x[2 * k + 11] = 12.0;
            x[3 * k + 0] = 254.0;
            x[3 * k + 1] = 1.0; // 1.0 * (-127/254) = -0.5 (exact tie to even!)
            x[3 * k + 2] = 3.0; // -1.5 (exact tie to even!)
            x[3 * k + 3] = -5.0; // +2.5 (exact tie to even!)

            let bytes = 4 * ActType::Q8K.bytes(k);
            let mut got = vec![0xAAu8; bytes];
            let mut want = vec![0x55u8; bytes];
            unsafe {
                ffi::oxe_quantize_mat_q8_K_4x8(x.as_ptr(), got.as_mut_ptr(), k as i64);
                ffi::ggml_quantize_mat_q8_K_4x8_generic(x.as_ptr(), want.as_mut_ptr(), k as i64);
            }
            assert_eq!(got, want, "oxe_quantize_mat_q8_K_4x8 mismatch for k={k}");
        }
    }

    #[test]
    fn pf_gemm_q80_matches_reference_bitwise() {
        let mut seed = 0x243f_6a88_85a3_08d3u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };
        for &(k, nr, nc) in &[
            (32usize, 4usize, 4usize),
            (64, 8, 8),
            (128, 12, 12),
            (256, 68, 72),
            (512, 128, 128),
            (1024, 64, 64),
        ] {
            let mut w_raw = vec![0u8; QType::Q8_0.row_bytes(k) * nc];
            let mut w_f32 = vec![0f32; k];
            let rb = QType::Q8_0.row_bytes(k);
            for r in 0..nc {
                for v in &mut w_f32 {
                    *v = next_f32() * 2.0;
                }
                unsafe {
                    quantize_row_raw(
                        ActType::Q8_0,
                        w_f32.as_ptr(),
                        w_raw[r * rb..].as_mut_ptr(),
                        k,
                    );
                }
            }
            let mut w_pack = vec![0u8; w_raw.len()];
            repack(QType::Q8_0, &w_raw, &mut w_pack, nc, k);

            let mut a_f32 = vec![0f32; nr * k];
            for v in &mut a_f32 {
                *v = next_f32() * 3.0;
            }
            let grp_bytes = 4 * ActType::Q8_0.bytes(k);
            let mut a_pack = vec![0u8; (nr / 4) * grp_bytes];
            for g in 0..nr / 4 {
                unsafe {
                    quantize_mat4_raw(
                        ActType::Q8_0,
                        a_f32[g * 4 * k..].as_ptr(),
                        a_pack[g * grp_bytes..].as_mut_ptr(),
                        k,
                    );
                }
            }
            let bs = nc + 4; // test non-trivial output stride too
            let mut got = vec![0f32; nr * bs];
            let mut want = vec![0f32; nr * bs];
            unsafe {
                ffi::oxe_pf_gemm_q8_0(
                    k as c_int,
                    got.as_mut_ptr(),
                    bs,
                    w_pack.as_ptr(),
                    a_pack.as_ptr(),
                    nr as c_int,
                    nc as c_int,
                );
                ffi::ggml_gemm_q8_0_4x8_q8_0(
                    k as c_int,
                    want.as_mut_ptr(),
                    bs,
                    w_pack.as_ptr(),
                    a_pack.as_ptr(),
                    nr as c_int,
                    nc as c_int,
                );
            }
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "oxe_pf_gemm_q8_0 mismatch for k={k} nr={nr} nc={nc}"
            );
        }
    }

    fn cos_and_rel_l2(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb, mut e2, mut ma) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
            let d = (xf - yf).abs();
            if d > ma {
                ma = d;
            }
            e2 += d * d;
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        let rel = (e2 / nb.max(1e-30)).sqrt();
        (cos, rel, ma)
    }

    #[test]
    fn v0514_dot_q8_tile_smmla_matches_generic_bit_exact() {
        let mut seed = 0x514d_0708_9abc_def0u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };
        for &(n, nx, ny) in &[
            (32usize, 8usize, 8usize),
            (64, 9, 12),
            (128, 8, 8),
            (128, 13, 15),
            (128, 16, 16),
            (128, 64, 32),
            (128, 256, 68),
            (256, 12, 9),
            (256, 72, 36),
        ] {
            let rb = ActType::Q8_0.bytes(n);
            let xs = rb + 34; // test non-contiguous row stride too
            let ys = rb + 34;
            let mut x_q8 = vec![0u8; nx * xs];
            let mut y_q8 = vec![0u8; ny * ys];
            let mut tmp = vec![0.0f32; n];
            for r in 0..nx {
                for v in &mut tmp {
                    *v = next_f32() * 3.0;
                }
                quantize_act(ActType::Q8_0, &tmp, &mut x_q8[r * xs..r * xs + rb]);
            }
            for c in 0..ny {
                for v in &mut tmp {
                    *v = next_f32() * 3.0;
                }
                quantize_act(ActType::Q8_0, &tmp, &mut y_q8[c * ys..c * ys + rb]);
            }
            let oy = nx + 3;
            let mut got = vec![f32::NAN; ny * oy];
            let mut want = vec![0.0f32; ny * oy];
            unsafe {
                ffi::oxe_dot_q8_tile(
                    n as c_int,
                    x_q8.as_ptr(),
                    xs as i64,
                    nx as c_int,
                    y_q8.as_ptr(),
                    ys as i64,
                    ny as c_int,
                    got.as_mut_ptr(),
                    1,
                    oy as i64,
                );
            }
            for c in 0..ny {
                for r in 0..nx {
                    want[c * oy + r] = vec_dot_generic(
                        QType::Q8_0,
                        n,
                        &x_q8[r * xs..r * xs + rb],
                        &y_q8[c * ys..c * ys + rb],
                    );
                }
            }
            let mut max_abs = 0.0f32;
            for c in 0..ny {
                for r in 0..nx {
                    let g = got[c * oy + r];
                    let w = want[c * oy + r];
                    max_abs = max_abs.max((g - w).abs());
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "SMMLA bit-exact mismatch n={n} nx={nx} ny={ny} r={r} c={c}: got={g} want={w}"
                    );
                }
            }
            assert_eq!(max_abs, 0.0);
        }
    }

    #[test]
    fn v0514_pv_q8_int_sink_tail_pinning_accuracy_and_edges() {
        let mut seed = 0x514d_51aa_cafe_babeu64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };

        // 1. Extreme attention-sink spike test: p[0..4] holds ~90% mass while bulk p[4..256] holds
        // ~10% spread across 252 tokens — tested with BOTH uniform V scale (1x) and outlier sink
        // V scale (15x).
        let hd = 128usize;
        let np = 256usize;
        let rb = ActType::Q8_0.bytes(hd);
        for &(sink_amp, label) in &[(1.0f32, "uniform-V"), (15.0f32, "outlier-V-15x")] {
            for &ncol in &[1usize, 4, 5, 8, 12, 16] {
                let mut v_q8 = vec![0u8; np * rb];
                let mut row = vec![0.0f32; hd];
                for p in 0..np {
                    let amp = if p < 4 { sink_amp } else { 1.0 };
                    for x in &mut row {
                        *x = next_f32() * amp;
                    }
                    quantize_act(ActType::Q8_0, &row, &mut v_q8[p * rb..(p + 1) * rb]);
                }
                let mut prob_f32 = vec![0.0f32; ncol * np];
                for c in 0..ncol {
                    // 90% probability mass concentrated in attention sinks pos 0..4,
                    // 10% distributed across bulk pos 4..256 (~0.0004 each).
                    prob_f32[c * np] = 0.55;
                    prob_f32[c * np + 1] = 0.18;
                    prob_f32[c * np + 2] = 0.10;
                    prob_f32[c * np + 3] = 0.07;
                    let mut bsum = 0.0f32;
                    for p in 4..np {
                        let w = 0.25 + (next_f32() * 0.5 + 0.5);
                        prob_f32[c * np + p] = w;
                        bsum += w;
                    }
                    for p in 4..np {
                        prob_f32[c * np + p] *= 0.10 / bsum;
                    }
                }
                let mut prob_f16 = vec![0u16; ncol * np];
                f32_to_f16(&prob_f32, &mut prob_f16);

                let nc4 = ncol.div_ceil(4) * 4;
                let mut fast_scr = vec![0.0f32; 2 * np * nc4];
                let mut out_ref = vec![0.0f32; ncol * hd];
                unsafe {
                    ffi::oxe_pv_q8_fast(
                        hd as c_int,
                        v_q8.as_ptr(),
                        rb as i64,
                        0,
                        np as c_int,
                        prob_f16.as_ptr(),
                        np as i64,
                        ncol as c_int,
                        out_ref.as_mut_ptr(),
                        fast_scr.as_mut_ptr(),
                    );
                }

                let ib =
                    unsafe { ffi::oxe_pv_q8_int_scratch(hd as c_int, np as c_int, ncol as c_int) }
                        as usize;
                let mut int_scr = vec![0u32; ib.div_ceil(4)];
                for &bits in &[16i32, 8i32] {
                    let mut out_unpinned = vec![0.0f32; ncol * hd];
                    let mut out_pinned = vec![0.0f32; ncol * hd];
                    unsafe {
                        ffi::oxe_pv_q8_int(
                            hd as c_int,
                            v_q8.as_ptr(),
                            rb as i64,
                            0,
                            np as c_int,
                            prob_f16.as_ptr(),
                            np as i64,
                            ncol as c_int,
                            out_unpinned.as_mut_ptr(),
                            int_scr.as_mut_ptr() as *mut core::ffi::c_void,
                            bits,
                        );
                        ffi::oxe_pv_q8_int_pinned(
                            hd as c_int,
                            v_q8.as_ptr(),
                            rb as i64,
                            0,
                            np as c_int,
                            prob_f16.as_ptr(),
                            np as i64,
                            ncol as c_int,
                            out_pinned.as_mut_ptr(),
                            int_scr.as_mut_ptr() as *mut core::ffi::c_void,
                            bits,
                            4,
                            16,
                        );
                    }
                    let (cos_u, rel_u, ma_u) = cos_and_rel_l2(&out_unpinned, &out_ref);
                    let (cos_p, rel_p, ma_p) = cos_and_rel_l2(&out_pinned, &out_ref);
                    let ratio = rel_u / rel_p.max(1e-12);
                    if ncol == 16 {
                        eprintln!(
                            "[sink-spike {label} bits={bits} ncol={ncol}] unpinned: rel={rel_u:.3e} ma={ma_u:.3e} cos={cos_u:.8} | \
                             pinned(4,16): rel={rel_p:.3e} ma={ma_p:.3e} cos={cos_p:.8} ({ratio:.1}x lower err)"
                        );
                    }
                    assert!(
                        ratio >= 10.0,
                        "sink pinning {label} bits={bits} ncol={ncol} did not slash error >=10x: unpinned={rel_u:.3e} pinned={rel_p:.3e} ({ratio:.2}x)"
                    );
                    assert!(
                        cos_p >= 0.99998,
                        "sink pinning {label} bits={bits} ncol={ncol} cos={cos_p:.8} < 0.99998"
                    );
                }
            }
        }

        // 2. Edge cases: all-pinned (np <= 20), zero-bulk (only sinks non-zero), all-zero probs,
        // non-zero p0 slice, and tail-only pinning.
        for &(np_e, ph, pt, ncol) in &[
            (1usize, 4usize, 16usize, 4usize),
            (16, 4, 16, 9),
            (20, 4, 16, 16),
            (37, 4, 16, 7),
            (64, 0, 16, 12),
            (128, 4, 0, 5),
        ] {
            let mut v_q8 = vec![0u8; (np_e + 8) * rb];
            let mut row = vec![0.0f32; hd];
            for p in 0..np_e + 8 {
                for x in &mut row {
                    *x = next_f32() * 2.0;
                }
                quantize_act(ActType::Q8_0, &row, &mut v_q8[p * rb..(p + 1) * rb]);
            }
            let ps = np_e + 8;
            let p0 = 3usize;
            let p1 = p0 + np_e;
            for mode in 0..3 {
                let mut pf32 = vec![0.0f32; ncol * ps];
                if mode == 0 {
                    // dense positive probs
                    for c in 0..ncol {
                        for p in p0..p1 {
                            pf32[c * ps + p] = (next_f32() * 0.5 + 0.5) * 0.05;
                        }
                    }
                } else if mode == 1 {
                    // only first 2 positions non-zero (zero bulk!)
                    for c in 0..ncol {
                        pf32[c * ps + p0] = 0.7;
                        if np_e > 1 {
                            pf32[c * ps + p0 + 1] = 0.3;
                        }
                    }
                } // mode == 2: all-zero probs
                let mut pf16 = vec![0u16; ncol * ps];
                f32_to_f16(&pf32, &mut pf16);
                let nc4 = ncol.div_ceil(4) * 4;
                let mut fscr = vec![0.0f32; 2 * np_e * nc4];
                let mut ref_out = vec![f32::NAN; ncol * hd];
                let ib = unsafe {
                    ffi::oxe_pv_q8_int_scratch(hd as c_int, np_e as c_int, ncol as c_int)
                } as usize;
                let mut iscr = vec![0u32; ib.div_ceil(4)];
                let mut got_out = vec![f32::NAN; ncol * hd];
                unsafe {
                    ffi::oxe_pv_q8_fast(
                        hd as c_int,
                        v_q8.as_ptr(),
                        rb as i64,
                        p0 as c_int,
                        p1 as c_int,
                        pf16.as_ptr(),
                        ps as i64,
                        ncol as c_int,
                        ref_out.as_mut_ptr(),
                        fscr.as_mut_ptr(),
                    );
                    ffi::oxe_pv_q8_int_pinned(
                        hd as c_int,
                        v_q8.as_ptr(),
                        rb as i64,
                        p0 as c_int,
                        p1 as c_int,
                        pf16.as_ptr(),
                        ps as i64,
                        ncol as c_int,
                        got_out.as_mut_ptr(),
                        iscr.as_mut_ptr() as *mut core::ffi::c_void,
                        16,
                        ph as c_int,
                        pt as c_int,
                    );
                }
                assert!(got_out.iter().all(|v| v.is_finite()));
                if mode == 2 || ph + pt >= np_e || (mode == 1 && ph >= 2) {
                    assert_eq!(
                        got_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        ref_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "exact FP32 edge mismatch np={np_e} ph={ph} pt={pt} ncol={ncol} mode={mode}"
                    );
                } else {
                    let (cos, _, _) = cos_and_rel_l2(&got_out, &ref_out);
                    assert!(
                        cos >= 0.99998,
                        "edge cos={cos:.8} np={np_e} ph={ph} pt={pt} ncol={ncol} mode={mode}"
                    );
                }
            }
        }
    }

    #[test]
    fn v0514_pv_q8_int_pinned_microbench() {
        use std::time::Instant;
        let hd = 128usize;
        let ch = 256usize;
        let rb = ActType::Q8_0.bytes(hd);
        let group = 8usize; // Qwen3.5 / GQA-8
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };
        let max_n = 8192usize;
        let max_ncol = 16 * group;
        let mut v_q8 = vec![0u8; max_n * rb];
        let mut row = vec![0.0f32; hd];
        for p in 0..max_n {
            for x in &mut row {
                *x = next_f32() * 1.5;
            }
            quantize_act(ActType::Q8_0, &row, &mut v_q8[p * rb..(p + 1) * rb]);
        }
        let mut pf32 = vec![0.0f32; max_ncol * ch];
        for c in 0..max_ncol {
            for p in 0..ch {
                pf32[c * ch + p] = if p < 4 {
                    0.20
                } else {
                    0.0005 + (next_f32() * 0.5 + 0.5) * 0.001
                };
            }
        }
        let mut pf16 = vec![0u16; max_ncol * ch];
        f32_to_f16(&pf32, &mut pf16);

        let mut out = vec![0.0f32; max_ncol * hd];
        let mut fscr = vec![0.0f32; 2 * ch * max_ncol.div_ceil(4) * 4];
        let ib = unsafe { ffi::oxe_pv_q8_int_scratch(hd as c_int, ch as c_int, max_ncol as c_int) }
            as usize;
        let mut iscr = vec![0u32; ib.div_ceil(4)];

        for &(n, t_lanes) in &[
            (2048usize, 1usize),
            (2048, 8),
            (4096, 1),
            (4096, 8),
            (8192, 1),
            (8192, 16),
        ] {
            let ncol = t_lanes * group;
            let nch = n / ch;
            let iters = if t_lanes == 1 { 20 } else { 6 };

            let out_ptr = out.as_mut_ptr();
            let fscr_ptr = fscr.as_mut_ptr();
            let iscr_ptr = iscr.as_mut_ptr() as *mut core::ffi::c_void;
            let run_fast = || {
                for c_idx in 0..nch {
                    unsafe {
                        ffi::oxe_pv_q8_fast(
                            hd as c_int,
                            v_q8.as_ptr().add(c_idx * ch * rb),
                            rb as i64,
                            0,
                            ch as c_int,
                            pf16.as_ptr(),
                            ch as i64,
                            ncol as c_int,
                            out_ptr,
                            fscr_ptr,
                        );
                    }
                }
            };
            let run_pinned = |bits: i32| {
                for c_idx in 0..nch {
                    let ph = if c_idx == 0 { 4 } else { 0 };
                    let pt = if c_idx + 1 == nch { 16 } else { 0 };
                    unsafe {
                        ffi::oxe_pv_q8_int_pinned(
                            hd as c_int,
                            v_q8.as_ptr().add(c_idx * ch * rb),
                            rb as i64,
                            0,
                            ch as c_int,
                            pf16.as_ptr(),
                            ch as i64,
                            ncol as c_int,
                            out_ptr,
                            iscr_ptr,
                            bits,
                            ph,
                            pt,
                        );
                    }
                }
            };
            // Warmup
            run_fast();
            run_pinned(16);
            run_pinned(8);

            let t0 = Instant::now();
            for _ in 0..iters {
                run_fast();
            }
            let us_fast = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                run_pinned(16);
            }
            let us_i16 = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t2 = Instant::now();
            for _ in 0..iters {
                run_pinned(8);
            }
            let us_i8 = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

            eprintln!(
                "[pv_q8 bench N={n} D={hd} T={t_lanes} ncol={ncol}] fast={us_fast:.1}us | \
                 pinned_i16={us_i16:.1}us ({:.2}x) | pinned_i8={us_i8:.1}us ({:.2}x)",
                us_fast / us_i16,
                us_fast / us_i8
            );
            assert!(out[0].is_finite());
        }
    }
}

#[test]
fn repack_unaligned_slices() {
    for ty in [QType::Q3K, QType::Q4K, QType::Q5K, QType::Q6K, QType::Q8_0] {
        let bytes = ty.row_bytes(512) * 16;
        let input: Vec<_> = (0..bytes).map(|i| i as u8).collect();
        let mut expected = vec![0; bytes];
        repack(ty, &input, &mut expected, 16, 512);
        let mut offset = vec![0];
        offset.extend_from_slice(&input);
        let mut out = vec![0; bytes + 1];
        repack(ty, &offset[1..], &mut out[1..], 16, 512);
        assert_eq!(&out[1..], expected);
    }
}

#[test]
#[should_panic(expected = "repack size overflow")]
fn oversized_repack() {
    repack(QType::Q4K, &[], &mut [], 1usize << (usize::BITS - 4), 256);
}

#[test]
#[should_panic]
fn oversized_gemv() {
    gemv(QType::Q8_0, 1usize << 31, &mut [0.; 4], &[], &[]);
}
