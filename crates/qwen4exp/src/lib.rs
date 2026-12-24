//! qwen4exp: Qwen3.8-Flash-Next in the oxe engine. M0 = timing prototype only (see archived docs/lab-notes/M0-FLASH.md):
//! real weights and kernels, static per-thread plan, expert streaming from an R4 sidecar
//! through an io_uring cache, replayed routing; activations are dummy.

pub mod fitq_admission;
pub mod fitq_draft;
#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
pub mod fitq_engine;
pub mod fitq_experts;
#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
pub use fitq_engine::FitqQwen4Engine;
pub mod fitq_model;
#[cfg(feature = "npu-prefill")]
pub mod fitq_npu_prefill;
#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
pub mod fitq_ple;
pub mod fitq_tokenizer;
pub mod overlap;
pub mod slru;
/// Declares kernel entry points of the Flash C/C++ side: `extern "C"` on aarch64 (the objects
/// `build.rs` builds and links); on any other target a stub of the same signature that refuses by
/// panicking, because `build.rs` compiles nothing there and a fabricated result would be a fake
/// successful kernel. Same guard as `kernels-sys` (`ffi_decls!`) and `int8-gemm`
/// (`kernel_decls!`), which this mirrors: same signatures, `extern "C"` on both sides so a Rust
/// function pointer taken to an entry point (`ffi::W::vec_dot`) still type-checks.
macro_rules! kernel_decls {
    ($( $(#[$m:meta])* $vis:vis fn $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? ; )*) => {
        #[cfg(target_arch = "aarch64")]
        extern "C" {
            $( $(#[$m])* $vis fn $name($($arg: $ty),*) $(-> $ret)?; )*
        }
        $(
            #[cfg(not(target_arch = "aarch64"))]
            // Stubs mirror the C symbol names, including quantization suffixes.
            #[allow(non_snake_case, unused_variables, dead_code, clippy::missing_safety_doc, clippy::too_many_arguments)]
            $(#[$m])*
            $vis unsafe extern "C" fn $name($($arg: $ty),*) $(-> $ret)? {
                panic!("qwen4exp: {} is an aarch64 kernel; this build has none", stringify!($name))
            }
        )*
    };
}

pub mod cache;
pub mod cli;
pub mod dense;
pub mod exec;
pub mod ffi;
pub mod graph;
pub mod io;
pub mod lookahead;
pub mod lowrank_experts;
pub mod model;
pub mod mtp;
pub mod mtp_engine;
pub mod mtp_graph;
pub mod mtp_head;
pub mod mtp_vocab;
pub mod ngram;
#[cfg(feature = "npu-prefill")]
pub mod npu_prefill;
pub use oxe2 as oxe2_sparse;
pub mod oxq2h_store;
pub mod pf_plan;
pub mod ple_io;
pub mod qsa_kv_pager;
pub mod qsa_shared_scan;
pub mod qwen4_experts;
pub mod sidecar;
pub mod silicon_router;
pub mod stq;
pub mod stream;
pub mod trace;
#[cfg(feature = "hyperdrive")]
mod triple;
#[cfg_attr(target_os = "macos", path = "pread.rs")]
pub mod uring;
pub mod vk_prefill;
pub mod vk_qsa;

pub const KERNEL_CFLAGS: &str = env!("OXF_KERNEL_CFLAGS");
pub const ENGINE_COMMIT: &str = env!("OXE_GIT_COMMIT");

/// The production archive identity carried by Flash execution receipts.
pub fn ggml_prod_cpu_sha256() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        env!("OXF_GGML_PROD_CPU_SHA")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        cli::die("the production Flash ggml archive is only available on aarch64")
    }
}
pub mod xray;

#[cfg(all(test, qsa_asm))]
mod hc_post_tests {
    unsafe extern "C" {
        fn fg_hc_tap4(
            out: *mut f32,
            residual: *const f32,
            block: *const f32,
            tap: *mut f32,
            weights: *const f32,
            stride: usize,
            tiles: usize,
        );
        fn fg_hc_ffn4(
            out: *mut f32,
            residual: *const f32,
            moe: *const f32,
            shared: *const f32,
            weights: *const f32,
            stride: usize,
            tiles: usize,
        );
    }

    #[test]
    fn hc_post_matches_scalar_fma_and_preserves_stripe_edges() {
        let mut seed = 47_u32;
        let mut value = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32) as f32 * 1.0e-9
        };
        let weights = [0.17, 1.33, 0.51, 1.91, 0.735];
        for tiles in [1, 4, 28, 320] {
            let n = tiles * 8;
            let stride = n + 2;
            let residual: Vec<_> = (0..4 * stride).map(|_| value()).collect();
            let block: Vec<_> = (0..n).map(|_| value()).collect();
            let shared: Vec<_> = (0..n).map(|_| value()).collect();
            for ffn in [false, true] {
                let mut expected = vec![99.0_f32; residual.len()];
                let mut mean = vec![99.0_f32; stride];
                for i in 0..n {
                    let b = if ffn {
                        shared[i].mul_add(weights[4], block[i])
                    } else {
                        block[i]
                    };
                    let y = core::array::from_fn::<_, 4, _>(|s| {
                        let j = s * stride + i + 1;
                        expected[j] = b.mul_add(weights[s], residual[j]);
                        expected[j]
                    });
                    if !ffn {
                        mean[i + 1] = ((y[0] + y[1]) + (y[2] + y[3])) * 0.25;
                    }
                }
                let mut out = vec![99.0_f32; residual.len()];
                let mut tap = vec![99.0_f32; stride];
                // SAFETY: four disjoint n-float stripes with a guard on each
                // side, n inputs, five weights and a positive n/8 tile count.
                unsafe {
                    if ffn {
                        fg_hc_ffn4(
                            out.as_mut_ptr().add(1),
                            residual.as_ptr().add(1),
                            block.as_ptr(),
                            shared.as_ptr(),
                            weights.as_ptr(),
                            stride * 4,
                            tiles,
                        );
                    } else {
                        fg_hc_tap4(
                            out.as_mut_ptr().add(1),
                            residual.as_ptr().add(1),
                            block.as_ptr(),
                            tap.as_mut_ptr().add(1),
                            weights.as_ptr(),
                            stride * 4,
                            tiles,
                        );
                    }
                }
                for (got, want) in out.iter().chain(&tap).zip(expected.iter().chain(&mean)) {
                    assert_eq!(got.to_bits(), want.to_bits());
                }
            }
        }
    }
}
