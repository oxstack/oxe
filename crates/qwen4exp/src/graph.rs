//! The qwen4exp forward pass as a ggml graph computed by the PRODUCTION ggml objects
//! (`csrc/flash_graph.cpp`, linked against the libggml-base/libggml-cpu that production runs; see
//! `tools/sync_ggml_prod.sh`). This is the exactness reference inside the engine and the prefill
//! path: same ops, same order, same op parameters as BigMoeOnEdge's llama.cpp graph.
//!
//! Weights: the dense arena (`Dense`) for every non-expert tensor; the routed experts and the
//! N-gram table from read-only mappings of the shards (or, with an expert callback, from the
//! engine's streaming cache).

use crate::dense::Dense;
use crate::model::Shards;
use std::ffi::{c_char, c_int, c_void, CString};
use std::os::unix::io::AsRawFd;
use std::sync::Arc;
use tokenizer::latin::CompactVocab;

// The graph owns each fixed-shape router for the lifetime of all its nodes.
#[cfg(target_arch = "aarch64")]
mod packed {
    use kernels_sys::packed_router::PackedF32Router;

    #[no_mangle]
    unsafe extern "C" fn fg_pack_router(w: *const f32) -> *mut PackedF32Router {
        // SAFETY: the builder checks contiguous F32, alignment and exact dimensions.
        let weights = unsafe { std::slice::from_raw_parts(w, 2048 * 256) };
        PackedF32Router::pack(weights, 2048)
            .map_or(std::ptr::null_mut(), |r| Box::into_raw(Box::new(r)))
    }

    #[no_mangle]
    unsafe extern "C" fn fg_drop_router(p: *mut PackedF32Router) {
        // SAFETY: the model's unique_ptr calls this once with the original Box.
        unsafe {
            drop(Box::from_raw(p));
        }
    }

    #[no_mangle]
    unsafe extern "C" fn fg_router_rows(
        p: *const PackedF32Router,
        x: *const f32,
        y: *mut f32,
        start: usize,
        end: usize,
    ) {
        assert!(start <= end && end <= 256);
        // SAFETY: one contiguous activation and disjoint worker output ranges.
        unsafe {
            (*p).project(
                start,
                std::slice::from_raw_parts(x, 2048),
                std::slice::from_raw_parts_mut(y.add(start), end - start),
            );
        }
    }
}

#[repr(C)]
pub struct FgRegion {
    pub base: *mut c_void,
    pub size: usize,
}
#[repr(C)]
pub struct FgTensorRef {
    pub name: *const c_char,
    pub ty: i32,
    pub ne: [i64; 4],
    pub data: *mut c_void,
    pub region: i32,
}
#[repr(C)]
pub struct FgPle {
    pub mult: [u64; 3],
    pub head_offsets: [u32; 16],
    pub head_vocab: [u32; 16],
    pub eos: i32,
    pub qwen4_35b: i32,
    kept_ids: *const u32,
    kept_count: usize,
}
#[repr(C)]
pub struct FgDump {
    pub dir: *const c_char,
    pub names: *const *const c_char,
    pub n_names: c_int,
}
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct FgOptions {
    /// attention in fixed 256-cell blocks merged in order (thread-count and batch independent)
    pub fixed_attn: c_int,
    /// shared expert built right after the expert fetch
    pub shexp_first: c_int,
    /// > 0: ubatches with at least this many tokens use the batched (wave) expert node
    pub batch_min_tokens: c_int,
    /// compute node by node and accumulate time per node kind (diagnostics, slow)
    pub profile: c_int,
    /// non-fresh one-sequence ubatches read the recurrent states in place (bitwise the same, no 3 MB 1-thread copies)
    pub rs_view: c_int,
    /// S-b: cached one-token graphs run by production ggml's op functions under the engine's barrier schedule (same bits)
    pub executor: c_int,
    /// S-c fused phases bitmask: 1 hc-mix, 2 router, 4 shared expert + combine (each bitwise = the nodes it replaces)
    pub fuse: c_int,
}
pub enum FgModel {}
pub enum FgCtx {}
pub enum GgmlTensor {}
pub type ExpertFn = unsafe extern "C" fn(call: *const crate::stream::FgExpertCall, ud: *mut c_void);
pub type FgExBarrierFn = unsafe extern "C" fn(bctx: *mut c_void);
pub type FgExWorkerFn = unsafe extern "C" fn(
    ith: c_int,
    nth: c_int,
    barrier: FgExBarrierFn,
    bctx: *mut c_void,
    ud: *mut c_void,
);
pub type FgExPoolRunFn = unsafe extern "C" fn(
    nth: c_int,
    worker: FgExWorkerFn,
    ud: *mut c_void,
    pool_ud: *mut c_void,
) -> c_int;

#[repr(C)]
pub struct FgRepackOps {
    pub repack_q4k: unsafe extern "C" fn(*const u8, *mut u8, i64, i64) -> c_int,
    pub repack_q5k: unsafe extern "C" fn(*const u8, *mut u8, i64, i64) -> c_int,
    pub repack_q6k: unsafe extern "C" fn(*const u8, *mut u8, i64, i64) -> c_int,
    pub repack_q80: unsafe extern "C" fn(*const u8, *mut u8, i64, i64) -> c_int,
    pub quant_row_q8k: unsafe extern "C" fn(*const f32, *mut u8, i64),
    pub quant_row_q80: unsafe extern "C" fn(*const f32, *mut u8, i64),
    pub quant_mat4_q8k: unsafe extern "C" fn(*const f32, *mut u8, i64),
    pub quant_mat4_q80: unsafe extern "C" fn(*const f32, *mut u8, i64),
    pub gemv_q4k: unsafe extern "C" fn(c_int, *mut f32, usize, *const u8, *const u8, c_int, c_int),
    pub gemv_q5k: unsafe extern "C" fn(c_int, *mut f32, usize, *const u8, *const u8, c_int, c_int),
    pub gemv_q6k: unsafe extern "C" fn(c_int, *mut f32, usize, *const u8, *const u8, c_int, c_int),
    pub gemv_q80: unsafe extern "C" fn(c_int, *mut f32, usize, *const u8, *const u8, c_int, c_int),
    pub vl_gemv: unsafe extern "C" fn(
        c_int,
        c_int,
        *const *mut f32,
        *const u8,
        *const *const u8,
        c_int,
        c_int,
    ) -> c_int,
    pub pf_gemm_q4k:
        unsafe extern "C" fn(c_int, *mut f32, usize, *const u8, *const u8, c_int, c_int),
    pub gemm_q5k: unsafe extern "C" fn(c_int, *mut f32, usize, *const u8, *const u8, c_int, c_int),
    pub pf_gemm_q6k:
        unsafe extern "C" fn(c_int, *mut f32, usize, *const u8, *const u8, c_int, c_int),
    pub gemm_q80: unsafe extern "C" fn(c_int, *mut f32, usize, *const u8, *const u8, c_int, c_int),
    pub plane_open: unsafe extern "C" fn(*const u8, usize, i32) -> *mut c_void,
    pub plane_close: unsafe extern "C" fn(*mut c_void),
    pub plane_topk: unsafe extern "C" fn(
        *const c_void,
        i32,
        i32,
        *const *const u8,
        i32,
        i32,
        *mut kernels_sys::PlaneHit,
        *mut kernels_sys::PlaneHit,
        *const i32,
        i32,
    ) -> bool,
}

pub type NpuMmFn = unsafe extern "C" fn(
    w_name: *const c_char,
    k: i64,
    o: i64,
    t: i64,
    x: *const f32,
    y: *mut f32,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int;

pub type NpuHcMixFn = unsafe extern "C" fn(
    w_name: *const c_char,
    k: i64,
    embd: i64,
    hc: i64,
    t: i64,
    lo: *const f32,
    xn: *const f32,
    mixed: *mut f32,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int;

pub const FG_HC_CHAIN_SYNC: c_int = 0;
pub const FG_HC_CHAIN_LAUNCH: c_int = 1;
pub const FG_HC_CHAIN_WAIT: c_int = 2;

pub type NpuHcChainFn = unsafe extern "C" fn(
    phase: c_int,
    w_down_name: *const c_char,
    w_up_name: *const c_char,
    k: i64,
    m: i64,
    embd: i64,
    hc: i64,
    t: i64,
    xn: *const f32,
    mixed: *mut f32,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int;

pub const FG_SHEXP_CHAIN_LAUNCH: c_int = 0;
pub const FG_SHEXP_CHAIN_WAIT: c_int = 1;

pub type NpuShexpChainFn = unsafe extern "C" fn(
    phase: c_int,
    w_gu_name: *const c_char,
    w_down_name: *const c_char,
    k: i64,
    m: i64,
    o: i64,
    t: i64,
    x: *const f32,
    y: *mut f32,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int;

pub const FG_DIRECT_ACT_ACQUIRE: c_int = 0;
pub const FG_DIRECT_ACT_UNPACK: c_int = 1;

pub type NpuDirectActFn = unsafe extern "C" fn(
    phase: c_int,
    xn_key: usize,
    t: i64,
    k: i64,
    act_ptr_out: *mut *mut u16,
    overflow_out: *mut *mut u8,
    unpack_dst: *mut f32,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int;

pub type VkQsaSubmitFn = unsafe extern "C" fn(
    n_rows: i64,
    heads: i64,
    n_kvh: i64,
    n_kv: i64,
    q_data: *const f32,
    q_nb1: usize,
    q_nb2: usize,
    k_data: *const u8,
    k_nb1: usize,
    k_nb2: usize,
    v_data: *const u8,
    v_nb1: usize,
    v_nb2: usize,
    sel_data: *const i32,
    sel_nb1: usize,
    scale: f32,
    v_q40: c_int,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int;

pub type VkQsaWaitFn = unsafe extern "C" fn(
    n_rows: i64,
    heads: i64,
    dst_data: *mut f32,
    dst_nb1: usize,
    dst_nb2: usize,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int;

kernel_decls! {
    fn fg_model_new(
        refs: *const FgTensorRef,
        n: c_int,
        regions: *const FgRegion,
        n_regions: c_int,
        ple: *const FgPle,
    ) -> *mut FgModel;
    #[cfg(feature = "hyperdrive")]
    fn fg_set_prefill_target(m: *mut FgModel, target: *const c_void);
    fn fg_model_free(m: *mut FgModel);
    fn fg_ctx_new_kv(m: *mut FgModel, n_ctx: u32, kv_v_q4: c_int) -> *mut FgCtx;
    fn fg_ctx_new_kv_paged(
        m: *mut FgModel,
        n_ctx: u32,
        kv_v_q4: c_int,
        pager_ops: *const crate::qsa_kv_pager::FgKvPagerOps,
    ) -> *mut FgCtx;
    fn fg_model_is_qwen4(m: *const FgModel) -> c_int;
    fn fg_ctx_is_kv_paged(c: *const FgCtx) -> c_int;
    fn fg_ctx_indexer_k_bytes(c: *const FgCtx) -> usize;
    fn fg_ctx_free(c: *mut FgCtx);
    fn fg_ctx_clear(c: *mut FgCtx);
    fn fg_ctx_release_prefill_scratch(c: *mut FgCtx) -> usize;
    fn fg_ctx_state_bytes(c: *const FgCtx) -> usize;
    fn fg_ctx_before_kv_write(c: *mut FgCtx, first_token: usize);
    fn fg_ctx_cohort_credit(c: *const FgCtx) -> usize;
    fn fg_ctx_set_expert_fn(c: *mut FgCtx, f: Option<ExpertFn>, ud: *mut c_void);
    fn fg_ctx_set_expert_async(c: *mut FgCtx, on: c_int);
    fn fg_ctx_set_gdn_delta_replay(c: *mut FgCtx, on: c_int);
    fn fg_ctx_set_dual_microbatch(c: *mut FgCtx, on: c_int);
    fn fg_ctx_set_options(c: *mut FgCtx, o: *const FgOptions);
    fn fg_ctx_profile_text(c: *const FgCtx, buf: *mut c_char, cap: usize) -> usize;
    #[cfg(target_os = "macos")]
    fn fg_ctx_metal_admission(c: *mut FgCtx) -> u32;
    #[cfg(target_os = "macos")]
    fn fg_ctx_metal_step_widths(c: *const FgCtx) -> u32;
    fn fg_ctx_profile_reset(c: *mut FgCtx);
    fn fg_ctx_timing(c: *mut FgCtx, out5: *mut f64, reset: c_int);
    fn fg_ctx_set_graph_reuse(c: *mut FgCtx, on: c_int);
    fn fg_selftest_exec(nth: c_int) -> c_int;
    fn fg_ctx_set_ex_pool_fn(c: *mut FgCtx, f: Option<FgExPoolRunFn>, pool_ud: *mut c_void);
    fn fg_selftest_exec_with_pool(
        nth: c_int,
        f: Option<FgExPoolRunFn>,
        pool_ud: *mut c_void,
    ) -> c_int;
    fn fg_selftest_fuse_hc(nth: c_int) -> c_int;
    fn fg_selftest_fuse_ffn(nth: c_int) -> c_int;
    fn fg_selftest_fuse_hcpost(nth: c_int) -> c_int;
    fn fg_selftest_fuse_gdn(nth: c_int) -> c_int;
    fn fg_selftest_fuse_attn(nth: c_int) -> c_int;
    fn fg_selftest_fuse_barrier() -> c_int;
    fn fg_bench_dense(nth: c_int, copies: c_int, reps: c_int);
    fn fg_ctx_exec_stats(c: *const FgCtx, out3: *mut f64);
    fn fg_ctx_set_trace(c: *mut FgCtx, on: c_int);
    fn fg_ctx_trace_text(c: *const FgCtx, buf: *mut c_char, cap: usize) -> usize;
    fn fg_selftest_attn(n_kv: c_int, n_rows: c_int) -> c_int;
    fn fg_set_repack_ops(ops: *const FgRepackOps);
    fn fg_model_mark_repacked(m: *mut FgModel, name: *const c_char) -> c_int;
    fn fg_model_init_tok_cache(
        m: *mut FgModel,
        fd: c_int,
        file_off: u64,
        n_prefix: i32,
    ) -> c_int;
    fn fg_model_embed_token(m: *mut FgModel, tok: i32, out: *mut f32) -> c_int;
    fn fg_ctx_set_dflash_taps_mode(
        c: *mut FgCtx,
        layers: *const i32,
        n_layers: c_int,
        mode: c_int,
    ) -> c_int;
    fn fg_ctx_dflash_taps_n(c: *const FgCtx) -> c_int;
    fn fg_ctx_dflash_taps_dim(c: *const FgCtx) -> c_int;
    fn fg_ctx_dflash_taps_ptr(c: *const FgCtx) -> *const f32;
    fn fg_ctx_set_verify_survival(c: *mut FgCtx, surv: *const f32, n: c_int, witness: bool);
    fn fg_ctx_active_lanes(c: *const FgCtx) -> c_int;
    fn fg_ctx_active_lanes_ptr(c: *mut FgCtx) -> *mut i32;
    fn fg_ctx_drop_layer(c: *const FgCtx) -> c_int;
    fn fg_ctx_drop_layer_ptr(c: *mut FgCtx) -> *mut i32;
    fn fg_ctx_lane_surv_ptr(c: *const FgCtx) -> *const f32;
    fn fg_ctx_lane_drop_enabled_ptr(c: *const FgCtx) -> *const u8;
    fn fg_selftest_repack(nth: c_int) -> c_int;
    fn fg_selftest_fast_ops(nth: c_int) -> c_int;
    fn fg_selftest_tok_embd(nth: c_int) -> c_int;
    fn fg_model_mark_npu(m: *mut FgModel, name: *const c_char) -> c_int;
    fn fg_ctx_set_npu_mm_fn(c: *mut FgCtx, f: Option<NpuMmFn>, ud: *mut c_void, min_tokens: c_int);
    fn fg_ctx_set_npu_verify_layers(c: *mut FgCtx, min_tokens: c_int, routed: u64);
    fn fg_ctx_set_npu_limits(c: *mut FgCtx, max_act_bytes: usize, max_out_bytes: usize);
    fn fg_ctx_set_npu_hc_mix_fn(c: *mut FgCtx, f: Option<NpuHcMixFn>, ud: *mut c_void);
    fn fg_ctx_set_npu_hc_chain_fn(c: *mut FgCtx, f: Option<NpuHcChainFn>, ud: *mut c_void);
    fn fg_ctx_set_npu_shexp_chain_fn(c: *mut FgCtx, f: Option<NpuShexpChainFn>, ud: *mut c_void);
    fn fg_ctx_set_npu_direct_act_fn(c: *mut FgCtx, f: Option<NpuDirectActFn>, ud: *mut c_void);
    fn fg_set_vk_qsa_async_fns(
        submit_fn: Option<VkQsaSubmitFn>,
        wait_fn: Option<VkQsaWaitFn>,
        ud: *mut c_void,
    );
    fn fg_set_vk_qsa_hybrid(mode: c_int);
    fn fg_model_mark_gpu(m: *mut FgModel, name: *const c_char) -> c_int;
    fn fg_ctx_set_gpu_mm_fn(c: *mut FgCtx, f: Option<NpuMmFn>, ud: *mut c_void, min_tokens: c_int);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn fg_model_prepare_metal_ple(m: *mut FgModel, available: u64) -> bool;
    fn fg_model_set_ple_fn(m: *mut FgModel, f: Option<crate::ple_io::PleIoFn>, ud: *mut c_void);
    #[allow(dead_code)]
    pub(crate) fn fg_ple_dequant_rows(
        ggml_ty: i32,
        ne0: i64,
        src: *const u8,
        dst: *mut f32,
        n_rows: i64,
    ) -> c_int;
    #[allow(dead_code)]
    fn fg_compute_ple_rows_seq(
        m: *const FgModel,
        hist: *const i32,
        n_hist: c_int,
        tokens: *const i32,
        n_tokens: c_int,
        rows_out: *mut i32,
    ) -> c_int;
    fn fg_ctx_arm_ple_lookahead(
        c: *mut FgCtx,
        cur_tokens: *const i32,
        n_cur: c_int,
        next_tokens: *const i32,
        n_next: c_int,
    ) -> c_int;
    fn fg_ctx_cancel_ple_lookahead(c: *mut FgCtx);
    fn fg_ctx_release_ple_packed(c: *mut FgCtx);
    fn fg_selftest_ple_conv(nth: c_int) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_adaptive_threads(f: Option<FgExPoolRunFn>, pool_ud: *mut c_void) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_multi(nth: c_int, solo: *mut f32, packed: *mut f32, capacity: usize) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_dual_microbatch(nth: c_int) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_hc_norm_inject(nth: c_int) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_compact_idx(nth: c_int) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_router_6x8(nth: c_int, out4: *mut f64) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_qsa_skip_iq(nth: c_int) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_verify_hmx_eligibility(nth: c_int) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_v0517_parity(nth: c_int) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_v0518_qsa_0ulp(nth: c_int) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_qsa_nvme_pager(
        nth: c_int,
        pager_ops: *const crate::qsa_kv_pager::FgKvPagerOps,
        pager_ops_load: *const crate::qsa_kv_pager::FgKvPagerOps,
        kv_v_q4: c_int,
        check_save_failure: extern "C" fn(*mut FgCtx) -> bool,
    ) -> c_int;
    #[allow(dead_code)]
    fn fg_quantize_test_rows(
        ggml_ty: i32,
        src: *const f32,
        dst: *mut c_void,
        n_rows: i64,
        ne0: i64,
    ) -> c_int;
    #[allow(dead_code)]
    fn fg_selftest_ple_gather(
        ggml_ty: i32,
        ne0: i64,
        n_rows_total: i64,
        weight_data: *const c_void,
        row_ids: *const i32,
        n_lookup: i64,
        nth: c_int,
        ple_fn: Option<crate::ple_io::PleIoFn>,
        ple_ud: *mut c_void,
    ) -> c_int;
    #[allow(dead_code)]
    fn fg_row_size(ty: i32, n: i64) -> usize;
    // PREFILL (csrc/flash_dense.cpp): multi-column dense matmul
    fn fg_pf_set_dense(mode: c_int);
    // FP-9 (csrc/pf_phase.cpp): per-phase clocks of the prefill custom ops
    fn fg_pf_phase_ms(out: *mut f64, calls: *mut std::ffi::c_long, reset: c_int);
    // PREFILL FP-1 (csrc/pf_attn.cpp): fixed-chunk attention part op in register tiles
    fn fg_pf_set_attn(on: c_int);
    fn fg_pf_get_attn() -> c_int;
    fn fg_pf_attn_units(reset: c_int) -> std::ffi::c_long;
    fn fg_pf_selftest_attn(
        n_kv: c_int,
        n_rows: c_int,
        nth: c_int,
        pattern: c_int,
        reps: c_int,
        out2: *mut f64,
    ) -> c_int;
    fn fg_pf_stats(out2: *mut std::ffi::c_long, reset: c_int);
    fn fg_selftest_dense(nth: c_int) -> c_int;
    fn fg_selftest_split(nth: c_int) -> c_int;
    fn fg_selftest_mm_cols(
        nth: c_int,
        max_w: c_int,
        bitwise_out: *mut c_int,
        maxd_out: *mut f64,
    ) -> c_int;
    fn fg_pf_bench_dense(
        ty: c_int,
        k: std::ffi::c_long,
        r: std::ffi::c_long,
        t: std::ffi::c_long,
        nth: c_int,
        reps: c_int,
        out3: *mut f64,
    ) -> c_int;
    fn fg_ctx_copy_state(dst: *mut FgCtx, src: *const FgCtx) -> c_int;
    fn fg_head_rows(c: *mut FgCtx, lane: c_int, ids: *const u32, n: usize);
    fn fg_ctx_pos(c: *const FgCtx) -> u32;
    fn fg_ctx_finish_state(c: *const FgCtx);
    #[cfg(target_os = "macos")]
    fn fg_ctx_release_metal_step(c: *mut FgCtx);
    #[cfg(target_os = "macos")]
    fn fg_ctx_force_owned_kv_for_test(c: *mut FgCtx);
    fn fg_ctx_state_data(c: *mut FgCtx) -> *mut c_void;
    fn fg_ctx_get_tokens(c: *const FgCtx, out: *mut i32);
    fn fg_ctx_set_tokens(c: *mut FgCtx, toks: *const i32, n: u32);
    fn fg_ctx_recurrent_bytes(c: *const FgCtx) -> usize;
    fn fg_ctx_compact_bytes(c: *mut FgCtx, pos: u32) -> usize;
    fn fg_ctx_poison_restore(c: *mut FgCtx);
    fn fg_ctx_save_compact(c: *mut FgCtx, buf: *mut c_void) -> c_int;
    fn fg_ctx_save_compact_cb(
        c: *mut FgCtx,
        cb: extern "C" fn(*mut c_void, *const c_char, usize) -> c_int,
        user: *mut c_void,
    ) -> c_int;
    fn fg_ctx_load_compact(c: *mut FgCtx, buf: *const c_void, pos: u32) -> c_int;
    fn fg_ctx_save_recurrent(c: *const FgCtx, buf: *mut c_void);
    fn fg_ctx_restore_recurrent(c: *mut FgCtx, buf: *const c_void, pos: u32) -> c_int;
    fn fg_step_ragged(ctxs:*mut *mut FgCtx,tokens:*const i32,lengths:*const i32,count:c_int,nth:c_int,logits:*mut *mut f32,kept:*mut i32,hidden:*mut *mut f32)->c_int;
    fn fg_step_winners(ctxs: *mut *mut FgCtx, tokens: *const i32, count: c_int, nth: c_int, winners: *mut i32) -> c_int;
    fn fg_step_multi(ctxs: *mut *mut FgCtx, tokens: *const i32, count: c_int, nth: c_int, logits: *mut *mut f32) -> c_int;
    fn fg_decode_argmax(c: *mut FgCtx, token: i32, n_threads: c_int, fallback: *mut f32, winner: *mut i32) -> c_int;
    fn fg_prefill_layer_major(c: *mut FgCtx, tokens: *const i32, n: c_int, nth: c_int,
        logits: *mut f32, hidden: *mut f32) -> c_int;
    fn fg_decode(
        c: *mut FgCtx,
        tokens: *const i32,
        n: c_int,
        n_threads: c_int,
        logits: *mut f32,
        dump: *const FgDump,
    ) -> c_int;
    fn fg_ctx_set_abort(c: *mut FgCtx, flag: *const u8);
    fn fg_selftest_abort() -> c_int;
}

/// Read-only mapping of one shard.
pub struct Mapped {
    pub ptr: *mut u8,
    pub len: usize,
}
impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: our own mapping.
        unsafe { libc::munmap(self.ptr as *mut c_void, self.len) };
    }
}
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

fn map_file(shard: &gguf::Gguf) -> Result<Mapped, String> {
    map_file_advice(shard, libc::MADV_RANDOM)
}

fn map_file_advice(shard: &gguf::Gguf, advice: libc::c_int) -> Result<Mapped, String> {
    let f = shard.file();
    let len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
    // SAFETY: read-only shared mapping of a file we keep no writer to.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            f.as_raw_fd(),
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(format!(
            "mmap {}: {}",
            shard.path.display(),
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: advisory.
    unsafe { libc::madvise(ptr, len, advice) };
    Ok(Mapped {
        ptr: ptr as *mut u8,
        len,
    })
}

/// `[off, off + bytes)` inside a mapping of `len` bytes, without overflow.
pub(crate) fn tensor_in_mapping(off: u64, bytes: u64, len: usize) -> Result<(), String> {
    match off.checked_add(bytes) {
        Some(end) if end <= len as u64 => Ok(()),
        _ => Err(format!(
            "data [{off}, +{bytes}) outside its {len}-byte mapping"
        )),
    }
}

type RepackJob = (usize, u32, usize, usize, usize);

/// Read bounded source panels so the full head never occupies the dense arena.
/// Use the same selection on initial load and after idle eviction.
fn read_compact(
    file: &std::fs::File,
    offset: u64,
    dst: &mut [u8],
    map: &CompactVocab,
    stride: usize,
) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    if !(1..=8192).contains(&stride)
        || !dst.len().is_multiple_of(stride)
        || dst.len() / stride < map.ids().len()
    {
        return Err("invalid compact head stride".into());
    }
    let mut panel = vec![0; 128 * stride];
    let mut ids = map.ids().iter().copied().peekable();
    let mut out = dst.chunks_exact_mut(stride);
    for start in (0..map.vocab()).step_by(128) {
        let end = (start + 128).min(map.vocab());
        let src = &mut panel[..(end - start) * stride];
        let off = offset
            .checked_add((start * stride) as u64)
            .ok_or("output offset overflow")?;
        file.read_exact_at(src, off)
            .map_err(|e| format!("compact output.weight: {e}"))?;
        while let Some(id) = ids.next_if(|&id| (id as usize) < end) {
            let pos = (id as usize - start) * stride;
            out.next().unwrap().copy_from_slice(&src[pos..pos + stride]);
        }
    }
    dst[map.ids().len() * stride..].fill(0);
    Ok(())
}
struct DenseRead {
    compact: Option<(Arc<CompactVocab>, usize)>,
    shard: usize,
    offset: u64,
    dst: std::ops::Range<usize>,
}

impl DenseRead {
    fn replay(&self, dst: &mut [u8], file: &std::fs::File) -> Result<(), String> {
        use std::os::unix::fs::FileExt;
        if let Some((map, stride)) = &self.compact {
            return read_compact(file, self.offset, &mut dst[self.dst.clone()], map, *stride);
        }
        file.read_exact_at(&mut dst[self.dst.clone()], self.offset)
            .map_err(|e| format!("restore dense weights: {e}"))
    }
}

// Metal dense projections and the production CPU graph share this layout.
// In particular, Q3_K expert slots are packed, but dense Q3_K stays raw.
fn dense_repack_eligible(ty: u32, k: usize, rows: usize) -> bool {
    match ty {
        12..=14 => k.is_multiple_of(256) && rows.is_multiple_of(8),
        8 => k.is_multiple_of(32) && rows.is_multiple_of(4),
        _ => false,
    }
}

#[test]
fn dense_low_bit_layout_matches_metal() {
    for k in [256, 512, 2048, 4096, 8192] {
        for rows in [4, 32, 128, 256, 512, 2048, 8192, 248320] {
            assert!(!dense_repack_eligible(11, k, rows));
            assert!(!dense_repack_eligible(2, k, rows));
            assert_eq!(dense_repack_eligible(12, k, rows), rows != 4);
        }
    }
    assert!(!dense_repack_eligible(12, 128, 8));
}

// Both initial load and wake use exactly the same layout and kernels.
fn repack_dense(arena: &crate::uring::Arena, repack_jobs: &[RepackJob]) {
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (arena, repack_jobs);
    #[cfg(target_arch = "aarch64")]
    if !repack_jobs.is_empty() {
        ensure_repack_ops();
        let base = arena.ptr as usize;
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4);
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..n_threads {
                sc.spawn(|| {
                    let mut tmp = Vec::<u8>::new();
                    loop {
                        let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= repack_jobs.len() {
                            break;
                        }
                        let (_, ty, off, k, r) = repack_jobs[idx];
                        let (grp, rb) = match ty {
                            12 => (8usize, (k / 256) * 144),
                            13 => (8usize, (k / 256) * 176),
                            14 => (8usize, (k / 256) * 210),
                            8 => (4usize, (k / 32) * 34),
                            _ => continue,
                        };
                        let chunk_rows = (64 / grp) * grp;
                        let mut r0 = 0usize;
                        while r0 < r {
                            let nr = (r - r0).min(chunk_rows);
                            let nbytes = nr * rb;
                            if tmp.len() < nbytes {
                                tmp.resize(nbytes, 0);
                            }
                            // SAFETY: disjoint tensor ranges inside dense_arena.
                            let ptr = unsafe { (base as *mut u8).add(off + r0 * rb) };
                            unsafe { std::ptr::copy_nonoverlapping(ptr, tmp.as_mut_ptr(), nbytes) };
                            let ok = unsafe {
                                match ty {
                                    12 => kernels_sys::ffi::oxe_repack_q4_K_8x8(
                                        tmp.as_ptr(),
                                        ptr,
                                        nr as i64,
                                        k as i64,
                                    ),
                                    13 => kernels_sys::ffi::oxe_repack_q5_K_8x8(
                                        tmp.as_ptr(),
                                        ptr,
                                        nr as i64,
                                        k as i64,
                                    ),
                                    14 => kernels_sys::ffi::oxe_repack_q6_K_8x8(
                                        tmp.as_ptr(),
                                        ptr,
                                        nr as i64,
                                        k as i64,
                                    ),
                                    8 => kernels_sys::ffi::oxe_repack_q8_0_4x8(
                                        tmp.as_ptr(),
                                        ptr,
                                        nr as i64,
                                        k as i64,
                                    ),
                                    _ => -1,
                                }
                            };
                            assert_eq!(ok, 0, "repack failed for ty={ty} k={k} nr={nr}");
                            r0 += nr;
                        }
                    }
                });
            }
        });
    }
}

pub struct GraphModel {
    #[cfg(feature = "hyperdrive")]
    _prefill: Option<Box<::model::QwenTarget>>,
    #[cfg(feature = "hyperdrive")]
    _triple: Option<std::sync::Arc<::model::QwenTarget>>,
    pub(crate) m: *mut FgModel,
    pub maps: Vec<Mapped>,
    _dense_arena: Option<crate::uring::Arena>,
    dense_reads: Vec<DenseRead>,
    pub(crate) latin: Option<Arc<CompactVocab>>,
    dense_repack: Vec<RepackJob>,
    dense_discarded: bool,
    pub(crate) _mtp_arena: Option<crate::uring::Arena>,
    _ple_io: Option<Box<crate::ple_io::PleIo>>,
    _names: Vec<CString>,
    pub(crate) _mtp_names: Vec<CString>,
    /// Read-only shard mmap ranges (`(addr, len)`) shadowed by `PleIo`/`fg_tok_cache` that can be
    /// safely released via page-aligned `madvise(MADV_DONTNEED)` post-prefill / periodically.
    cold_mmap_ranges: Vec<(usize, usize)>,
    /// Repacked `output.weight` view in `_dense_arena` (`(QType, byte_off, k, rows)`), if eligible.
    repacked_output: Option<(kernels_sys::QType, usize, usize, usize)>,
}
unsafe impl Send for GraphModel {}
unsafe impl Sync for GraphModel {}

impl GraphModel {
    /// `map_experts`: give the graph the routed experts from shard mappings (reference / prefill).
    pub fn new(s: &Shards, d: &Dense, map_experts: bool) -> Result<GraphModel, String> {
        let maps: Vec<Mapped> = s.files.iter().map(map_file).collect::<Result<_, _>>()?;
        let (dbase, dlen) = d.region();
        let mut regions = vec![FgRegion {
            base: dbase as *mut c_void,
            size: dlen,
        }];
        for mp in &maps {
            regions.push(FgRegion {
                base: mp.ptr as *mut c_void,
                size: mp.len,
            });
        }
        let mut names = Vec::new();
        let mut refs = Vec::new();
        let mut ple_backing: Option<(std::path::PathBuf, u64, u64, usize, u64, i32, i64)> = None;
        for t in &s.tensors {
            let is_exp = t.name.contains("_exps.");
            let (data, region) = if let Some(m) = d.mats.get(&t.name) {
                (m.p as *mut c_void, 0)
            } else if is_exp && !map_experts {
                continue;
            } else {
                // REVIEW-v0.1.1 S1: check the range against the mapping we actually hold (the file
                // can differ from the one Gguf::open checked), with checked arithmetic
                let mp = maps
                    .get(t.shard)
                    .ok_or_else(|| format!("{}: shard {} not mapped", t.name, t.shard))?;
                tensor_in_mapping(t.off, t.bytes, mp.len)
                    .map_err(|e| format!("{}: {e}", t.name))?;
                if t.name == "per_layer_token_embd.weight" && t.shape.len() >= 2 && t.shape[1] > 0 {
                    let n_rows = t.shape[1];
                    if t.bytes % n_rows == 0 {
                        ple_backing = Some((
                            s.files[t.shard].path.clone(),
                            t.off,
                            mp.len as u64,
                            (t.bytes / n_rows) as usize,
                            n_rows,
                            t.w.ggml_type(),
                            t.shape[0] as i64,
                        ));
                    }
                }
                // SAFETY: [off, off + bytes) lies inside the mapping of its shard (checked above).
                (
                    unsafe { mp.ptr.add(t.off as usize) } as *mut c_void,
                    1 + t.shard as i32,
                )
            };
            if t.shape.len() > 4 || t.shape.iter().any(|&x| x > i64::MAX as u64) {
                return Err(format!(
                    "{}: shape {:?} is not a ggml shape",
                    t.name, t.shape
                ));
            }
            let mut ne = [1i64; 4];
            for (i, &x) in t.shape.iter().enumerate() {
                ne[i] = x as i64;
            }
            let c = CString::new(t.name.clone()).unwrap();
            refs.push(FgTensorRef {
                name: c.as_ptr(),
                ty: t.w.ggml_type(),
                ne,
                data,
                region,
            });
            names.push(c);
        }
        let (offs, voc) = s.ple_heads();
        let mult = s.u64_array("qwen4exp.ple.layer_multipliers");
        if offs.len() < 16 || voc.len() < 16 || mult.len() < 3 {
            return Err("PLE metadata incomplete".into());
        }
        let mut ple = FgPle {
            mult: [mult[0], mult[1], mult[2]],
            head_offsets: [0; 16],
            head_vocab: [0; 16],
            eos: 0,
            qwen4_35b: 0,
            kept_ids: std::ptr::null(),
            kept_count: 0,
        };
        for h in 0..16 {
            ple.head_offsets[h] = offs[h] as u32;
            ple.head_vocab[h] = voc[h] as u32;
        }
        ple.eos = s
            .meta_u64_pub("qwen4exp.ple.eos_token_id")
            .ok_or("ple eos")? as i32;
        let mut model = Self::from_refs(maps, None, names, &refs, &regions, &ple)?;
        if let Some((path, off, file_len, row_bytes, n_rows, ggml_ty, ne0)) = ple_backing {
            model.try_attach_ple_io(&path, off, file_len, row_bytes, n_rows, ggml_ty, ne0);
        }
        Ok(model)
    }

    pub fn compact_latin_head(&self) -> bool {
        self.latin.is_some()
    }

    pub fn qwen4_35b(path: &std::path::Path) -> Result<Self, String> {
        let weights = gguf::qwen4::Weights::open(path)?;
        Self::qwen4_35b_from_weights(&weights)
    }

    pub fn qwen4_35b_from_weights(weights: &gguf::qwen4::Weights) -> Result<Self, String> {
        use std::os::unix::fs::FileExt;
        // Shard holding the 11.5 GiB PLE n-gram table stays MADV_RANDOM (16 tiny rows/tok);
        // Keep mmap'd shards on MADV_RANDOM so uncached expert or PLE lookups do not trigger
        // 128 KiB kernel read-ahead amplification; dense backbone tensors are read sequentially
        // via pread into an anonymous THP arena below.
        let maps = weights
            .files
            .iter()
            .map(|f| map_file_advice(f, libc::MADV_RANDOM))
            .collect::<Result<Vec<_>, _>>()?;

        // Copy all dense backbone weights (~1.84 GiB) into one anonymous THP arena so they stay
        // 100% resident on 2 MiB pages and never compete with file page cache or fault 4 KiB pages.
        let is_dense = |name: &str| {
            !name.contains("_exps.")
                && name != "per_layer_token_embd.weight"
                && name != "token_embd.weight"
        };
        let latin = if cfg!(target_os = "linux")
            && std::env::var("OXE_QWEN4_LATIN_VOCAB_ONLY").as_deref() == Ok("1")
        {
            let tok = tokenizer::Tokenizer::from_gguf(
                &weights.files.first().ok_or("missing tokenizer shard")?.path,
            )
            .map_err(|e| e.to_string())?;
            if tok.n_vocab() != crate::model::N_VOCAB {
                return Err("wrong Qwen4 tokenizer size".into());
            }
            Some(Arc::new(CompactVocab::new(&tokenizer::latin::classes(
                &tok,
            ))?))
        } else {
            None
        };
        let layout = |t: &gguf::TensorInfo| -> Result<_, String> {
            let bytes = usize::try_from(t.bytes()).map_err(|_| "dense tensor too large")?;
            if let Some(map) = latin.as_ref().filter(|_| t.name == "output.weight") {
                if t.shape != [2048, map.vocab() as u64] || !bytes.is_multiple_of(map.vocab()) {
                    return Err("invalid Qwen4 output shape".into());
                }
                let stride = bytes / map.vocab();
                // K-quants use 8x8, Q8_0 uses 4x8.
                let group = if matches!(t.ty.0, 12..=14) { 8 } else { 4 };
                let rows = map.ids().len().next_multiple_of(group);
                Ok((rows * stride, Some((map.clone(), stride))))
            } else {
                Ok((bytes, None))
            }
        };
        let mut dense_total = 0usize;
        for (_, t) in weights.tensors.iter().filter(|(_, t)| is_dense(&t.name)) {
            let bytes = layout(t)?
                .0
                .checked_next_multiple_of(64)
                .ok_or("dense alignment overflow")?;
            dense_total = dense_total
                .checked_add(bytes)
                .ok_or("dense size overflow")?;
        }
        let dense_arena = if dense_total > 0 {
            Some(
                crate::uring::Arena::new(dense_total, false)
                    .map_err(|e| format!("qwen4 dense arena ({dense_total} B): {e}"))?,
            )
        } else {
            None
        };

        let mut regions = Vec::with_capacity(maps.len() + usize::from(dense_arena.is_some()));
        let dense_region = if let Some(ref a) = dense_arena {
            regions.push(FgRegion {
                base: a.ptr.cast(),
                size: a.len,
            });
            0i32
        } else {
            -1i32
        };
        let map_region_base = regions.len() as i32;
        for m in &maps {
            regions.push(FgRegion {
                base: m.ptr.cast(),
                size: m.len,
            });
        }

        let mut refs = Vec::with_capacity(weights.tensors.len());
        let mut names = Vec::with_capacity(weights.tensors.len());
        let mut repack_jobs = Vec::new();
        let mut dense_reads = Vec::new();
        let mut ple_backing: Option<(std::path::PathBuf, u64, u64, usize, u64, i32, i64)> = None;
        let mut cold_mmap_ranges: Vec<(usize, usize)> = Vec::new();
        let mut repacked_output: Option<(kernels_sys::QType, usize, usize, usize)> = None;
        let mut dense_off = 0usize;
        for (shard, t) in &weights.tensors {
            let off = weights.files[*shard].header.data_offset + t.offset;
            let mp = &maps[*shard];
            tensor_in_mapping(off, t.bytes(), mp.len)?;
            if t.name == "per_layer_token_embd.weight" && t.shape.len() >= 2 && t.shape[1] > 0 {
                let n_rows = t.shape[1];
                let tbytes = t.bytes();
                if tbytes % n_rows == 0 {
                    ple_backing = Some((
                        weights.files[*shard].path.clone(),
                        off,
                        mp.len as u64,
                        (tbytes / n_rows) as usize,
                        n_rows,
                        t.ty.0 as i32,
                        t.shape[0] as i64,
                    ));
                }
                cold_mmap_ranges.push(((mp.ptr as usize) + off as usize, t.bytes() as usize));
            } else if t.name == "token_embd.weight" {
                cold_mmap_ranges.push(((mp.ptr as usize) + off as usize, t.bytes() as usize));
            }
            let mut ne = [1; 4];
            for (dim, size) in ne.iter_mut().zip(&t.shape) {
                *dim = *size as i64;
            }
            let name = CString::new(t.name.as_str()).map_err(|_| "invalid tensor name")?;
            let (data, region) = if is_dense(&t.name) {
                let a = dense_arena.as_ref().unwrap();
                let (n, compact) = layout(t)?;
                if let Some((_, stride)) = &compact {
                    if *stride == 0 {
                        return Err("empty output row".into());
                    }
                    ne[1] = (n / stride) as i64;
                }
                let end = dense_off
                    .checked_add(n)
                    .filter(|&end| end <= a.len)
                    .ok_or("dense range overflow")?;
                dense_reads.push(DenseRead {
                    compact,
                    shard: *shard,
                    offset: off,
                    dst: dense_off..end,
                });
                // SAFETY: dense_off + n <= a.len (checked above).
                let dst = unsafe { std::slice::from_raw_parts_mut(a.ptr.add(dense_off), n) };
                let f = weights.files[*shard].file();
                if let Some((map, stride)) = &dense_reads.last().unwrap().compact {
                    read_compact(f, off, dst, map, *stride)?;
                } else {
                    f.read_exact_at(dst, off)
                        .map_err(|e| format!("{}: {e}", t.name))?;
                }
                #[cfg(target_os = "linux")]
                gguf::advise_copied_range(f, off, t.bytes());
                if cfg!(target_arch = "aarch64") && t.shape.len() == 2 {
                    let k = ne[0] as usize;
                    let r = ne[1] as usize;
                    if dense_repack_eligible(t.ty.0, k, r) {
                        repack_jobs.push((names.len(), t.ty.0, dense_off, k, r));
                        if t.name == "output.weight" {
                            let qt = match t.ty.0 {
                                12 => Some(kernels_sys::QType::Q4K),
                                13 => Some(kernels_sys::QType::Q5K),
                                14 => Some(kernels_sys::QType::Q6K),
                                8 => Some(kernels_sys::QType::Q8_0),
                                _ => None,
                            };
                            if let Some(qt) = qt {
                                repacked_output = Some((qt, dense_off, k, r));
                            }
                        }
                    }
                }
                let ptr = dst.as_mut_ptr().cast();
                dense_off += n.div_ceil(64) * 64;
                (ptr, dense_region)
            } else {
                // SAFETY: the complete tensor lies in the retained mapping.
                (
                    unsafe { mp.ptr.add(off as usize) }.cast(),
                    map_region_base + *shard as i32,
                )
            };
            refs.push(FgTensorRef {
                name: name.as_ptr(),
                ty: t.ty.0 as i32,
                ne,
                data,
                region,
            });
            names.push(name);
        }

        if let Some(arena) = &dense_arena {
            repack_dense(arena, &repack_jobs);
        }

        let ple = FgPle {
            mult: weights.multipliers,
            head_offsets: weights.offsets,
            head_vocab: weights.vocab,
            eos: weights.eos,
            qwen4_35b: 1,
            // fg_model_new copies these IDs before returning.
            kept_ids: latin
                .as_ref()
                .map_or(std::ptr::null(), |m| m.ids().as_ptr()),
            kept_count: latin.as_ref().map_or(0, |m| m.ids().len()),
        };
        let mut model = Self::from_refs(maps, dense_arena, names, &refs, &regions, &ple)?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Ok(available) = sched::available_memory() {
            // SAFETY: the model owns the checked read-only shard mappings
            // through fg_model_free. Clean pages can still be reclaimed
            // between requests without invalidating the Metal view.
            unsafe { fg_model_prepare_metal_ple(model.m, available) };
        }
        model.cold_mmap_ranges = cold_mmap_ranges;
        // External draft heads index by original ID and cannot borrow compact rows.
        if latin.is_none() {
            model.repacked_output = repacked_output;
        }
        model.latin = latin;
        #[cfg(target_arch = "aarch64")]
        for (name_idx, _, _, _, _) in &repack_jobs {
            // SAFETY: valid model and CString owned by model._names.
            let rc = unsafe { fg_model_mark_repacked(model.m, model._names[*name_idx].as_ptr()) };
            assert_eq!(rc, 0, "fg_model_mark_repacked failed");
        }
        model.dense_reads = dense_reads;
        model.dense_repack = repack_jobs;
        if let Some((path, off, file_len, row_bytes, n_rows, ggml_ty, ne0)) = ple_backing {
            model.try_attach_ple_io(&path, off, file_len, row_bytes, n_rows, ggml_ty, ne0);
        }
        // Pre-warm the hot BPE prefix (0..8192) + 4096-slot dynamic raw-row cache (~13.5-16.5 MiB)
        // for `token_embd.weight` so both trunk `model.input_embed` and `blk.40` `mtp_tok_embd`
        // avoid MADV_RANDOM mmap page faults while staying 100% bitwise identical to ggml_get_rows.
        #[cfg(target_arch = "aarch64")]
        if let Some((shard, t)) = weights
            .tensors
            .iter()
            .find(|(_, t)| t.name == "token_embd.weight")
        {
            let file_off = weights.files[*shard].header.data_offset + t.offset;
            let fd = weights.files[*shard].file().as_raw_fd();
            // SAFETY: valid model and open shard fd (C side dup()s fd and owns its duplicate).
            let rc = unsafe { fg_model_init_tok_cache(model.m, fd, file_off, 8192) };
            if rc != 0 {
                eprintln!("qwen4-embd: tok_cache init skipped (rc={rc}); using mmap get_rows");
            }
        }
        Ok(model)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_attach_ple_io(
        &mut self,
        path: &std::path::Path,
        off: u64,
        file_len: u64,
        row_bytes: usize,
        n_rows: u64,
        ggml_ty: i32,
        ne0: i64,
    ) {
        match crate::ple_io::PleIo::open(
            path,
            off,
            file_len,
            row_bytes,
            n_rows,
            crate::ple_io::DEFAULT_CACHE_BYTES,
        ) {
            Ok(ple_io) => {
                #[cfg(target_arch = "aarch64")]
                if ne0 > 0 {
                    ple_io.set_pack_format(crate::ple_io::PlePackFormat {
                        ggml_ty,
                        ne0,
                        dequant_fn: fg_ple_dequant_rows,
                    });
                }
                #[cfg(not(target_arch = "aarch64"))]
                let _ = (ggml_ty, ne0);
                let st = ple_io.stats();
                let ud = (&*ple_io as *const crate::ple_io::PleIo) as *mut c_void;
                // SAFETY: `_ple_io` is boxed (stable heap address) and dropped after `fg_model_free`.
                unsafe {
                    fg_model_set_ple_fn(self.m, Some(crate::ple_io::PleIo::callback()), ud);
                }
                let packed_mode = st.packed_mode;
                self._ple_io = Some(ple_io);
                eprintln!(
                    "qwen4-ple: async io_uring O_DIRECT enabled (row_bytes={row_bytes}, cache={:.1} MiB, {} rows, packed={packed_mode:?})",
                    st.cache_bytes as f64 / (1024.0 * 1024.0),
                    st.cache_cap_rows,
                );
            }
            Err(e) => {
                eprintln!("qwen4-ple: fallback to mmap get_rows ({e})");
            }
        }
    }

    pub fn set_ple_io_cpus(&self, cpus: &[usize]) -> bool {
        self._ple_io.as_ref().is_some_and(|p| p.set_io_cpus(cpus))
    }

    pub fn ple_lookahead_enabled(&self) -> bool {
        self._ple_io
            .as_ref()
            .is_some_and(|p| p.packed_mode() != crate::ple_io::PlePackedMode::Off)
    }

    pub fn ple_packed_dirty(&self) -> bool {
        self._ple_io.as_ref().is_some_and(|p| p.packed_dirty())
    }

    pub fn save_ple_cache(&self) {
        if let Some(ple) = &self._ple_io {
            ple.save_snapshot();
        }
    }

    pub fn report_ple_cache(&self) {
        if let Some(ple) = &self._ple_io {
            ple.report_cache();
        }
    }

    pub fn ple_stats(&self) -> Option<crate::ple_io::PleStats> {
        self._ple_io.as_ref().map(|p| p.stats())
    }

    /// Mark a named 2-D dense trunk tensor as eligible for the optional NPU prefill callback.
    pub fn mark_npu(&mut self, name: &str) -> Result<(), String> {
        let cname = std::ffi::CString::new(name).map_err(|_| "invalid tensor name")?;
        // SAFETY: valid model and NUL-terminated name.
        match unsafe { fg_model_mark_npu(self.m, cname.as_ptr()) } {
            0 => Ok(()),
            r => Err(format!("fg_model_mark_npu({name}): {r}")),
        }
    }

    /// Mark a named 2-D dense trunk tensor as eligible for the optional Vulkan GPU prefill callback.
    pub fn mark_gpu(&mut self, name: &str) -> Result<(), String> {
        let cname = std::ffi::CString::new(name).map_err(|_| "invalid tensor name")?;
        // SAFETY: valid model and NUL-terminated name.
        match unsafe { fg_model_mark_gpu(self.m, cname.as_ptr()) } {
            0 => Ok(()),
            r => Err(format!("fg_model_mark_gpu({name}): {r}")),
        }
    }

    fn from_refs(
        maps: Vec<Mapped>,
        dense_arena: Option<crate::uring::Arena>,
        names: Vec<CString>,
        refs: &[FgTensorRef],
        regions: &[FgRegion],
        ple: &FgPle,
    ) -> Result<Self, String> {
        // SAFETY: refs/regions/ple outlive the call; the model keeps pointers into the arena and the
        // mappings, which GraphModel owns (the arena via the caller's Dense, which must outlive it).
        let m = unsafe {
            fg_model_new(
                refs.as_ptr(),
                refs.len() as c_int,
                regions.as_ptr(),
                regions.len() as c_int,
                ple,
            )
        };
        if m.is_null() {
            return Err("fg_model_new failed".into());
        }
        #[cfg(feature = "hyperdrive")]
        let prefill = if ple.qwen4_35b != 0 {
            ::model::QwenTarget::for_prefill().map(Box::new)
        } else {
            None
        };
        #[cfg(feature = "hyperdrive")]
        if let Some(target) = prefill.as_deref() {
            // SAFETY: stable allocation, released after fg_model_free.
            unsafe { fg_set_prefill_target(m, std::ptr::from_ref(target).cast()) };
        }
        Ok(GraphModel {
            #[cfg(feature = "hyperdrive")]
            _prefill: prefill,
            #[cfg(feature = "hyperdrive")]
            _triple: if ple.qwen4_35b != 0 {
                crate::triple::attach()
            } else {
                None
            },
            m,
            maps,
            _dense_arena: dense_arena,
            dense_reads: Vec::new(),
            latin: None,
            dense_repack: Vec::new(),
            dense_discarded: false,
            _mtp_arena: None,
            _ple_io: None,
            _names: names,
            _mtp_names: Vec::new(),
            cold_mmap_ranges: Vec::new(),
            repacked_output: None,
        })
    }

    /// Keep the virtual addresses embedded in ggml tensors while returning anonymous
    /// weight pages to Linux. On other platforms leave the arena intact.
    ///
    /// # Safety
    /// All graph users must be quiescent until restore_dense succeeds or the graph is dropped.
    pub unsafe fn discard_dense(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(a) = &self._dense_arena {
            // Even a failed madvise may have discarded a subrange.
            self.dense_discarded = true;
            // SAFETY: the entire page-aligned private mapping belongs to this idle graph.
            unsafe { libc::madvise(a.ptr.cast(), a.len, libc::MADV_DONTNEED) };
        }
    }

    /// Whether the arena still requires replay before use.
    #[cfg(target_os = "linux")]
    pub fn dense_discarded(&self) -> bool {
        self.dense_discarded
    }

    /// Replay the original reads after checking shard identity. A failed read leaves
    /// the graph asleep and retryable, including after a partial restore.
    pub fn restore_dense(&mut self, weights: &gguf::qwen4::Weights) -> Result<(), String> {
        if !self.dense_discarded {
            return Ok(());
        }
        let a = self._dense_arena.as_ref().ok_or("missing dense arena")?;
        // SAFETY: discard_dense requires exclusive access through successful restore.
        // Arena::new bounds len by isize::MAX and retains the mapping until drop.
        let dst = unsafe { std::slice::from_raw_parts_mut(a.ptr, a.len) };
        for read in &self.dense_reads {
            let file = weights
                .files
                .get(read.shard)
                .ok_or("missing dense shard")?
                .file();
            read.replay(dst, file)?;
        }
        repack_dense(a, &self.dense_repack);
        self.dense_discarded = false;
        Ok(())
    }

    /// Discard only the read-only shard mappings. Repacked arenas and GraphCtx state are separate.
    pub fn release_weight_pages(&self) {
        for shard in &self.maps {
            // SAFETY: same live mapping and length used by Mapped::drop. MAP_SHARED and
            // PROT_READ ensure that future faults recover identical bytes from the file.
            unsafe { libc::madvise(shard.ptr.cast(), shard.len, libc::MADV_DONTNEED) };
        }
    }

    /// Release clean mmap PTEs on cold PLE / `token_embd.weight` shard mappings shadowed by
    /// `PleIo` O_DIRECT and `fg_tok_cache` (read-only page-aligned `MADV_DONTNEED`).
    pub fn release_cold_mmap_pages(&self) {
        if self.cold_mmap_ranges.is_empty() {
            return;
        }
        // SAFETY: page-aligned advisory MADV_DONTNEED on read-only shard mappings we own.
        unsafe {
            let ps = libc::sysconf(libc::_SC_PAGESIZE) as usize;
            let ps = if ps > 0 { ps } else { 4096 };
            for &(addr, len) in &self.cold_mmap_ranges {
                let p0 = addr;
                let p1 = addr.saturating_add(len);
                let a0 = (p0 + ps - 1) & !(ps - 1);
                let a1 = p1 & !(ps - 1);
                if a1 > a0 {
                    libc::madvise(a0 as *mut c_void, a1 - a0, libc::MADV_DONTNEED);
                }
            }
        }
    }

    /// Release all faulted read-only GGUF shard mmap pages before expert arena admission so
    /// single-use startup reads (dense/MTP/NPU loading) do not reduce admitted expert residency.
    /// Any live read-only page refaults cleanly from the backing file.
    pub fn release_all_mmap_pages(&self) {
        #[cfg(target_os = "linux")]
        // SAFETY: advisory MADV_DONTNEED on read-only file-backed mappings we own.
        unsafe {
            let ps = usize::try_from(libc::sysconf(libc::_SC_PAGESIZE))
                .ok()
                .filter(|ps| ps.is_power_of_two())
                .unwrap_or(4096);
            for mp in &self.maps {
                let addr = mp.ptr as usize;
                let a0 = addr.saturating_add(ps - 1) & !(ps - 1);
                let a1 = addr.saturating_add(mp.len) & !(ps - 1);
                if a1 > a0 {
                    libc::madvise(a0 as *mut c_void, a1 - a0, libc::MADV_DONTNEED);
                }
            }
        }
    }

    /// Look up and dequantize one `token_embd.weight` row via `fg_tok_cache` (zero mmap faults).
    pub fn embed_token(&self, tok: u32, out: &mut [f32]) -> Result<(), String> {
        // SAFETY: valid model and output slice.
        let rc = unsafe { fg_model_embed_token(self.m, tok as i32, out.as_mut_ptr()) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("fg_model_embed_token({tok}): {rc}"))
        }
    }

    /// Preserve the regular single-token graph for every other output layout.
    pub fn plane_head_eligible(&self) -> bool {
        matches!(
            self.repacked_output,
            Some((kernels_sys::QType::Q6K, _, 2048, 248320))
        ) && kernels_sys::plane_head_enabled()
    }

    /// Zero-copy view of repacked `output.weight` in `_dense_arena`, if available.
    /// Returns `(QType, ptr, k, rows)`. Pointer is valid for the lifetime of `&self`.
    pub fn repacked_output_weight(&self) -> Option<(kernels_sys::QType, *const u8, usize, usize)> {
        let (qt, off, k, rows) = self.repacked_output?;
        let arena = self._dense_arena.as_ref()?;
        // SAFETY: `off` was placed inside `_dense_arena` when repacking `output.weight`.
        Some((qt, unsafe { arena.ptr.add(off) }, k, rows))
    }
}
impl Drop for GraphModel {
    fn drop(&mut self) {
        // SAFETY: created by fg_model_new.
        unsafe { fg_model_free(self.m) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvTensorKind {
    /// Per-position row tensor (`k_l`, `v_l`, legacy `ik_l`): `row_bytes` bytes per token position.
    PerPos { off: usize, row_bytes: usize },
    /// Pooled-4 indexer key tensor (`pk_l`, `KPOOL = 4`): `pool_row_bytes` bytes per 4-token pool
    /// group (`pool_row_bytes % 4 == 0`, serialized as `pool_row_bytes / 4` bytes per position).
    Pooled4 { off: usize, pool_row_bytes: usize },
}

impl KvTensorKind {
    #[inline]
    pub(crate) fn row_bytes_per_pos(self) -> usize {
        match self {
            Self::PerPos { row_bytes, .. } => row_bytes,
            Self::Pooled4 { pool_row_bytes, .. } => pool_row_bytes / 4,
        }
    }
}

struct KvLayout {
    sbuf_base: *mut u8,
    sbuf_len: usize,
    n_ctx: usize,
    row_bytes: usize,
    tensors: Vec<KvTensorKind>,
}

// SAFETY: `GraphCtx` owns `c` and `sbuf_base` exclusively (`GraphCtx: Send`).
unsafe impl Send for KvLayout {}

impl KvLayout {
    /// Discover exact per-layer KV (`k_l`, `v_l`) and compact pooled-key (`pk_l`) offsets/strides
    /// inside `c->sbuf` at context creation using `fg_ctx_save_compact_cb` (zero bytes copied,
    /// zero hardcoded offsets, automatically adapts to Q8_0/Q4_0 V-cache).
    unsafe fn probe(c: *mut FgCtx, n_ctx: usize) -> Option<Self> {
        if n_ctx < 4 {
            return None;
        }
        let sbuf_base = fg_ctx_state_data(c) as *mut u8;
        let sbuf_len = fg_ctx_state_bytes(c);
        if sbuf_base.is_null() || sbuf_len == 0 {
            return None;
        }
        extern "C" fn collect_cb(user: *mut c_void, data: *const c_char, n: usize) -> c_int {
            // SAFETY: `user` points to `Vec<(usize, usize)>` alive for this call.
            let out = unsafe { &mut *(user as *mut Vec<(usize, usize)>) };
            out.push((data as usize, n));
            0
        }
        let collect = |ctx: *mut FgCtx| -> Option<Vec<(usize, usize)>> {
            let mut spans = Vec::new();
            let rc = fg_ctx_save_compact_cb(
                ctx,
                collect_cb,
                &mut spans as *mut Vec<(usize, usize)> as *mut c_void,
            );
            (rc == 0).then_some(spans)
        };

        let s0 = collect(c)?;
        let n_kv = s0.iter().take_while(|&&(_, len)| len == 0).count();
        if n_kv == 0 {
            return None;
        }
        let (s1, s4) = {
            let one = [0i32; 1];
            fg_ctx_set_tokens(c, one.as_ptr(), 1);
            let r1 = collect(c);
            let four = [0i32; 4];
            fg_ctx_set_tokens(c, four.as_ptr(), 4);
            let r4 = collect(c);
            // Always restore clean empty token state (`pos = 0, fresh = true, gdn_bank = 0`).
            fg_ctx_set_tokens(c, std::ptr::null(), 0);
            (r1?, r4?)
        };
        if s1.len() < n_kv || s4.len() < n_kv {
            return None;
        }
        let base_addr = sbuf_base as usize;
        let mut tensors = Vec::with_capacity(n_kv);
        let mut row_bytes_total = 0usize;
        for i in 0..n_kv {
            let addr = s0[i].0;
            if addr == 0 || s1[i].0 != addr || s4[i].0 != addr {
                return None;
            }
            if addr < base_addr || addr >= base_addr + sbuf_len {
                return None;
            }
            let off = addr - base_addr;
            if s1[i].1 > 0 {
                let rb = s1[i].1;
                if s4[i].1 != 4 * rb || off.checked_add(n_ctx.checked_mul(rb)?)? > sbuf_len {
                    return None;
                }
                let kind = KvTensorKind::PerPos { off, row_bytes: rb };
                row_bytes_total = row_bytes_total.checked_add(kind.row_bytes_per_pos())?;
                tensors.push(kind);
            } else if s4[i].1 > 0 && s4[i].1 % 4 == 0 {
                let prb = s4[i].1;
                let n_pk = n_ctx / 4 + 1;
                if off.checked_add(n_pk.checked_mul(prb)?)? > sbuf_len {
                    return None;
                }
                let kind = KvTensorKind::Pooled4 {
                    off,
                    pool_row_bytes: prb,
                };
                row_bytes_total = row_bytes_total.checked_add(kind.row_bytes_per_pos())?;
                tensors.push(kind);
            } else {
                return None;
            }
        }
        Some(Self {
            sbuf_base,
            sbuf_len,
            n_ctx,
            row_bytes: row_bytes_total,
            tensors,
        })
    }
}

#[expect(clippy::manual_is_multiple_of)]
pub(crate) fn kv_slab_save(
    slab: &[u8],
    n_ctx: usize,
    tensors: &[KvTensorKind],
    a: usize,
    b: usize,
    w: &mut dyn std::io::Write,
) -> std::io::Result<()> {
    if a > b || b > n_ctx {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("kv_rows_save range [{a}, {b}) out of bounds (n_ctx={n_ctx})"),
        ));
    }
    if a == b {
        return Ok(());
    }
    for &t in tensors {
        match t {
            KvTensorKind::PerPos { off, row_bytes } => {
                let s0 = off + a * row_bytes;
                let s1 = off + b * row_bytes;
                w.write_all(&slab[s0..s1])?;
            }
            KvTensorKind::Pooled4 {
                off,
                pool_row_bytes,
            } => {
                let q_bytes = pool_row_bytes / 4;
                if a % 4 == 0 {
                    let g0 = a / 4;
                    let g1 = b / 4;
                    if g1 > g0 {
                        let s0 = off + g0 * pool_row_bytes;
                        let s1 = off + g1 * pool_row_bytes;
                        w.write_all(&slab[s0..s1])?;
                    }
                    let tail = b - g1 * 4;
                    if tail > 0 {
                        let zeros = vec![0u8; tail * q_bytes];
                        w.write_all(&zeros)?;
                    }
                } else {
                    for p in a..b {
                        let g = p / 4;
                        let q = p % 4;
                        if (g + 1) * 4 <= b {
                            let s0 = off + g * pool_row_bytes + q * q_bytes;
                            w.write_all(&slab[s0..s0 + q_bytes])?;
                        } else {
                            let zeros = vec![0u8; q_bytes];
                            w.write_all(&zeros)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[expect(clippy::manual_is_multiple_of)]
pub(crate) fn kv_slab_load(
    slab: &mut [u8],
    n_ctx: usize,
    tensors: &[KvTensorKind],
    a: usize,
    b: usize,
    r: &mut dyn std::io::Read,
) -> std::io::Result<()> {
    if a > b || b > n_ctx {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("kv_rows_load range [{a}, {b}) out of bounds (n_ctx={n_ctx})"),
        ));
    }
    if a == b {
        return Ok(());
    }
    for &t in tensors {
        match t {
            KvTensorKind::PerPos { off, row_bytes } => {
                let s0 = off + a * row_bytes;
                let s1 = off + b * row_bytes;
                r.read_exact(&mut slab[s0..s1])?;
            }
            KvTensorKind::Pooled4 {
                off,
                pool_row_bytes,
            } => {
                let q_bytes = pool_row_bytes / 4;
                if a % 4 == 0 {
                    let g0 = a / 4;
                    let g1 = b / 4;
                    if g1 > g0 {
                        let s0 = off + g0 * pool_row_bytes;
                        let s1 = off + g1 * pool_row_bytes;
                        r.read_exact(&mut slab[s0..s1])?;
                    }
                    let tail = b - g1 * 4;
                    if tail > 0 {
                        let mut skip = vec![0u8; tail * q_bytes];
                        r.read_exact(&mut skip)?;
                    }
                } else {
                    let mut scratch = vec![0u8; q_bytes];
                    for p in a..b {
                        let g = p / 4;
                        let q = p % 4;
                        if (g + 1) * 4 <= b {
                            let s0 = off + g * pool_row_bytes + q * q_bytes;
                            r.read_exact(&mut slab[s0..s0 + q_bytes])?;
                        } else {
                            r.read_exact(&mut scratch)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Whether the pinned `sched::Pool` executor for `ex_run` is enabled (`OXE_EX_POOL=1` default; `0` falls back to OpenMP).
pub fn ex_pool_enabled() -> bool {
    match std::env::var("OXE_EX_POOL") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// RAII guard that temporarily pins the calling thread to `cpu` and restores its previous affinity mask on drop.
pub struct PinCpuGuard {
    #[cfg(target_os = "linux")]
    saved: Option<libc::cpu_set_t>,
}

impl PinCpuGuard {
    pub fn enter(cpu: usize) -> Self {
        #[cfg(target_os = "linux")]
        {
            let saved = sched::thread_affinity(0).ok();
            if saved.is_some() {
                let _ = sched::pin_current_thread(cpu);
            }
            Self { saved }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = cpu;
            Self {}
        }
    }
}

impl Drop for PinCpuGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(ref set) = self.saved {
            let _ = sched::set_thread_affinity(0, set);
        }
    }
}

/// On Snapdragon, reserve the wide team for full 64-token prefill panels, except
/// on the 8-core X Plus quiet split (6 decode / 7 verify) where both teams already
/// span both L2 clusters and speculative verify / verbatim copy (`T >= 4`) benefit
/// directly from all 7 quiet cores.
#[inline]
pub fn active_threads(n_tokens: usize, dec_threads: usize, verify_threads: usize) -> usize {
    let wide_min = if sched::is_snapdragon() {
        if sched::calibrated_x_plus() && dec_threads == 6 && verify_threads == 7 {
            4
        } else {
            64
        }
    } else {
        3
    };
    if n_tokens >= wide_min {
        verify_threads
    } else {
        dec_threads
    }
}

/// Reserve the widest team before assigning I/O. Prefer Prime cores on hybrid
/// machines and stride round-robin across all available L2 clusters first so
/// partial teams keep full L2 capacity; spare I/O takes the complement CPUs.
pub fn executor_cpus(root: &std::path::Path, allowed: &[usize], width: usize) -> Vec<usize> {
    executor_cpus_with_stride(
        root,
        allowed,
        width,
        sched::placement::cluster_stride_enabled(),
    )
}

/// Pure form of [`executor_cpus`] with an explicit L2 cluster-stride toggle.
pub fn executor_cpus_with_stride(
    root: &std::path::Path,
    allowed: &[usize],
    width: usize,
    stride: bool,
) -> Vec<usize> {
    let mut cpus = sched::placement::read_cpu_tree(root)
        .ok()
        .and_then(|data| {
            sched::placement::select_with_stride(&data, None, Some(allowed), width, stride).ok()
        })
        .map_or_else(Vec::new, |p| p.cpus);
    if cpus.is_empty() {
        let mut fallback = sched::placement::cluster_strided_cpus_from(root, allowed, stride);
        fallback.truncate(width);
        return fallback;
    }
    if cpus.len() < width {
        let remainder: Vec<usize> = allowed
            .iter()
            .copied()
            .filter(|c| !cpus.contains(c))
            .collect();
        let ordered_rem = sched::placement::cluster_strided_cpus_from(root, &remainder, stride);
        for cpu in ordered_rem {
            if cpus.len() >= width {
                break;
            }
            cpus.push(cpu);
        }
    }
    cpus
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
extern "C" {
    fn fg_set_fuse_three_way(enabled: c_int) -> c_int;
}

fn three_way_l2(cpus: &[usize], topology: &[sched::placement::CpuData]) -> bool {
    if !(8..=12).contains(&cpus.len()) {
        return false;
    }
    let mut groups = [None; 3];
    for (i, &cpu) in cpus.iter().enumerate() {
        if cpus[..i].contains(&cpu) {
            return false;
        }
        let Some(id) = topology
            .iter()
            .find(|c| c.id == cpu && c.online)
            .and_then(|c| c.l2_cluster)
        else {
            return false;
        };
        if i < 3 {
            if groups.contains(&Some(id)) {
                return false;
            }
            groups[i] = Some(id);
        } else if groups[i % 3] != Some(id) {
            return false;
        }
    }
    true
}

#[test]
fn fuse_groups_follow_executor_order() {
    let topology: Vec<_> = (0..12)
        .map(|id| sched::placement::CpuData {
            id,
            online: true,
            capacity: None,
            l2_cluster: Some(id / 4 * 4),
        })
        .collect();
    let cpus = [4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 0];
    for n in 8..=12 {
        assert!(three_way_l2(&cpus[..n], &topology));
    }
    assert!(!three_way_l2(&cpus, &topology[..11]));
    assert!(!three_way_l2(&[4, 8, 1, 5, 9, 2, 4, 10], &topology));
    let mut topology = topology;
    topology[0].online = false;
    assert!(!three_way_l2(&cpus, &topology));
    assert!(!three_way_l2(&[0, 1, 2, 3, 4, 5, 6, 7], &topology));
    assert!(!three_way_l2(&[4, 8, 1, 5, 9, 2, 10, 6], &topology));
}

/// Persistent L2-cluster-strided `sched::Pool` cache backing `ex_run` in `flash_graph.cpp`.
/// Lazily constructs a pinned pool large enough for the configured wide step,
/// saving and restoring caller thread affinity so other thread pools / OpenMP never inherit a 1-core mask.
pub(crate) struct ExPoolCache {
    short_phases: std::sync::atomic::AtomicBool,
    cpus: Vec<usize>,
    pools: std::sync::Mutex<Vec<(usize, usize, sched::Pool, bool)>>,
}

impl ExPoolCache {
    pub(crate) fn new() -> Box<Self> {
        Box::new(Self {
            cpus: Vec::new(),
            pools: std::sync::Mutex::new(Vec::new()),
            short_phases: Default::default(),
        })
    }

    pub(crate) fn run_c_worker(
        &self,
        nth: usize,
        worker: FgExWorkerFn,
        ud: *mut c_void,
    ) -> Result<(), ()> {
        if nth == 0 {
            return Err(());
        }
        if nth == 1 {
            let _pin = self.cpus.first().copied().map(PinCpuGuard::enter);
            // SAFETY: caller guarantees `worker` and `ud` are valid for single-thread execution.
            unsafe {
                worker(0, 1, ex_pool_noop_barrier, std::ptr::null_mut(), ud);
            }
            return Ok(());
        }
        let barrier: FgExBarrierFn = if self.short_phases.load(std::sync::atomic::Ordering::Relaxed)
        {
            ex_pool_barrier::<true>
        } else {
            ex_pool_barrier::<false>
        };
        let worker_addr = worker as usize;
        let ud_addr = ud as usize;
        self.run(nth, |ctx: &mut sched::Ctx| {
            let f: FgExWorkerFn = unsafe { std::mem::transmute(worker_addr) };
            let ctx_ptr = (ctx as *mut sched::Ctx) as *mut c_void;
            // SAFETY: `f` and `ud_addr` remain valid until `pool.run` join barrier finishes.
            unsafe {
                f(
                    ctx.tid as c_int,
                    ctx.nthreads as c_int,
                    barrier,
                    ctx_ptr,
                    ud_addr as *mut c_void,
                );
            }
        })
    }

    fn run(&self, nth: usize, job: impl Fn(&mut sched::Ctx) + Sync) -> Result<(), ()> {
        // `try_lock` prevents deadlock if a custom op ever re-entered `ex_run` (falls back to OpenMP).
        let mut guard = self.pools.try_lock().map_err(|_| ())?;
        let size = nth.max(self.cpus.len());
        let idx = if let Some(i) = guard.iter().position(|(n, _, _, _)| *n >= size) {
            i
        } else {
            let base = sched::online_allowed_cpus();
            let cpus = if self.cpus.is_empty() {
                if size > base.len() {
                    return Err(());
                }
                sched::placement::cluster_strided_cpus(&base)[..size].to_vec()
            } else {
                // Never grow a configured pool into the CPUs reserved for I/O.
                if size > self.cpus.len() || !self.cpus.iter().all(|c| base.contains(c)) {
                    return Err(());
                }
                self.cpus.clone()
            };
            let cpu0 = cpus[0];
            // Save caller affinity before `Pool::new` (which pins caller to `cpus[0]`), and restore immediately.
            #[cfg(target_os = "linux")]
            let saved = sched::thread_affinity(0).ok();
            let pool =
                sched::Pool::new(&cpus, std::time::Duration::from_micros(150)).map_err(|_| ())?;
            #[cfg(target_os = "linux")]
            if let Some(ref set) = saved {
                let _ = sched::set_thread_affinity(0, set);
            }
            let strided = cfg!(all(target_os = "linux", target_arch = "aarch64"))
                && (8..=12).contains(&size)
                && sched::placement::read_cpu_tree(std::path::Path::new("/sys/devices/system/cpu"))
                    .is_ok_and(|data| three_way_l2(&cpus, &data));
            guard.push((size, cpu0, pool, strided));
            guard.len() - 1
        };
        let (_, cpu0, ref pool, _strided) = guard[idx];
        let _pin = PinCpuGuard::enter(cpu0);
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        if _strided && nth >= 8 {
            pool.run_active(nth, |ctx| {
                struct RestoreFuse(c_int);
                impl Drop for RestoreFuse {
                    fn drop(&mut self) {
                        // SAFETY: this local guard stays on the same worker even on unwind.
                        unsafe { fg_set_fuse_three_way(self.0) };
                    }
                }
                // SAFETY: the setter only exchanges this worker's thread-local flag.
                let _restore = RestoreFuse(unsafe { fg_set_fuse_three_way(1) });
                job(ctx);
            });
            return Ok(());
        }
        pool.run_active(nth, job);
        Ok(())
    }
}

unsafe extern "C" fn ex_pool_noop_barrier(_bctx: *mut c_void) {}

unsafe extern "C" fn ex_pool_barrier<const SHORT: bool>(bctx: *mut c_void) {
    let ctx = &mut *(bctx as *mut sched::Ctx);
    if SHORT {
        ctx.short_phase_barrier();
    } else {
        ctx.barrier();
    }
}

unsafe extern "C" fn ex_pool_run_cb(
    nth: c_int,
    worker: FgExWorkerFn,
    ud: *mut c_void,
    pool_ud: *mut c_void,
) -> c_int {
    if pool_ud.is_null() || nth <= 0 {
        return -1;
    }
    let cache = &*(pool_ud as *const ExPoolCache);
    match cache.run_c_worker(nth as usize, worker, ud) {
        Ok(()) => 0,
        Err(()) => -1,
    }
}

pub struct GraphCtx {
    pub(crate) verify_prewarm: Option<std::sync::Arc<crate::qwen4_experts::PrewarmCtl>>,
    pub(crate) c: *mut FgCtx,
    /// serving cancel flag (kept alive while registered)
    abort: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Probed KV/indexer slab layout inside `c->sbuf` for 256-token segmented `StateStore`.
    kv_layout: Option<KvLayout>,
    /// Optional 100% bit-exact NVMe-paged QSA KV cache (dropped AFTER `fg_ctx_free`).
    kv_pager: Option<crate::qsa_kv_pager::QsaKvPagerBridge>,
    /// Pinned `sched::Pool` executor cache registered on `self.c` (unregistered before `fg_ctx_free`).
    _ex_pool: Option<Box<ExPoolCache>>,
}

/// `GraphCtx::decode` error text of a cancelled decode (positions unchanged; restore the recurrent snapshot or clear
/// before the next decode, which otherwise fails with "fg_decode: -7 (state dirty)").
pub const DECODE_ABORTED: &str = "fg_decode: -6 (aborted)";
unsafe impl Send for GraphCtx {}

pub struct Dump {
    pub dir: String,
    pub names: Vec<String>,
}

impl GraphCtx {
    // The graph calls the executor synchronously. Choose once per graph,
    // outside the barrier loop. Include the anchor in a full Burst-24 graph.
    // Multi-token prefill and catchup use the normal wait policy.
    pub(crate) fn set_phase_width(&self, rows: usize) {
        if let Some(cache) = &self._ex_pool {
            cache.short_phases.store(
                cfg!(all(target_os = "linux", target_arch = "aarch64"))
                    && rows <= crate::mtp_graph::MAX_VERIFY,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    /// Configure before the first dispatch so a narrow first token also
    /// allocates the full worker team. ggml keeps width-specific plan state.
    pub fn set_executor_capacity(&mut self, threads: usize) {
        if let Some(cache) = &mut self._ex_pool {
            cache.cpus = executor_cpus(
                std::path::Path::new("/sys/devices/system/cpu"),
                &sched::online_allowed_cpus(),
                threads,
            );
        }
    }

    /// Use the server's validated compute mask, including on peer contexts.
    pub fn set_executor_cpus(&mut self, cpus: &[usize]) {
        if let Some(cache) = &mut self._ex_pool {
            cache.cpus = cpus.to_vec();
        }
    }

    /// Configured persistent team, including the calling thread.
    pub fn executor_cpus(&self) -> &[usize] {
        self._ex_pool.as_ref().map_or(&[], |cache| &cache.cpus)
    }

    /// A context of `n_ctx` positions; panics when the C side cannot allocate it (CLI tools). Servers use
    /// [`GraphCtx::try_new`].
    pub fn new(m: &GraphModel, n_ctx: u32) -> GraphCtx {
        Self::try_new(m, n_ctx).unwrap_or_else(|e| panic!("{e}"))
    }
    /// S9 (REVIEW-v0.1.1): `fg_ctx_new` returns null when the context cannot be allocated; every later call would
    /// dereference it. Checked here, like `fg_model_new`.
    pub fn try_new(m: &GraphModel, n_ctx: u32) -> Result<GraphCtx, String> {
        Self::try_new_kv(m, n_ctx, false)
    }
    /// Context allocation with optional `Q4_0` V-cache (`kv_v_q4 = true`, opt-in; K stays `Q8_0`).
    /// When `OXE_QWEN4_NVME_KV` / `OXE_QWEN4_KV_PAGE_DIR` activates NVMe QSA paging, automatically
    /// attaches a 100% bit-exact [`crate::qsa_kv_pager::QsaKvPager`] (zero overhead when off).
    pub fn try_new_kv(m: &GraphModel, n_ctx: u32, kv_v_q4: bool) -> Result<GraphCtx, String> {
        // Only Qwen4-35B-A3B (`10` QSA layers, Q8_0 K / Q4_0 or Q8_0 V) matches the
        // `QsaKvPager` geometry; Flash-Next (12 QSA layers, F16 KV) stays resident.
        let pager_cfg = if unsafe { fg_model_is_qwen4(m.m) } != 0 {
            let k_row_bytes = crate::qsa_kv_pager::QWEN4_K_ROW_Q8_0;
            let v_row_bytes = if kv_v_q4 {
                crate::qsa_kv_pager::QWEN4_V_ROW_Q4_0
            } else {
                crate::qsa_kv_pager::QWEN4_V_ROW_Q8_0
            };
            crate::qsa_kv_pager::config_from_env(
                crate::qsa_kv_pager::QWEN4_35B_QSA_LAYERS,
                n_ctx as usize,
                k_row_bytes,
                v_row_bytes,
                None,
            )?
        } else {
            None
        };
        Self::try_new_kv_paged(m, n_ctx, kv_v_q4, pager_cfg)
    }

    /// Context allocation with explicit optional NVMe-paged QSA KV configuration.
    pub fn try_new_kv_paged(
        m: &GraphModel,
        n_ctx: u32,
        kv_v_q4: bool,
        pager_cfg: Option<crate::qsa_kv_pager::QsaKvPagerConfig>,
    ) -> Result<GraphCtx, String> {
        let kv_pager = match pager_cfg {
            Some(cfg) => Some(
                crate::qsa_kv_pager::QsaKvPagerBridge::open(cfg)
                    .map_err(|e| format!("qsa_kv_pager open failed: {e}"))?,
            ),
            None => None,
        };
        // SAFETY: valid model; `kv_pager` is heap-pinned inside `Box` and lives in `GraphCtx`
        // until after `fg_ctx_free(self.c)` completes in `Drop`.
        let c = unsafe {
            if let Some(ref pager) = kv_pager {
                let ops = pager.c_ops();
                fg_ctx_new_kv_paged(m.m, n_ctx, c_int::from(kv_v_q4), &ops)
            } else {
                fg_ctx_new_kv(m.m, n_ctx, c_int::from(kv_v_q4))
            }
        };
        if c.is_null() {
            return Err(format!(
                "fg_ctx_new_kv failed (n_ctx {n_ctx}, kv_v_q4 {kv_v_q4}): context allocation"
            ));
        }
        let dual_mb = std::env::var("OXE_DUAL_MICROBATCH")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let delta_replay = std::env::var("OXE_GDN_DELTA_REPLAY")
            .map(|v| !matches!(v.trim(), "0" | "off"))
            .unwrap_or(true);
        // SAFETY: `c` is a newly allocated, non-null context.
        unsafe {
            fg_ctx_set_gdn_delta_replay(c, c_int::from(delta_replay));
            fg_ctx_set_dual_microbatch(c, c_int::from(dual_mb));
        }
        // Enable concurrent hybrid Adreno GPU (KV head 0, 14.75 KiB 2 WG/SP `VK_QSA_SPARSE_SPV`) +
        // Oryon CPU (KV head 1) QSA prefill by default when Vulkan DP4A is available (`T >= 256` &
        // `n_kv >= 1024`). `OXE_VK_QSA=0` opts out; `OXE_VK_QSA=hybrid` forces hybrid; `OXE_VK_QSA=1|full`
        // runs all KV heads on GPU.
        if crate::vk_qsa::is_enabled(true) {
            crate::vk_qsa::ensure_global_hooks_installed();
        }
        let kv_layout = if kv_pager.is_some() {
            None
        } else {
            unsafe { KvLayout::probe(c, n_ctx as usize) }
        };
        let ex_pool = if ex_pool_enabled() {
            let mut cache = ExPoolCache::new();
            let ptr = (&mut *cache as *mut ExPoolCache) as *mut c_void;
            // SAFETY: `cache` is heap-pinned inside `Box` and lives in `GraphCtx` until after `fg_ctx_set_ex_pool_fn(None)`.
            unsafe { fg_ctx_set_ex_pool_fn(c, Some(ex_pool_run_cb), ptr) };
            Some(cache)
        } else {
            None
        };
        Ok(GraphCtx {
            verify_prewarm: None,
            c,
            abort: None,
            kv_layout,
            kv_pager,
            _ex_pool: ex_pool,
        })
    }

    pub fn peer_pager_config(&self) -> Option<crate::qsa_kv_pager::QsaKvPagerConfig> {
        self.kv_pager
            .as_ref()
            .map(|p| p.with_pager(|kv| kv.config().clone()))
    }

    /// True if this context pages QSA K/V to NVMe while keeping Indexer-K (`pk_l`) in RAM.
    pub fn is_kv_paged(&self) -> bool {
        // SAFETY: valid context.
        unsafe { fg_ctx_is_kv_paged(self.c) != 0 }
    }

    /// Exact RAM bytes occupied by Indexer-K (`pk_l` + `ik_tail` / `ik_l`) in this context.
    pub fn indexer_k_bytes(&self) -> usize {
        // SAFETY: valid context.
        unsafe { fg_ctx_indexer_k_bytes(self.c) }
    }

    /// Live RAM & NVMe budget report when NVMe QSA paging is active.
    pub fn kv_pager_budget(&self) -> Option<crate::qsa_kv_pager::QsaRamBudget> {
        self.kv_pager.as_ref().map(|p| p.ram_budget())
    }

    /// Live NVMe QSA pager hit/miss/latency telemetry when NVMe QSA paging is active.
    pub fn kv_pager_stats(&self) -> Option<crate::qsa_kv_pager::QsaPagerStats> {
        self.kv_pager.as_ref().map(|p| p.stats())
    }
    pub fn clear(&mut self) {
        unsafe { fg_ctx_clear(self.c) }
    }
    /// Release the uncached prefill scratch allocator(s) (`c->galloc` and `c->mtp->galloc`) while
    /// leaving cached decode/verify `dslot` allocations intact. Returns the freed byte count.
    /// Configure DFlash2 `hc_stream_mean` taps after 0-based layers `layers` (empty disables).
    pub fn set_dflash_taps(&mut self, layers: &[i32]) -> Result<(), String> {
        self.set_dflash_taps_mode(layers, false)
    }

    /// Configure DFlash2 target hidden-state taps (empty disables):
    /// - `hc_mixed == false`: `hc_stream_mean` (`0.25 * sum res_hc`) after FFN of `layers[i]`.
    /// - `hc_mixed == true`: `hc_mixed` (`attn_mix.cur`) entering attention of `layers[i]` (Qwen4-35B-A3B-DFlash2).
    pub fn set_dflash_taps_mode(&mut self, layers: &[i32], hc_mixed: bool) -> Result<(), String> {
        let ptr = if layers.is_empty() {
            std::ptr::null()
        } else {
            layers.as_ptr()
        };
        let mode = i32::from(hc_mixed) as c_int;
        // SAFETY: valid context and slice.
        match unsafe { fg_ctx_set_dflash_taps_mode(self.c, ptr, layers.len() as c_int, mode) } {
            0 => Ok(()),
            r => Err(format!("fg_ctx_set_dflash_taps_mode: {r}")),
        }
    }

    /// Number of trailing tokens captured into `dflash_taps` by the last decode/verify/prefill.
    pub fn dflash_taps_n(&self) -> usize {
        // SAFETY: valid context.
        unsafe { fg_ctx_dflash_taps_n(self.c).max(0) as usize }
    }

    /// Flattened per-token tap dimension (`n_taps * embd`, e.g. `5 * 2048 = 10240`).
    pub fn dflash_taps_dim(&self) -> usize {
        // SAFETY: valid context.
        unsafe { fg_ctx_dflash_taps_dim(self.c).max(0) as usize }
    }

    /// Borrow the contiguous tapped hidden states `[dflash_taps_n(), dflash_taps_dim()]` from the last run.
    pub fn dflash_taps_slice(&self) -> &[f32] {
        let n = self.dflash_taps_n();
        let dim = self.dflash_taps_dim();
        let len = n * dim;
        if len == 0 {
            return &[];
        }
        // SAFETY: valid context and buffer sized to at least `len` floats.
        let ptr = unsafe { fg_ctx_dflash_taps_ptr(self.c) };
        if ptr.is_null() {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }

    /// Arm 100% lossless Progressive Mid-Verify Lane Dropping for the next linear verify call.
    pub fn set_verify_survival(&mut self, surv: &[f32]) {
        self.arm_verify(surv, false)
    }

    /// Only strict greedy verification may discard unreachable argmax rows.
    pub fn arm_verify(&mut self, surv: &[f32], strict_greedy: bool) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let witness = strict_greedy
            && *ON.get_or_init(|| match std::env::var("OXE_REJECT_WITNESS").as_deref() {
                Ok("on") => true,
                Ok("off") => false,
                _ => std::env::var("OXE_PLANE_V2").as_deref() == Ok("1"),
            });
        let ptr = if surv.is_empty() {
            std::ptr::null()
        } else {
            surv.as_ptr()
        };
        // SAFETY: valid context and slice.
        unsafe { fg_ctx_set_verify_survival(self.c, ptr, surv.len() as c_int, witness) };
    }

    /// Publish accepted state and release the queue and borrowed arena views.
    /// The caller must copy deferred logits before dropping their backing buffers.
    #[cfg(target_os = "macos")]
    pub fn release_metal_step(&mut self) {
        // SAFETY: exclusive access to the live context.
        unsafe { fg_ctx_release_metal_step(self.c) }
    }

    #[cfg(target_os = "macos")]
    #[doc(hidden)]
    pub fn force_owned_kv_for_test(&mut self) {
        // SAFETY: only changes allocation policy for future views on this context.
        unsafe { fg_ctx_force_owned_kv_for_test(self.c) }
    }

    /// Check resident prefill and step dispatch layouts while prewarm is paused.
    #[cfg(target_os = "macos")]
    pub fn metal_admission(&mut self) -> (bool, bool) {
        // SAFETY: exclusive graph owner, synchronous query, no retained views.
        let flags = unsafe { fg_ctx_metal_admission(self.c) };
        (flags & 1 != 0, flags & 2 != 0)
    }

    /// Bit n means this context completed a resident Metal step of width n.
    #[cfg(target_os = "macos")]
    pub fn metal_step_widths(&self) -> u32 {
        // SAFETY: read-only access to the context owned by self.
        unsafe { fg_ctx_metal_step_widths(self.c) }
    }

    /// Number of verify lanes that actually survived mid-verify lane dropping in the last verify call.
    pub fn active_lanes(&self) -> usize {
        // SAFETY: valid context.
        unsafe { fg_ctx_active_lanes(self.c).max(0) as usize }
    }

    /// Exact transformer layer index where mid-verify lane dropping first shrank `active_lanes`
    /// during the last verify call, or `LAYERS` (`shape.layers`) if no mid-verify shrink occurred
    /// (including when Two-Wave `Head` skipped Wave B at the final head).
    pub fn drop_layer(&self) -> usize {
        // SAFETY: valid context.
        unsafe { fg_ctx_drop_layer(self.c).max(0) as usize }
    }

    /// Raw atomic pointer to `fg_ctx::drop_layer` for direct `Qwen4Experts` mid-verify wiring.
    pub fn drop_layer_ptr(&mut self) -> *mut i32 {
        // SAFETY: valid context; pointer remains stable for the lifetime of `self`.
        unsafe { fg_ctx_drop_layer_ptr(self.c) }
    }

    /// Raw pointers for wiring `Qwen4Experts` mid-verify lane dropping directly to this `GraphCtx`.
    pub fn verify_drop_handles(&mut self) -> (*mut i32, *const f32, *const u8) {
        // SAFETY: valid context; pointers remain stable for the lifetime of `self`.
        unsafe {
            (
                fg_ctx_active_lanes_ptr(self.c),
                fg_ctx_lane_surv_ptr(self.c),
                fg_ctx_lane_drop_enabled_ptr(self.c),
            )
        }
    }

    pub fn release_prefill_scratch(&mut self) -> usize {
        // SAFETY: valid context; only frees & recreates uncached prefill gallocr buffers.
        unsafe { fg_ctx_release_prefill_scratch(self.c) }
    }
    /// Profile table (kind, calls, ms) accumulated since the last reset (options.profile).
    pub fn profile(&self) -> Vec<(String, u64, f64)> {
        // SAFETY: two-call size protocol on a valid context.
        let txt = unsafe {
            let n = fg_ctx_profile_text(self.c, std::ptr::null_mut(), 0);
            let mut b = vec![0u8; n];
            fg_ctx_profile_text(self.c, b.as_mut_ptr() as *mut c_char, n);
            String::from_utf8_lossy(&b[..n.saturating_sub(1)]).to_string()
        };
        txt.lines()
            .filter_map(|l| {
                let mut it = l.split('\t');
                Some((
                    it.next()?.to_string(),
                    it.next()?.parse().ok()?,
                    it.next()?.parse().ok()?,
                ))
            })
            .collect()
    }
    /// fg_decode stage times since the last reset: [build, alloc, inputs, compute] ms and the call count.
    pub fn timing(&mut self, reset: bool) -> ([f64; 4], f64) {
        let mut o = [0f64; 5];
        unsafe { fg_ctx_timing(self.c, o.as_mut_ptr(), reset as c_int) };
        ([o[0], o[1], o[2], o[3]], o[4])
    }
    /// One-token decodes reuse the previous graph + allocation while the shape is unchanged (default on).
    pub fn set_graph_reuse(&mut self, on: bool) {
        unsafe { fg_ctx_set_graph_reuse(self.c, on as c_int) }
    }
    /// FD-1 work/wait trace of executor runs (see flash_graph.cpp); `trace_text` returns its table.
    pub fn set_trace(&mut self, on: bool) {
        unsafe { fg_ctx_set_trace(self.c, on as c_int) }
    }
    pub fn trace_text(&self) -> String {
        unsafe {
            let n = fg_ctx_trace_text(self.c, std::ptr::null_mut(), 0);
            let mut b = vec![0u8; n];
            fg_ctx_trace_text(self.c, b.as_mut_ptr() as *mut c_char, n);
            String::from_utf8_lossy(&b[..n.saturating_sub(1)]).into_owned()
        }
    }
    /// S-b executor: (graphs scheduled, nodes in the last schedule, barriers in it).
    pub fn exec_stats(&self) -> [f64; 3] {
        let mut o = [0f64; 3];
        unsafe { fg_ctx_exec_stats(self.c, o.as_mut_ptr()) };
        o
    }
    pub fn profile_reset(&mut self) {
        unsafe { fg_ctx_profile_reset(self.c) }
    }
    pub fn set_options(&mut self, o: &FgOptions) {
        // SAFETY: valid context; plain struct copy.
        unsafe { fg_ctx_set_options(self.c, o) }
    }
    /// Snapshot / restore: copy `src`'s whole sequence state into this context (same model, n_ctx).
    pub fn copy_state_from(&mut self, src: &GraphCtx) -> Result<(), String> {
        // SAFETY: two valid contexts.
        match unsafe { fg_ctx_copy_state(self.c, src.c) } {
            0 => Ok(()),
            r => Err(format!("fg_ctx_copy_state: {r}")),
        }
    }
    /// Restrict packed output GEMVs until cleared with an empty slice.
    /// Native graph layouts without this dispatch keep computing full logits.
    pub fn set_head_rows(&mut self, lanes: &[&[u32]]) {
        assert!(lanes.len() <= 16);
        // SAFETY: exclusive context, sentinel clears before dereferencing ids.
        unsafe { fg_head_rows(self.c, -1, std::ptr::null(), 0) };
        for (ln, ids) in lanes.iter().enumerate() {
            assert!(
                ids.len() <= 2048
                    && ids.windows(2).all(|p| p[0] < p[1])
                    && ids
                        .last()
                        .is_none_or(|&i| (i as usize) < crate::model::N_VOCAB)
            );
            // SAFETY: bounded slice copied synchronously. No retained borrow.
            unsafe { fg_head_rows(self.c, ln as i32, ids.as_ptr(), ids.len()) };
        }
    }
    /// Tokens in the state.
    pub fn pos(&self) -> usize {
        unsafe { fg_ctx_pos(self.c) as usize }
    }
    /// Save the whole sequence state to `path` (header, tokens, `extra` f32s e.g. logits, state).
    pub fn save_file(&mut self, path: &std::path::Path, extra: &[f32]) -> Result<(), String> {
        use std::io::Write;
        let n = self.pos();
        let mut toks = vec![0i32; n];
        let sb = self.state_bytes();
        // SAFETY: buffers sized from the context.
        let st = unsafe {
            fg_ctx_get_tokens(self.c, toks.as_mut_ptr());
            std::slice::from_raw_parts(fg_ctx_state_data(self.c) as *const u8, sb)
        };
        let mut f =
            std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"FGS1");
        for v in [n as u64, extra.len() as u64, sb as u64] {
            hdr.extend_from_slice(&v.to_le_bytes());
        }
        f.write_all(&hdr).map_err(|e| e.to_string())?;
        for t in &toks {
            f.write_all(&t.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for x in extra {
            f.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        f.write_all(st).map_err(|e| e.to_string())?;
        f.flush().map_err(|e| e.to_string())
    }
    /// Load a state saved by `save_file`; returns (tokens, extra).
    pub fn load_file(&mut self, path: &std::path::Path) -> Result<(Vec<i32>, Vec<f32>), String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if b.len() < 28 || &b[..4] != b"FGS1" {
            return Err("not an FGS1 state file".into());
        }
        let u =
            |i: usize| u64::from_le_bytes(b[4 + 8 * i..12 + 8 * i].try_into().unwrap()) as usize;
        let (n, ne, sb) = (u(0), u(1), u(2));
        if sb != self.state_bytes() || b.len() != 28 + 4 * n + 4 * ne + sb {
            return Err("state file does not match this context".into());
        }
        let toks: Vec<i32> = (0..n)
            .map(|i| i32::from_le_bytes(b[28 + 4 * i..32 + 4 * i].try_into().unwrap()))
            .collect();
        let o = 28 + 4 * n;
        let extra: Vec<f32> = (0..ne)
            .map(|i| f32::from_le_bytes(b[o + 4 * i..o + 4 + 4 * i].try_into().unwrap()))
            .collect();
        // SAFETY: sizes checked above.
        unsafe {
            fg_ctx_before_kv_write(self.c, 0);
            std::ptr::copy_nonoverlapping(
                b[o + 4 * ne..].as_ptr(),
                fg_ctx_state_data(self.c) as *mut u8,
                sb,
            );
            fg_ctx_set_tokens(self.c, toks.as_ptr(), n as u32);
        }
        Ok((toks, extra))
    }
    /// Compact whole state at the current position: (tokens, KV/indexer rows < pos + recurrent bytes).
    pub fn save_compact(&mut self) -> Result<(Vec<i32>, Vec<u8>), String> {
        let n = self.pos();
        let mut toks = vec![0i32; n];
        // SAFETY: buffers sized by the context.
        unsafe {
            fg_ctx_get_tokens(self.c, toks.as_mut_ptr());
            let mut b = vec![0u8; fg_ctx_compact_bytes(self.c, n as u32)];
            let rc = fg_ctx_save_compact(self.c, b.as_mut_ptr().cast());
            if rc != 0 {
                return Err(format!("compact snapshot failed: {rc}"));
            }
            Ok((toks, b))
        }
    }
    /// Bytes `save_compact` produces at the current position (without the token history).
    pub fn compact_bytes(&self) -> usize {
        let n = self.pos() as u32;
        // SAFETY: valid context; fg_ctx_compact_bytes only reads the layout (its pointer is non-const by history).
        unsafe { fg_ctx_compact_bytes(self.c, n) }
    }
    /// Bytes of a compact state at `pos` positions of this context's layout; None past `n_ctx` (FLASH-PREFIX-1:
    /// a loader checks a stored length against this BEFORE allocating).
    pub fn compact_bytes_at(&self, pos: usize, n_ctx: usize) -> Option<usize> {
        if pos > n_ctx || pos > u32::MAX as usize {
            return None;
        }
        // SAFETY: valid context; the size is computed from the layout (pos * row stride per tensor).
        Some(unsafe { fg_ctx_compact_bytes(self.c, pos as u32) })
    }
    /// `save_compact` without its own buffers (FLASH-PREFIX-1: one copy of a ~285 MB state, not two): appends
    /// `u64 compact length`, the token history (i32 LE each) and the compact state to `out`. The bytes equal
    /// `len.to_le_bytes() ++ toks ++ b` of `save_compact`.
    pub fn save_compact_append(&mut self, out: &mut Vec<u8>) -> std::io::Result<()> {
        let start = out.len();
        out.reserve(8 + 4 * self.pos() + self.compact_bytes());
        self.save_compact_to(out)
            .inspect_err(|_| out.truncate(start))
    }
    /// FP-2: the bytes of [`GraphCtx::save_compact_append`] (u64 compact length, the token ids, the compact state) written
    /// to `w` region by region: no buffer of the whole state (~285 MB at 5.5K tokens).
    pub fn save_compact_to(&mut self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        struct St<'a> {
            w: &'a mut dyn std::io::Write,
            err: Option<std::io::Error>,
            n: usize,
        }
        extern "C" fn put(user: *mut c_void, d: *const c_char, n: usize) -> c_int {
            // SAFETY: `user` is the St below, alive for the call; `d` points at `n` readable bytes of the context.
            let st = unsafe { &mut *(user as *mut St) };
            let b = unsafe { std::slice::from_raw_parts(d.cast::<u8>(), n) };
            match st.w.write_all(b) {
                Ok(()) => {
                    st.n += n;
                    0
                }
                Err(e) => {
                    st.err = Some(e);
                    1
                }
            }
        }
        let n = self.pos();
        let nb = self.compact_bytes();
        let mut toks = vec![0i32; n];
        // SAFETY: n tokens.
        unsafe { fg_ctx_get_tokens(self.c, toks.as_mut_ptr()) };
        w.write_all(&(nb as u64).to_le_bytes())?;
        let tb: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        w.write_all(&tb)?;
        let mut st = St { w, err: None, n: 0 };
        // SAFETY: valid context; the callback only reads the regions it is handed.
        let rc = unsafe { fg_ctx_save_compact_cb(self.c, put, &mut st as *mut St as *mut c_void) };
        if let Some(e) = st.err {
            return Err(e);
        }
        if rc != 0 || st.n != nb {
            return Err(std::io::Error::other(format!(
                "compact state stream: {} of {nb} bytes (rc {rc})",
                st.n
            )));
        }
        Ok(())
    }
    /// A companion checkpoint failed after the trunk was installed. Require clear().
    pub fn poison_restore(&mut self) {
        // SAFETY: exclusive live context.
        unsafe { fg_ctx_poison_restore(self.c) }
    }
    /// Load a state saved by `save_compact` (the context's other cells are left as they are).
    pub fn load_compact(&mut self, toks: &[i32], b: &[u8]) -> Result<(), String> {
        // SAFETY: size checked against the context's layout.
        unsafe {
            if toks.len() > u32::MAX as usize
                || b.len() != fg_ctx_compact_bytes(self.c, toks.len() as u32)
            {
                return Err("compact state size does not match this context".into());
            }
            let rc = fg_ctx_load_compact(self.c, b.as_ptr().cast(), toks.len() as u32);
            if rc != 0 {
                return Err(format!("compact restore failed: {rc}"));
            }
            fg_ctx_set_tokens(self.c, toks.as_ptr(), toks.len() as u32);
        }
        Ok(())
    }
    /// Recurrent snapshot at the current position (GDN conv/ssm + PLE history).
    pub fn save_recurrent(&self) -> (usize, Vec<u8>) {
        let mut b = Vec::new();
        let pos = self.save_recurrent_into(&mut b);
        (pos, b)
    }
    /// Recurrent snapshot written into a caller-owned buffer (reuses pages across cycles).
    pub fn save_recurrent_into(&self, dst: &mut Vec<u8>) -> usize {
        // SAFETY: both functions walk the same recurrent_slices for this
        // context. The writer copies every slice at its cumulative byte
        // offset and joins the OpenMP team before returning. Only then
        // expose the initialized bytes. Avoid a serial zero-fill before
        // the parallel copy, including on the first touch of fresh pages.
        unsafe {
            let need = fg_ctx_recurrent_bytes(self.c);
            dst.clear();
            dst.reserve_exact(need);
            fg_ctx_save_recurrent(self.c, dst.as_mut_ptr() as *mut c_void);
            dst.set_len(need);
            self.pos()
        }
    }
    /// Back to a snapshot taken at `pos` (<= the current position).
    pub fn restore_recurrent(&mut self, pos: usize, b: &[u8]) -> Result<(), String> {
        // SAFETY: as save_recurrent.
        unsafe {
            if pos > u32::MAX as usize || b.len() != fg_ctx_recurrent_bytes(self.c) {
                return Err("snapshot size".into());
            }
            match fg_ctx_restore_recurrent(self.c, b.as_ptr() as *const c_void, pos as u32) {
                0 => Ok(()),
                r => Err(format!("fg_ctx_restore_recurrent: {r}")),
            }
        }
    }
    /// Shared page credit during append-only multi-chat admission.
    pub fn cohort_credit(&self) -> usize {
        // SAFETY: the context owns the live page mappings.
        unsafe { fg_ctx_cohort_credit(self.c) }
    }
    pub fn state_bytes(&self) -> usize {
        unsafe { fg_ctx_state_bytes(self.c) }
    }
    /// Recurrent state byte size (GDN conv/ssm + compact `ik_tail` + PLE history).
    pub fn recurrent_bytes(&self) -> usize {
        // SAFETY: valid context.
        unsafe { fg_ctx_recurrent_bytes(self.c) }
    }
    /// Copy the context's exact token history `0..pos()` as `Vec<u32>`.
    pub fn tokens_u32(&self) -> Vec<u32> {
        let n = self.pos();
        let mut raw = vec![0i32; n];
        if n > 0 {
            // SAFETY: `raw` has length `n == pos()`.
            unsafe { fg_ctx_get_tokens(self.c, raw.as_mut_ptr()) };
        }
        raw.into_iter().map(|t| t as u32).collect()
    }
    /// Bytes written per token position by `kv_rows_save` (`0` if segmented KV layout unavailable).
    pub fn kv_row_bytes(&self) -> usize {
        self.kv_layout.as_ref().map_or(0, |l| l.row_bytes)
    }
    /// Write attention KV (`k_l`, `v_l`) and pooled indexer (`pk_l`) rows for positions `[a, b)`.
    pub fn kv_rows_save(
        &self,
        a: usize,
        b: usize,
        w: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        let Some(ref lay) = self.kv_layout else {
            return Err(std::io::Error::other("GraphCtx has no segmented KV layout"));
        };
        // Publish owned Metal KV before borrowing the CPU slab.
        // SAFETY: live context, no outstanding slab borrow.
        unsafe { fg_ctx_finish_state(self.c) };
        // SAFETY: `lay.sbuf_base..+lay.sbuf_len` is `c->sbuf`, valid for the lifetime of `self`.
        let slab = unsafe { std::slice::from_raw_parts(lay.sbuf_base, lay.sbuf_len) };
        kv_slab_save(slab, lay.n_ctx, &lay.tensors, a, b, w)
    }
    /// Read attention KV (`k_l`, `v_l`) and pooled indexer (`pk_l`) rows for positions `[a, b)`.
    pub fn kv_rows_load(
        &mut self,
        a: usize,
        b: usize,
        r: &mut dyn std::io::Read,
    ) -> std::io::Result<()> {
        let Some(ref lay) = self.kv_layout else {
            return Err(std::io::Error::other("GraphCtx has no segmented KV layout"));
        };
        // Finish first so a later snapshot restore cannot overwrite loaded rows.
        // SAFETY: live context, no outstanding slab borrow.
        unsafe {
            fg_ctx_finish_state(self.c);
            fg_ctx_before_kv_write(self.c, a);
        }
        // SAFETY: `&mut self` grants exclusive access to `c->sbuf`.
        let slab = unsafe { std::slice::from_raw_parts_mut(lay.sbuf_base, lay.sbuf_len) };
        kv_slab_load(slab, lay.n_ctx, &lay.tensors, a, b, r)
    }
    /// Restore a segmented snapshot after its KV rows `[0, toks.len())` were loaded via
    /// `kv_rows_load`: sets token history (`fg_ctx_set_tokens`) and restores all recurrent slices
    /// (`r_l`, `s_l`, `ik_tail`, `p_l`) cleanly from position `0` up to `toks.len()`.
    pub fn restore_segmented_snapshot(&mut self, toks: &[i32], rec: &[u8]) -> Result<(), String> {
        let max_ctx = self.kv_layout.as_ref().map_or(usize::MAX, |l| l.n_ctx);
        if toks.len() > max_ctx || toks.len() > u32::MAX as usize {
            return Err(format!(
                "segmented snapshot position {} exceeds n_ctx {}",
                toks.len(),
                max_ctx
            ));
        }
        // SAFETY: valid context; check exact recurrent byte count before copying.
        unsafe {
            if rec.len() != fg_ctx_recurrent_bytes(self.c) {
                return Err(format!(
                    "segmented snapshot recurrent size mismatch: got {}, expected {}",
                    rec.len(),
                    fg_ctx_recurrent_bytes(self.c)
                ));
            }
            let ptr = if toks.is_empty() {
                std::ptr::null()
            } else {
                toks.as_ptr()
            };
            fg_ctx_set_tokens(self.c, ptr, toks.len() as u32);
            match fg_ctx_restore_recurrent(self.c, rec.as_ptr() as *const c_void, toks.len() as u32)
            {
                0 => Ok(()),
                r => Err(format!("fg_ctx_restore_recurrent: {r}")),
            }
        }
    }
    /// # Safety
    /// `ud` must stay valid while the context evaluates.
    pub unsafe fn set_expert_fn(&mut self, f: Option<ExpertFn>, ud: *mut c_void) {
        self.verify_prewarm = None;
        fg_ctx_set_expert_fn(self.c, f, ud)
    }
    /// Enable async `FG_EXP_BATCH_LAUNCH`/`FG_EXP_BATCH_WAIT` overlap for the attached expert callback.
    pub fn set_expert_async(&mut self, on: bool) {
        unsafe { fg_ctx_set_expert_async(self.c, c_int::from(on)) }
    }
    /// Enable or disable two-microbatch CPU↔HMX prefill pipelining (`OXE_DUAL_MICROBATCH`).
    pub fn set_dual_microbatch(&mut self, on: bool) {
        unsafe { fg_ctx_set_dual_microbatch(self.c, c_int::from(on)) }
    }
    /// Attach an optional dense prefill offload callback (e.g. Hexagon HMX via `oxn`).
    /// # Safety
    /// `ud` must stay valid while the context evaluates.
    pub unsafe fn set_npu_mm_fn(&mut self, f: Option<NpuMmFn>, ud: *mut c_void, min_tokens: usize) {
        fg_ctx_set_npu_mm_fn(self.c, f, ud, min_tokens as c_int)
    }
    /// Set opt-in minimum verify width (`0` disables HMX verify).
    pub fn set_npu_verify_min_tokens(&mut self, min_tokens: usize) {
        self.set_npu_verify(min_tokens, false);
    }

    /// Enable routed W4A8 overlap when the attached expert executor has W4A8 mirrors.
    pub fn set_npu_verify(&mut self, min_tokens: usize, routed: bool) {
        self.set_npu_verify_layers(min_tokens, if routed { u64::MAX } else { 0 });
    }

    pub fn set_npu_verify_layers(&mut self, min_tokens: usize, routed: u64) {
        // SAFETY: valid context, scalar threshold and layer mask only.
        unsafe { fg_ctx_set_npu_verify_layers(self.c, min_tokens.try_into().unwrap_or(0), routed) }
    }
    /// Set the NPU activation and output staging buffer size limits (bytes) used to guard dispatch.
    pub fn set_npu_limits(&mut self, max_act_bytes: usize, max_out_bytes: usize) {
        // SAFETY: valid context; plain scalar limit update.
        unsafe { fg_ctx_set_npu_limits(self.c, max_act_bytes, max_out_bytes) }
    }
    /// Attach an optional fused `hc_up` + `hc_pre_gated` NPU callback (eliminates 16 MiB F32 `gate` in DRAM).
    /// # Safety
    /// `ud` must stay valid while the context evaluates.
    pub unsafe fn set_npu_hc_mix_fn(&mut self, f: Option<NpuHcMixFn>, ud: *mut c_void) {
        fg_ctx_set_npu_hc_mix_fn(self.c, f, ud)
    }
    /// Attach an optional fused in-VTCM `hc_down -> scale -> SiLU -> hc_up` + `hc_pre_gated` NPU callback
    /// (`OXN_OP_HC_CHAIN`, halves HyperConnections FastRPC calls and eliminates DDR `lo` round-trip).
    /// When the callback is [`crate::npu_prefill::Qwen4NpuPrefill::hc_chain_mix_callback`], also
    /// automatically attaches `OXN_HC_F_SWIGLU` (`shexp_chain`) and `Direct-to-NpuAct` when supported
    /// by the loaded DSP skeleton.
    /// # Safety
    /// `ud` must stay valid while the context evaluates.
    pub unsafe fn set_npu_hc_chain_fn(&mut self, f: Option<NpuHcChainFn>, ud: *mut c_void) {
        fg_ctx_set_npu_hc_chain_fn(self.c, f, ud);
        #[cfg(feature = "npu-prefill")]
        match f {
            Some(cb)
                if cb as usize
                    == crate::npu_prefill::Qwen4NpuPrefill::hc_chain_mix_callback() as usize
                    && !ud.is_null() =>
            {
                let npu = &*(ud as *const crate::npu_prefill::Qwen4NpuPrefill);
                if npu.supports_hc_swiglu() {
                    fg_ctx_set_npu_shexp_chain_fn(
                        self.c,
                        Some(crate::npu_prefill::Qwen4NpuPrefill::shexp_chain_callback()),
                        ud,
                    );
                } else {
                    fg_ctx_set_npu_shexp_chain_fn(self.c, None, std::ptr::null_mut());
                }
                if npu.supports_direct_act() {
                    fg_ctx_set_npu_direct_act_fn(
                        self.c,
                        Some(crate::npu_prefill::Qwen4NpuPrefill::direct_act_callback()),
                        ud,
                    );
                } else {
                    fg_ctx_set_npu_direct_act_fn(self.c, None, std::ptr::null_mut());
                }
            }
            None => {
                fg_ctx_set_npu_shexp_chain_fn(self.c, None, std::ptr::null_mut());
                fg_ctx_set_npu_direct_act_fn(self.c, None, std::ptr::null_mut());
            }
            _ => {}
        }
    }
    /// Attach an optional fused in-VTCM shared-expert SwiGLU chain callback (`OXN_HC_F_SWIGLU`).
    /// # Safety
    /// `ud` must stay valid while the context evaluates.
    pub unsafe fn set_npu_shexp_chain_fn(&mut self, f: Option<NpuShexpChainFn>, ud: *mut c_void) {
        fg_ctx_set_npu_shexp_chain_fn(self.c, f, ud)
    }
    /// Attach an optional `Direct-to-NpuAct` activation-tile producer callback.
    /// # Safety
    /// `ud` must stay valid while the context evaluates.
    pub unsafe fn set_npu_direct_act_fn(&mut self, f: Option<NpuDirectActFn>, ud: *mut c_void) {
        fg_ctx_set_npu_direct_act_fn(self.c, f, ud)
    }
    /// Install or clear global async Adreno Vulkan QSA submit/wait callbacks for DualPipe tri-engine overlap.
    /// # Safety
    /// `ud` must stay valid while any graph context evaluates.
    pub unsafe fn set_vk_qsa_async_fns(
        submit_fn: Option<VkQsaSubmitFn>,
        wait_fn: Option<VkQsaWaitFn>,
        ud: *mut c_void,
    ) {
        fg_set_vk_qsa_async_fns(submit_fn, wait_fn, ud)
    }
    /// Configure hybrid Adreno GPU + Oryon CPU KV-head-split QSA mode (`0` = full GPU,
    /// `1` = auto-hybrid for `T >= 256 && n_kv >= 1024`, `2` = forced hybrid for `T >= 8`).
    pub fn set_vk_qsa_hybrid(mode: i32) {
        unsafe { fg_set_vk_qsa_hybrid(mode as c_int) }
    }
    /// Attach an optional Vulkan GPU dense prefill offload callback (e.g. Adreno X1-45).
    /// # Safety
    /// `ud` must stay valid while the context evaluates.
    pub unsafe fn set_gpu_mm_fn(&mut self, f: Option<NpuMmFn>, ud: *mut c_void, min_tokens: usize) {
        fg_ctx_set_gpu_mm_fn(self.c, f, ud, min_tokens as c_int)
    }
    /// Commit one independent strict row per context, in caller order.
    pub fn step_multi(
        rows: &mut [(&mut GraphCtx, u32, &mut [f32])],
        threads: usize,
    ) -> Result<(), String> {
        Self::step_multi_output(rows, threads, None)
    }

    /// A compact Metal request leaves all full score buffers untouched.
    pub fn step_multi_output(
        rows: &mut [(&mut GraphCtx, u32, &mut [f32])],
        threads: usize,
        winners: Option<&mut Vec<u32>>,
    ) -> Result<(), String> {
        let mut contexts = [std::ptr::null_mut(); 16];
        let mut tokens = [0; 16];
        let mut outputs = [std::ptr::null_mut(); 16];
        // The full-logit path supports a single decode. Compact output requires peers.
        let min_rows = if winners.is_some() { 2 } else { 1 };
        if !(min_rows..=16).contains(&rows.len()) || !(1..=i32::MAX as usize).contains(&threads) {
            return Err("invalid Qwen4 multi-chat dimensions".into());
        }
        let rows_len = rows.len();
        for (i, (ctx, token, out)) in rows.iter_mut().enumerate() {
            if *token as usize >= crate::model::N_VOCAB || out.len() < crate::model::N_VOCAB {
                return Err("invalid Qwen4 multi-chat row".into());
            }
            ctx.set_phase_width(rows_len);
            contexts[i] = ctx.c;
            tokens[i] = *token as i32;
            outputs[i] = out.as_mut_ptr();
        }
        if let Some(ids) = winners {
            ids.resize(rows_len, 0);
            // SAFETY: exclusive contexts and one writable 32-bit ID per
            // validated input. The synchronous call retains no pointers.
            let rc = unsafe {
                fg_step_winners(
                    contexts.as_mut_ptr(),
                    tokens.as_ptr(),
                    rows_len as i32,
                    threads as i32,
                    ids.as_mut_ptr().cast(),
                )
            };
            return if rc == 0 {
                Ok(())
            } else {
                Err(format!("fg_step_winners: {rc}"))
            };
        }
        // SAFETY: exclusive borrows cover all contexts and full vocabulary outputs.
        // Native code validates common weights and retains no peer pointers.
        let rc = unsafe {
            fg_step_multi(
                contexts.as_mut_ptr(),
                tokens.as_ptr(),
                rows.len() as i32,
                threads as i32,
                outputs.as_mut_ptr(),
            )
        };
        match rc {
            0 => Ok(()),
            -6 => Err(DECODE_ABORTED.into()),
            _ => Err(format!("fg_step_multi: {rc}")),
        }
    }

    /// Independent linear chains. Native commit completes before the
    /// temporary packed graph is released. Only retained logits escape.
    pub fn step_ragged(
        contexts: &mut [&mut GraphCtx],
        chains: &[&[u32]],
        threads: usize,
        hidden: &mut [Vec<f32>],
    ) -> Result<Vec<Vec<Vec<f32>>>, String> {
        let count = contexts.len();
        let vocab = crate::model::N_VOCAB;
        if !(1..=16).contains(&count)
            || count != chains.len()
            || (!hidden.is_empty() && hidden.len() != count)
            || !(1..=i32::MAX as usize).contains(&threads)
            || chains
                .iter()
                .any(|c| !(1..=17).contains(&c.len()) || c.iter().any(|&t| t as usize >= vocab))
            || chains.iter().map(|c| c.len()).sum::<usize>() > 25
        {
            return Err("invalid packed Qwen4 chains".into());
        }
        let ids: Vec<_> = chains
            .iter()
            .flat_map(|c| c.iter().map(|&id| id as i32))
            .collect();
        let lengths: Vec<_> = chains.iter().map(|c| c.len() as i32).collect();
        let mut ctxs: Vec<_> = contexts
            .iter_mut()
            .map(|ctx| {
                ctx.set_phase_width(ids.len());
                ctx.c
            })
            .collect();
        let mut logits: Vec<_> = chains.iter().map(|c| vec![0.; c.len() * vocab]).collect();
        let mut ptrs: Vec<_> = logits.iter_mut().map(Vec::as_mut_ptr).collect();
        let mut hidden_ptrs = [std::ptr::null_mut(); 16];
        for (i, h) in hidden.iter_mut().enumerate() {
            h.resize(contexts[i].h_dim() * chains[i].len(), 0.);
            hidden_ptrs[i] = h.as_mut_ptr();
        }
        let mut keep = [0; 16];
        // SAFETY: bounded descriptors above, disjoint full output planes,
        // exclusive contexts, and no retained input or output addresses.
        let rc = unsafe {
            fg_step_ragged(
                ctxs.as_mut_ptr(),
                ids.as_ptr(),
                lengths.as_ptr(),
                count as i32,
                threads as i32,
                ptrs.as_mut_ptr(),
                keep.as_mut_ptr(),
                if hidden.is_empty() {
                    std::ptr::null_mut()
                } else {
                    hidden_ptrs.as_mut_ptr()
                },
            )
        };
        if rc != 0 || lengths.iter().zip(keep).any(|(&n, k)| k < 1 || k > n) {
            return Err(format!("packed Qwen4 verification failed ({rc})"));
        }
        Ok(logits
            .into_iter()
            .zip(keep)
            .map(|(l, k)| {
                l.chunks_exact(vocab)
                    .take(k as usize)
                    .map(<[f32]>::to_vec)
                    .collect()
            })
            .collect())
    }

    /// Run one admitted single-sequence prompt window. Hidden rows are the
    /// complete FP32 HC residuals consumed by deferred MTP catch-up.
    pub fn decode_layer_major(
        &mut self,
        tokens: &[i32],
        n_threads: usize,
        logits: Option<&mut [f32]>,
        hidden: Option<&mut [f32]>,
    ) -> Result<(), String> {
        if !(1..=8192).contains(&tokens.len())
            || !(1..=64).contains(&n_threads)
            || logits
                .as_ref()
                .is_some_and(|v| v.len() < crate::model::N_VOCAB)
            || hidden
                .as_ref()
                .is_some_and(|v| v.len() / tokens.len() < self.h_dim())
        {
            return Err("invalid layer-major prefill extent".into());
        }
        self.set_phase_width(usize::MAX);
        let rollback = self.abort.as_ref().map(|_| self.save_recurrent());
        // SAFETY: the graph runs synchronously under the exclusive context
        // borrow. Both optional output extents and C integer bounds are checked.
        match unsafe {
            fg_prefill_layer_major(
                self.c,
                tokens.as_ptr(),
                tokens.len() as c_int,
                n_threads as c_int,
                logits.map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr),
                hidden.map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr),
            )
        } {
            0 => Ok(()),
            -6 => {
                if let Some((pos, state)) = rollback {
                    self.restore_recurrent(pos, &state)?;
                }
                Err(DECODE_ABORTED.into())
            }
            r => Err(format!("fg_prefill_layer_major: {r}")),
        }
    }

    pub fn decode(
        &mut self,
        tokens: &[i32],
        n_threads: usize,
        logits: &mut [f32],
        dump: Option<&Dump>,
    ) -> Result<(), String> {
        let (_cs, _ps, d);
        let dp = if let Some(dm) = dump {
            let dir = CString::new(dm.dir.clone()).unwrap();
            let cs: Vec<CString> = dm
                .names
                .iter()
                .map(|n| CString::new(n.clone()).unwrap())
                .collect();
            let ps: Vec<*const c_char> = cs.iter().map(|c| c.as_ptr()).collect();
            d = FgDump {
                dir: dir.as_ptr(),
                names: ps.as_ptr(),
                n_names: ps.len() as c_int,
            };
            _cs = (dir, cs);
            _ps = ps;
            &d as *const FgDump
        } else {
            std::ptr::null()
        };
        assert!(logits.len() >= crate::model::N_VOCAB);
        self.set_phase_width(if tokens.len() == 1 { 1 } else { usize::MAX });
        // SAFETY: valid context, buffers sized above.
        let r = unsafe {
            fg_decode(
                self.c,
                tokens.as_ptr(),
                tokens.len() as c_int,
                n_threads as c_int,
                logits.as_mut_ptr(),
                dp,
            )
        };
        match r {
            0 => Ok(()),
            -6 => Err(DECODE_ABORTED.to_string()),
            -7 => Err(
                "fg_decode: -7 (state dirty: incomplete decode or failed restore, reset required)"
                    .to_string(),
            ),
            r => Err(format!("fg_decode: {r}")),
        }
    }

    /// One committed decode. Some means the row is lazy, None means
    /// the original graph wrote all logits into fallback.
    pub fn decode_head_argmax(
        &mut self,
        token: i32,
        n_threads: usize,
        fallback: &mut [f32],
    ) -> Result<Option<u32>, String> {
        assert!(fallback.len() >= crate::model::N_VOCAB);
        self.set_phase_width(1);
        let mut winner = -1;
        // SAFETY: unique context, full fallback row and one writable winner.
        match unsafe {
            fg_decode_argmax(
                self.c,
                token,
                n_threads as c_int,
                fallback.as_mut_ptr(),
                &mut winner,
            )
        } {
            0 => Ok(u32::try_from(winner).ok()),
            -6 => Err(DECODE_ABORTED.to_string()),
            r => Err(format!("fg_decode_argmax: {r}")),
        }
    }

    /// Quiet prefill ubatch: skips `head_mix` + `output.weight` when caller discards logits.
    pub fn decode_quiet(&mut self, tokens: &[i32], n_threads: usize) -> Result<(), String> {
        self.set_phase_width(usize::MAX);
        // SAFETY: valid context; null logits instructs fg_decode_impl to skip lm_head.
        let r = unsafe {
            fg_decode(
                self.c,
                tokens.as_ptr(),
                tokens.len() as c_int,
                n_threads as c_int,
                std::ptr::null_mut(),
                std::ptr::null(),
            )
        };
        match r {
            0 => Ok(()),
            -6 => Err(DECODE_ABORTED.to_string()),
            -7 => Err(
                "fg_decode: -7 (state dirty: incomplete decode or failed restore, reset required)"
                    .to_string(),
            ),
            r => Err(format!("fg_decode_quiet: {r}")),
        }
    }

    /// Stage chunk `N+1` PLE lookahead rows using `current_tokens` and context history so the
    /// background PLE worker can prefetch and pre-pack FP32 rows while chunk `N` runs all 40 layers.
    pub fn arm_ple_lookahead(&self, cur_tokens: &[i32], next_tokens: &[i32]) -> i32 {
        if next_tokens.is_empty() {
            return 1;
        }
        let (Ok(n_cur), Ok(n_next)) = (
            c_int::try_from(cur_tokens.len()),
            c_int::try_from(next_tokens.len()),
        ) else {
            return -1;
        };
        // SAFETY: valid context and read-only slices for the duration of the call.
        unsafe {
            fg_ctx_arm_ple_lookahead(
                self.c,
                cur_tokens.as_ptr(),
                n_cur,
                next_tokens.as_ptr(),
                n_next,
            )
        }
    }

    /// Cancel any queued or in-flight PLE lookahead batch.
    pub fn cancel_ple_lookahead(&self) {
        // SAFETY: valid context.
        unsafe { fg_ctx_cancel_ple_lookahead(self.c) };
    }

    /// Cancel pending PLE lookahead and free temporary packed FP32 buffers.
    pub fn release_ple_packed(&self) {
        // SAFETY: valid context.
        unsafe { fg_ctx_release_ple_packed(self.c) };
    }

    /// Serving cancel: while `flag` is non-zero, a running or new decode stops (between graph nodes) with
    /// `DECODE_ABORTED`. None = off.
    pub fn set_abort(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        // AtomicBool has bool's layout (one byte, 0 / 1): the C side reads it with a relaxed atomic byte load between graph nodes
        let p = flag
            .as_ref()
            .map_or(std::ptr::null(), |a| a.as_ptr() as *const u8);
        // SAFETY: the Arc stays in self.abort while registered.
        unsafe { fg_ctx_set_abort(self.c, p) };
        self.abort = flag;
    }
}
// A self-test borrows the native context synchronously. Ownership stays
// with the native fixture, so the Rust destructor must never run.
fn test_context(c: *mut FgCtx) -> std::mem::ManuallyDrop<GraphCtx> {
    std::mem::ManuallyDrop::new(GraphCtx {
        verify_prewarm: None,
        c,
        abort: None,
        kv_layout: None,
        kv_pager: None,
        _ex_pool: None,
    })
}

#[cfg(test)]
pub(crate) fn verify_topk_invalid_shape(ctl: std::sync::Arc<crate::qwen4_experts::PrewarmCtl>) {
    // Width zero returns before any FFI.
    let mut ctx = test_context(std::ptr::null_mut());
    ctx.verify_prewarm = Some(ctl);
    assert!(ctx.verify_topk(&[], None, 1, 1, &mut []).is_err());
    ctx.verify_prewarm.take();
}

impl Drop for GraphCtx {
    fn drop(&mut self) {
        unsafe {
            fg_ctx_set_ex_pool_fn(self.c, None, std::ptr::null_mut());
            fg_ctx_free(self.c);
        }
    }
}

/// Serving-cancel self-test (synthetic graph, no model): ggml stops on the flag.
pub fn selftest_abort() -> bool {
    unsafe { fg_selftest_abort() == 0 }
}

/// S-b executor self-test (synthetic graph, no model): bitwise equal to ggml_graph_compute.
pub fn selftest_exec(nth: usize) -> bool {
    unsafe { fg_selftest_exec(nth as c_int) == 0 }
}

/// S-b executor self-test backed by the pinned `sched::Pool` executor: bitwise equal to `ggml_graph_compute`.
pub fn selftest_exec_pool(nth: usize) -> bool {
    let mut cache = ExPoolCache::new();
    let ptr = (&mut *cache as *mut ExPoolCache) as *mut c_void;
    // SAFETY: `cache` outlives the synchronous C selftest call.
    unsafe { fg_selftest_exec_with_pool(nth as c_int, Some(ex_pool_run_cb), ptr) == 0 }
}

/// End-to-end 0-ULP bit-exact parity self-test comparing RAM-resident QSA vs NVMe-paged QSA
/// across prefill, decode, mid-page rewind/truncate, and compact checkpoint restore.
pub fn selftest_qsa_nvme_pager(
    nth: usize,
    pager: &crate::qsa_kv_pager::QsaKvPagerBridge,
    pager_load: &crate::qsa_kv_pager::QsaKvPagerBridge,
    kv_v_q4: bool,
) -> bool {
    extern "C" fn check_save_failure(c: *mut FgCtx) -> bool {
        let mut ctx = test_context(c);
        let mut out = vec![123];
        ctx.save_compact().is_err()
            && ctx.save_compact_append(&mut out).is_err()
            && out == [123]
            && ctx.save_compact_to(&mut std::io::sink()).is_err()
    }
    let ops = pager.c_ops();
    let ops_load = pager_load.c_ops();
    // SAFETY: `pager` and `pager_load` remain alive for the entire duration of the C selftest.
    unsafe {
        fg_selftest_qsa_nvme_pager(
            nth as c_int,
            &ops,
            &ops_load,
            c_int::from(kv_v_q4),
            check_save_failure,
        ) == 0
    }
}

/// PREFILL FP-1: process-wide switch of the register-tile attention part op for prefill ubatches (>= 16 rows, mode
/// `--attn online`); bitwise equal to the graph port's own tiled path.
pub fn set_attn_tile(on: bool) {
    // SAFETY: an atomic store.
    unsafe { fg_pf_set_attn(on as c_int) }
}

/// Units (8-row tile x kv head x 256-cell block) computed by the tile path since the last reset.
pub fn attn_tile_units(reset: bool) -> i64 {
    // SAFETY: an atomic load.
    unsafe { fg_pf_attn_units(reset as c_int) as i64 }
}

/// Model-free check of the tile path against the graph port's tiled path on one fixture (patterns 0-2): (bitwise
/// equal and tile path taken, ms off, ms on).
pub fn selftest_attn_tile(
    n_kv: usize,
    n_rows: usize,
    nth: usize,
    pattern: usize,
    reps: usize,
) -> (bool, f64, f64) {
    let mut o = [0f64; 4];
    // SAFETY: self-contained; four doubles.
    let rc = unsafe {
        fg_pf_selftest_attn(
            n_kv as c_int,
            n_rows as c_int,
            nth as c_int,
            pattern as c_int,
            reps as c_int,
            o.as_mut_ptr(),
        )
    };
    (rc == 0, o[0], o[1])
}

/// As [`selftest_attn_tile`], all timings: (bitwise incl. the fused node == merge(part), [ms part off, ms part tiles,
/// ms part + merge (tiles), ms fused node]).
pub fn selftest_attn_tile4(
    n_kv: usize,
    n_rows: usize,
    nth: usize,
    pattern: usize,
    reps: usize,
) -> (bool, [f64; 4]) {
    let mut o = [0f64; 4];
    // SAFETY: self-contained; four doubles.
    let rc = unsafe {
        fg_pf_selftest_attn(
            n_kv as c_int,
            n_rows as c_int,
            nth as c_int,
            pattern as c_int,
            reps as c_int,
            o.as_mut_ptr(),
        )
    };
    (rc == 0, o)
}

/// W4-I: attention switch as a mode: 0 off, 1 register tiles in the part op, 2 = 1 + the fused part+merge node for
/// prefill ubatches (no partial tensor; needed for passes beyond ~4K tokens).
pub fn set_attn_tile_mode(mode: i32) {
    // SAFETY: an atomic store.
    unsafe { fg_pf_set_attn(mode as c_int) }
}

/// W4-I: the current attention switch mode (0 / 1 / 2, see [`set_attn_tile_mode`]).
pub fn attn_tile_mode() -> i32 {
    // SAFETY: an atomic load.
    unsafe { fg_pf_get_attn() as i32 }
}

/// FP-9: wall ms on thread 0 inside the prefill custom ops since the last reset: [attention tiles, dense pack,
/// dense matmul tiles], and their call counts.
pub fn pf_phase_ms(reset: bool) -> ([f64; 3], [i64; 3]) {
    let mut ms = [0f64; 3];
    let mut calls = [0 as std::ffi::c_long; 3];
    // SAFETY: three doubles and three longs.
    unsafe { fg_pf_phase_ms(ms.as_mut_ptr(), calls.as_mut_ptr(), reset as c_int) };
    (ms, calls)
}

/// PREFILL: process-wide switch of the multi-column dense matmul (read when a graph is built). Eligible Q6_K / Q8_0
/// matmuls of ubatches of >= 256 tokens are computed in 8x4 SMMLA tiles, bitwise equal to production's mul_mat.
pub fn set_dense_gemm(on: bool) {
    // SAFETY: an atomic store.
    unsafe { fg_pf_set_dense(on as c_int) }
}

/// (matmul nodes built as multi-column, built as ggml fallback while the switch was on) since the last reset.
pub fn dense_gemm_stats(reset: bool) -> [i64; 2] {
    let mut o = [0 as std::ffi::c_long; 2];
    // SAFETY: two longs.
    unsafe { fg_pf_stats(o.as_mut_ptr(), reset as c_int) };
    o
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn ensure_repack_ops() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let ops = FgRepackOps {
            plane_open: kernels_sys::open_plane_head,
            plane_close: kernels_sys::ffi::oxe_plane_close,
            plane_topk: kernels_sys::ffi::oxe_plane_topk_global,
            repack_q4k: kernels_sys::ffi::oxe_repack_q4_K_8x8,
            repack_q5k: kernels_sys::ffi::oxe_repack_q5_K_8x8,
            repack_q6k: kernels_sys::ffi::oxe_repack_q6_K_8x8,
            repack_q80: kernels_sys::ffi::oxe_repack_q8_0_4x8,
            quant_row_q8k: kernels_sys::ffi::oxe_quantize_row_q8_K,
            quant_row_q80: kernels_sys::ffi::quantize_row_q8_0,
            quant_mat4_q8k: kernels_sys::ffi::oxe_quantize_mat_q8_K_4x8,
            quant_mat4_q80: kernels_sys::ffi::ggml_quantize_mat_q8_0_4x8,
            gemv_q4k: kernels_sys::ffi::ggml_gemv_q4_K_8x8_q8_K,
            gemv_q5k: kernels_sys::ffi::ggml_gemv_q5_K_8x8_q8_K,
            gemv_q6k: kernels_sys::ffi::ggml_gemv_q6_K_8x8_q8_K,
            gemv_q80: kernels_sys::ffi::ggml_gemv_q8_0_4x8_q8_0,
            vl_gemv: kernels_sys::ffi::oxe_vl_gemv,
            pf_gemm_q4k: kernels_sys::ffi::oxe_pf_gemm_q4_K,
            gemm_q5k: kernels_sys::ffi::oxe_pf_gemm_q5_K,
            pf_gemm_q6k: kernels_sys::ffi::oxe_pf_gemm_q6_K,
            gemm_q80: kernels_sys::ffi::oxe_pf_gemm_q8_0,
        };
        // SAFETY: ops is copied by value into C++ static storage.
        unsafe { fg_set_repack_ops(&ops) };
    });
}

#[cfg(target_arch = "aarch64")]
pub fn selftest_repack(nth: usize) -> bool {
    ensure_repack_ops();
    // SAFETY: self-contained model-free check.
    unsafe { fg_selftest_repack(nth as c_int) == 0 }
}

/// Model-free test of NEON Gated DeltaNet (`fg_gdn_x4_op`) and fused RMSNorm/L2Norm/Sigmoid ops.
#[cfg(target_arch = "aarch64")]
pub fn selftest_fast_ops(nth: usize) -> bool {
    // SAFETY: self-contained model-free check.
    unsafe { fg_selftest_fast_ops(nth as c_int) == 0 }
}

/// Model-free parity test of `fg_ple_conv_silu_op` vs reference `im2col + mul_mat + permute + silu`
/// for `nt = 1, 5, 64, 512` across F32, F16, and BF16 weights.
#[cfg(target_arch = "aarch64")]
pub fn selftest_ple_conv(nth: usize) -> bool {
    // SAFETY: self-contained model-free check.
    unsafe { fg_selftest_ple_conv(nth as c_int) == 0 }
}

/// Model-free bitwise parity test of `fg_tok_embd_op` (hot BPE prefix + 4096-slot dynamic cache
/// + parallel pread) vs `ggml_get_rows` across F32/Q4_K/Q5_K/IQ4_NL and intra-batch slot collisions.
#[cfg(target_arch = "aarch64")]
pub fn selftest_tok_embd(nth: usize) -> bool {
    // SAFETY: self-contained model-free check.
    unsafe { fg_selftest_tok_embd(nth as c_int) == 0 }
}

/// Multi-column dense matmul self-test (synthetic, no model): tiles == scalar definitions, op bitwise == ggml_mul_mat.
pub fn selftest_dense(nth: usize) -> bool {
    // SAFETY: self-contained.
    unsafe { fg_selftest_dense(nth as c_int) == 0 }
}

/// Chunked-prefill split evidence (synthetic, no model): prints one "split <component> <pattern>" line per comparison.
/// True when every width-independent component (GDN, ssm_conv, rms_norm) is bitwise; matmul lines are reported only.
pub fn selftest_split(nth: usize) -> bool {
    // SAFETY: self-contained.
    unsafe { fg_selftest_split(nth as c_int) == 0 }
}

/// F87 (model-free): for the Flash dense weight types [Q6_K, Q8_0] and widths w = 1..=max_w, how many columns of one
/// w-column `ggml_mul_mat` equal the same token computed as a 1-column call, bit for bit, and the max |diff|.
pub fn selftest_mm_cols(nth: usize, max_w: usize) -> [Vec<(usize, f64)>; 2] {
    let mut b = vec![0 as c_int; 2 * max_w];
    let mut d = vec![0f64; 2 * max_w];
    // SAFETY: self-contained; both arrays hold 2 x max_w entries.
    unsafe { fg_selftest_mm_cols(nth as c_int, max_w as c_int, b.as_mut_ptr(), d.as_mut_ptr()) };
    let row = |t: usize| {
        (0..max_w)
            .map(|w| (b[t * max_w + w] as usize, d[t * max_w + w]))
            .collect::<Vec<_>>()
    };
    [row(0), row(1)]
}

/// Model-free timing of one shape (ggml type id): (ms ggml_mul_mat, ms multi-column, bitwise equal).
pub fn bench_dense_gemm(
    ty: i32,
    k: usize,
    r: usize,
    t: usize,
    nth: usize,
    reps: usize,
) -> (f64, f64, bool) {
    let mut o = [0f64; 3];
    // SAFETY: self-contained; three doubles.
    unsafe {
        fg_pf_bench_dense(
            ty,
            k as _,
            r as _,
            t as _,
            nth as c_int,
            reps as c_int,
            o.as_mut_ptr(),
        )
    };
    (o[0], o[1], o[2] == 1.0)
}

/// S-c fused phases self-tests (synthetic, no model): bitwise equal to the ggml subgraphs.
pub fn selftest_fuse(nth: usize) -> (bool, bool, bool) {
    unsafe {
        (
            fg_selftest_fuse_hc(nth as c_int) == 0,
            fg_selftest_fuse_ffn(nth as c_int) == 0,
            fg_selftest_fuse_hcpost(nth as c_int) == 0,
        )
    }
}

/// S-c P3/P4 (GDN pre/post) self-test (synthetic, no model): bitwise equal to build_layer_attn_linear's nodes.
pub fn selftest_fuse_gdn(nth: usize) -> bool {
    unsafe { fg_selftest_fuse_gdn(nth as c_int) == 0 }
}

/// S-c P7 (attention pre/post) self-test (synthetic, no model): bitwise equal to build_layer_attn's nodes.
pub fn selftest_fuse_attn(nth: usize) -> bool {
    unsafe { fg_selftest_fuse_attn(nth as c_int) == 0 }
}

pub fn selftest_fuse_barrier() -> bool {
    unsafe { fg_selftest_fuse_barrier() == 0 }
}

/// Model-free dense matvec bandwidth bench (Flash shapes): ggml graph vs static rows vs raw read.
pub fn bench_dense(nth: usize, copies: usize, reps: usize) {
    unsafe { fg_bench_dense(nth as c_int, copies as c_int, reps as c_int) }
}

/// Fixed-chunk attention self-test (synthetic, no model): true = pass.
pub fn selftest_attn(n_kv: usize, n_rows: usize) -> bool {
    // SAFETY: self-contained.
    unsafe { fg_selftest_attn(n_kv as c_int, n_rows as c_int) == 0 }
}

/// Greedy pick as llama's greedy sampler: the first maximum.
pub fn argmax(l: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..l.len() {
        if l[i] > l[best] {
            best = i;
        }
    }
    best
}

/// The packed graph supplies complete Q8_0 rows for worker zero and
/// exclusively owns the first `cols` floats of each output row.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[no_mangle]
unsafe extern "C" fn fg_metal_q80(
    weights: *const u8,
    acts: *const u8,
    dst: *mut f32,
    k: usize,
    rows: usize,
    cols: usize,
    stride: usize,
) -> c_int {
    use kernels_sys::{metal, QType};
    if !metal::prefill()
        || !(2048..=8192).contains(&k)
        || !(128..=4096).contains(&rows)
        || !(256..=2048).contains(&cols)
        || !(cols..=16384).contains(&stride)
        || !rows.is_multiple_of(4)
        || !(k | cols).is_multiple_of(32)
    {
        return 0;
    }
    let q = QType::Q8_0;
    let rb = q.row_bytes(k);
    let mut output = vec![0.; rows * cols];
    // SAFETY: repack_mm_op supplies the same live packed ranges as CPU
    // GEMM. The synchronous encoder never retains the graph's mappings.
    let mut ops = [metal::Projection {
        q,
        k,
        weights: unsafe { std::slice::from_raw_parts(weights, cols * rb) },
        activations: unsafe { std::slice::from_raw_parts(acts, rows * rb) },
        output: &mut output,
    }];
    if !metal::execute(rows, false, &mut ops) {
        return 0;
    }
    for (t, row) in output.chunks_exact(cols).enumerate() {
        // SAFETY: only copy the prefix owned by this worker, never
        // construct a mutable slice spanning concurrent CPU writes.
        unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), dst.add(t * stride), cols) };
    }
    1
}

#[cfg(test)]
mod s1_tests {
    use super::tensor_in_mapping;

    #[test]
    #[cfg(target_os = "linux")]
    fn executor_pins_each_participant_and_restores_caller() {
        let allowed = sched::online_allowed_cpus();
        if allowed.len() < 3 {
            return;
        }
        let mut cache = super::ExPoolCache::new();
        cache.cpus = vec![allowed[2], allowed[1]];
        let masks = std::sync::Mutex::new([Vec::new(), Vec::new()]);
        cache
            .run(2, |ctx| {
                masks.lock().unwrap()[ctx.tid] = sched::online_allowed_cpus();
            })
            .unwrap();
        assert_eq!(
            masks.into_inner().unwrap(),
            [vec![allowed[2]], vec![allowed[1]]]
        );
        assert_eq!(sched::online_allowed_cpus(), allowed);
        assert!(cache.run(3, |_| {}).is_err());
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn adaptive_threads_full_graph_logit_and_greedy_parity() {
        let mut cache = super::ExPoolCache::new();
        cache.cpus = sched::online_allowed_cpus().into_iter().take(4).collect();
        let ptr = std::ptr::from_mut(&mut *cache).cast();
        // SAFETY: the fixture joins all workers and frees both contexts before returning.
        let rc = unsafe { super::fg_selftest_adaptive_threads(Some(super::ex_pool_run_cb), ptr) };
        assert_eq!(rc, 0, "first failing graph width {rc}");
    }

    #[test]
    fn adaptive_threads_row_partition_logit_and_greedy_parity() {
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        let cpus = sched::online_allowed_cpus();
        if cpus.len() < 4 {
            return;
        }
        let mut pool = super::ExPoolCache::new();
        pool.cpus = cpus[..4].to_vec();
        let run = |width: usize, active| {
            let logits = (0..width * 257)
                .map(|_| AtomicU32::new(f32::NAN.to_bits()))
                .collect::<Vec<_>>();
            pool.run(active, |ctx| {
                for row in 0..width {
                    for col in (ctx.tid..257).step_by(ctx.nthreads) {
                        let mut dot = 0f32;
                        for k in 0..64 {
                            let x = ((row * 7 + k * 13) % 31) as f32 - 14.;
                            let w = ((col * 11 + k * 5) % 67) as f32 / 37. - 1.;
                            dot = x.mul_add(w, dot);
                        }
                        logits[row * 257 + col].store(dot.to_bits(), Relaxed);
                    }
                    ctx.barrier();
                }
            })
            .unwrap();
            let bits = logits.iter().map(|x| x.load(Relaxed)).collect::<Vec<_>>();
            assert!(bits.iter().all(|&x| f32::from_bits(x).is_finite()));
            let greedy = bits
                .as_chunks::<257>()
                .0
                .iter()
                .map(|row| {
                    (0..257).fold(0, |best, i| {
                        if f32::from_bits(row[i]) > f32::from_bits(row[best]) {
                            i
                        } else {
                            best
                        }
                    })
                })
                .collect::<Vec<_>>();
            (bits, greedy)
        };
        for width in [1, 64, 1, 2, 3, 1, 16, 24, 1] {
            assert_eq!(
                run(width, super::active_threads(width, 2, 4)),
                run(width, 4)
            );
        }
        let pools = pool.pools.lock().unwrap();
        assert_eq!(pools.len(), 1);
        assert_eq!(pools[0].2.nthreads(), 4);
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn gdn_scalar_delta_replay_is_bit_exact() {
        run_cpp_test(&["-DFG_GDN_REPLAY_SELFTEST", "csrc/flash_graph.cpp"]);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires a Metal device with a 24 GiB working set and OXF_GGML_PROD"]
    fn metal_dense_raw_dots_and_replay_widths_1_to_25() {
        for script in ["tests/metal_step.sh", "tests/metal_window.sh"] {
            let status = std::process::Command::new("bash")
                .arg(script)
                .status()
                .unwrap();
            assert!(status.success(), "{script} failed with {status}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn executor_cancel_generation_survives_late_reader() {
        run_cpp_test(&["-pthread", "tests/ex_abort.cpp"]);
    }

    #[cfg(unix)]
    fn run_cpp_test(args: &[&str]) {
        use std::process::Command;
        let dir = Command::new("mktemp").arg("-d").output().unwrap();
        assert!(dir.status.success());
        let dir = std::path::PathBuf::from(String::from_utf8(dir.stdout).unwrap().trim_end());
        let exe = dir.join("replay");
        let build = Command::new("c++")
            .args(["-std=c++17", "-O3"])
            .args(args)
            .arg("-o")
            .arg(&exe)
            .status()
            .unwrap();
        let passed = build.success() && Command::new(&exe).status().unwrap().success();
        if exe.exists() {
            std::fs::remove_file(exe).unwrap();
        }
        std::fs::remove_dir(dir).unwrap();
        assert!(passed);
    }

    /// REVIEW-v0.1.1 S1: the shard pointer is only formed for a range inside the mapping;
    /// an offset near 2^64 must not wrap into range.
    #[test]
    fn tensor_range_must_lie_inside_the_mapping() {
        assert!(tensor_in_mapping(0, 4096, 4096).is_ok());
        assert!(tensor_in_mapping(4000, 96, 4096).is_ok());
        assert!(tensor_in_mapping(4000, 97, 4096).is_err());
        assert!(tensor_in_mapping(u64::MAX - 8, 16, 4096).is_err());
        assert!(tensor_in_mapping(8, u64::MAX, 4096).is_err());
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn qwen4_grouped_attention_matches_f64_with_a_sparse_mask() {
        assert!(super::selftest_attn(512, 5));
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    #[test]
    fn dense_replay_preserves_packed_bytes_and_alignment() {
        use std::os::fd::FromRawFd;
        use std::os::unix::fs::FileExt;
        // SAFETY: constant nul-terminated name. The returned fd is owned below.
        let fd = unsafe { libc::memfd_create(c"dense-test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        // SAFETY: unique ownership of a valid descriptor.
        let file = unsafe { std::fs::File::from_raw_fd(fd) };
        let arena = crate::uring::Arena::new(1 << 20, false).unwrap();
        let mut jobs = vec![];
        let mut reads = vec![];
        let mut end = 0usize;
        for (ty, rb) in [(12, 144), (13, 176), (14, 210), (8, 272)] {
            let start = end.next_multiple_of(64);
            end = start + 72 * rb;
            let offset = 17 + start as u64;
            jobs.push((0, ty, start, 256, 72));
            let read = super::DenseRead {
                compact: None,
                shard: 0,
                offset,
                dst: start..end,
            };
            let data: Vec<_> = (0..end - start).map(|i| (i * 37 + 11) as u8).collect();
            file.write_all_at(&data, offset).unwrap();
            // SAFETY: each validated test range fits the exclusively owned arena.
            unsafe { std::slice::from_raw_parts_mut(arena.ptr.add(start), data.len()) }
                .copy_from_slice(&data);
            reads.push(read);
        }
        super::repack_dense(&arena, &jobs);
        // SAFETY: take a copy before discarding. No slices survive the call.
        let expected = unsafe { std::slice::from_raw_parts(arena.ptr, end) }.to_vec();
        // SAFETY: private idle arena. No external graph users in this test.
        assert_eq!(
            unsafe { libc::madvise(arena.ptr.cast(), arena.len, libc::MADV_DONTNEED) },
            0
        );
        // SAFETY: unique access until repack.
        let dst = unsafe { std::slice::from_raw_parts_mut(arena.ptr, end) };
        assert!(dst.iter().all(|&x| x == 0));
        for read in reads {
            read.replay(dst, &file).unwrap();
        }
        super::repack_dense(&arena, &jobs);
        // SAFETY: all repack workers joined.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(arena.ptr, end) },
            expected
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn repack_dense_selftest() {
        super::ensure_repack_ops();
        assert!(super::selftest_repack(1));
        assert!(super::selftest_repack(8));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fast_neon_ops_selftest() {
        assert!(super::selftest_fast_ops(1));
        assert!(super::selftest_fast_ops(8));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn ple_conv_silu_prefill_parity() {
        assert!(super::selftest_ple_conv(1));
        assert!(super::selftest_ple_conv(8));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn tok_embd_cache_selftest() {
        assert!(super::selftest_tok_embd(1));
        assert!(super::selftest_tok_embd(4));
        assert!(super::selftest_tok_embd(8));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn ple_gather_bitwise_parity_all_quant_types() {
        use std::io::Write;
        use std::path::{Path, PathBuf};

        unsafe extern "C" fn always_fail_ple(
            _phase: std::ffi::c_int,
            _rows: *const i32,
            _n_rows: i64,
            _raw_out: *mut *const u8,
            _ith: std::ffi::c_int,
            _nth: std::ffi::c_int,
            _ud: *mut std::ffi::c_void,
        ) -> std::ffi::c_int {
            -1
        }

        let base_dir = if Path::new("/var/tmp").is_dir() {
            PathBuf::from("/var/tmp")
        } else {
            std::env::temp_dir()
        };
        let dir = base_dir.join(format!("oxe-ple-gather-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Test IQ4_NL (Qwen4-35B 128 & Flash 160), Q4_0, Q4_K, Q8_0, F16, BF16, and F32.
        let cases: &[(i32, i64, &str)] = &[
            (20, 128, "IQ4_NL_128"),
            (20, 160, "IQ4_NL_160"),
            (2, 128, "Q4_0_128"),
            (12, 256, "Q4_K_256"),
            (8, 128, "Q8_0_128"),
            (1, 128, "F16_128"),
            (30, 128, "BF16_128"),
            (0, 128, "F32_128"),
        ];

        let mut rng = 0x1234_5678u32;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            ((rng >> 8) as i32 as f32 / 8388608.0) - 1.0
        };

        for &(ty, ne0, label) in cases {
            let n_rows_total = 512i64;
            let row_bytes = unsafe { super::fg_row_size(ty, ne0) };
            assert!(row_bytes > 0, "{label}: invalid row_bytes");
            let mut src_f32 = vec![0.0f32; (n_rows_total * ne0) as usize];
            for v in &mut src_f32 {
                *v = next_f32() * 1.5;
            }
            let mut weight_buf = vec![0u8; (n_rows_total as usize) * row_bytes];
            let qrc = unsafe {
                super::fg_quantize_test_rows(
                    ty,
                    src_f32.as_ptr(),
                    weight_buf.as_mut_ptr().cast(),
                    n_rows_total,
                    ne0,
                )
            };
            assert_eq!(qrc, 0, "{label}: quantize failed");

            // Non-4096 base offset so rows straddle 4 KiB page boundaries & EOF is unaligned.
            let base_offset = 173u64;
            let path = dir.join(format!("{label}.bin"));
            {
                let mut f = std::fs::File::create(&path).unwrap();
                f.write_all(&vec![0xA5u8; base_offset as usize]).unwrap();
                f.write_all(&weight_buf).unwrap();
            }
            let file_len = base_offset + weight_buf.len() as u64;

            // Build a lookup batch containing straddling rows, EOF row, row 0, and duplicates.
            let mut row_ids: Vec<i32> = Vec::new();
            let mut n_straddlers = 0usize;
            for r in 0..n_rows_total as i32 {
                let off = base_offset + (r as u64) * (row_bytes as u64);
                if off / 4096 != (off + row_bytes as u64 - 1) / 4096 {
                    row_ids.push(r);
                    n_straddlers += 1;
                }
            }
            assert!(n_straddlers > 0, "{label}: expected straddling rows");
            row_ids.push(0);
            row_ids.push((n_rows_total - 1) as i32);
            row_ids.push(row_ids[0]); // duplicate straddling row
            for r in (1..200).step_by(5) {
                row_ids.push(r);
                row_ids.push(r); // duplicate in-batch
            }

            // 1. Test real async io_uring + O_DIRECT + small Clock row cache (misses, hits, evictions).
            if let Ok(ple) = crate::ple_io::PleIo::open(
                &path,
                base_offset,
                file_len,
                row_bytes,
                n_rows_total as u64,
                8192, // small cache to force evictions too
            ) {
                let ud = (&*ple as *const crate::ple_io::PleIo) as *mut std::ffi::c_void;
                for nth in [1usize, 8usize] {
                    // Cold / mixed batch
                    let rc = unsafe {
                        super::fg_selftest_ple_gather(
                            ty,
                            ne0,
                            n_rows_total,
                            weight_buf.as_ptr().cast(),
                            row_ids.as_ptr(),
                            row_ids.len() as i64,
                            nth as std::ffi::c_int,
                            Some(crate::ple_io::PleIo::callback()),
                            ud,
                        )
                    };
                    assert_eq!(rc, 0, "{label} nth={nth} batch1 bitwise mismatch");

                    // Hot cache-hit batch (recent rows including straddler + EOF)
                    let hot = [0i32, (n_rows_total - 1) as i32, row_ids[0], 0i32];
                    let rc2 = unsafe {
                        super::fg_selftest_ple_gather(
                            ty,
                            ne0,
                            n_rows_total,
                            weight_buf.as_ptr().cast(),
                            hot.as_ptr(),
                            hot.len() as i64,
                            nth as std::ffi::c_int,
                            Some(crate::ple_io::PleIo::callback()),
                            ud,
                        )
                    };
                    assert_eq!(rc2, 0, "{label} nth={nth} hot-cache bitwise mismatch");
                }
                assert!(ple.stats().hits > 0, "{label}: expected cache hits");
            }

            // 2. Test explicit non-O_DIRECT / error fallback path (bitwise identical to ggml_get_rows).
            let rc_none = unsafe {
                super::fg_selftest_ple_gather(
                    ty,
                    ne0,
                    n_rows_total,
                    weight_buf.as_ptr().cast(),
                    row_ids.as_ptr(),
                    row_ids.len() as i64,
                    4,
                    None,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(rc_none, 0, "{label} fallback(None) bitwise mismatch");

            let rc_err = unsafe {
                super::fg_selftest_ple_gather(
                    ty,
                    ne0,
                    n_rows_total,
                    weight_buf.as_ptr().cast(),
                    row_ids.as_ptr(),
                    row_ids.len() as i64,
                    4,
                    Some(always_fail_ple),
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(rc_err, 0, "{label} fallback(err) bitwise mismatch");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn ple_packed_lookahead_0ulp_all_quant_types() {
        use crate::ple_io::{PleIo, PlePackFormat, PlePackedMode};
        use std::io::Write;
        use std::path::{Path, PathBuf};

        let base_dir = if Path::new("/var/tmp").is_dir() {
            PathBuf::from("/var/tmp")
        } else {
            std::env::temp_dir()
        };
        let dir = base_dir.join(format!("oxe-ple-packed-0ulp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let cases: &[(i32, i64, &str)] = &[
            (20, 128, "IQ4_NL_128"),
            (20, 160, "IQ4_NL_160"),
            (2, 128, "Q4_0_128"),
            (12, 256, "Q4_K_256"),
            (8, 128, "Q8_0_128"),
            (1, 128, "F16_128"),
            (30, 128, "BF16_128"),
            (0, 128, "F32_128"),
        ];

        let mut rng = 0x9e37_79b9u32;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            ((rng >> 8) as i32 as f32 / 8388608.0) - 1.0
        };

        for &(ty, ne0, label) in cases {
            let n_rows_total = 1024i64;
            let row_bytes = unsafe { super::fg_row_size(ty, ne0) };
            let mut src_f32 = vec![0.0f32; (n_rows_total * ne0) as usize];
            for v in &mut src_f32 {
                *v = next_f32() * 1.5;
            }
            let mut weight_buf = vec![0u8; (n_rows_total as usize) * row_bytes];
            assert_eq!(
                unsafe {
                    super::fg_quantize_test_rows(
                        ty,
                        src_f32.as_ptr(),
                        weight_buf.as_mut_ptr().cast(),
                        n_rows_total,
                        ne0,
                    )
                },
                0,
                "{label}: quantize failed"
            );

            let base_offset = 173u64;
            let path = dir.join(format!("{label}.bin"));
            {
                let mut f = std::fs::File::create(&path).unwrap();
                f.write_all(&vec![0x5Au8; base_offset as usize]).unwrap();
                f.write_all(&weight_buf).unwrap();
            }
            let file_len = base_offset + weight_buf.len() as u64;

            let ple = match PleIo::open(
                &path,
                base_offset,
                file_len,
                row_bytes,
                n_rows_total as u64,
                16 << 10,
            ) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("O_DIRECT/io_uring unsupported here ({e}); skipping");
                    let _ = std::fs::remove_dir_all(&dir);
                    return;
                }
            };
            ple.set_pack_format(PlePackFormat {
                ggml_ty: ty,
                ne0,
                dequant_fn: super::fg_ple_dequant_rows,
            });
            ple.set_packed_mode(PlePackedMode::Auto);
            let ud = (&*ple as *const PleIo) as *mut std::ffi::c_void;

            // Duplicates, straddling rows, row 0, and EOF tail.
            let mut c0 = Vec::with_capacity(512);
            let mut c1 = Vec::with_capacity(512);
            for i in 0..512i32 {
                c0.push(if i % 4 == 0 {
                    0
                } else {
                    (i * 7) % n_rows_total as i32
                });
                c1.push(if i % 5 == 0 {
                    (n_rows_total - 1) as i32
                } else if i % 3 == 0 {
                    17
                } else {
                    (i * 13 + 3) % n_rows_total as i32
                });
            }

            // Multi-chunk lookahead: arm C1 while C0 runs, then gather C1 via fg_selftest_ple_gather.
            assert_eq!(ple.arm_lookahead(&c1), 0);
            assert_eq!(
                unsafe {
                    super::fg_selftest_ple_gather(
                        ty,
                        ne0,
                        n_rows_total,
                        weight_buf.as_ptr().cast(),
                        c0.as_ptr(),
                        c0.len() as i64,
                        8,
                        Some(PleIo::callback()),
                        ud,
                    )
                },
                0,
                "{label}: C0 raw gather mismatch"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
            for nth in [1usize, 8usize] {
                if nth == 8 {
                    assert_eq!(ple.prefetch_lookahead(&c1), 0);
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                assert_eq!(
                    unsafe {
                        super::fg_selftest_ple_gather(
                            ty,
                            ne0,
                            n_rows_total,
                            weight_buf.as_ptr().cast(),
                            c1.as_ptr(),
                            c1.len() as i64,
                            nth as std::ffi::c_int,
                            Some(PleIo::callback()),
                            ud,
                        )
                    },
                    0,
                    "{label}: C1 packed lookahead nth={nth} 0-ULP mismatch"
                );
            }
            let st = ple.stats();
            assert!(
                st.lookahead_hits >= 2,
                "{label}: expected lookahead hits, got {st:?}"
            );
            assert!(
                st.packed_batches >= 2,
                "{label}: expected packed batches, got {st:?}"
            );

            // Mismatched lookahead fallback (single row changed).
            let mut c1_bad = c1.clone();
            c1_bad[257] = (c1_bad[257] + 1) % n_rows_total as i32;
            assert_eq!(ple.prefetch_lookahead(&c1), 0);
            assert_eq!(
                unsafe {
                    super::fg_selftest_ple_gather(
                        ty,
                        ne0,
                        n_rows_total,
                        weight_buf.as_ptr().cast(),
                        c1_bad.as_ptr(),
                        c1_bad.len() as i64,
                        8,
                        Some(PleIo::callback()),
                        ud,
                    )
                },
                0,
                "{label}: diverged lookahead fallback mismatch"
            );

            // Mode On single-chunk packed gather.
            ple.set_packed_mode(PlePackedMode::On);
            assert_eq!(
                unsafe {
                    super::fg_selftest_ple_gather(
                        ty,
                        ne0,
                        n_rows_total,
                        weight_buf.as_ptr().cast(),
                        c0.as_ptr(),
                        c0.len() as i64,
                        8,
                        Some(PleIo::callback()),
                        ud,
                    )
                },
                0,
                "{label}: mode On packed gather mismatch"
            );
            ple.release_packed();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "synthetic 16K/32K/64K multi-chunk PLE packed microbenchmark"]
    fn ple_packed_multichunk_iq4nl_bench() {
        use crate::ple_io::{PleIo, PlePackFormat, PlePackedMode};
        use std::io::Write;
        use std::path::{Path, PathBuf};
        use std::time::{Duration, Instant};

        const TY_IQ4_NL: i32 = 20;
        const NE0: i64 = 128;
        const PLE_HEADS: usize = 16;
        const CHUNK_TOKS: usize = 4096;
        const ROWS_PER_CHUNK: usize = CHUNK_TOKS * PLE_HEADS;
        const N_ROWS_TOTAL: u64 = 1_500_000;

        let base_dir = if Path::new("/var/tmp").is_dir() {
            PathBuf::from("/var/tmp")
        } else {
            std::env::temp_dir()
        };
        let dir = base_dir.join(format!("oxe-ple-bench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("iq4nl_ple.bin");
        let row_bytes = unsafe { super::fg_row_size(TY_IQ4_NL, NE0) };
        assert_eq!(row_bytes, 72);

        let base_offset = 137u64;
        let mut seed_f32 = vec![0.0f32; 4096 * NE0 as usize];
        let mut rng = 0x1234_abcd_5678_ef01u64;
        for v in &mut seed_f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = ((rng >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
        }
        let mut seed_q = vec![0u8; 4096 * row_bytes];
        assert_eq!(
            unsafe {
                super::fg_quantize_test_rows(
                    TY_IQ4_NL,
                    seed_f32.as_ptr(),
                    seed_q.as_mut_ptr().cast(),
                    4096,
                    NE0,
                )
            },
            0
        );
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&vec![0u8; base_offset as usize]).unwrap();
            let mut rem = N_ROWS_TOTAL as usize;
            while rem > 0 {
                let take = rem.min(4096);
                f.write_all(&seed_q[..take * row_bytes]).unwrap();
                rem -= take;
            }
            f.sync_all().unwrap();
        }
        let file_len = base_offset + N_ROWS_TOTAL * row_bytes as u64;

        let make_rows = |chunk_idx: usize, salt: u64| -> Vec<i32> {
            let mut out = Vec::with_capacity(ROWS_PER_CHUNK);
            let mut s = 0x517c_c1b7_2722_0a95u64 ^ salt ^ ((chunk_idx as u64) << 20);
            for i in 0..ROWS_PER_CHUNK {
                if i % 5 == 0 {
                    out.push(((i / 5) % 256 + chunk_idx * 17) as i32 % N_ROWS_TOTAL as i32);
                } else {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    out.push(((s >> 33) % N_ROWS_TOTAL) as i32);
                }
            }
            out
        };

        let run_case = |n_chunks: usize,
                        warm: bool,
                        mode: PlePackedMode,
                        compute_ms: u64,
                        salt: u64|
         -> (f64, Vec<Vec<f32>>, crate::ple_io::PleStats) {
            let ple = PleIo::open(
                &path,
                base_offset,
                file_len,
                row_bytes,
                N_ROWS_TOTAL,
                64 << 20,
            )
            .expect("PleIo::open O_DIRECT/io_uring");
            ple.set_pack_format(PlePackFormat {
                ggml_ty: TY_IQ4_NL,
                ne0: NE0,
                dequant_fn: super::fg_ple_dequant_rows,
            });
            ple.set_packed_mode(mode);
            let chunks: Vec<Vec<i32>> = (0..n_chunks).map(|c| make_rows(c, salt)).collect();
            let mut dst = vec![0.0f32; ROWS_PER_CHUNK * NE0 as usize];
            let mut saved = Vec::with_capacity(n_chunks);
            if warm {
                let prev_mode = ple.packed_mode();
                ple.set_packed_mode(PlePackedMode::Off);
                for ch in &chunks {
                    assert_eq!(ple.launch(ch), 0);
                    let mut rp: *const u8 = std::ptr::null();
                    assert_eq!(unsafe { ple.wait_ready(ch.len(), &mut rp) }, 0);
                }
                ple.set_packed_mode(prev_mode);
            }
            let l0 = Duration::from_micros(compute_ms * 1000 / 40);
            let l_rest = Duration::from_micros(compute_ms * 1000 - l0.as_micros() as u64);
            let mut gather_ms = 0.0f64;
            for ci in 0..n_chunks {
                if mode != PlePackedMode::Off && ci + 1 < n_chunks {
                    assert_eq!(ple.arm_lookahead(&chunks[ci + 1]), 0);
                }
                assert_eq!(ple.launch(&chunks[ci]), 0);
                if compute_ms > 0 {
                    std::thread::sleep(l0);
                }
                let tg = Instant::now();
                let mut pp: *const f32 = std::ptr::null();
                let prc = if mode != PlePackedMode::Off {
                    unsafe { ple.wait_packed(chunks[ci].len(), &mut pp) }
                } else {
                    1
                };
                if prc == 0 && !pp.is_null() {
                    let src = unsafe { std::slice::from_raw_parts(pp, dst.len()) };
                    dst.copy_from_slice(src);
                } else {
                    let mut rp: *const u8 = std::ptr::null();
                    assert_eq!(unsafe { ple.wait_ready(chunks[ci].len(), &mut rp) }, 0);
                    assert_eq!(
                        unsafe {
                            super::fg_ple_dequant_rows(
                                TY_IQ4_NL,
                                NE0,
                                rp,
                                dst.as_mut_ptr(),
                                chunks[ci].len() as i64,
                            )
                        },
                        0
                    );
                }
                gather_ms += tg.elapsed().as_secs_f64() * 1e3;
                saved.push(dst.clone());
                if compute_ms > 0 {
                    std::thread::sleep(l_rest);
                }
            }
            let st = ple.stats();
            ple.release_packed();
            (gather_ms, saved, st)
        };

        for (i, &n_chunks) in [4usize, 8, 16].iter().enumerate() {
            let prompt_k = n_chunks * 4;
            for &warm in &[false, true] {
                for &compute_ms in &[80u64, 400u64] {
                    if compute_ms == 400 && n_chunks == 16 && warm {
                        continue;
                    }
                    let salt = (i as u64 + 1) * 0x1000_0001
                        + if warm { 0x999 } else { 0x111 }
                        + (compute_ms << 32);
                    let (before_ms, ref_outs, sb) =
                        run_case(n_chunks, warm, PlePackedMode::Off, compute_ms, salt);
                    let (after_ms, got_outs, sa) =
                        run_case(n_chunks, warm, PlePackedMode::Auto, compute_ms, salt);
                    let (after_all_ms, got_all, sa_on) =
                        run_case(n_chunks, warm, PlePackedMode::On, compute_ms, salt);
                    for ci in 0..n_chunks {
                        let r: &[u8] = unsafe {
                            std::slice::from_raw_parts(
                                ref_outs[ci].as_ptr().cast(),
                                ref_outs[ci].len() * 4,
                            )
                        };
                        let g: &[u8] = unsafe {
                            std::slice::from_raw_parts(
                                got_outs[ci].as_ptr().cast(),
                                got_outs[ci].len() * 4,
                            )
                        };
                        let ga: &[u8] = unsafe {
                            std::slice::from_raw_parts(
                                got_all[ci].as_ptr().cast(),
                                got_all[ci].len() * 4,
                            )
                        };
                        assert_eq!(
                            r, g,
                            "{prompt_k}K warm={warm} cmp={compute_ms}ms chunk={ci} auto 0-ULP mismatch"
                        );
                        assert_eq!(
                            r, ga,
                            "{prompt_k}K warm={warm} cmp={compute_ms}ms chunk={ci} on 0-ULP mismatch"
                        );
                    }
                    eprintln!(
                        "BENCH {prompt_k}K warm={warm} chunk_compute={compute_ms}ms: before(off)={before_ms:.2}ms ({:.2}ms/ch, wake={}) | after(auto)={after_ms:.2}ms ({:.2}ms/ch, la_hits={}, packed={}) | after(on)={after_all_ms:.2}ms ({:.2}ms/ch, la_hits={}, packed={})",
                        before_ms / n_chunks as f64,
                        sb.worker_wakeups,
                        after_ms / n_chunks as f64,
                        sa.lookahead_hits,
                        sa.packed_batches,
                        after_all_ms / n_chunks as f64,
                        sa_on.lookahead_hits,
                        sa_on.packed_batches,
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn fuse_barrier_hierarchical_stress_selftest() {
        assert!(super::selftest_fuse_barrier());
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    fn attn_prefetch_full_logit_parity() {
        check_attn_prefetch_parity(4, true);
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    fn attn_prefetch_folded_prediction_with_unfused_attention() {
        // Exercise the standalone hint node and hierarchical barrier across layers.
        check_attn_prefetch_parity(5, false);
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    fn check_attn_prefetch_parity(nth: i32, folded: bool) {
        unsafe extern "C" {
            fn fg_selftest_attn_prefetch(
                nth: i32,
                folded: i32,
                rows: *mut f32,
                capacity: usize,
            ) -> i32;
        }
        let vocab = crate::model::N_VOCAB;
        let mut rows = vec![f32::NAN; 9 * vocab];
        // SAFETY: three modes, each writing three full vocabulary rows.
        assert_eq!(
            unsafe { fg_selftest_attn_prefetch(nth, folded.into(), rows.as_mut_ptr(), rows.len()) },
            0
        );
        let winner = |row: &[f32]| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        for (i, row) in rows.chunks_exact(vocab).enumerate() {
            let baseline = &rows[i % 3 * vocab..(i % 3 + 1) * vocab];
            assert!(row.iter().all(|v| v.is_finite()));
            assert_eq!(winner(row), winner(baseline));
            assert!(
                row.iter()
                    .zip(baseline)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {i}"
            );
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[cfg(target_arch = "aarch64")]
    fn multi_chat_full_logit_parity() {
        use sha2::{Digest, Sha256};
        let vocab = crate::model::N_VOCAB;
        let mut solo = vec![f32::NAN; 20 * vocab];
        let mut packed = solo.clone();
        // SAFETY: the fixture writes 1 + 2 + 4 + 4 + 8 + 1 full vocabulary rows to each buffer.
        assert_eq!(
            unsafe {
                super::fg_selftest_multi(4, solo.as_mut_ptr(), packed.as_mut_ptr(), solo.len())
            },
            0
        );
        let signature = |row: &[f32]| {
            let mut hash = Sha256::new();
            let mut best = 0;
            for (i, &v) in row.iter().enumerate() {
                assert!(v.is_finite());
                if v > row[best] {
                    best = i;
                }
                hash.update(v.to_le_bytes());
            }
            (best, hash.finalize())
        };
        for (i, (a, b)) in solo
            .chunks_exact(vocab)
            .zip(packed.chunks_exact(vocab))
            .enumerate()
        {
            assert_eq!(signature(a), signature(b), "row {i}");
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn layer_major_parity() {
        unsafe extern "C" {
            fn fg_selftest_layer_major_parity(nth: i32) -> i32;
        }
        for nth in [1, 6] {
            // SAFETY: the fixture owns all buffers and checks the thread count.
            assert_eq!(unsafe { fg_selftest_layer_major_parity(nth) }, 0);
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn dual_microbatch_parity_1t_and_8t() {
        assert_eq!(
            unsafe { super::fg_selftest_dual_microbatch(1) },
            0,
            "dual-microbatch parity failed at nth=1"
        );
        assert_eq!(
            unsafe { super::fg_selftest_dual_microbatch(8) },
            0,
            "dual-microbatch parity failed at nth=8"
        );
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn compact_idx_and_scratch_release_1t_and_8t() {
        assert_eq!(
            unsafe { super::fg_selftest_compact_idx(1) },
            0,
            "compact indexer + scratch release selftest failed at nth=1"
        );
        assert_eq!(
            unsafe { super::fg_selftest_compact_idx(8) },
            0,
            "compact indexer + scratch release selftest failed at nth=8"
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn hc_norm_inject_selftest() {
        super::ensure_repack_ops();
        assert_eq!(
            unsafe { super::fg_selftest_hc_norm_inject(1) },
            0,
            "hc_norm_inject parity failed at nth=1"
        );
        assert_eq!(
            unsafe { super::fg_selftest_hc_norm_inject(8) },
            0,
            "hc_norm_inject parity failed at nth=8"
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn router_6x8_exact_fp32_parity_and_bench() {
        let mut out1 = [0.0f64; 4];
        assert_eq!(
            unsafe { super::fg_selftest_router_6x8(1, out1.as_mut_ptr()) },
            0,
            "6x8 router parity failed at nth=1"
        );
        let mut out8 = [0.0f64; 4];
        assert_eq!(
            unsafe { super::fg_selftest_router_6x8(8, out8.as_mut_ptr()) },
            0,
            "6x8 router parity failed at nth=8"
        );
        let speedup = if out8[1] > 0.0 {
            out8[0] / out8[1]
        } else {
            0.0
        };
        eprintln!(
            "[wave5a router 1024x2048x256 nth=8] before(4x4)={:.3}ms after(6x8)={:.3}ms speedup={:.2}x max_abs={:.3e} top8_flips={}",
            out8[0], out8[1], speedup, out8[2], out8[3] as i64
        );
        assert!(out8[2] < 1e-5, "6x8 router max_abs too high: {}", out8[2]);
        assert_eq!(out8[3] as i64, 0, "6x8 router must have 0 top-8 flips");
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fuse_ffn_router_selftest() {
        for nth in [1, 6, 8, 12] {
            let (hc, ffn, hcpost) = super::selftest_fuse(nth);
            assert!(hc, "selftest_fuse_hc failed at nth={nth}");
            assert!(ffn, "selftest_fuse_ffn failed at nth={nth}");
            assert!(hcpost, "selftest_fuse_hcpost failed at nth={nth}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    unsafe extern "C" {
        fn fg_test_linear_head(nth: i32, bench: bool, q4: bool) -> i32;
        fn fg_test_gdn_partition() -> i32;
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn linear_head_bitwise() {
        super::ensure_repack_ops();
        for nth in [1, 4] {
            for q4 in [false, true] {
                // SAFETY: the native self-test owns all its buffers.
                assert_eq!(
                    unsafe { fg_test_linear_head(nth, false, q4) },
                    0,
                    "nth={nth} q4={q4}"
                );
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "native Q6_K head benchmark, allocates about 430 MiB"]
    fn linear_head_bench() {
        super::ensure_repack_ops();
        // SAFETY: the native self-test owns all its buffers.
        assert_eq!(unsafe { fg_test_linear_head(4, true, false) }, 0);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn gdn_static_partition_bitwise() {
        // SAFETY: no arguments or retained pointers.
        assert_eq!(unsafe { fg_test_gdn_partition() }, 0);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fuse_gdn_and_attn_selftest() {
        for nth in [1, 6, 8, 12] {
            assert!(
                super::selftest_fuse_gdn(nth),
                "selftest_fuse_gdn failed at nth={nth}"
            );
            assert!(
                super::selftest_fuse_attn(nth),
                "selftest_fuse_attn failed at nth={nth}"
            );
        }
    }

    /// The real Flash shards (headers only; skipped when absent) pass the parser limits and
    /// every tensor lies inside its shard file.
    #[test]
    fn real_flash_shards_pass_the_range_check() {
        let dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".local/share/ai-stack/models/llm/Qwen3.8-Flash-Next/UD-IQ3_XXS");
        if !dir.is_dir() {
            eprintln!("skip: no Flash shards");
            return;
        }
        let s = crate::model::Shards::open(&dir).unwrap();
        for t in &s.tensors {
            let len = s.files[t.shard].file_bytes as usize;
            tensor_in_mapping(t.off, t.bytes, len).unwrap_or_else(|e| panic!("{}: {e}", t.name));
            assert!(t.shape.len() <= 4);
        }
    }

    #[test]
    fn kv_slab_segmented_256_roundtrip_bit_identical() {
        use super::{kv_slab_load, kv_slab_save, KvTensorKind};
        // Exact Qwen4-35B-A3B compact layout: 10 attention layers of (k_l Q8_0=544B, v_l Q4_0=288B, pk_l F16=256B/4tok).
        let n_ctx = 768usize;
        let n_attn = 10usize;
        let k_rb = 544usize;
        let v_rb = 288usize;
        let pk_rb = 256usize;
        let n_pk = n_ctx / 4 + 1;

        let mut tensors = Vec::with_capacity(n_attn * 3);
        let mut off = 64usize; // non-zero recurrent prefix offset
        for _ in 0..n_attn {
            tensors.push(KvTensorKind::PerPos {
                off,
                row_bytes: k_rb,
            });
            off += n_ctx * k_rb;
            tensors.push(KvTensorKind::PerPos {
                off,
                row_bytes: v_rb,
            });
            off += n_ctx * v_rb;
            tensors.push(KvTensorKind::Pooled4 {
                off,
                pool_row_bytes: pk_rb,
            });
            off += n_pk * pk_rb;
        }
        let row_bytes: usize = tensors.iter().map(|t| t.row_bytes_per_pos()).sum();
        assert_eq!(row_bytes, n_attn * (k_rb + v_rb + pk_rb / 4));

        // Populate source slab deterministically for pos = 603 (2 full 256-blocks + 91-row partial, 603 % 4 == 3).
        let mut src = vec![0u8; off];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u8 = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 56) as u8
        };
        let pos = 603usize;
        for &t in &tensors {
            match t {
                KvTensorKind::PerPos { off, row_bytes } => {
                    for b in &mut src[off..off + pos * row_bytes] {
                        *b = next_u8();
                    }
                }
                KvTensorKind::Pooled4 {
                    off,
                    pool_row_bytes,
                } => {
                    for b in &mut src[off..off + (pos / 4) * pool_row_bytes] {
                        *b = next_u8();
                    }
                }
            }
        }

        // Save 256-token blocks [0..256), [256..512) and partial [512..603).
        let mut blk0 = Vec::new();
        let mut blk1 = Vec::new();
        let mut part = Vec::new();
        kv_slab_save(&src, n_ctx, &tensors, 0, 256, &mut blk0).unwrap();
        kv_slab_save(&src, n_ctx, &tensors, 256, 512, &mut blk1).unwrap();
        kv_slab_save(&src, n_ctx, &tensors, 512, pos, &mut part).unwrap();
        assert_eq!(blk0.len(), 256 * row_bytes);
        assert_eq!(blk1.len(), 256 * row_bytes);
        assert_eq!(part.len(), (pos - 512) * row_bytes);

        // Mutating future rows >= pos (including completing pool group pos/4!) must NOT change [512..pos) bytes!
        for &t in &tensors {
            match t {
                KvTensorKind::PerPos { off, row_bytes } => {
                    src[off + pos * row_bytes..off + (pos + 4) * row_bytes].fill(0xFE);
                }
                KvTensorKind::Pooled4 {
                    off,
                    pool_row_bytes,
                } => {
                    src[off + (pos / 4) * pool_row_bytes..off + (pos / 4 + 1) * pool_row_bytes]
                        .fill(0xCD);
                }
            }
        }
        let mut part_after_future_write = Vec::new();
        kv_slab_save(
            &src,
            n_ctx,
            &tensors,
            512,
            pos,
            &mut part_after_future_write,
        )
        .unwrap();
        assert_eq!(part, part_after_future_write);

        // Restore into a dirty destination slab and verify 100% bit-identical KV & pooled keys up to `pos`.
        let mut dst = vec![0x55u8; off];
        kv_slab_load(&mut dst, n_ctx, &tensors, 0, 256, &mut &blk0[..]).unwrap();
        kv_slab_load(&mut dst, n_ctx, &tensors, 256, 512, &mut &blk1[..]).unwrap();
        kv_slab_load(&mut dst, n_ctx, &tensors, 512, pos, &mut &part[..]).unwrap();
        for &t in &tensors {
            match t {
                KvTensorKind::PerPos { off, row_bytes } => {
                    assert_eq!(
                        &dst[off..off + pos * row_bytes],
                        &src[off..off + pos * row_bytes],
                        "PerPos tensor mismatch after segmented 256-token load"
                    );
                }
                KvTensorKind::Pooled4 {
                    off,
                    pool_row_bytes,
                } => {
                    assert_eq!(
                        &dst[off..off + (pos / 4) * pool_row_bytes],
                        &src[off..off + (pos / 4) * pool_row_bytes],
                        "Pooled4 pk_l tensor mismatch after segmented 256-token load"
                    );
                }
            }
        }

        // Out-of-bounds ranges must return an error cleanly.
        assert!(kv_slab_save(&src, n_ctx, &tensors, 256, 128, &mut Vec::new()).is_err());
        assert!(kv_slab_save(&src, n_ctx, &tensors, 0, n_ctx + 1, &mut Vec::new()).is_err());
        assert!(kv_slab_load(&mut dst, n_ctx, &tensors, 0, n_ctx + 1, &mut &[][..]).is_err());
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn ex_pool_executor_bitwise_parity_and_affinity_preservation() {
        let allowed = sched::allowed_cpus().max(1);
        #[cfg(target_os = "linux")]
        let before_mask = sched::thread_affinity(0).ok();

        // Test 1-thread inline, 2-thread, 4-thread, and full-machine pinned sched::Pool ex_run,
        // plus oversubscribed fallback (`allowed + 2`, which must cleanly fall back to OpenMP without deadlock).
        let mut widths = vec![1usize, 2usize.min(allowed), 4usize.min(allowed), allowed];
        // Include partial final L2 rotations, not just a full machine.
        widths.extend([8, 10, 11, 12].into_iter().filter(|&n| n <= allowed));
        widths.sort_unstable();
        widths.dedup();
        for nth in widths {
            assert!(
                super::selftest_exec_pool(nth),
                "pinned sched::Pool ex_run bitwise parity failed at nth={nth}"
            );
            assert!(
                super::selftest_exec(nth),
                "OpenMP fallback ex_run bitwise parity failed at nth={nth}"
            );
        }
        // Oversubscribed request must fall back cleanly instead of spin-livelocking.
        assert!(
            super::selftest_exec_pool(allowed + 2),
            "oversubscribed ex_run fallback failed at nth={}",
            allowed + 2
        );

        #[cfg(target_os = "linux")]
        if let (Some(before), Ok(after)) = (before_mask, sched::thread_affinity(0)) {
            let mut same = true;
            for cpu in 0..libc::CPU_SETSIZE as usize {
                let b = unsafe { libc::CPU_ISSET(cpu, &before) };
                let a = unsafe { libc::CPU_ISSET(cpu, &after) };
                if b != a {
                    same = false;
                    break;
                }
            }
            assert!(
                same,
                "caller CPU affinity mask must be identically preserved after ExPoolCache run & drop"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn selftest_qsa_skip_iq_short_ctx_boundary_tree_rewind() {
        assert_eq!(
            unsafe { super::fg_selftest_qsa_skip_iq(1) },
            0,
            "fg_selftest_qsa_skip_iq(1) failed"
        );
        assert_eq!(
            unsafe { super::fg_selftest_qsa_skip_iq(4) },
            0,
            "fg_selftest_qsa_skip_iq(4) failed"
        );
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn selftest_verify_hmx_eligibility_vmode1() {
        assert_eq!(
            unsafe { super::fg_selftest_verify_hmx_eligibility(1) },
            0,
            "fg_selftest_verify_hmx_eligibility(1) failed"
        );
        assert_eq!(
            unsafe { super::fg_selftest_verify_hmx_eligibility(4) },
            0,
            "fg_selftest_verify_hmx_eligibility(4) failed"
        );
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn v0517_qwen4_0ulp_parity() {
        for nth in [1, 4, 8] {
            assert_eq!(
                unsafe { super::fg_selftest_v0517_parity(nth) },
                0,
                "fg_selftest_v0517_parity({nth}) failed"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn v0518_qsa_position_bucket_0ulp_parity() {
        for nth in [1, 4, 8] {
            assert_eq!(
                unsafe { super::fg_selftest_v0518_qsa_0ulp(nth) },
                0,
                "fg_selftest_v0518_qsa_0ulp({nth}) failed"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn v0517_pf_expert_lut4_vl_16lane_0ulp_parity() {
        use crate::ffi::{pf_expert_lut4_vl, pf_expert_lut4_vl_gate_up, pf_lut4_transcode_rows, W};
        use std::ffi::c_int;
        let mut seed = 0x0517_A416_9911u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let cases: [(c_int, W, &str); 3] = [
            (0, W::Iq4Xs, "IQ4_XS"),
            (1, W::Iq3S, "IQ3_S"),
            (2, W::Iq3Xxs, "IQ3_XXS"),
        ];
        // Test nb = 8 (K=2048 hoisted), nb = 16 (K=4096 hoisted boundary), nb = 20 (K=5120 fallback).
        for &(k, rows) in &[
            (2048usize, 16usize),
            (4096usize, 8usize),
            (5120usize, 8usize),
        ] {
            let nb = k / 256;
            let max_nl = 16usize;
            let act_rb = nb * 292;
            let mut acts = vec![0u8; max_nl * act_rb];
            let mut x_f32 = vec![0f32; k];
            for t in 0..max_nl {
                for v in &mut x_f32 {
                    *v = ((next_u64() >> 40) as f32 / 16777216.0) * 2.0 - 1.0;
                }
                kernels_sys::quantize_act(
                    kernels_sys::ActType::Q8K,
                    &x_f32,
                    &mut acts[t * act_rb..(t + 1) * act_rb],
                );
            }

            for (kind, w, label) in cases {
                let raw_rb = w.row_bytes(k);
                let raw_blk = raw_rb / nb;
                let mut make_lut4 = || {
                    let mut raw = vec![0u8; rows * raw_rb];
                    for r in 0..rows {
                        for b in 0..nb {
                            let blk =
                                &mut raw[r * raw_rb + b * raw_blk..r * raw_rb + (b + 1) * raw_blk];
                            let d_bits: u16 = 0x2200 + ((next_u64() & 0x3ff) as u16);
                            blk[0] = (d_bits & 0xff) as u8;
                            blk[1] = (d_bits >> 8) as u8;
                            for byte in &mut blk[2..] {
                                *byte = (next_u64() & 0xff) as u8;
                            }
                        }
                    }
                    let mut lut4 = vec![0u8; rows * nb * 140];
                    let rc = unsafe {
                        pf_lut4_transcode_rows(
                            kind,
                            k as i64,
                            rows as i64,
                            raw.as_ptr(),
                            lut4.as_mut_ptr(),
                        )
                    };
                    assert_eq!(rc, 0, "{label}: pf_lut4_transcode_rows failed");
                    lut4
                };
                let lut4_g = make_lut4();
                let lut4_u = make_lut4();

                // 1-lane reference for every lane 0..16.
                let mut ref_g = vec![0f32; max_nl * rows];
                let mut ref_u = vec![0f32; max_nl * rows];
                for t in 0..max_nl {
                    let vy = [acts[t * act_rb..].as_ptr()];
                    let sg = [ref_g[t * rows..].as_mut_ptr()];
                    let su = [ref_u[t * rows..].as_mut_ptr()];
                    unsafe {
                        pf_expert_lut4_vl(
                            kind,
                            k as i64,
                            lut4_g.as_ptr(),
                            rows as i64,
                            vy.as_ptr(),
                            sg.as_ptr(),
                            1,
                        );
                        pf_expert_lut4_vl(
                            kind,
                            k as i64,
                            lut4_u.as_ptr(),
                            rows as i64,
                            vy.as_ptr(),
                            su.as_ptr(),
                            1,
                        );
                    }
                }

                for nl in [1usize, 2, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] {
                    let mut got_g = vec![f32::NAN; nl * rows];
                    let mut got_u = vec![f32::NAN; nl * rows];
                    let vy: Vec<*const u8> = (0..nl).map(|t| acts[t * act_rb..].as_ptr()).collect();
                    let sg: Vec<*mut f32> = (0..nl)
                        .map(|t| unsafe { got_g.as_mut_ptr().add(t * rows) })
                        .collect();
                    let su: Vec<*mut f32> = (0..nl)
                        .map(|t| unsafe { got_u.as_mut_ptr().add(t * rows) })
                        .collect();

                    unsafe {
                        pf_expert_lut4_vl(
                            kind,
                            k as i64,
                            lut4_g.as_ptr(),
                            rows as i64,
                            vy.as_ptr(),
                            sg.as_ptr(),
                            nl as c_int,
                        );
                    }
                    for i in 0..nl * rows {
                        assert_eq!(
                            got_g[i].to_bits(),
                            ref_g[i].to_bits(),
                            "{label} k={k} nl={nl} pf_expert_lut4_vl 0-ULP mismatch at idx={i}"
                        );
                    }

                    got_g.fill(f32::NAN);
                    got_u.fill(f32::NAN);
                    unsafe {
                        pf_expert_lut4_vl_gate_up(
                            kind,
                            k as i64,
                            lut4_g.as_ptr(),
                            lut4_u.as_ptr(),
                            rows as i64,
                            vy.as_ptr(),
                            sg.as_ptr(),
                            su.as_ptr(),
                            nl as c_int,
                        );
                    }
                    for i in 0..nl * rows {
                        assert_eq!(
                            got_g[i].to_bits(),
                            ref_g[i].to_bits(),
                            "{label} k={k} nl={nl} gate_up gate 0-ULP mismatch at idx={i}"
                        );
                        assert_eq!(
                            got_u[i].to_bits(),
                            ref_u[i].to_bits(),
                            "{label} k={k} nl={nl} gate_up up 0-ULP mismatch at idx={i}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
#[test]
fn latin_head_graph_bitwise() {
    unsafe extern "C" {
        fn fg_selftest_latin_head() -> i32;
    }
    ensure_repack_ops();
    // SAFETY: model-free test creates and frees its own graphs.
    assert_eq!(unsafe { fg_selftest_latin_head() }, 0);
}

#[test]
fn latin_head_replay_interleaved() {
    use std::os::unix::fs::FileExt;
    use tokenizer::latin::classify;
    for keep in [2, 3] {
        let classes: Vec<_> = (0..260)
            .map(|i| {
                let piece = if i % 4 < keep {
                    ["æøåÆØÅ", "<0xFF>", "return;", "中文", "äö", "π", "🙂"][i % 7]
                } else {
                    ["北京", "العربية"][i % 2]
                };
                classify(piece.as_bytes(), piece == "中文")
            })
            .collect();
        let map = Arc::new(CompactVocab::new(&classes).unwrap());
        assert_eq!(map.ids().len(), 65 * keep);
        let file = tempfile::tempfile().unwrap();
        let raw: Vec<_> = (0..260 * 16)
            .map(|i| ((i * 31 % 277) as f32 - 99.) / 1024.)
            .collect();
        let bytes: Vec<_> = raw.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.write_all_at(&bytes, 17).unwrap();
        let rows = map.ids().len().next_multiple_of(8);
        let read = DenseRead {
            shard: 0,
            offset: 17,
            dst: 0..rows * 64,
            compact: Some((map.clone(), 64)),
        };
        let mut data = vec![255; rows * 64];
        read.replay(&mut data, &file).unwrap();
        assert!(data[map.ids().len() * 64..].iter().all(|&b| b == 0));
        let project = |b: &[u8]| {
            b.as_chunks::<64>()
                .0
                .iter()
                .map(|r| {
                    r.as_chunks::<4>()
                        .0
                        .iter()
                        .enumerate()
                        .map(|(j, v)| f32::from_le_bytes(*v) * j as f32)
                        .sum::<f32>()
                })
                .collect::<Vec<_>>()
        };
        let mut scores = project(&data);
        map.scatter(&mut scores, 260);
        for (i, full) in project(&bytes).into_iter().enumerate() {
            let expected = if i % 4 < keep {
                full
            } else {
                f32::NEG_INFINITY
            };
            assert_eq!(scores[i].to_bits(), expected.to_bits());
        }
    }
}

#[cfg(test)]
#[test]
fn active_threads_xplus_quiet_split_uses_wide_team_from_four_tokens() {
    if sched::calibrated_x_plus() {
        assert_eq!(active_threads(1, 6, 7), 6);
        assert_eq!(active_threads(3, 6, 7), 6);
        assert_eq!(active_threads(4, 6, 7), 7);
        assert_eq!(active_threads(24, 6, 7), 7);
        assert_eq!(active_threads(24, 8, 10), 8);
        assert_eq!(active_threads(64, 8, 10), 10);
    } else if sched::is_snapdragon() {
        assert_eq!(active_threads(4, 6, 7), 6);
        assert_eq!(active_threads(64, 6, 7), 7);
    } else {
        assert_eq!(active_threads(2, 6, 7), 6);
        assert_eq!(active_threads(3, 6, 7), 7);
    }
}
