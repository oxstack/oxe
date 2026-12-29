// flash_graph: C API of the qwen4exp ggml graph port (see flash_graph.cpp).
#pragma once

#include <stddef.h>
#include <stdbool.h>
struct OxePlane;
struct OxeHit;
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;
typedef struct fg_model fg_model;
typedef struct fg_ctx fg_ctx;

// a memory region weights live in (dense arena, a mapped shard)
typedef struct fg_region {
    void * base;
    size_t size;
} fg_region;

typedef struct fg_tensor_ref {
    const char * name;
    int32_t type;    // ggml_type
    int64_t ne[4];   // file shape
    void * data;
    int32_t region;  // index into the regions, -1 = none
} fg_tensor_ref;

typedef struct fg_ple_params {
    uint64_t mult[3];
    uint32_t head_offsets[16];
    uint32_t head_vocab[16];
    int32_t eos;
    int32_t qwen4_35b;
    const uint32_t * kept_ids;
    size_t kept_count;
} fg_ple_params;

typedef struct fg_dump {
    const char * dir;            // NULL = off; files <dir>/<node name>.bin
    const char * const * names;  // exact, "prefix*" or "*suffix"
    int n_names;
} fg_dump;

// The engine's expert path (streaming cache). With a callback set, the three mul_mat_id of the
// routed experts become custom nodes, in production's order and with production's names:
//   ffn_moe_fetch-<il> (1 thread: look up / queue the selected experts, quantise x)
//   ffn_moe_up-<il>, ffn_moe_gate-<il> [FF, n_used, n_tokens] = W x per selected expert
//   ffn_moe_swiglu-<il> (production ggml_swiglu_split, unchanged)
//   ffn_moe_down-<il> [n_embd, n_used, n_tokens] = W_down act
// Every node, the fetch node included, is called on every graph thread (ith of nth): ggml-cpu ignores a
// custom op's n_tasks at compute time, so the fetch callback must act on ith == 0 only.
// FG_EXP_BATCH: one node for a large ubatch (n_tokens >= fg_options.batch_min_tokens): src = x,
// dst = [n_embd, n_used, n_tokens] down outputs; the callback does fetch/gate/up/swiglu/down itself.
// FG_EXP_CAP: a query at graph build, not a node: the callback writes into dst[0] how many tokens the per-token op
// may take (tokens x n_used experts must fit in the smallest pool with room to spare); wider ubatches use the
// batched op (same bits). F38: a 16-token chunk needs 160 distinct slots under one stamp.
enum { FG_EXP_FETCH = 0, FG_EXP_GATE = 1, FG_EXP_UP = 2, FG_EXP_DOWN = 3, FG_EXP_BATCH = 4, FG_EXP_CAP = 5, FG_EXP_BATCH_LAUNCH = 6, FG_EXP_BATCH_WAIT = 7, FG_EXP_VERIFY_LAUNCH = 11, FG_EXP_VERIFY_WAIT = 12 };
typedef struct fg_expert_call {
    int kind, il, ith, nth;
    int n_tokens;
    const int32_t * ids;  // selected experts [n_used, n_tokens]
    size_t ids_nb1;       // bytes between tokens
    const float * src;    // x [n_embd, 1, n_tokens] (fetch/gate/up) or act [FF, n_used, n_tokens] (down)
    size_t src_nb1, src_nb2;
    float * dst;          // [rows, n_used, n_tokens]
    size_t dst_nb1, dst_nb2;
    const float * router; // optional normalized [n_used, n_tokens], unified FETCH/BATCH only
} fg_expert_call;
typedef void (*fg_expert_fn)(const fg_expert_call * call, void * userdata);

fg_model * fg_model_new(const fg_tensor_ref * refs, int n, const fg_region * regions, int n_regions, const fg_ple_params * ple);
void fg_model_free(fg_model * m);

// Optional 100% bit-exact NVMe-paged QSA KV cache callback table (v0.5.16).
// When attached via `fg_ctx_new_kv_paged`, QSA layers keep only Indexer-K (`pk_l`) in RAM
// while writing/gathering quantized K (`Q8_0`/`F16`) and V (`Q4_0`/`Q8_0`/`F16`) rows through
// the Rust `QsaKvPager` (zero overhead and zero behavior change when NULL).
typedef struct fg_kv_pager_ops {
    int (*write_rows)(
        int qsa_layer,
        const uint32_t * positions,
        const uint8_t * k_data,
        const uint8_t * v_data,
        size_t n_rows,
        void * userdata);
    int (*gather_rows)(
        int qsa_layer,
        const uint32_t * positions,
        size_t n_rows,
        uint8_t * k_out,
        uint8_t * v_out,
        void * userdata);
    int (*read_range)(
        int qsa_layer,
        uint32_t start_pos,
        size_t n_rows,
        uint8_t * k_out,
        uint8_t * v_out,
        void * userdata);
    int (*copy_row)(
        int qsa_layer,
        uint32_t src_pos,
        uint32_t dst_pos,
        void * userdata);
    int (*truncate_to)(
        uint32_t new_pos,
        void * userdata);
    void * userdata;
} fg_kv_pager_ops;

fg_ctx * fg_ctx_new(fg_model * m, uint32_t n_ctx);
fg_ctx * fg_ctx_new_kv(fg_model * m, uint32_t n_ctx, int kv_v_q4);
fg_ctx * fg_ctx_new_kv_paged(fg_model * m, uint32_t n_ctx, int kv_v_q4, const fg_kv_pager_ops * pager_ops);
int fg_model_is_qwen4(const fg_model * m);
int fg_ctx_is_kv_paged(const fg_ctx * c);
size_t fg_ctx_indexer_k_bytes(const fg_ctx * c);
void fg_ctx_free(fg_ctx * c);
void fg_ctx_clear(fg_ctx * c);
size_t fg_ctx_release_prefill_scratch(fg_ctx * c);
size_t fg_ctx_state_bytes(const fg_ctx * c);
void fg_ctx_before_kv_write(fg_ctx * c, size_t first_token);
size_t fg_ctx_cohort_credit(const fg_ctx * c);
void fg_ctx_set_expert_fn(fg_ctx * c, fg_expert_fn fn, void * userdata);
void fg_ctx_set_expert_async(fg_ctx * c, int on);
void fg_ctx_set_dual_microbatch(fg_ctx * c, int on);

// Fast-path options (all 0 = the M1 exact graph, production-identical).
#define FG_FUSE_HC 1     // P1 hc-mix (norm, down, silu, up, inject)
#define FG_FUSE_ROUTER 2 // P5 router (logits, softmax, top-k, weights)
#define FG_FUSE_COMB 4   // P6 shared expert + routed-expert combine + final add
#define FG_FUSE_HCPOST 8 // P2 hc-combine (sigmoid, scale 2, hc_post)
#define FG_FUSE_GDN 16   // P3 + P4 GDN pre/post (projections, gates, conv, norms; gated norm, ssm_out; state writes)
#define FG_FUSE_ATTN 32  // P7 attention pre (Q/K/V, q/k norms, gate) and post (sigmoid gate * attention, wo)
typedef struct fg_options {
    int fixed_attn;        // attention in fixed 256-cell blocks merged in order (thread-count / batch independent)
    int shexp_first;       // build the shared expert right after the expert fetch (overlaps the SSD reads)
    int batch_min_tokens;  // >0: ubatches of at least this many tokens use the FG_EXP_BATCH node
    int profile;           // compute node by node and accumulate wall time per node kind (slow; diagnostics)
    int rs_view;           // non-fresh one-sequence ubatches read the recurrent states in place (no 1-row get_rows copy)
    int executor;          // S-b: cached one-token graphs run by ggml's op functions under the engine's barrier schedule
    int fuse;              // S-c fused phases, bitmask FG_FUSE_* (each bitwise = the ggml nodes it replaces)
} fg_options;
// profile table "kind<TAB>calls<TAB>ms" lines, sorted by time; returns the bytes needed (incl. NUL)
size_t fg_ctx_profile_text(const fg_ctx * c, char * buf, size_t cap);
void fg_ctx_profile_reset(fg_ctx * c);
// per-stage wall time of fg_decode since the last reset, ms: graph build, gallocr, inputs, compute; [4] = calls
void fg_ctx_timing(fg_ctx * c, double * out5, int reset);
// one-token decodes reuse the previous call's graph + allocation while the shape is unchanged (default on)
void fg_ctx_set_graph_reuse(fg_ctx * c, int on);
// S-b executor: model-free bitwise check vs ggml_graph_compute (0 = pass); stats = graphs scheduled, nodes, barriers
int fg_selftest_exec(int nth);
// Pinned sched::Pool executor callback for ex_run (OXE_EX_POOL=1 default; 0 = OpenMP fallback).
// Returns 0 if executed on the pool; non-zero falls back cleanly to OpenMP.
typedef void (*fg_ex_barrier_fn)(void * bctx);
typedef void (*fg_ex_worker_fn)(int ith, int nth, fg_ex_barrier_fn barrier, void * bctx, void * ud);
typedef int  (*fg_ex_pool_run_fn)(int nth, fg_ex_worker_fn worker, void * ud, void * pool_ud);
void fg_ctx_set_ex_pool_fn(fg_ctx * c, fg_ex_pool_run_fn fn, void * pool_ud);
int  fg_selftest_exec_with_pool(int nth, fg_ex_pool_run_fn fn, void * pool_ud);
// serving cancel: *flag != 0 aborts the running decode between graph nodes -> fg_decode returns -6, positions unchanged,
// the context then returns -7 until fg_ctx_restore_recurrent / fg_ctx_clear. nullptr = off.
void fg_ctx_set_abort(fg_ctx * c, const unsigned char * flag); // a Rust AtomicBool
int fg_selftest_abort(void);
// S-c fused phases, model-free bitwise tests vs the ggml subgraphs (0 = pass)
int fg_selftest_fuse_hc(int nth);
int fg_selftest_fuse_ffn(int nth);
int fg_selftest_fuse_hcpost(int nth);
int fg_selftest_fuse_gdn(int nth);
int fg_selftest_fuse_attn(int nth);
int fg_selftest_fuse_barrier(void);
// chunked-prefill split test: which components differ between one chunk and split chunks (flash_split_test.inc)
int fg_selftest_split(int nth);
// F87: per (type, width) bitwise columns of a w-column mul_mat vs 1-column calls (flash_mmcols_test.inc)
int fg_selftest_mm_cols(int nth, int max_w, int * bitwise_out, double * maxd_out);
// model-free dense matvec bandwidth bench at Flash's shapes (prints one line per call)
void fg_bench_dense(int nth, int copies, int reps);
void fg_ctx_exec_stats(const fg_ctx * c, double * out3);
// FD-1 work/wait trace (executor runs only): on/off, and the text table (see flash_graph.cpp)
void fg_ctx_set_trace(fg_ctx * c, int on);
size_t fg_ctx_trace_text(const fg_ctx * c, char * buf, size_t cap);
void fg_ctx_set_options(fg_ctx * c, const fg_options * o);
// self-test of the fixed-chunk attention (no model): 0 = pass
int fg_selftest_attn(int n_kv, int n_rows);
// production swiglu row kernel: y = silu(g) * u
void fg_vec_swiglu(int n, float * y, const float * g, const float * u);
// copy the whole sequence state (KV, indexer, recurrent, PLE history, tokens) of src (same model, n_ctx)
int fg_ctx_copy_state(fg_ctx * dst, const fg_ctx * src);

// position (tokens in the state) and the recurrent snapshot (GDN conv/ssm + PLE history; KV and
// the indexer cache stay in place). restore: pos <= current position; the state becomes that after
// token pos-1 (the snapshot must have been taken at pos).
void fg_head_rows(fg_ctx * c, int lane, const uint32_t * ids, size_t n);
uint32_t fg_ctx_pos(const fg_ctx * c);
// raw state (fg_ctx_state_bytes bytes) and the token history: save / load a whole sequence state
void fg_ctx_finish_state(const fg_ctx *c);
#ifdef __APPLE__
void fg_ctx_release_metal_step(fg_ctx *c);
void fg_ctx_force_owned_kv_for_test(fg_ctx *c);
#endif
void * fg_ctx_state_data(fg_ctx * c);
void fg_ctx_get_tokens(const fg_ctx * c, int32_t * out);
void fg_ctx_set_tokens(fg_ctx * c, const int32_t * toks, uint32_t n);
size_t fg_ctx_recurrent_bytes(const fg_ctx * c);
// compact whole state at position pos (KV/indexer rows < pos + recurrent), for persistence
size_t fg_ctx_compact_bytes(fg_ctx * c, uint32_t pos);
void fg_ctx_poison_restore(fg_ctx * c);
int fg_ctx_save_compact(fg_ctx * c, void * buf);                    // at the current position
int fg_ctx_save_compact_cb(fg_ctx * c, int (*cb)(void * user, const char * data, size_t n), void * user);  // same bytes, streamed
int fg_ctx_load_compact(fg_ctx * c, const void * buf, uint32_t pos);  // then fg_ctx_set_tokens
void fg_ctx_save_recurrent(const fg_ctx * c, void * buf);
int fg_ctx_restore_recurrent(fg_ctx * c, const void * buf, uint32_t pos);

// production ggml-cpu kernels, for the engine's own ops (exactly what mul_mat_id calls)
int32_t fg_vec_dot_type(int32_t type);
size_t fg_row_size(int32_t type, int64_t n);
void fg_from_float(int32_t vec_dot_type, const float * x, void * y, int64_t n);
void fg_vec_dot(int32_t type, int n, float * s, const void * x, const void * y);

int fg_raw_expert_cols(int32_t type, int64_t k, const void *weights, size_t stride, size_t rows,
                       const void *const *acts, float *const *out, size_t n);

// i8mm repacked dense matmul callbacks (supplied by Rust from kernels-sys so liboxf_flash_graph.a
// stays isolated from kernels-sys's vendored ggml symbols)
typedef struct {
    int  (*repack_q4k)(const void * src, void * dst, int64_t nrows, int64_t k);
    int  (*repack_q5k)(const void * src, void * dst, int64_t nrows, int64_t k);
    int  (*repack_q6k)(const void * src, void * dst, int64_t nrows, int64_t k);
    int  (*repack_q80)(const void * src, void * dst, int64_t nrows, int64_t k);
    void (*quant_row_q8k)(const float * x, void * y, int64_t k);
    void (*quant_row_q80)(const float * x, void * y, int64_t k);
    void (*quant_mat4_q8k)(const float * x, void * y, int64_t k);
    void (*quant_mat4_q80)(const float * x, void * y, int64_t k);
    void (*gemv_q4k)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
    void (*gemv_q5k)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
    void (*gemv_q6k)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
    void (*gemv_q80)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
    int  (*vl_gemv)(int ty, int n, float * const * s, const void * vx, const void * const * y, int nl, int nc);
    void (*pf_gemm_q4k)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
    void (*gemm_q5k)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
    void (*pf_gemm_q6k)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
    void (*gemm_q80)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
    struct OxePlane *(*plane_open)(const void *, size_t, int);
    void (*plane_close)(struct OxePlane *);
    bool (*plane_topk)(const struct OxePlane *, int, int, const void *const *, int, int,
                       struct OxeHit *, struct OxeHit *, const int *, int);
} fg_repack_ops;

void fg_set_repack_ops(const fg_repack_ops * ops);
int fg_model_mark_repacked(fg_model * m, const char * name);
int fg_model_init_tok_cache(fg_model * m, int fd, uint64_t file_off, int32_t n_prefix);
int fg_model_embed_token(fg_model * m, int32_t tok, float * out);
int fg_selftest_repack(int nth);
int fg_selftest_fast_ops(int nth);
int fg_selftest_tok_embd(int nth);

// Optional dense prefill offload callback (e.g. Hexagon HMX via oxn).
// Computes Y [O, T] = X [K, T] * W^T [K, O] (F32 contiguous). Returns 0 on success;
// any non-zero return latches fallback to CPU matmul for this and future calls.
typedef int (*fg_npu_mm_fn)(const char * w_name, int64_t K, int64_t O, int64_t T,
                            const float * x, float * y, int ith, int nth, void * userdata);
typedef int (*fg_npu_hc_mix_fn)(const char * w_name, int64_t K, int64_t embd, int64_t hc, int64_t T,
                                const float * lo, const float * xn, float * mixed,
                                int ith, int nth, void * userdata);
enum { FG_HC_CHAIN_SYNC = 0, FG_HC_CHAIN_LAUNCH = 1, FG_HC_CHAIN_WAIT = 2 };
typedef int (*fg_npu_hc_chain_fn)(int phase, const char * w_down_name, const char * w_up_name,
                                  int64_t K, int64_t M, int64_t embd, int64_t hc, int64_t T,
                                  const float * xn, float * mixed,
                                  int ith, int nth, void * userdata);
enum { FG_SHEXP_CHAIN_LAUNCH = 0, FG_SHEXP_CHAIN_WAIT = 1 };
typedef int (*fg_npu_shexp_chain_fn)(int phase, const char * w_gu_name, const char * w_down_name,
                                     int64_t K, int64_t M, int64_t O, int64_t T,
                                     const float * x, float * y,
                                     int ith, int nth, void * userdata);
enum { FG_DIRECT_ACT_ACQUIRE = 0, FG_DIRECT_ACT_UNPACK = 1 };
typedef int (*fg_npu_direct_act_fn)(int phase, uintptr_t xn_key, int64_t T, int64_t K,
                                    uint16_t ** act_ptr_out, volatile uint8_t ** overflow_out,
                                    float * unpack_dst, int ith, int nth, void * userdata);
typedef int (*fg_vk_qsa_submit_fn)(
    int64_t n_rows, int64_t heads, int64_t n_kvh, int64_t n_kv,
    const float * q_data, size_t q_nb1, size_t q_nb2,
    const uint8_t * k_data, size_t k_nb1, size_t k_nb2,
    const uint8_t * v_data, size_t v_nb1, size_t v_nb2,
    const int32_t * sel_data, size_t sel_nb1,
    float scale, int v_q40,
    int ith, int nth, void * userdata);
typedef int (*fg_vk_qsa_wait_fn)(
    int64_t n_rows, int64_t heads,
    float * dst_data, size_t dst_nb1, size_t dst_nb2,
    int ith, int nth, void * userdata);
int fg_model_mark_npu(fg_model * m, const char * name);
void fg_ctx_set_npu_mm_fn(fg_ctx * c, fg_npu_mm_fn fn, void * userdata, int min_tokens);
void fg_ctx_set_npu_verify_layers(fg_ctx * c, int min_tokens, uint64_t routed);
void fg_ctx_set_npu_verify_min_tokens(fg_ctx * c, int min_tokens, int routed);
void fg_ctx_set_npu_limits(fg_ctx * c, size_t max_act_bytes, size_t max_out_bytes);
void fg_ctx_set_npu_hc_mix_fn(fg_ctx * c, fg_npu_hc_mix_fn fn, void * userdata);
void fg_ctx_set_npu_hc_chain_fn(fg_ctx * c, fg_npu_hc_chain_fn fn, void * userdata);
void fg_ctx_set_npu_shexp_chain_fn(fg_ctx * c, fg_npu_shexp_chain_fn fn, void * userdata);
void fg_ctx_set_npu_direct_act_fn(fg_ctx * c, fg_npu_direct_act_fn fn, void * userdata);
int fg_npu_acquire_act_ptr(fg_ctx * c, uintptr_t xn_key, int64_t T, int64_t K,
                           uint16_t ** act_ptr_out, volatile uint8_t ** overflow_out,
                           int ith, int nth);
void fg_set_vk_qsa_async_fns(fg_vk_qsa_submit_fn submit_fn, fg_vk_qsa_wait_fn wait_fn, void * userdata);
void fg_set_vk_qsa_hybrid(int mode);
int fg_model_mark_gpu(fg_model * m, const char * name);
void fg_ctx_set_gpu_mm_fn(fg_ctx * c, fg_npu_mm_fn fn, void * userdata, int min_tokens);

// Optional async PLE (per_layer_token_embd) O_DIRECT + io_uring + row-cache callback.
// FG_PLE_LAUNCH: called before Layer 0 on all graph threads (acts on ith == 0) to submit async reads.
// FG_PLE_WAIT: called at Layer 1 on all graph threads before parallel dequant; sets *raw_out to
//   contiguous raw quantized rows [n_rows * row_bytes], valid until the next FG_PLE_LAUNCH.
// FG_PLE_WAIT_PACKED: called at Layer 1 before FG_PLE_WAIT; returns 0 with *raw_out pointing to
//   contiguous pre-dequantized FP32 [n_rows * ne0] rows, 1 if valid but not packed (call FG_PLE_WAIT),
//   or <0 on error (fallback to mmap).
// FG_PLE_ARM_LOOKAHEAD: stage chunk N+1 rows to prefetch and pack while chunk N runs all 40 layers.
// FG_PLE_CANCEL_LOOKAHEAD: cancel any queued or in-flight lookahead batch.
// FG_PLE_RELEASE_PACKED: cancel lookahead and release temporary packed FP32 buffers.
// Non-zero return from launch/wait falls back to reading per_layer_token_embd via mmap.
enum {
    FG_PLE_LAUNCH = 0,
    FG_PLE_WAIT = 1,
    FG_PLE_WAIT_PACKED = 2,
    FG_PLE_ARM_LOOKAHEAD = 3,
    FG_PLE_CANCEL_LOOKAHEAD = 4,
    FG_PLE_RELEASE_PACKED = 5,
};
typedef int (*fg_ple_io_fn)(int phase, const int32_t * rows, int64_t n_rows,
                            const uint8_t ** raw_out, int ith, int nth, void * userdata);
void fg_model_set_ple_fn(fg_model * m, fg_ple_io_fn fn, void * userdata);
int fg_ple_dequant_rows(int32_t ggml_ty, int64_t ne0, const uint8_t * src, float * dst, int64_t n_rows);
int fg_compute_ple_rows_seq(const fg_model * m, const int32_t * hist, int n_hist,
                            const int32_t * tokens, int n_tokens, int32_t * rows_out);
int fg_ctx_arm_ple_lookahead(fg_ctx * c, const int32_t * cur_tokens, int n_cur,
                             const int32_t * next_tokens, int n_next);
void fg_ctx_cancel_ple_lookahead(fg_ctx * c);
void fg_ctx_release_ple_packed(fg_ctx * c);

// Model-free parity tests for PLE dilated conv1d + SiLU and async PLE gather vs ggml_get_rows.
int fg_selftest_ple_conv(int nth);
int fg_quantize_test_rows(int32_t ggml_ty, const float * src, void * dst, int64_t n_rows, int64_t ne0);
int fg_selftest_ple_gather(int32_t ggml_ty, int64_t ne0, int64_t n_rows_total, const void * weight_data,
                           const int32_t * row_ids, int64_t n_lookup, int nth,
                           fg_ple_io_fn ple_fn, void * ple_ud);
int fg_selftest_adaptive_threads(fg_ex_pool_run_fn fn, void * pool_ud);
int fg_selftest_multi(int nth, float * solo, float * packed, size_t capacity);
int fg_selftest_dual_microbatch(int nth);
int fg_selftest_hc_norm_inject(int nth);
int fg_selftest_compact_idx(int nth);
int fg_selftest_router_6x8(int nth, double * out4);

// Strict resident Metal only. Write one winning ID per independent context.
int fg_step_winners(fg_ctx **ctxs,const int32_t *tokens,int count,int nth,int32_t *winners);
// Full scores, one N_VOCAB plane per input token.
int fg_step_ragged(fg_ctx **ctxs,const int32_t *tokens,const int *lengths,int count,int nth,float **logits,int *kept,float **hidden);
int fg_step_multi(fg_ctx ** ctxs, const int32_t * tokens, int count, int nth, float ** logits);
int fg_decode_argmax(fg_ctx * c, int32_t token, int n_threads, float * fallback, int32_t * winner);
int fg_decode(fg_ctx * c, const int32_t * tokens, int n_tokens, int n_threads, float * logits, const fg_dump * dump);

// Speculative tree verification & batched top-K MTP drafting (flash_mtp.inc)
int fg_verify(fg_ctx * c, const int32_t * tokens, int n, int n_threads, float * logits_all, float * h_all);
int fg_commit(fg_ctx * c, int m);
int fg_verify_tree(fg_ctx * c, const int32_t * tokens, const int32_t * parents, int n, int n_threads, float * logits_all, float * h_all);
int fg_verify_legal(fg_ctx * c, const int32_t * tokens, const int32_t * parents, int n, int nth, float * scores, size_t count);
int fg_verify_tree_argmax(fg_ctx * c, const int32_t * tokens, const int32_t * parents, int n, int n_threads, int32_t * argmax_out, float * h_all);
int fg_commit_tree(fg_ctx * c, const int32_t * path, int m);
int fg_mtp_step_topk(fg_ctx * c, const int32_t * tokens, const float * h, int n, uint32_t pos0, int n_threads,
                     int k_out, int32_t * toks_out, float * probs_out, float * h_out);
int fg_mtp_step_batch_topk(fg_ctx * c, const int32_t * tokens, const float * h, int n, uint32_t base_p0, uint32_t pos_d,
                           const uint32_t * cells, const uint32_t * anc_cells, const int32_t * anc_cnt, int max_anc,
                           int n_threads, int k_out, int32_t * toks_out, float * probs_out, float * h_out);
int fg_selftest_tree(int nth);

// DFlash2 target hidden-state taps:
//   mode = 0: `hc_stream_mean` (0.25 * sum_{s=0..3} res_hc[d, s, t] after FFN of `layers[i]`)
//   mode = 1: `hc_mixed` (`attn_mix.cur` entering attention of `layers[i]`, Qwen4-35B-A3B-DFlash2)
int fg_ctx_set_dflash_taps(fg_ctx * c, const int32_t * layers, int n_layers);
int fg_ctx_set_dflash_taps_mode(fg_ctx * c, const int32_t * layers, int n_layers, int mode);
int fg_ctx_dflash_taps_n(const fg_ctx * c);
int fg_ctx_dflash_taps_dim(const fg_ctx * c);
const float * fg_ctx_dflash_taps_ptr(const fg_ctx * c);

// Progressive Mid-Verify Lane Dropping (100% lossless linear verify early-drop)
void fg_ctx_set_verify_survival(fg_ctx * c, const float * surv, int n, bool witness);
int fg_ctx_active_lanes(const fg_ctx * c);
int32_t * fg_ctx_active_lanes_ptr(fg_ctx * c);
int fg_ctx_drop_layer(const fg_ctx * c);
int32_t * fg_ctx_drop_layer_ptr(fg_ctx * c);
const float * fg_ctx_lane_surv_ptr(const fg_ctx * c);
const uint8_t * fg_ctx_lane_drop_enabled_ptr(const fg_ctx * c);

// Fast-mode (:fast / :turbo) verification & routing controls (0 = strict lossless)
void fg_ctx_set_verify_relax(fg_ctx * c, float delta, const uint32_t * strict_toks, int n_strict_toks);
void fg_ctx_set_verify_relax_v2(fg_ctx * c, float delta, float gap_lock, const uint32_t * strict_toks, int n_strict_toks);
void fg_ctx_set_token_lock_tiers(fg_ctx * c, const uint8_t * tiers, size_t n_bytes);
float fg_ctx_verify_max_val(const fg_ctx * c, int lane);
float fg_ctx_verify_second_val(const fg_ctx * c, int lane);
float fg_ctx_verify_cand_val(const fg_ctx * c, int lane);
void fg_ctx_set_moe_prune(fg_ctx * c, float tau, int min_k);
typedef bool (*fg_union_fn)(int32_t *, float *, int, int, int);
bool fg_ctx_set_union(fg_ctx * c, int budget, fg_union_fn run);
void fg_ctx_set_moe_prune_v2(fg_ctx * c, float tau, float tau_solo, int min_k, int edge_first, int edge_last);
void fg_ctx_set_qsa_topk(fg_ctx * c, int top_k);
int fg_selftest_verify_relax(int nth);
int fg_selftest_moe_prune(int nth);

// Per-pass Qwen4 prefill only. Zero disables and clears the counters.
void fg_ctx_set_prefill_mass_prune(fg_ctx * c, float threshold, int64_t prompt_len, int64_t chunk_pos0);
void fg_ctx_prefill_mass_stats(const fg_ctx * c, uint64_t * rows, uint64_t * kept);
int fg_selftest_prefill_mass_prune(int nth);
int fg_selftest_gdn_verify_slab(int nth);
int fg_selftest_qsa_fast_topk(int nth);
int fg_selftest_qsa_skip_iq(int nth);
int fg_selftest_verify_hmx_eligibility(int nth);
int fg_selftest_qsa_hybrid(
    int n_kv, int n_rows, int nth,
    fg_vk_qsa_submit_fn submit_fn, fg_vk_qsa_wait_fn wait_fn, void * ud,
    double * out5);
int fg_selftest_qsa_nvme_pager(
    int nth,
    const fg_kv_pager_ops * pager_ops,
    const fg_kv_pager_ops * pager_ops_load,
    int kv_v_q4, bool (*check_save_failure)(fg_ctx *));

#ifdef __cplusplus
}
#endif
