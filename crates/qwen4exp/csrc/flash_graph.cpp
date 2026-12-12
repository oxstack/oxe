// flash_graph: the qwen4exp (Qwen3.8-Flash-Next) forward pass as a ggml graph, op for op the graph
// production builds (llama.cpp 04ff7df src/models/qwen4exp.cpp + the llama-graph.cpp helpers it
// calls, BigMoeOnEdge 930b2c9 context settings), computed by the PRODUCTION ggml-base/ggml-cpu
// objects (linked, not recompiled). Same ops, same node order (so the CPU backend fuses the same
// RMS_NORM+MUL pairs), same op parameters => bitwise the same tensors as production.
//
// What production configures and this file hard-wires (from the fixed353 run's log and source):
//   flash attention ON, fused GDN (AR + chunked) ON, fused DSV4 HC pre/post ON, fused top-k mask
//   ON, f16 K/V cache (no rotation), one sequence, unified cache, n_rs_seq 0, no MTP, outputs of
//   the last token only, cell index == position (one sequence from position 0 in a cleared cache).
// Engine-owned state replaces llama's memory objects: KV cache, indexer cache (raw | pooled keys),
// GDN conv/ssm states, the PLE conv history, and the token history the N-gram hash reads.
//
// Experts: ffn_{gate,up,down}_exps are ordinary [.., .., 512] tensors (the caller maps the shards)
// unless an expert callback is set, in which case the three mul_mat_id + swiglu are replaced by one
// custom node that produces the [n_embd, n_used, n_tokens] down outputs (the engine's streaming
// cache path). Everything around it (router, softmax, top-k, weights, the weighted sum) stays.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include "flash_graph.h"
#include "flash_dense.h"
#include "pf_attn.h"
#include "flash_fuse_common.h"
#include <map>
#include <unordered_set>
#if defined(__linux__)
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

// production ggml-cpu's swiglu row kernel (vec.cpp, C linkage; what GGML_OP_GLU/SWIGLU calls per row)
extern "C" void ggml_vec_swiglu_f32(const int n, float * y, const float * x, const float * g);

// ---- S-b executor support: production ggml-cpu's own op functions (global symbols of libggml-cpu.a) ----
// struct layout = ggml-cpu-impl.h at the production commit (eae95db)
struct ggml_compute_params {
    int ith, nth;
    size_t wsize;
    void * wdata;
    struct ggml_threadpool * threadpool;
    bool use_ref;
};
#define FG_OPS(X) X(dup) X(add) X(add1) X(sub) X(mul) X(div) X(sqr) X(sqrt) X(log) X(sum) X(sum_rows) X(mean) X(argmax) \
    X(repeat) X(concat) X(norm) X(rms_norm) X(l2_norm) X(mul_mat) X(scale) X(set) X(cpy) X(cont) X(get_rows) X(set_rows) \
    X(soft_max) X(rope) X(clamp) X(argsort) X(top_k) X(fill) X(flash_attn_ext) X(ssm_conv) X(unary) X(glu) \
    X(gated_delta_net) X(lightning_indexer) X(dsv4_hc_comb) X(dsv4_hc_pre) X(dsv4_hc_post) X(top_k_mask) X(im2col) X(custom)
#define FG_DECL(name) extern "C" void ggml_compute_forward_##name(const ggml_compute_params *, ggml_tensor *);
FG_OPS(FG_DECL)
#undef FG_DECL
extern "C" void ggml_compute_forward_rms_norm_mul_fused(const ggml_compute_params *, ggml_tensor *, ggml_tensor *);
extern "C" bool ggml_cpu_extra_compute_forward(ggml_compute_params *, ggml_tensor *);

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <cctype>
#include <functional>
#include <map>
#include <string>
#include <sys/stat.h>
#include <vector>
#include <array>
#include <deque>
#include <thread>
#include <omp.h>
#include <unordered_map>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

constexpr int64_t N_EMBD = 2560, HC = 4, HC_LR = 320, N_LAYER = 48, N_EXPERT = 512, N_USED = 10;
constexpr int64_t FF_EXP = 640; // routed expert FFN width
constexpr int64_t N_VOCAB = 248320;
constexpr int64_t N_HEAD = 24, N_HEAD_KV = 2, HEAD_D = 256, N_ROT = 64;
constexpr int64_t IDX_H = 4, IDX_D = 128, KPOOL = 4, IDX_TOP_K = 2048;
constexpr int64_t IK_RING = 32; // compact raw indexer key ring buffer rows per attn layer (power of 2; >= KPOOL-1 + FG_GRAPH_SLOTS)
constexpr int64_t SSM_D = 128, SSM_KH = 16, SSM_VH = 48, SSM_CONV = 4;
constexpr int64_t CONV_CH = SSM_D * SSM_KH * 2 + SSM_D * SSM_VH; // 10240
constexpr int64_t N_EMBD_S = SSM_D * SSM_D * SSM_VH;              // 786432
constexpr int64_t N_EMBD_R = (SSM_CONV - 1) * CONV_CH;            // 30720
constexpr int64_t PLE_HEADS = 16, PLE_DIM = 160, PLE_NGRAM = 3, PLE_PER_GRAM = 8, PLE_KERN = 4;
constexpr int64_t PLE_HIST = (PLE_KERN - 1) * PLE_NGRAM; // 9
constexpr float EPS = 1e-6f;
constexpr int PLE_LAYER = 1;
constexpr int ROPE_TYPE = GGML_ROPE_TYPE_IMROPE;

// Wave 3A prefill schedule-inversion expert phases (must match qwen4_experts.rs)
constexpr int FG_EXP_BATCH_PREP_STEAL  = 8;
constexpr int FG_EXP_BATCH_HMX_COLLECT = 9;
constexpr int FG_EXP_BATCH_TAIL        = 10;

static bool fg_prefill_sched_inv_enabled() {
    const char * v = std::getenv("OXE_PREFILL_SCHED_INV");
    return !(v && std::strcmp(v, "0") == 0);
}
static bool fg_prefill_ex_run_enabled() {
    const char * v = std::getenv("OXE_PREFILL_EX_RUN");
    return !(v && std::strcmp(v, "0") == 0);
}
static bool fg_npu_cal_dyn_enabled() {
    const char * v = std::getenv("OXE_NPU_CAL_DYN");
    return v && std::strcmp(v, "1") == 0;
}
constexpr float FREQ_BASE = 10000000.0f, FREQ_SCALE = 1.0f;
constexpr int N_CTX_ORIG = 262144;
constexpr float EXT_FACTOR = 0.0f, ATTN_FACTOR = 1.0f, BETA_FAST = 32.0f, BETA_SLOW = 1.0f;

// Fixed-shape fused kernels still use the Flash constants above. The reference
// graph also runs the 35B model, with its own geometry and mapped experts.
struct ModelShape {
    int64_t embedding, layers, heads, experts, active, expert_width, value_heads, ple_width;
    int trained_context;
    int64_t ssm_state() const { return SSM_D * SSM_D * value_heads; }
    int64_t conv_channels() const { return SSM_D * (2 * SSM_KH + value_heads); }
    int64_t conv_state() const { return (SSM_CONV - 1) * conv_channels(); }
};
constexpr ModelShape flash_shape{N_EMBD, N_LAYER, N_HEAD, N_EXPERT, N_USED, FF_EXP, SSM_VH, PLE_DIM, N_CTX_ORIG};
constexpr ModelShape qwen4_35b_shape{2048, 40, 16, 256, 8, 512, 32, 128, 1048576};

bool is_recr(int il) { return (il + 1) % 4 != 0; }

struct Layer {
    ggml_tensor *hc_attn_norm, *hc_attn_down, *hc_attn_up, *hc_attn_inject;
    ggml_tensor *hc_ffn_norm, *hc_ffn_down, *hc_ffn_up, *hc_ffn_inject;
    // gdn
    ggml_tensor *wqkv, *wqkv_gate, *ssm_conv1d, *ssm_dt, *ssm_a, *ssm_beta, *ssm_alpha, *ssm_norm, *ssm_out;
    // attention
    ggml_tensor *wq, *wk, *wv, *wo, *attn_q_norm, *attn_k_norm, *index_q_proj, *index_k_proj, *index_q_norm, *index_k_norm;
    // ple
    ggml_tensor *ple_key, *ple_value, *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv1d;
    // moe
    ggml_tensor *ffn_gate_inp, *ffn_up_exps, *ffn_gate_exps, *ffn_down_exps;
    ggml_tensor *ffn_gate_inp_shexp, *ffn_gate_shexp, *ffn_up_shexp, *ffn_down_shexp;
};

} // namespace

struct fg_tok_cache {
    static constexpr int32_t N_DYN = 4096;
    static constexpr int32_t DYN_MASK = N_DYN - 1;

    int fd = -1;
    uint64_t file_off = 0;
    ggml_type ty = GGML_TYPE_F32;
    int64_t embd = 0;
    int64_t n_vocab = 0;
    size_t row_bytes = 0;
    int32_t n_prefix = 0;
    std::vector<uint8_t> prefix_raw;
    std::vector<int32_t> dyn_tag;
    std::vector<uint8_t> dyn_raw;

    FuseBarrier bar;
    std::vector<int32_t> misses;
    std::vector<uint8_t> batch_raw;
    size_t cur_n_miss = 0;

    ~fg_tok_cache() {
#if defined(__linux__)
        if (fd >= 0) close(fd);
#endif
    }
};

struct fg_model {
    ModelShape shape = flash_shape;
    ggml_context * ctx = nullptr;
    std::vector<ggml_backend_buffer_t> bufs;
    std::map<std::string, ggml_tensor *> by_name;
    Layer layers[N_LAYER + 1] = {};  // [N_LAYER] = the MTP head block (blk.48), set by fg_mtp_attach (T2)
    struct fg_mtp_model * mtp = nullptr;
    fg_tok_cache * tok_cache = nullptr;
    ggml_tensor *tok_embd = nullptr, *output = nullptr, *hc_head_norm = nullptr, *hc_head_down = nullptr, *hc_head_up = nullptr;
    ggml_tensor * per_layer_tok_embd = nullptr;
    fg_ple_io_fn ple_fn = nullptr;
    void * ple_ud = nullptr;
    std::unordered_set<const ggml_tensor *> npu_tensors;
    std::unordered_set<const ggml_tensor *> npu_fused_qkv_gate;
    std::unordered_set<const ggml_tensor *> npu_fused_shexp;
    std::unordered_set<const ggml_tensor *> npu_fused_kv_idx;
    std::unordered_set<const ggml_tensor *> gpu_tensors;
    bool test_fast_ops = false;
    uint64_t ple_mult[PLE_NGRAM] = {};
    uint32_t ple_off[PLE_HEADS] = {}, ple_voc[PLE_HEADS] = {};
    int32_t ple_eos = 0;
};

// cached graphs: one slot per ubatch width 1..FG_GRAPH_SLOTS (decode = 1, MTP / prompt-lookup / DFlash2 verify = 2..16).
// Plain T=1 keeps its own gallocr; all verify widths T=1..16 share ONE `verify_galloc` and single-owner DecCache::meta
// (switching verify_galloc_owner resets old_owner so at most one verify slot holds ~11.5 MiB meta at any time).
constexpr int FG_GRAPH_SLOTS = 16;

struct fg_ctx;

struct Qwen4AttnShared {
    FuseBarrier bar;
    int64_t n_active[FG_GRAPH_SLOTS];
    std::vector<int32_t> act_pos[FG_GRAPH_SLOTS];
    std::vector<float> act_bias[FG_GRAPH_SLOTS];
    std::vector<float> part_M;
    std::vector<float> part_S;
    std::vector<float> part_O;
    std::vector<float> qsa_scores;
    // Exact Union-Pool Verify QSA scratch (`2 <= n_rows <= FG_GRAPH_SLOTS`, GQA=8, Q8_0 K).
    std::vector<uint16_t> u_seen;
    std::vector<int32_t> u_pos;
    std::vector<uint16_t> u_mask;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    alignas(64) float16_t u_qh[FG_GRAPH_SLOTS][16][HEAD_D];
    alignas(64) float u_qd[FG_GRAPH_SLOTS][16][HEAD_D / 32];
#endif
    // Tree verify extra tail cells per token (pre-p0 partial pool + node t's ancestor chain).
    const fg_ctx * ctx = nullptr;
    bool tree_active = false;
    uint32_t tree_pre_start = 0;
    int32_t tree_tail_cnt[FG_GRAPH_SLOTS] = {};
    int32_t tree_tail[FG_GRAPH_SLOTS][KPOOL + FG_GRAPH_SLOTS] = {};
};

struct fg_ctx {
    fg_model * m = nullptr;
    uint32_t n_ctx = 0;
    bool kv_v_q4 = false;
    ggml_context * sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;
    size_t kv_sbuf_off = 0; // byte offset in sbuf where KV/indexer tensors begin (recurrent precedes it)
    // index N_LAYER = the MTP head block's cells (own buffer, fg_mtp_ctx_init; not part of the sequence state)
    ggml_tensor * k_l[N_LAYER + 1] = {};   // [HEAD_D*N_HEAD_KV, n_ctx] f16
    ggml_tensor * v_l[N_LAYER + 1] = {};
    ggml_tensor * ik_l[N_LAYER + 1] = {};    // legacy indexer cache [2*IDX_D, n_ctx] f16 (raw | pooled; nullptr in compact mode)
    ggml_tensor * ik_tail[N_LAYER + 1] = {}; // compact raw indexer ring [IDX_D, IK_RING] f16 (last IK_RING raw keys)
    ggml_context * pk_sctx = nullptr;
    ggml_backend_buffer_t pk_sbuf = nullptr;
    ggml_tensor * pk_l[N_LAYER + 1] = {};    // contiguous pooled-key cache [IDX_D, n_ctx/KPOOL + 1] f16 (64 B/tok vs 512 B/tok)
    ggml_tensor * r_l[N_LAYER] = {};   // conv state [N_EMBD_R, 1]
    ggml_tensor * s_l[N_LAYER] = {};   // ssm state [N_EMBD_S, 1]
    ggml_tensor * p_l = nullptr;       // PLE conv history [PLE_HIST*HC*N_EMBD, 1]
    std::vector<int32_t> toks;         // token at each position (cell)
    bool fresh = true;                 // the recurrent states are zeroed by the next ubatch (rs_z = 0)
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t galloc = nullptr;
    fg_expert_fn expert_fn = nullptr;
    fg_options opts = {};
    std::map<std::string, std::pair<uint64_t, double>> prof; // kind -> (calls, ms)
    double tim[5] = {};  // ms since the last timing reset: build, alloc, inputs, compute, calls
    // decode-graph reuse (S-a): the last one-token graph, valid while no other graph has been allocated
    struct DecCache {
        std::vector<uint8_t> meta;
        ggml_context * ctx0 = nullptr;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * out = nullptr;
        void * g = nullptr;
        void (*del)(void *) = nullptr;
        uint64_t key[6] = {};
        bool valid = false;
        // S-b executor schedule for this graph (built on first use): node index, fused partner (-1), barrier before
        std::vector<int> ex_node, ex_fused;
        std::vector<uint8_t> ex_barrier, ex_work;
        int ex_nth = 0, ex_barriers = 0;
        bool ex_built = false, ex_ok = false;
        // O(1) incremental pool_cells / pool_idxs / pool_mask tracking for cached decode/verify slots
        bool pool_init = false;
        uint32_t pool_n_pool = 0;
        int32_t pool_sentinel = -1;
        uint32_t pool_real_written = 0;
        uint32_t pool_mask_nv[FG_GRAPH_SLOTS] = {};
        void reset() {
            if (g && del) del(g);
            if (ctx0) ggml_free(ctx0);
            g = nullptr;
            ctx0 = nullptr;
            gf = nullptr;
            out = nullptr;
            valid = false;
            std::vector<uint8_t>().swap(meta);
            ex_node.clear();
            ex_fused.clear();
            ex_barrier.clear();
            std::vector<uint8_t>().swap(ex_work);
            ex_built = ex_ok = false;
            pool_init = false;
            pool_n_pool = 0;
            pool_sentinel = -1;
            pool_real_written = 0;
            std::fill(pool_mask_nv, pool_mask_nv + FG_GRAPH_SLOTS, 0u);
            bars.clear();
        }
        // per-slot allocator (used only by dcs[0] plain T=1; verify slots share fg_ctx::verify_galloc) and fused barriers
        ggml_gallocr_t galloc = nullptr;
        std::deque<FuseBarrier> bars;
    } dcs[2 * FG_GRAPH_SLOTS]; // [0, SLOTS) plain widths, [SLOTS, 2 SLOTS) T2 verify widths (g_mtp_verify_cache)
    ggml_gallocr_t verify_galloc = nullptr;
    DecCache * verify_galloc_owner = nullptr;
    DecCache * cur_dc = &dcs[0]; // the slot of the graph being built / run (the executor schedules it)
    int reuse_graph = 1;  // fg_ctx_set_graph_reuse
    DecCache prefill_ex;  // Wave 3A: dedicated prefill ex_run schedule/work buffer (independent of dcs)
    bool force_ggml_compute = false; // selftest-only bypass of prefill ex_run for direct ggml_backend_graph_compute parity
    // S-c: one barrier per fused-phase node of the current graph (op userdata); cleared when a new graph is built
    std::deque<FuseBarrier> fuse_bars;              // barriers of an uncached graph's fused nodes
    std::deque<FuseBarrier> * cur_bars = &fuse_bars; // where the graph being built takes its barriers
    bool bind_active_lanes = false;
    FuseBarrier * fuse_barrier() {
        FuseBarrier & b = cur_bars->emplace_back();
        if (bind_active_lanes) b.active_lanes = &active_lanes;
        return &b;
    }
    ggml_threadpool * ex_tp = nullptr; // S-b executor's threadpool (its n_graph / current_chunk serve ggml's ops)
    int ex_tp_nth = 0;
    fg_ex_pool_run_fn ex_pool_fn = nullptr;
    void * ex_pool_ud = nullptr;
    double ex_stats[3] = {};           // graphs scheduled, nodes, barriers (last schedule)
    // serving abort (fg_ctx_set_abort): checked by ggml between graph nodes; an aborted decode leaves the recurrent
    // state half-updated, so the context refuses decodes (rs_dirty) until fg_ctx_restore_recurrent / fg_ctx_clear
    const volatile unsigned char * abort_flag = nullptr; // a Rust AtomicBool (one byte)
    // tokens the per-token expert op may take (FG_EXP_CAP query at each graph build; wider -> batched op)
    int per_tok_cap = 1 << 30;
    bool rs_dirty = false;
    bool ple_prelaunched = false;
    // FD-1 trace (fg_ctx_set_trace; executor runs only): per node kind {calls, work ms, graph-barrier wait ms, nodes}
    // summed per token over threads / nth; fused-phase counters of the last graph build
    int trace = 0;
    std::map<std::string, std::array<double, 4>> tr_kinds;
    double tr_tokens = 0, tr_fuse_spin_ms = 0, tr_fuse_waits = 0, tr_region_ms = 0;
    uint64_t fuse_built[6] = {}, fuse_fallback[6] = {}; // P1 hc-mix, P2 hc-combine, P3/4 GDN, P5 router, P6 combine, P7 attn
    void * expert_ud = nullptr;
    struct Call { fg_ctx * c; int il; } calls[N_LAYER + 1] = {};
    // T2 (flash_mtp.inc): a verify's provisional recurrent results, applied by fg_commit; the head's state
    struct Pend {
        bool active = false;
        bool rewind_ok = false;
        bool two_bank = false;
        bool tree_mode = false;
        int n = 0;
        int active_n = 0;
        int committed = 0;
        uint32_t p0 = 0;
        int layer_n[N_LAYER] = {}; // per-layer active_lanes recorded by 2-bank GDN verify op
        struct Gdn { float * state; const float * snaps; };            // snaps: n slots of N_EMBD_S floats, slot s = s tokens back
        struct Conv { float * state; const float * input; int64_t cols, ch; }; // input [cols + n, ch]
        std::vector<Gdn> gdn;
        std::vector<int> gdn_layers;
        std::vector<Conv> conv;
        int32_t tree_toks[FG_GRAPH_SLOTS] = {};
        int32_t commit_path[FG_GRAPH_SLOTS] = {};
        int32_t tree_primary_leaf = -1;
    } pend;
    // Speculative tree verify topology (active only during fg_verify_tree*).
    struct TreeState {
        bool active = false;
        int n = 0;
        int32_t parent[FG_GRAPH_SLOTS] = {};
        int32_t depth[FG_GRAPH_SLOTS] = {};
        int32_t conv_tap[FG_GRAPH_SLOTS][SSM_CONV] = {};
        int32_t ple_tap[FG_GRAPH_SLOTS][PLE_KERN] = {};
        int32_t branch_slot[FG_GRAPH_SLOTS] = {};
        int n_branch_slots = 0;
        int32_t primary_leaf = -1;
    } tree;
    // 2-bank zero-copy GDN state: bank 0 = s_l[il] (in sbuf), bank 1 = s_alt_ptr[il] (separate THP buffer).
    // Eliminates the 600 MiB dcs[4..7] verify snapshot buffers and 2x DRAM copy on T=1 decode & full-accept verify.
    static constexpr int MAX_VERIFY_T = 16;
    // Progressive Mid-Verify Lane Dropping (100% lossless linear verify early-drop).
    std::atomic<int> active_lanes{0};
    float lane_surv[FG_GRAPH_SLOTS] = {};
    uint8_t lane_drop_armed = 0;
    uint8_t lane_drop_enabled = 0;
    // DFlash2 exact `hc_stream_mean` tap buffer: 0.25 * sum_{s=0..3} res_hc[d, s, t] after selected layers.
    struct DflashTaps {
        static constexpr int MAX_TAPS = 8;
        static constexpr int MAX_PREFILL_TAPS = 2048;
        bool active = false;
        int tap_mode = 0; // 0 = hc_stream_mean (post-FFN), 1 = hc_mixed (pre-attn attn_mix.cur)
        int n_taps = 0;
        int tap_layers[MAX_TAPS] = {};
        int64_t embd = 0;
        int64_t last_n_tokens = 0;
        int64_t last_skip = 0;
        std::vector<float> buf;
        int slot_for_layer(int il) const {
            if (!active) return -1;
            for (int i = 0; i < n_taps; ++i) {
                if (tap_layers[i] == il) return i;
            }
            return -1;
        }
        void prepare(int64_t nt, int64_t d_embd) {
            if (!active || n_taps <= 0) return;
            embd = d_embd;
            const int64_t keep = std::min<int64_t>(nt, MAX_PREFILL_TAPS);
            last_n_tokens = keep;
            last_skip = nt - keep;
            const size_t need = (size_t) keep * (size_t) n_taps * (size_t) embd;
            if (buf.size() < need) buf.resize(need, 0.0f);
        }
        size_t shrink_after_prefill() {
            if (!active || n_taps <= 0 || embd <= 0) return 0;
            const size_t small_cap = (size_t) FG_GRAPH_SLOTS * (size_t) n_taps * (size_t) embd;
            if (buf.capacity() <= small_cap * 2) return 0;
            const size_t before = buf.capacity() * sizeof(float);
            std::vector<float> fresh(small_cap, 0.0f);
            buf.swap(fresh);
            last_n_tokens = 0;
            last_skip = 0;
            const size_t after = buf.capacity() * sizeof(float);
            return before > after ? (before - after) : 0;
        }
    } dflash_taps;
    struct TapUd {
        fg_ctx * c = nullptr;
        int tap_slot = -1;
        int64_t tok_off = 0;
    };
    std::deque<TapUd> tap_uds;
    TapUd * alloc_tap_ud(int slot, int64_t tok_off) {
        TapUd & u = tap_uds.emplace_back();
        u.c = this;
        u.tap_slot = slot;
        u.tok_off = tok_off;
        return &u;
    }
    int gdn_bank = 0;
    void * s_alt_mem = nullptr;
    size_t s_alt_bytes = 0;
    float * s_alt_ptr[N_LAYER] = {};
    struct GdnOpUd {
        fg_ctx * c;
        int il;
        uint8_t is_verify;
        uint8_t ignore_fresh;
    };
    GdnOpUd gdn_ud[N_LAYER] = {};
    GdnOpUd gdn_ud_b[N_LAYER] = {};
    GdnOpUd gdn_ud_v[N_LAYER] = {};
    struct PendQkv {
        std::vector<float> q, k, v, g, b;
        int64_t T = 0, H_k = 0, H_v = 0, S_v = 0;
    };
    PendQkv pend_qkv[N_LAYER];
    inline float * gdn_bank_ptr(int il, int bank) const {
        return (bank == 0 || !s_alt_ptr[il]) ? (float *) s_l[il]->data : s_alt_ptr[il];
    }
    void ensure_s_alt() {
        if (s_alt_mem) return;
        const size_t layer_elems = (size_t) m->shape.ssm_state();
        int n_rec = 0;
        for (int il = 0; il < m->shape.layers; ++il) {
            if (s_l[il]) ++n_rec;
        }
        if (n_rec == 0) return;
        const size_t layer_bytes = layer_elems * sizeof(float);
        const size_t total = (size_t) n_rec * layer_bytes;
        const size_t align = 2u << 20;
        const size_t alloc_bytes = (total + align - 1) & ~(align - 1);
        void * mem = nullptr;
#if defined(_POSIX_C_SOURCE) || defined(__linux__) || defined(__APPLE__)
        if (posix_memalign(&mem, align, alloc_bytes) != 0) mem = nullptr;
#endif
        if (!mem) mem = std::malloc(alloc_bytes);
        if (!mem) return;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        madvise(mem, alloc_bytes, MADV_HUGEPAGE);
#endif
        std::memset(mem, 0, total);
        s_alt_mem = mem;
        s_alt_bytes = total;
        char * p = (char *) mem;
        const int64_t hv = m->shape.value_heads;
        for (int il = 0; il < m->shape.layers; ++il) {
            if (!s_l[il]) continue;
            s_alt_ptr[il] = (float *) p;
            p += layer_bytes;
            pend_qkv[il].q.resize((size_t) MAX_VERIFY_T * SSM_KH * SSM_D, 0.0f);
            pend_qkv[il].k.resize((size_t) MAX_VERIFY_T * SSM_KH * SSM_D, 0.0f);
            pend_qkv[il].v.resize((size_t) MAX_VERIFY_T * (size_t) hv * SSM_D, 0.0f);
            pend_qkv[il].g.resize((size_t) MAX_VERIFY_T * (size_t) hv, 0.0f);
            pend_qkv[il].b.resize((size_t) MAX_VERIFY_T * (size_t) hv, 0.0f);
        }
    }
    void normalize_gdn_bank0() {
        if (gdn_bank == 0 || !s_alt_mem) {
            gdn_bank = 0;
            return;
        }
        const size_t layer_bytes = (size_t) m->shape.ssm_state() * sizeof(float);
        std::vector<int> rec;
        for (int il = 0; il < m->shape.layers; ++il) {
            if (s_l[il] && s_alt_ptr[il]) rec.push_back(il);
        }
        const int nr = (int) rec.size();
        const int max_t = std::min<int>(16, std::max<int>(1, omp_get_max_threads()));
#pragma omp parallel for schedule(static) num_threads(nr < max_t ? (nr > 0 ? nr : 1) : max_t)
        for (int i = 0; i < nr; ++i) {
            const int il = rec[i];
            std::memcpy(s_l[il]->data, s_alt_ptr[il], layer_bytes);
        }
        gdn_bank = 0;
    }
    struct fg_mtp_ctx * mtp = nullptr;
    double mtp_stats[4] = {};  // verify calls, verify rows, per-column matmul fallbacks, head passes
    const float * last_verify_logits = nullptr;
    int last_verify_n = 0;
    Qwen4AttnShared * qwen4_attn = nullptr;
    fg_npu_mm_fn npu_mm_fn = nullptr;
    void * npu_mm_ud = nullptr;
    fg_npu_hc_mix_fn npu_hc_mix_fn = nullptr;
    void * npu_hc_mix_ud = nullptr;
    fg_npu_hc_chain_fn npu_hc_chain_fn = nullptr;
    void * npu_hc_chain_ud = nullptr;
    fg_npu_shexp_chain_fn npu_shexp_chain_fn = nullptr;
    void * npu_shexp_chain_ud = nullptr;
    fg_npu_direct_act_fn npu_direct_act_fn = nullptr;
    void * npu_direct_act_ud = nullptr;
    int npu_min_tokens = 64;
    int64_t npu_max_act_bytes = 32LL << 20;
    int64_t npu_max_out_bytes = 64LL << 20;
    bool npu_failed = false;
    bool expert_async = false;
    bool dual_microbatch = true;
    fg_npu_mm_fn gpu_mm_fn = nullptr;
    void * gpu_mm_ud = nullptr;
    int gpu_min_tokens = 64;
    bool gpu_failed = false;

    // Fused L1-streaming argmax + Two-Wave Conditional Head inside `repack_mm_op` for `output.weight`
    // during greedy verify: eliminates the second OpenMP pass / 6 MiB DRAM re-read, and when
    // `T_eff > 8 && P(enter Wave B) <= 0.35` (Wave A = `0..8`) or `T_eff in 5..=8 && P(enter Wave B) <= 0.25`
    // (Wave A = `0..4`), evaluates Wave A first and skips Wave B completely when the greedy verified path
    // rejects inside Wave A (100% bit-exact).
    struct FusedArgmax {
        int32_t idx[64][16];
        float   val[64][16];
        int32_t toks[16] = {};
        int32_t parents[16] = {};
        float   surv[16] = {};
        bool    has_surv = false;
        bool    two_wave_skip_b = false;
        FuseBarrier bar;
        int     nth = 0;
        int     nt = 0;
        bool    active = false;
        bool    done = false;
    } fused_am;

    // Closed-loop per-shape Hexagon HMX vs Oryon CPU token-split calibrator (auto-balances join barrier).
    struct NpuSplitCal {
        int64_t K = 0, O = 0;
        uint8_t overlap = 0;
        uint8_t locked = 0;
        int8_t  last_dir = 0;
        uint8_t flips = 0;
        int     updates = 0;
        double  frac = 0.0;
    };
    static constexpr int MAX_NPU_CAL = 16;
    NpuSplitCal npu_cal[MAX_NPU_CAL] = {};
    std::atomic<int> npu_cal_n{0};

    // Read-only lookup safe from all graph threads without locking.
    const NpuSplitCal * find_npu_cal_ro(int64_t K, int64_t O, bool has_overlap) const {
        const uint8_t ov = has_overlap ? 1u : 0u;
        const int n = npu_cal_n.load(std::memory_order_acquire);
        for (int i = 0; i < n; ++i) {
            if (npu_cal[i].K == K && npu_cal[i].O == O && npu_cal[i].overlap == ov) return &npu_cal[i];
        }
        return nullptr;
    }

    // Mutating lookup called strictly by ith == 0 after wait_mt barrier, before op exit barrier.
    NpuSplitCal * find_or_add_npu_cal_t0(int64_t K, int64_t O, bool has_overlap) {
        const uint8_t ov = has_overlap ? 1u : 0u;
        const int n = npu_cal_n.load(std::memory_order_relaxed);
        for (int i = 0; i < n; ++i) {
            if (npu_cal[i].K == K && npu_cal[i].O == O && npu_cal[i].overlap == ov) return &npu_cal[i];
        }
        if (n < MAX_NPU_CAL) {
            NpuSplitCal & e = npu_cal[n];
            e = {};
            e.K = K;
            e.O = O;
            e.overlap = ov;
            npu_cal_n.store(n + 1, std::memory_order_release);
            return &e;
        }
        return nullptr;
    }

    void observe_npu_cal(int64_t K, int64_t O, bool has_overlap, int64_t T, int64_t t_npu,
                         double cpu_us, double exact_wait_us) {
        if (!fg_npu_cal_dyn_enabled()) return;
        if (T < 256 || t_npu <= 0 || t_npu > T) return;
        NpuSplitCal * e = find_or_add_npu_cal_t0(K, O, has_overlap);
        if (!e || e->locked) return;
        if (e->frac <= 0.0) e->frac = (double) t_npu / (double) T;
        const double max_frac = has_overlap ? 1.0 : 0.9375;
        // Only shift MORE work onto HMX when HMX consistently finishes with zero wait (CPU-bound,
        // e.g. Q6_K/Q5_K dense trunks like UD-IQ3_S). Never shift work OFF HMX below the tuned
        // baseline, because adding CPU GEMM rows increases LPDDR5X contention and slows HMX.
        if (exact_wait_us <= 20.0 && cpu_us > 150.0 && e->frac < max_frac) {
            e->updates++;
            if (e->updates >= 2) {
                e->frac = std::min(max_frac, e->frac + 0.0625);
                e->updates = 0;
            }
        } else {
            e->flips++;
            if (e->flips >= 3) e->locked = 1;
        }
    }
};

static inline bool fg_is_qwen4_fast(const fg_model & m) {
    return m.shape.layers == qwen4_35b_shape.layers || m.test_fast_ops;
}

static inline bool fg_compact_idx(const fg_model & m) {
    return fg_is_qwen4_fast(m);
}

static inline int32_t fg_row_argmax_neon(const float * row, int64_t n) {
    int64_t best = 0;
    float bv = -INFINITY;
    int64_t i = 0;
#if defined(__ARM_NEON)
    for (; i + 16 <= n; i += 16) {
        const float32x4_t v0 = vld1q_f32(row + i + 0);
        const float32x4_t v1 = vld1q_f32(row + i + 4);
        const float32x4_t v2 = vld1q_f32(row + i + 8);
        const float32x4_t v3 = vld1q_f32(row + i + 12);
        const float m = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(v0, v1), vmaxnmq_f32(v2, v3)));
        if (m > bv) {
            for (int64_t k = 0; k < 16; ++k) {
                const float v = row[i + k];
                if (v > bv) {
                    bv = v;
                    best = i + k;
                }
            }
        }
    }
#endif
    for (; i < n; ++i) {
        if (row[i] > bv) {
            bv = row[i];
            best = i;
        }
    }
    return (int32_t) best;
}

// i8mm repacked dense matmul (kernels-sys callbacks, set once by Rust)
static fg_repack_ops g_repack_ops = {};
static int g_repack_tag = 0;

static inline bool fg_is_repacked(const ggml_tensor * w) {
    return w != nullptr && w->extra == (void *) &g_repack_tag;
}

static inline bool repack_type_ok(ggml_type ty) {
    return ty == GGML_TYPE_Q4_K || ty == GGML_TYPE_Q5_K || ty == GGML_TYPE_Q6_K || ty == GGML_TYPE_Q8_0;
}

static inline int repack_vl_ty(ggml_type ty) {
    switch (ty) {
        case GGML_TYPE_Q4_K: return 4;
        case GGML_TYPE_Q5_K: return 5;
        case GGML_TYPE_Q6_K: return 6;
        case GGML_TYPE_Q8_0: return 80;
        default: return 0;
    }
}

static inline size_t repack_act_row_bytes(ggml_type wty, int64_t K) {
    return wty == GGML_TYPE_Q8_0 ? (size_t) (K / 32) * 34u : (size_t) (K / 256) * 292u;
}

static inline bool repack_vl_1lane_ok(ggml_type ty) {
    return ty == GGML_TYPE_Q4_K || ty == GGML_TYPE_Q5_K || ty == GGML_TYPE_Q6_K || ty == GGML_TYPE_Q8_0;
}

static inline int64_t repack_nr_group(ggml_type wty) {
    return wty == GGML_TYPE_Q8_0 ? 4 : 8;
}

// Rows per L2-resident slab for T=9..16 verify-lane strip-mining (<= 256 KiB/core, aligned to
// repack_nr_group) so t0=8..16 hits L2 instead of re-reading weights from DRAM.
static inline int64_t repack_l2_strip(const ggml_tensor * w) {
    const int64_t nr_grp = repack_nr_group(w->type);
    const size_t rb = w->nb[1] > 0 ? w->nb[1] : 1u;
    const int64_t rows = (int64_t) ((256u * 1024u) / rb);
    const int64_t aligned = (rows / nr_grp) * nr_grp;
    return aligned > nr_grp ? aligned : nr_grp;
}

// Stream L1 strip buffer to DRAM via non-temporal `stnp` (zero L2 eviction of weights while
// preserving bit-exact logits in `Y` for callers such as `fg_verify_copy_row`).
static inline void fg_stream_store_f32(float * dst, const float * src, int64_t n) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    if ((((uintptr_t) dst & 15u) == 0)) {
        int64_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const float32x4_t v0 = vld1q_f32(src + i);
            const float32x4_t v1 = vld1q_f32(src + i + 4);
            asm volatile("stnp %q0, %q1, [%2]" :: "w"(v0), "w"(v1), "r"(dst + i) : "memory");
        }
        if (i < n) std::memcpy(dst + i, src + i, (size_t) (n - i) * sizeof(float));
        return;
    }
#endif
    std::memcpy(dst, src, (size_t) n * sizeof(float));
}

static inline void repack_quant_row(ggml_type wty, const float * x, void * y, int64_t K) {
    if (wty == GGML_TYPE_Q8_0) g_repack_ops.quant_row_q80(x, y, K);
    else                       g_repack_ops.quant_row_q8k(x, y, K);
}

static inline void repack_gemv(ggml_type wty, int K, float * s, const void * w, const void * a, int nc) {
    switch (wty) {
        case GGML_TYPE_Q4_K: g_repack_ops.gemv_q4k(K, s, 0, w, a, 1, nc); break;
        case GGML_TYPE_Q5_K: g_repack_ops.gemv_q5k(K, s, 0, w, a, 1, nc); break;
        case GGML_TYPE_Q6_K: g_repack_ops.gemv_q6k(K, s, 0, w, a, 1, nc); break;
        case GGML_TYPE_Q8_0: g_repack_ops.gemv_q80(K, s, 0, w, a, 1, nc); break;
        default: GGML_ABORT("repack_gemv: unsupported type");
    }
}

static inline void repack_gemm(ggml_type wty, int K, float * s, size_t bs, const void * w, const void * a, int nr, int nc) {
    switch (wty) {
        case GGML_TYPE_Q4_K: g_repack_ops.pf_gemm_q4k(K, s, bs, w, a, nr, nc); break;
        case GGML_TYPE_Q5_K: g_repack_ops.gemm_q5k(K, s, bs, w, a, nr, nc); break;
        case GGML_TYPE_Q6_K: g_repack_ops.pf_gemm_q6k(K, s, bs, w, a, nr, nc); break;
        case GGML_TYPE_Q8_0: g_repack_ops.gemm_q80(K, s, bs, w, a, nr, nc); break;
        default: GGML_ABORT("repack_gemm: unsupported type");
    }
}

#if defined(__ARM_NEON)
// 4-wide NEON vectorized sigmoid(x) = 1 / (1 + exp(-x)) via Cody-Waite range reduction,
// degree-5 minimax polynomial, and pipelined 2-step Newton-Raphson reciprocal (max abs error < 4e-7,
// avoiding non-pipelined vdivq_f32 across hc_mixed, conv_silu_fused, norm_gated, and fused decode).
static inline float32x4_t fg_neon_sigmoid_f32x4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    // z = clamp(-x, -80.0, 80.0) so exp(z) stays in [1.8e-35, 5.5e34] (no subnormals or NaN).
    float32x4_t z = vnegq_f32(x);
    z = vminq_f32(vmaxq_f32(z, vdupq_n_f32(-80.0f)), vdupq_n_f32(80.0f));
    const float32x4_t log2e  = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    float32x4_t n = vrndnq_f32(vmulq_f32(z, log2e));
    float32x4_t r = vfmsq_f32(vfmsq_f32(z, n, ln2_hi), n, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, r);
    p = vfmaq_f32(one,                       p, r);
    p = vfmaq_f32(one,                       p, r);
    int32x4_t ni = vcvtq_s32_f32(n);
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23));
    float32x4_t d = vfmaq_f32(one, p, pow2n);
    float32x4_t inv = vrecpeq_f32(d);
    inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
    inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
    return inv;
}

// 4x unrolled NEON FP64 sum-of-squares (8 independent accumulators saturate Oryon's 4 FP pipes).
static inline double fg_neon_sum_sq_f64(const float * x, int64_t n) {
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
    float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
    float64x2_t a4 = vdupq_n_f64(0.0), a5 = vdupq_n_f64(0.0);
    float64x2_t a6 = vdupq_n_f64(0.0), a7 = vdupq_n_f64(0.0);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t v0 = vld1q_f32(x + i + 0);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        const float32x4_t v2 = vld1q_f32(x + i + 8);
        const float32x4_t v3 = vld1q_f32(x + i + 12);
        const float64x2_t l0 = vcvt_f64_f32(vget_low_f32(v0)), h0 = vcvt_high_f64_f32(v0);
        const float64x2_t l1 = vcvt_f64_f32(vget_low_f32(v1)), h1 = vcvt_high_f64_f32(v1);
        const float64x2_t l2 = vcvt_f64_f32(vget_low_f32(v2)), h2 = vcvt_high_f64_f32(v2);
        const float64x2_t l3 = vcvt_f64_f32(vget_low_f32(v3)), h3 = vcvt_high_f64_f32(v3);
        a0 = vfmaq_f64(a0, l0, l0); a1 = vfmaq_f64(a1, h0, h0);
        a2 = vfmaq_f64(a2, l1, l1); a3 = vfmaq_f64(a3, h1, h1);
        a4 = vfmaq_f64(a4, l2, l2); a5 = vfmaq_f64(a5, h2, h2);
        a6 = vfmaq_f64(a6, l3, l3); a7 = vfmaq_f64(a7, h3, h3);
    }
    a0 = vaddq_f64(vaddq_f64(a0, a2), vaddq_f64(a4, a6));
    a1 = vaddq_f64(vaddq_f64(a1, a3), vaddq_f64(a5, a7));
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        const float64x2_t lo = vcvt_f64_f32(vget_low_f32(v));
        const float64x2_t hi = vcvt_high_f64_f32(v);
        a0 = vfmaq_f64(a0, lo, lo);
        a1 = vfmaq_f64(a1, hi, hi);
    }
    double sum = vaddvq_f64(vaddq_f64(a0, a1));
    for (; i < n; ++i) {
        double v = (double) x[i];
        sum += v * v;
    }
    return sum;
}
#endif

// S-c fused decode phases (model-free bitwise tests in flash-m3 selftest; wired behind fg_options.fuse)
#include "flash_fuse_hc.inc"
#include "flash_fuse_ffn.inc"
#include "flash_fuse_comb.inc"
#include "flash_fuse_gdn.inc"
#include "flash_fuse_attn.inc"
#include "flash_split_test.inc"  // chunked-prefill split test (model-free, fg_selftest_split)
#include "flash_mmcols_test.inc"  // F87: mul_mat w columns vs 1 column (model-free, fg_selftest_mm_cols)

namespace {

template <int KIND>
void expert_trampoline(ggml_tensor * dst, int ith, int nth, void * ud) {
    auto * call = (fg_ctx::Call *) ud;
    const ggml_tensor * src = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    fg_expert_call e;
    e.kind = KIND;
    e.il = call->il;
    e.ith = ith;
    e.nth = nth;
    const int nt_ids = (int) ids->ne[1];
    e.n_tokens = (call->c->lane_drop_enabled != 0)
        ? std::min<int>(nt_ids, std::max<int>(1, call->c->active_lanes.load(std::memory_order_relaxed)))
        : nt_ids;
    e.ids = (const int32_t *) ids->data;
    e.ids_nb1 = ids->nb[1];
    e.src = (const float *) src->data;
    e.src_nb1 = src->nb[1];
    e.src_nb2 = src->nb[2];
    e.dst = (float *) dst->data;
    e.dst_nb1 = dst->nb[1];
    e.dst_nb2 = dst->nb[2];
    GGML_ASSERT(src->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t));
    call->c->expert_fn(&e, call->c->expert_ud);
}

// Schedule-inverted expert phase trampoline where `dst` is a 1-float ordering token and `dst->src[3]`
// is the shared `[embd, active, nt]` expert output tensor written in-place across PREP_STEAL / HMX_COLLECT / TAIL.
template<int KIND>
void expert_inplace_trampoline(ggml_tensor * dst, int ith, int nth, void * ud) {
    auto * call = (fg_ctx::Call *) ud;
    const ggml_tensor * src     = dst->src[0];
    const ggml_tensor * ids     = dst->src[1];
    ggml_tensor * exp_out       = dst->src[3];
    fg_expert_call e;
    e.kind = KIND;
    e.il = call->il;
    e.ith = ith;
    e.nth = nth;
    e.n_tokens = (int) ids->ne[1];
    e.ids = (const int32_t *) ids->data;
    e.ids_nb1 = ids->nb[1];
    e.src = (const float *) src->data;
    e.src_nb1 = src->nb[1];
    e.src_nb2 = src->nb[2];
    e.dst = (float *) exp_out->data;
    e.dst_nb1 = exp_out->nb[1];
    e.dst_nb2 = exp_out->nb[2];
    GGML_ASSERT(src->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t));
    call->c->expert_fn(&e, call->c->expert_ud);
    if (ith == 0 && dst->data) ((float *) dst->data)[0] = 0.0f;
}


// ---- fixed-chunk attention (fg_options.fixed_attn): one query row's softmax(QK^T)V over the KV
// cells in FIXED blocks of FG_ATTN_BLOCK cells, merged in block order. Independent of the thread
// count and of how many rows are evaluated together (decode == MTP verify per row, by construction).
// Per cell: production's K vec_dot (Q as f16, f16 K) and scale/mask as ggml's flash-attention; the
// V accumulator is f32 (production's decode path accumulates in f16): within noise, not bitwise.
constexpr int64_t FG_ATTN_BLOCK = 256;

// acc[0..DV) = sum_j p[j] * V[cells[j]][0..DV) (V f16, row stride vnb1 bytes, already offset to the kv head).
// Cell order is fixed, so the result depends only on the block's own inputs. NEON: 64-float chunks held
// in 16 float32x4 accumulators, V converted from f16 on the fly. Scalar path for other DV or no NEON.
// mode 1 online update for one cell, the exact expressions of the original loop (so results are bitwise those of
// tickets 002-010): vf = the V row in f32, acc rescaled when the max grows
static inline void attn_online_step(float s, const ggml_fp16_t * vd, float * vf, float * acc, int64_t DV, float & M, float & S) {
    const float Mold = M;
    float ms = 1.0f, vs = 1.0f;
    if (s > M) {
        M = s;
        ms = expf(Mold - M);
    } else {
        vs = expf(s - M);
    }
    ggml_fp16_to_fp32_row(vd, vf, DV);
    if (ms != 1.0f) for (int64_t i = 0; i < DV; ++i) acc[i] *= ms;
    for (int64_t i = 0; i < DV; ++i) acc[i] += vf[i] * vs;
    S = S * ms + vs;
}
static std::vector<float> & attn_vf(int64_t n) {
    thread_local std::vector<float> v;
    if ((int64_t) v.size() < n) v.resize(n);
    return v;
}

// Qwen4 keeps queries in f32 (converting queries to f16 shifts routing in later layers).
// GQA-shared NEON two-pass f32-Q attention:
// - Scans each token's mask ONCE (instead of 16x per query head) to collect active KV indices.
// - Shares each loaded f16 K and V row across all `groups` query heads (GQA=8 for Qwen4-35B)
//   in register chunks, converting f16->f32 once per KV row instead of 8x.
// - For few tokens (decode / verify), splits active KV positions into fixed 256-cell blocks
//   across threads using `FuseBarrier` userdata and merges in deterministic block order
//   (thread-count and batch-size invariant). For many tokens (prefill), each thread handles
//   whole (token, kv_head) pairs with zero barrier overhead.

#if defined(__ARM_NEON)
// 4-wide NEON vectorized exp(x) via Cody-Waite range reduction and degree-5 minimax polynomial (< 3e-7 rel error).
static inline float32x4_t fg_neon_exp_f32x4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t z = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-88.0f)), vdupq_n_f32(88.0f));
    const float32x4_t log2e  = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    float32x4_t n = vrndnq_f32(vmulq_f32(z, log2e));
    float32x4_t r = vfmsq_f32(vfmsq_f32(z, n, ln2_hi), n, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, r);
    p = vfmaq_f32(one,                       p, r);
    p = vfmaq_f32(one,                       p, r);
    int32x4_t ni = vcvtq_s32_f32(n);
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23));
    return vmulq_f32(p, pow2n);
}
#endif

// Scan F16 attention mask [n_kv] collecting all non-(-inf) positions and biases.
// Uses 8-wide NEON 0xFC00 (-INFINITY) fast skip for sparse QSA masks (~97% masked at 64K ctx).
static inline void qwen4_scan_active_mask(
    const ggml_fp16_t * allowed, int64_t n_kv,
    std::vector<int32_t> & act_pos, std::vector<float> & act_bias) {
    act_pos.clear();
    act_bias.clear();
    const uint16_t * raw = reinterpret_cast<const uint16_t *>(allowed);
    int64_t pos = 0;
#if defined(__ARM_NEON)
    const uint16x8_t v_ninf = vdupq_n_u16(0xFC00u);
    for (; pos + 8 <= n_kv; pos += 8) {
        const uint16x8_t v = vld1q_u16(raw + pos);
        if (vminvq_u16(vceqq_u16(v, v_ninf)) == 0xFFFFu) continue;
        for (int64_t k = 0; k < 8; ++k) {
            const uint16_t h = raw[pos + k];
            if (h != 0xFC00u) {
                act_pos.push_back((int32_t) (pos + k));
                act_bias.push_back(h == 0u ? 0.0f : ggml_fp16_to_fp32(allowed[pos + k]));
            }
        }
    }
#endif
    for (; pos < n_kv; ++pos) {
        const uint16_t h = raw[pos];
        if (h != 0xFC00u) {
            act_pos.push_back((int32_t) pos);
            act_bias.push_back(h == 0u ? 0.0f : ggml_fp16_to_fp32(allowed[pos]));
        }
    }
}

static inline void qwen4_dequant_q80_row(const uint8_t * src, float * dst, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b) {
        const uint8_t * blk = src + (size_t) b * 34;
        ggml_fp16_t dh;
        std::memcpy(&dh, blk, sizeof(dh));
        const float d = ggml_fp16_to_fp32(dh);
        const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
        for (int k = 0; k < 32; ++k) dst[b * 32 + k] = d * (float) qs[k];
    }
}

static inline void qwen4_dequant_q40_row(const uint8_t * src, float * dst, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b) {
        const uint8_t * blk = src + (size_t) b * 18;
        ggml_fp16_t dh;
        std::memcpy(&dh, blk, sizeof(dh));
        const float d = ggml_fp16_to_fp32(dh);
        const uint8_t * qs = blk + 2;
        for (int k = 0; k < 16; ++k) {
            dst[b * 32 + k]      = d * (float) ((int) (qs[k] & 0x0Fu) - 8);
            dst[b * 32 + 16 + k] = d * (float) ((int) (qs[k] >> 4) - 8);
        }
    }
}

static inline __attribute__((always_inline)) void fg_prfm_l1strm(const void * p) {
#if defined(__aarch64__)
    asm volatile("prfm pldl1strm, [%0]" :: "r"(p));
#else
    __builtin_prefetch(p, 0, 0);
#endif
}

static inline void fg_prfm_kv_row(const void * p, size_t bytes) {
    const uint8_t * b = static_cast<const uint8_t *>(p);
    for (size_t off = 0; off < bytes; off += 64) {
        fg_prfm_l1strm(b + off);
    }
}

static inline void qwen4_attn_block_gqa(
    const float * const * qs, int64_t groups,
    const char * kbase, size_t knb1,
    const char * vbase, size_t vnb1,
    const int32_t * pos, const float * bias, int64_t nc,
    float scale, bool is_q80, float * out_M, float * out_S, float * out_O, size_t out_O_stride,
    bool v_q40 = false
) {
    constexpr int64_t MAX_G = 16;
    if (nc == 0) {
        for (int64_t q = 0; q < groups; ++q) {
            out_M[q] = -INFINITY;
            out_S[q] = 0.0f;
            std::fill(out_O + q * out_O_stride, out_O + q * out_O_stride + HEAD_D, 0.0f);
        }
        return;
    }
#if defined(__ARM_NEON)
    // Register-clean GQA=8 fast path (Qwen4-35B-A3B: 16 Q heads / 2 KV heads, HEAD_D=256):
    // Eliminates register spilling from a[16][8] (128 regs -> 20 regs) and shares KV loads + NEON exp across 8 Q heads.
    if (groups == 8 && nc <= 256) {
        alignas(64) float sco[8 * 256];
        const float * q0 = qs[0], * q1 = qs[1], * q2 = qs[2], * q3 = qs[3];
        const float * q4 = qs[4], * q5 = qs[5], * q6 = qs[6], * q7 = qs[7];
        float M[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (is_q80) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            // Normalize each 32-dim block of the 8 query heads into [-1, 1] FP16 once per block
            // (4 KiB in L1D, 11-bit mantissa, zero overflow: |sum_32| <= 32 * 127 = 4064 << 65504),
            // then widen int8 K -> exact FP16 in 4 insns and run 8-wide vfmaq_f16 (2x FMA throughput,
            // < 2e-4 relative error vs F32, strictly within reorder class).
            alignas(64) float16_t qh[8][HEAD_D];
            alignas(64) float qd[HEAD_D / 32][8];
            for (int q = 0; q < 8; ++q) {
                const float * qp = qs[q];
                for (int64_t blk_i = 0; blk_i < HEAD_D / 32; ++blk_i) {
                    const float * bp = qp + blk_i * 32;
                    float32x4_t vm0 = vabsq_f32(vld1q_f32(bp + 0));
                    float32x4_t vm1 = vabsq_f32(vld1q_f32(bp + 4));
                    float32x4_t vm2 = vabsq_f32(vld1q_f32(bp + 8));
                    float32x4_t vm3 = vabsq_f32(vld1q_f32(bp + 12));
                    vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(bp + 16)));
                    vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(bp + 20)));
                    vm2 = vmaxq_f32(vm2, vabsq_f32(vld1q_f32(bp + 24)));
                    vm3 = vmaxq_f32(vm3, vabsq_f32(vld1q_f32(bp + 28)));
                    const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
                    qd[blk_i][q] = amax;
                    const float32x4_t vinv = vdupq_n_f32(amax > 0.0f ? (1.0f / amax) : 0.0f);
                    float16_t * dst_h = qh[q] + blk_i * 32;
                    for (int off = 0; off < 32; off += 8) {
                        const float16x4_t lo = vcvt_f16_f32(vmulq_f32(vld1q_f32(bp + off + 0), vinv));
                        const float16x4_t hi = vcvt_f16_f32(vmulq_f32(vld1q_f32(bp + off + 4), vinv));
                        vst1q_f16(dst_h + off, vcombine_f16(lo, hi));
                    }
                }
            }
            for (int64_t j = 0; j < nc; ++j) {
                if (j + 2 < nc) {
                    fg_prfm_kv_row(kbase + (size_t) pos[j + 2] * knb1, 272);
                }
                const uint8_t * kb = reinterpret_cast<const uint8_t *>(kbase + (size_t) pos[j] * knb1);
                float32x4_t acc03 = vdupq_n_f32(0.0f), acc47 = vdupq_n_f32(0.0f);
                for (int64_t blk_i = 0; blk_i < HEAD_D / 32; ++blk_i) {
                    const uint8_t * blk = kb + (size_t) blk_i * 34;
                    float16_t dh;
                    std::memcpy(&dh, blk, sizeof(dh));
                    const float dk = (float) dh;
                    const int8_t * qs8 = reinterpret_cast<const int8_t *>(blk + 2);
                    const int64_t i0 = blk_i * 32;
                    const int8x16_t k0 = vld1q_s8(qs8 + 0);
                    const int8x16_t k1 = vld1q_s8(qs8 + 16);
                    const float16x8_t kv0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(k0)));
                    const float16x8_t kv1 = vcvtq_f16_s16(vmovl_s8(vget_high_s8(k0)));
                    const float16x8_t kv2 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(k1)));
                    const float16x8_t kv3 = vcvtq_f16_s16(vmovl_s8(vget_high_s8(k1)));
                    auto dot_h = [&](const float16_t * qp) -> float32x4_t {
                        float16x8_t b = vmulq_f16(kv0, vld1q_f16(qp + 0));
                        b = vfmaq_f16(b, kv1, vld1q_f16(qp + 8));
                        b = vfmaq_f16(b, kv2, vld1q_f16(qp + 16));
                        b = vfmaq_f16(b, kv3, vld1q_f16(qp + 24));
                        return vaddq_f32(vcvt_f32_f16(vget_low_f16(b)), vcvt_f32_f16(vget_high_f16(b)));
                    };
                    const float32x4_t r0 = dot_h(qh[0] + i0);
                    const float32x4_t r1 = dot_h(qh[1] + i0);
                    const float32x4_t r2 = dot_h(qh[2] + i0);
                    const float32x4_t r3 = dot_h(qh[3] + i0);
                    const float32x4_t r4 = dot_h(qh[4] + i0);
                    const float32x4_t r5 = dot_h(qh[5] + i0);
                    const float32x4_t r6 = dot_h(qh[6] + i0);
                    const float32x4_t r7 = dot_h(qh[7] + i0);
                    const float32x4_t sum03 = vpaddq_f32(vpaddq_f32(r0, r1), vpaddq_f32(r2, r3));
                    const float32x4_t sum47 = vpaddq_f32(vpaddq_f32(r4, r5), vpaddq_f32(r6, r7));
                    acc03 = vfmaq_f32(acc03, sum03, vmulq_n_f32(vld1q_f32(&qd[blk_i][0]), dk));
                    acc47 = vfmaq_f32(acc47, sum47, vmulq_n_f32(vld1q_f32(&qd[blk_i][4]), dk));
                }
                const float b = bias ? bias[j] : 0.0f;
                const float32x4_t s03 = vfmaq_n_f32(vdupq_n_f32(b), acc03, scale);
                const float32x4_t s47 = vfmaq_n_f32(vdupq_n_f32(b), acc47, scale);
                float s[8];
                vst1q_f32(s + 0, s03);
                vst1q_f32(s + 4, s47);
                for (int q = 0; q < 8; ++q) {
                    sco[q * nc + j] = s[q];
                    if (s[q] > M[q]) M[q] = s[q];
                }
            }
#else
            for (int64_t j = 0; j < nc; ++j) {
                if (j + 2 < nc) {
                    fg_prfm_kv_row(kbase + (size_t) pos[j + 2] * knb1, 272);
                }
                const uint8_t * kb = reinterpret_cast<const uint8_t *>(kbase + (size_t) pos[j] * knb1);
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                float32x4_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
                for (int64_t blk_i = 0; blk_i < HEAD_D / 32; ++blk_i) {
                    const uint8_t * blk = kb + (size_t) blk_i * 34;
                    float16_t dh;
                    std::memcpy(&dh, blk, sizeof(dh));
                    const float d = (float) dh;
                    const int8_t * qs8 = reinterpret_cast<const int8_t *>(blk + 2);
                    const int64_t i0 = blk_i * 32;

                    const int8x16_t k0 = vld1q_s8(qs8 + 0);
                    const int16x8_t s0 = vmovl_s8(vget_low_s8(k0));
                    const int16x8_t s1 = vmovl_s8(vget_high_s8(k0));
                    const float32x4_t kv0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0)));
                    const float32x4_t kv1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0)));
                    const float32x4_t kv2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1)));
                    const float32x4_t kv3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1)));
                    float32x4_t b0 = vmulq_f32(kv0, vld1q_f32(q0 + i0 + 0));
                    b0 = vfmaq_f32(b0, kv1, vld1q_f32(q0 + i0 + 4));
                    b0 = vfmaq_f32(b0, kv2, vld1q_f32(q0 + i0 + 8));
                    b0 = vfmaq_f32(b0, kv3, vld1q_f32(q0 + i0 + 12));
                    float32x4_t b1 = vmulq_f32(kv0, vld1q_f32(q1 + i0 + 0));
                    b1 = vfmaq_f32(b1, kv1, vld1q_f32(q1 + i0 + 4));
                    b1 = vfmaq_f32(b1, kv2, vld1q_f32(q1 + i0 + 8));
                    b1 = vfmaq_f32(b1, kv3, vld1q_f32(q1 + i0 + 12));
                    float32x4_t b2 = vmulq_f32(kv0, vld1q_f32(q2 + i0 + 0));
                    b2 = vfmaq_f32(b2, kv1, vld1q_f32(q2 + i0 + 4));
                    b2 = vfmaq_f32(b2, kv2, vld1q_f32(q2 + i0 + 8));
                    b2 = vfmaq_f32(b2, kv3, vld1q_f32(q2 + i0 + 12));
                    float32x4_t b3 = vmulq_f32(kv0, vld1q_f32(q3 + i0 + 0));
                    b3 = vfmaq_f32(b3, kv1, vld1q_f32(q3 + i0 + 4));
                    b3 = vfmaq_f32(b3, kv2, vld1q_f32(q3 + i0 + 8));
                    b3 = vfmaq_f32(b3, kv3, vld1q_f32(q3 + i0 + 12));
                    float32x4_t b4 = vmulq_f32(kv0, vld1q_f32(q4 + i0 + 0));
                    b4 = vfmaq_f32(b4, kv1, vld1q_f32(q4 + i0 + 4));
                    b4 = vfmaq_f32(b4, kv2, vld1q_f32(q4 + i0 + 8));
                    b4 = vfmaq_f32(b4, kv3, vld1q_f32(q4 + i0 + 12));
                    float32x4_t b5 = vmulq_f32(kv0, vld1q_f32(q5 + i0 + 0));
                    b5 = vfmaq_f32(b5, kv1, vld1q_f32(q5 + i0 + 4));
                    b5 = vfmaq_f32(b5, kv2, vld1q_f32(q5 + i0 + 8));
                    b5 = vfmaq_f32(b5, kv3, vld1q_f32(q5 + i0 + 12));
                    float32x4_t b6 = vmulq_f32(kv0, vld1q_f32(q6 + i0 + 0));
                    b6 = vfmaq_f32(b6, kv1, vld1q_f32(q6 + i0 + 4));
                    b6 = vfmaq_f32(b6, kv2, vld1q_f32(q6 + i0 + 8));
                    b6 = vfmaq_f32(b6, kv3, vld1q_f32(q6 + i0 + 12));
                    float32x4_t b7 = vmulq_f32(kv0, vld1q_f32(q7 + i0 + 0));
                    b7 = vfmaq_f32(b7, kv1, vld1q_f32(q7 + i0 + 4));
                    b7 = vfmaq_f32(b7, kv2, vld1q_f32(q7 + i0 + 8));
                    b7 = vfmaq_f32(b7, kv3, vld1q_f32(q7 + i0 + 12));

                    const int8x16_t k1 = vld1q_s8(qs8 + 16);
                    const int16x8_t s2 = vmovl_s8(vget_low_s8(k1));
                    const int16x8_t s3 = vmovl_s8(vget_high_s8(k1));
                    const float32x4_t kv4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2)));
                    const float32x4_t kv5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2)));
                    const float32x4_t kv6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3)));
                    const float32x4_t kv7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3)));
                    b0 = vfmaq_f32(b0, kv4, vld1q_f32(q0 + i0 + 16));
                    b0 = vfmaq_f32(b0, kv5, vld1q_f32(q0 + i0 + 20));
                    b0 = vfmaq_f32(b0, kv6, vld1q_f32(q0 + i0 + 24));
                    b0 = vfmaq_f32(b0, kv7, vld1q_f32(q0 + i0 + 28));
                    b1 = vfmaq_f32(b1, kv4, vld1q_f32(q1 + i0 + 16));
                    b1 = vfmaq_f32(b1, kv5, vld1q_f32(q1 + i0 + 20));
                    b1 = vfmaq_f32(b1, kv6, vld1q_f32(q1 + i0 + 24));
                    b1 = vfmaq_f32(b1, kv7, vld1q_f32(q1 + i0 + 28));
                    b2 = vfmaq_f32(b2, kv4, vld1q_f32(q2 + i0 + 16));
                    b2 = vfmaq_f32(b2, kv5, vld1q_f32(q2 + i0 + 20));
                    b2 = vfmaq_f32(b2, kv6, vld1q_f32(q2 + i0 + 24));
                    b2 = vfmaq_f32(b2, kv7, vld1q_f32(q2 + i0 + 28));
                    b3 = vfmaq_f32(b3, kv4, vld1q_f32(q3 + i0 + 16));
                    b3 = vfmaq_f32(b3, kv5, vld1q_f32(q3 + i0 + 20));
                    b3 = vfmaq_f32(b3, kv6, vld1q_f32(q3 + i0 + 24));
                    b3 = vfmaq_f32(b3, kv7, vld1q_f32(q3 + i0 + 28));
                    b4 = vfmaq_f32(b4, kv4, vld1q_f32(q4 + i0 + 16));
                    b4 = vfmaq_f32(b4, kv5, vld1q_f32(q4 + i0 + 20));
                    b4 = vfmaq_f32(b4, kv6, vld1q_f32(q4 + i0 + 24));
                    b4 = vfmaq_f32(b4, kv7, vld1q_f32(q4 + i0 + 28));
                    b5 = vfmaq_f32(b5, kv4, vld1q_f32(q5 + i0 + 16));
                    b5 = vfmaq_f32(b5, kv5, vld1q_f32(q5 + i0 + 20));
                    b5 = vfmaq_f32(b5, kv6, vld1q_f32(q5 + i0 + 24));
                    b5 = vfmaq_f32(b5, kv7, vld1q_f32(q5 + i0 + 28));
                    b6 = vfmaq_f32(b6, kv4, vld1q_f32(q6 + i0 + 16));
                    b6 = vfmaq_f32(b6, kv5, vld1q_f32(q6 + i0 + 20));
                    b6 = vfmaq_f32(b6, kv6, vld1q_f32(q6 + i0 + 24));
                    b6 = vfmaq_f32(b6, kv7, vld1q_f32(q6 + i0 + 28));
                    b7 = vfmaq_f32(b7, kv4, vld1q_f32(q7 + i0 + 16));
                    b7 = vfmaq_f32(b7, kv5, vld1q_f32(q7 + i0 + 20));
                    b7 = vfmaq_f32(b7, kv6, vld1q_f32(q7 + i0 + 24));
                    b7 = vfmaq_f32(b7, kv7, vld1q_f32(q7 + i0 + 28));

                    a0 = vfmaq_n_f32(a0, b0, d); a1 = vfmaq_n_f32(a1, b1, d);
                    a2 = vfmaq_n_f32(a2, b2, d); a3 = vfmaq_n_f32(a3, b3, d);
                    a4 = vfmaq_n_f32(a4, b4, d); a5 = vfmaq_n_f32(a5, b5, d);
                    a6 = vfmaq_n_f32(a6, b6, d); a7 = vfmaq_n_f32(a7, b7, d);
                }
                const float b = bias ? bias[j] : 0.0f;
                const float32x4_t s03 = vfmaq_n_f32(vdupq_n_f32(b), vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)), scale);
                const float32x4_t s47 = vfmaq_n_f32(vdupq_n_f32(b), vpaddq_f32(vpaddq_f32(a4, a5), vpaddq_f32(a6, a7)), scale);
                float s[8];
                vst1q_f32(s + 0, s03);
                vst1q_f32(s + 4, s47);
                for (int q = 0; q < 8; ++q) {
                    sco[q * nc + j] = s[q];
                    if (s[q] > M[q]) M[q] = s[q];
                }
            }
#endif
        } else {
            for (int64_t j = 0; j < nc; ++j) {
                if (j + 2 < nc) {
                    fg_prfm_kv_row(kbase + (size_t) pos[j + 2] * knb1, HEAD_D * sizeof(float16_t));
                }
                const float16_t * kh = reinterpret_cast<const float16_t *>(kbase + (size_t) pos[j] * knb1);
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                float32x4_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
                for (int64_t i = 0; i < HEAD_D; i += 8) {
                    const float16x8_t kh8 = vld1q_f16(kh + i);
                    const float32x4_t kv0 = vcvt_f32_f16(vget_low_f16(kh8));
                    const float32x4_t kv1 = vcvt_f32_f16(vget_high_f16(kh8));
                    a0 = vfmaq_f32(a0, kv0, vld1q_f32(q0 + i)); a0 = vfmaq_f32(a0, kv1, vld1q_f32(q0 + i + 4));
                    a1 = vfmaq_f32(a1, kv0, vld1q_f32(q1 + i)); a1 = vfmaq_f32(a1, kv1, vld1q_f32(q1 + i + 4));
                    a2 = vfmaq_f32(a2, kv0, vld1q_f32(q2 + i)); a2 = vfmaq_f32(a2, kv1, vld1q_f32(q2 + i + 4));
                    a3 = vfmaq_f32(a3, kv0, vld1q_f32(q3 + i)); a3 = vfmaq_f32(a3, kv1, vld1q_f32(q3 + i + 4));
                    a4 = vfmaq_f32(a4, kv0, vld1q_f32(q4 + i)); a4 = vfmaq_f32(a4, kv1, vld1q_f32(q4 + i + 4));
                    a5 = vfmaq_f32(a5, kv0, vld1q_f32(q5 + i)); a5 = vfmaq_f32(a5, kv1, vld1q_f32(q5 + i + 4));
                    a6 = vfmaq_f32(a6, kv0, vld1q_f32(q6 + i)); a6 = vfmaq_f32(a6, kv1, vld1q_f32(q6 + i + 4));
                    a7 = vfmaq_f32(a7, kv0, vld1q_f32(q7 + i)); a7 = vfmaq_f32(a7, kv1, vld1q_f32(q7 + i + 4));
                }
                const float b = bias ? bias[j] : 0.0f;
                const float32x4_t s03 = vfmaq_n_f32(vdupq_n_f32(b), vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)), scale);
                const float32x4_t s47 = vfmaq_n_f32(vdupq_n_f32(b), vpaddq_f32(vpaddq_f32(a4, a5), vpaddq_f32(a6, a7)), scale);
                float s[8];
                vst1q_f32(s + 0, s03);
                vst1q_f32(s + 4, s47);
                for (int q = 0; q < 8; ++q) {
                    sco[q * nc + j] = s[q];
                    if (s[q] > M[q]) M[q] = s[q];
                }
            }
        }
        for (int q = 0; q < 8; ++q) {
            float * sq = sco + q * nc;
            const float mq = M[q];
            const float32x4_t vmq = vdupq_n_f32(mq);
            float32x4_t vsum = vdupq_n_f32(0.0f);
            int64_t j = 0;
            for (; j + 4 <= nc; j += 4) {
                const float32x4_t w = fg_neon_exp_f32x4(vsubq_f32(vld1q_f32(sq + j), vmq));
                vst1q_f32(sq + j, w);
                vsum = vaddq_f32(vsum, w);
            }
            float S = vaddvq_f32(vsum);
            for (; j < nc; ++j) {
                const float w = expf(sq[j] - mq);
                sq[j] = w;
                S += w;
            }
            out_M[q] = mq;
            out_S[q] = S;
        }
        // Single-pass L1-striped V dequant (16 rows x 256 dims = 16 KiB in L1D): reads each V row
        // ONCE sequentially instead of 32 times per block, and matches qwen4_attn_block_gqa_qt4 bitwise.
        alignas(64) float sco_t[256 * 8];
        for (int64_t j = 0; j < nc; ++j) {
            float * st = sco_t + j * 8;
            for (int q = 0; q < 8; ++q) st[q] = sco[q * nc + j];
        }
        if (is_q80) {
            alignas(64) float vf[16][HEAD_D];
            const uint8x16_t mask4 = vdupq_n_u8(0x0Fu);
            const int8x16_t sub8 = vdupq_n_s8(8);
            for (int64_t j0 = 0; j0 < nc; j0 += 16) {
                const int64_t nj = std::min<int64_t>(16, nc - j0);
                for (int64_t jj = 0; jj < nj; ++jj) {
                    if (j0 + jj + 2 < nc) {
                        fg_prfm_kv_row(vbase + (size_t) pos[j0 + jj + 2] * vnb1, v_q40 ? 144 : 272);
                    }
                    const uint8_t * vr = reinterpret_cast<const uint8_t *>(vbase + (size_t) pos[j0 + jj] * vnb1);
                    float * dst_v = vf[jj];
                    if (v_q40) {
                        for (int64_t bi = 0; bi < HEAD_D / 32; ++bi) {
                            const uint8_t * blk = vr + (size_t) bi * 18;
                            float16_t dh;
                            std::memcpy(&dh, blk, sizeof(dh));
                            const float32x4_t vd = vdupq_n_f32((float) dh);
                            const uint8x16_t q4 = vld1q_u8(blk + 2);
                            const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, mask4)), sub8);
                            const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), sub8);
                            const int16x8_t s0 = vmovl_s8(vget_low_s8(q0));
                            const int16x8_t s1 = vmovl_s8(vget_high_s8(q0));
                            const int16x8_t s2 = vmovl_s8(vget_low_s8(q1));
                            const int16x8_t s3 = vmovl_s8(vget_high_s8(q1));
                            float * dv = dst_v + bi * 32;
                            vst1q_f32(dv + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
                            vst1q_f32(dv + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
                            vst1q_f32(dv + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
                            vst1q_f32(dv + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
                            vst1q_f32(dv + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
                            vst1q_f32(dv + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
                            vst1q_f32(dv + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
                            vst1q_f32(dv + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
                        }
                    } else {
                        for (int64_t bi = 0; bi < HEAD_D / 32; ++bi) {
                            const uint8_t * blk = vr + (size_t) bi * 34;
                            float16_t dh;
                            std::memcpy(&dh, blk, sizeof(dh));
                            const float32x4_t vd = vdupq_n_f32((float) dh);
                            const int8_t * qs8 = reinterpret_cast<const int8_t *>(blk + 2);
                            const int8x16_t q0 = vld1q_s8(qs8 + 0);
                            const int8x16_t q1 = vld1q_s8(qs8 + 16);
                            const int16x8_t s0 = vmovl_s8(vget_low_s8(q0));
                            const int16x8_t s1 = vmovl_s8(vget_high_s8(q0));
                            const int16x8_t s2 = vmovl_s8(vget_low_s8(q1));
                            const int16x8_t s3 = vmovl_s8(vget_high_s8(q1));
                            float * dv = dst_v + bi * 32;
                            vst1q_f32(dv + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
                            vst1q_f32(dv + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
                            vst1q_f32(dv + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
                            vst1q_f32(dv + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
                            vst1q_f32(dv + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
                            vst1q_f32(dv + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
                            vst1q_f32(dv + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
                            vst1q_f32(dv + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
                        }
                    }
                }
                for (int64_t i0 = 0; i0 < HEAD_D; i0 += 8) {
                    float32x4_t a00, a01, a10, a11, a20, a21, a30, a31;
                    float32x4_t a40, a41, a50, a51, a60, a61, a70, a71;
                    if (j0 == 0) {
                        a00 = a01 = a10 = a11 = a20 = a21 = a30 = a31 = vdupq_n_f32(0.0f);
                        a40 = a41 = a50 = a51 = a60 = a61 = a70 = a71 = vdupq_n_f32(0.0f);
                    } else {
                        a00 = vld1q_f32(out_O + (size_t) 0 * out_O_stride + i0 + 0); a01 = vld1q_f32(out_O + (size_t) 0 * out_O_stride + i0 + 4);
                        a10 = vld1q_f32(out_O + (size_t) 1 * out_O_stride + i0 + 0); a11 = vld1q_f32(out_O + (size_t) 1 * out_O_stride + i0 + 4);
                        a20 = vld1q_f32(out_O + (size_t) 2 * out_O_stride + i0 + 0); a21 = vld1q_f32(out_O + (size_t) 2 * out_O_stride + i0 + 4);
                        a30 = vld1q_f32(out_O + (size_t) 3 * out_O_stride + i0 + 0); a31 = vld1q_f32(out_O + (size_t) 3 * out_O_stride + i0 + 4);
                        a40 = vld1q_f32(out_O + (size_t) 4 * out_O_stride + i0 + 0); a41 = vld1q_f32(out_O + (size_t) 4 * out_O_stride + i0 + 4);
                        a50 = vld1q_f32(out_O + (size_t) 5 * out_O_stride + i0 + 0); a51 = vld1q_f32(out_O + (size_t) 5 * out_O_stride + i0 + 4);
                        a60 = vld1q_f32(out_O + (size_t) 6 * out_O_stride + i0 + 0); a61 = vld1q_f32(out_O + (size_t) 6 * out_O_stride + i0 + 4);
                        a70 = vld1q_f32(out_O + (size_t) 7 * out_O_stride + i0 + 0); a71 = vld1q_f32(out_O + (size_t) 7 * out_O_stride + i0 + 4);
                    }
                    for (int64_t jj = 0; jj < nj; ++jj) {
                        const float32x4_t v0 = vld1q_f32(vf[jj] + i0 + 0);
                        const float32x4_t v1 = vld1q_f32(vf[jj] + i0 + 4);
                        const float32x4_t wlo = vld1q_f32(sco_t + (j0 + jj) * 8 + 0);
                        const float32x4_t whi = vld1q_f32(sco_t + (j0 + jj) * 8 + 4);
                        a00 = vfmaq_laneq_f32(a00, v0, wlo, 0); a01 = vfmaq_laneq_f32(a01, v1, wlo, 0);
                        a10 = vfmaq_laneq_f32(a10, v0, wlo, 1); a11 = vfmaq_laneq_f32(a11, v1, wlo, 1);
                        a20 = vfmaq_laneq_f32(a20, v0, wlo, 2); a21 = vfmaq_laneq_f32(a21, v1, wlo, 2);
                        a30 = vfmaq_laneq_f32(a30, v0, wlo, 3); a31 = vfmaq_laneq_f32(a31, v1, wlo, 3);
                        a40 = vfmaq_laneq_f32(a40, v0, whi, 0); a41 = vfmaq_laneq_f32(a41, v1, whi, 0);
                        a50 = vfmaq_laneq_f32(a50, v0, whi, 1); a51 = vfmaq_laneq_f32(a51, v1, whi, 1);
                        a60 = vfmaq_laneq_f32(a60, v0, whi, 2); a61 = vfmaq_laneq_f32(a61, v1, whi, 2);
                        a70 = vfmaq_laneq_f32(a70, v0, whi, 3); a71 = vfmaq_laneq_f32(a71, v1, whi, 3);
                    }
                    vst1q_f32(out_O + (size_t) 0 * out_O_stride + i0 + 0, a00); vst1q_f32(out_O + (size_t) 0 * out_O_stride + i0 + 4, a01);
                    vst1q_f32(out_O + (size_t) 1 * out_O_stride + i0 + 0, a10); vst1q_f32(out_O + (size_t) 1 * out_O_stride + i0 + 4, a11);
                    vst1q_f32(out_O + (size_t) 2 * out_O_stride + i0 + 0, a20); vst1q_f32(out_O + (size_t) 2 * out_O_stride + i0 + 4, a21);
                    vst1q_f32(out_O + (size_t) 3 * out_O_stride + i0 + 0, a30); vst1q_f32(out_O + (size_t) 3 * out_O_stride + i0 + 4, a31);
                    vst1q_f32(out_O + (size_t) 4 * out_O_stride + i0 + 0, a40); vst1q_f32(out_O + (size_t) 4 * out_O_stride + i0 + 4, a41);
                    vst1q_f32(out_O + (size_t) 5 * out_O_stride + i0 + 0, a50); vst1q_f32(out_O + (size_t) 5 * out_O_stride + i0 + 4, a51);
                    vst1q_f32(out_O + (size_t) 6 * out_O_stride + i0 + 0, a60); vst1q_f32(out_O + (size_t) 6 * out_O_stride + i0 + 4, a61);
                    vst1q_f32(out_O + (size_t) 7 * out_O_stride + i0 + 0, a70); vst1q_f32(out_O + (size_t) 7 * out_O_stride + i0 + 4, a71);
                }
            }
        } else {
            for (int64_t i0 = 0; i0 < HEAD_D; i0 += 8) {
                float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00;
                float32x4_t a10 = a00, a11 = a00;
                float32x4_t a20 = a00, a21 = a00;
                float32x4_t a30 = a00, a31 = a00;
                float32x4_t a40 = a00, a41 = a00;
                float32x4_t a50 = a00, a51 = a00;
                float32x4_t a60 = a00, a61 = a00;
                float32x4_t a70 = a00, a71 = a00;
                for (int64_t j = 0; j < nc; ++j) {
                    const float16_t * vh = reinterpret_cast<const float16_t *>(vbase + (size_t) pos[j] * vnb1) + i0;
                    const float16x8_t h0 = vld1q_f16(vh);
                    const float32x4_t v0 = vcvt_f32_f16(vget_low_f16(h0));
                    const float32x4_t v1 = vcvt_f32_f16(vget_high_f16(h0));
                    const float32x4_t wlo = vld1q_f32(sco_t + j * 8 + 0);
                    const float32x4_t whi = vld1q_f32(sco_t + j * 8 + 4);
                    a00 = vfmaq_laneq_f32(a00, v0, wlo, 0); a01 = vfmaq_laneq_f32(a01, v1, wlo, 0);
                    a10 = vfmaq_laneq_f32(a10, v0, wlo, 1); a11 = vfmaq_laneq_f32(a11, v1, wlo, 1);
                    a20 = vfmaq_laneq_f32(a20, v0, wlo, 2); a21 = vfmaq_laneq_f32(a21, v1, wlo, 2);
                    a30 = vfmaq_laneq_f32(a30, v0, wlo, 3); a31 = vfmaq_laneq_f32(a31, v1, wlo, 3);
                    a40 = vfmaq_laneq_f32(a40, v0, whi, 0); a41 = vfmaq_laneq_f32(a41, v1, whi, 0);
                    a50 = vfmaq_laneq_f32(a50, v0, whi, 1); a51 = vfmaq_laneq_f32(a51, v1, whi, 1);
                    a60 = vfmaq_laneq_f32(a60, v0, whi, 2); a61 = vfmaq_laneq_f32(a61, v1, whi, 2);
                    a70 = vfmaq_laneq_f32(a70, v0, whi, 3); a71 = vfmaq_laneq_f32(a71, v1, whi, 3);
                }
                vst1q_f32(out_O + (size_t) 0 * out_O_stride + i0 + 0, a00); vst1q_f32(out_O + (size_t) 0 * out_O_stride + i0 + 4, a01);
                vst1q_f32(out_O + (size_t) 1 * out_O_stride + i0 + 0, a10); vst1q_f32(out_O + (size_t) 1 * out_O_stride + i0 + 4, a11);
                vst1q_f32(out_O + (size_t) 2 * out_O_stride + i0 + 0, a20); vst1q_f32(out_O + (size_t) 2 * out_O_stride + i0 + 4, a21);
                vst1q_f32(out_O + (size_t) 3 * out_O_stride + i0 + 0, a30); vst1q_f32(out_O + (size_t) 3 * out_O_stride + i0 + 4, a31);
                vst1q_f32(out_O + (size_t) 4 * out_O_stride + i0 + 0, a40); vst1q_f32(out_O + (size_t) 4 * out_O_stride + i0 + 4, a41);
                vst1q_f32(out_O + (size_t) 5 * out_O_stride + i0 + 0, a50); vst1q_f32(out_O + (size_t) 5 * out_O_stride + i0 + 4, a51);
                vst1q_f32(out_O + (size_t) 6 * out_O_stride + i0 + 0, a60); vst1q_f32(out_O + (size_t) 6 * out_O_stride + i0 + 4, a61);
                vst1q_f32(out_O + (size_t) 7 * out_O_stride + i0 + 0, a70); vst1q_f32(out_O + (size_t) 7 * out_O_stride + i0 + 4, a71);
            }
        }
        return;
    }
#endif
    float M[MAX_G];
    for (int64_t q = 0; q < groups; ++q) M[q] = -INFINITY;
    thread_local std::vector<float> sco;
    sco.resize((size_t) groups * (size_t) nc);
    for (int64_t j = 0; j < nc; ++j) {
        const char * krow = kbase + (size_t) pos[j] * knb1;
        const float b = bias ? bias[j] : 0.0f;
#if defined(__ARM_NEON)
        float32x4_t acc[MAX_G];
        for (int64_t q = 0; q < groups; ++q) acc[q] = vdupq_n_f32(0.0f);
        if (is_q80) {
            const uint8_t * kb = reinterpret_cast<const uint8_t *>(krow);
            for (int64_t blk_i = 0; blk_i < HEAD_D / 32; ++blk_i) {
                const uint8_t * blk = kb + (size_t) blk_i * 34;
                float16_t dh;
                std::memcpy(&dh, blk, sizeof(dh));
                const float d = (float) dh;
                const int8_t * qs8 = reinterpret_cast<const int8_t *>(blk + 2);
                float32x4_t bacc[MAX_G];
                for (int64_t q = 0; q < groups; ++q) bacc[q] = vdupq_n_f32(0.0f);
                for (int h = 0; h < 2; ++h) {
                    const int64_t i0 = blk_i * 32 + h * 16;
                    const int8x16_t q8 = vld1q_s8(qs8 + h * 16);
                    const int16x8_t qlo = vmovl_s8(vget_low_s8(q8));
                    const int16x8_t qhi = vmovl_s8(vget_high_s8(q8));
                    const float32x4_t kv0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo)));
                    const float32x4_t kv1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo)));
                    const float32x4_t kv2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi)));
                    const float32x4_t kv3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi)));
                    for (int64_t q = 0; q < groups; ++q) {
                        bacc[q] = vfmaq_f32(bacc[q], kv0, vld1q_f32(qs[q] + i0 + 0));
                        bacc[q] = vfmaq_f32(bacc[q], kv1, vld1q_f32(qs[q] + i0 + 4));
                        bacc[q] = vfmaq_f32(bacc[q], kv2, vld1q_f32(qs[q] + i0 + 8));
                        bacc[q] = vfmaq_f32(bacc[q], kv3, vld1q_f32(qs[q] + i0 + 12));
                    }
                }
                for (int64_t q = 0; q < groups; ++q) acc[q] = vfmaq_n_f32(acc[q], bacc[q], d);
            }
        } else {
            const float16_t * kh = reinterpret_cast<const float16_t *>(krow);
            for (int64_t i = 0; i < HEAD_D; i += 4) {
                const float32x4_t kv = vcvt_f32_f16(vld1_f16(kh + i));
                for (int64_t q = 0; q < groups; ++q) {
                    acc[q] = vfmaq_f32(acc[q], kv, vld1q_f32(qs[q] + i));
                }
            }
        }
        for (int64_t q = 0; q < groups; ++q) {
            const float s = vaddvq_f32(acc[q]) * scale + b;
            sco[(size_t) q * (size_t) nc + (size_t) j] = s;
            if (s > M[q]) M[q] = s;
        }
#else
        float kf[HEAD_D];
        if (is_q80) qwen4_dequant_q80_row(reinterpret_cast<const uint8_t *>(krow), kf, HEAD_D);
        else ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(krow), kf, HEAD_D);
        for (int64_t q = 0; q < groups; ++q) {
            double sc = 0.0;
            for (int64_t i = 0; i < HEAD_D; ++i) sc += (double) kf[i] * (double) qs[q][i];
            const float s = (float) sc * scale + b;
            sco[(size_t) q * (size_t) nc + (size_t) j] = s;
            if (s > M[q]) M[q] = s;
        }
#endif
    }
    for (int64_t q = 0; q < groups; ++q) {
        float S = 0.0f;
        float * sq = sco.data() + (size_t) q * (size_t) nc;
        const float mq = M[q];
        for (int64_t j = 0; j < nc; ++j) {
            const float w = expf(sq[j] - mq);
            sq[j] = w;
            S += w;
        }
        out_M[q] = mq;
        out_S[q] = S;
    }
#if defined(__ARM_NEON)
    // Process V in 32-dim chunks (8 x f32x4 per head) in registers, sharing dequant across all heads
    for (int64_t i0 = 0; i0 < HEAD_D; i0 += 32) {
        float32x4_t a[MAX_G][8];
        for (int64_t q = 0; q < groups; ++q)
            for (int k = 0; k < 8; ++k) a[q][k] = vdupq_n_f32(0.0f);
        if (v_q40) {
            const size_t blk_off = (size_t) (i0 / 32) * 18;
            const uint8x16_t mask4 = vdupq_n_u8(0x0Fu);
            const int8x16_t sub8 = vdupq_n_s8(8);
            for (int64_t j = 0; j < nc; ++j) {
                const uint8_t * blk = reinterpret_cast<const uint8_t *>(vbase + (size_t) pos[j] * vnb1) + blk_off;
                float16_t dh;
                std::memcpy(&dh, blk, sizeof(dh));
                const float d = (float) dh;
                const uint8x16_t q4 = vld1q_u8(blk + 2);
                const int8x16_t qlo8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, mask4)), sub8);
                const int8x16_t qhi8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), sub8);
                const int16x8_t s0 = vmovl_s8(vget_low_s8(qlo8));
                const int16x8_t s1 = vmovl_s8(vget_high_s8(qlo8));
                const int16x8_t s2 = vmovl_s8(vget_low_s8(qhi8));
                const int16x8_t s3 = vmovl_s8(vget_high_s8(qhi8));
                float32x4_t vf[8] = {
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))),
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))),
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))),
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))),
                };
                for (int64_t q = 0; q < groups; ++q) {
                    const float32x4_t w = vdupq_n_f32(sco[(size_t) q * (size_t) nc + (size_t) j] * d);
                    for (int k = 0; k < 8; ++k) a[q][k] = vfmaq_f32(a[q][k], vf[k], w);
                }
            }
        } else if (is_q80) {
            const size_t blk_off = (size_t) (i0 / 32) * 34;
            for (int64_t j = 0; j < nc; ++j) {
                const uint8_t * blk = reinterpret_cast<const uint8_t *>(vbase + (size_t) pos[j] * vnb1) + blk_off;
                float16_t dh;
                std::memcpy(&dh, blk, sizeof(dh));
                const float d = (float) dh;
                const int8_t * qs8 = reinterpret_cast<const int8_t *>(blk + 2);
                const int8x16_t qlo8 = vld1q_s8(qs8 + 0);
                const int8x16_t qhi8 = vld1q_s8(qs8 + 16);
                const int16x8_t s0 = vmovl_s8(vget_low_s8(qlo8));
                const int16x8_t s1 = vmovl_s8(vget_high_s8(qlo8));
                const int16x8_t s2 = vmovl_s8(vget_low_s8(qhi8));
                const int16x8_t s3 = vmovl_s8(vget_high_s8(qhi8));
                float32x4_t vf[8] = {
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))),
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))),
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))),
                    vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),
                    vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))),
                };
                for (int64_t q = 0; q < groups; ++q) {
                    const float32x4_t w = vdupq_n_f32(sco[(size_t) q * (size_t) nc + (size_t) j] * d);
                    for (int k = 0; k < 8; ++k) a[q][k] = vfmaq_f32(a[q][k], vf[k], w);
                }
            }
        } else {
            for (int64_t j = 0; j < nc; ++j) {
                const auto * vr = (const ggml_fp16_t *) (vbase + (size_t) pos[j] * vnb1) + i0;
                const float16_t * vh = reinterpret_cast<const float16_t *>(vr);
                float32x4_t vf[8];
                for (int k = 0; k < 8; ++k) vf[k] = vcvt_f32_f16(vld1_f16(vh + 4 * k));
                for (int64_t q = 0; q < groups; ++q) {
                    const float32x4_t w = vdupq_n_f32(sco[(size_t) q * (size_t) nc + (size_t) j]);
                    for (int k = 0; k < 8; ++k) a[q][k] = vfmaq_f32(a[q][k], vf[k], w);
                }
            }
        }
        for (int64_t q = 0; q < groups; ++q) {
            float * dst = out_O + q * out_O_stride + i0;
            for (int k = 0; k < 8; ++k) vst1q_f32(dst + 4 * k, a[q][k]);
        }
    }
#else
    float vf[HEAD_D];
    for (int64_t q = 0; q < groups; ++q) std::fill(out_O + q * out_O_stride, out_O + q * out_O_stride + HEAD_D, 0.0f);
    for (int64_t j = 0; j < nc; ++j) {
        const char * vrow = vbase + (size_t) pos[j] * vnb1;
        if (v_q40) qwen4_dequant_q40_row(reinterpret_cast<const uint8_t *>(vrow), vf, HEAD_D);
        else if (is_q80) qwen4_dequant_q80_row(reinterpret_cast<const uint8_t *>(vrow), vf, HEAD_D);
        else ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(vrow), vf, HEAD_D);
        for (int64_t q = 0; q < groups; ++q) {
            const float w = sco[(size_t) q * (size_t) nc + (size_t) j];
            float * dst = out_O + q * out_O_stride;
            for (int64_t i = 0; i < HEAD_D; ++i) dst[i] += vf[i] * w;
        }
    }
#endif
}

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
// 4-token query-tiled Q8_0 GQA=8 attention block: loads & widens every shared K and V row ONCE
// across all `qn` (2..4) query tokens (= 16..32 query heads), bitwise identical to qwen4_attn_block_gqa.
static inline void qwen4_attn_block_gqa_qt4(
    const float * const qs[4][8], int64_t qn,
    const char * kbase, size_t knb1,
    const char * vbase, size_t vnb1,
    const int32_t * pos, int64_t nc,
    float scale,
    float out_M[4][8], float out_S[4][8], float * out_O[4], size_t out_O_stride,
    bool v_q40 = false
) {
    if (nc == 0) {
        for (int64_t qt = 0; qt < qn; ++qt) {
            for (int q = 0; q < 8; ++q) {
                out_M[qt][q] = -INFINITY;
                out_S[qt][q] = 0.0f;
                std::fill(out_O[qt] + (size_t) q * out_O_stride, out_O[qt] + (size_t) q * out_O_stride + HEAD_D, 0.0f);
            }
        }
        return;
    }
    alignas(64) float16_t qh[4][8][HEAD_D];
    alignas(64) float qd[4][HEAD_D / 32][8];
    for (int64_t qt = 0; qt < qn; ++qt) {
        for (int q = 0; q < 8; ++q) {
            const float * qp = qs[qt][q];
            for (int64_t bi = 0; bi < HEAD_D / 32; ++bi) {
                const float * qb = qp + bi * 32;
                float32x4_t vmax = vdupq_n_f32(0.0f);
                for (int i = 0; i < 32; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(qb + i)));
                const float amax = vmaxvq_f32(vmax);
                const float sc = amax > 0.0f ? amax : 1.0f;
                const float inv = amax > 0.0f ? (1.0f / amax) : 0.0f;
                qd[qt][bi][q] = sc;
                const float32x4_t vinv = vdupq_n_f32(inv);
                float16_t * dst_h = qh[qt][q] + bi * 32;
                for (int i = 0; i < 32; i += 8) {
                    const float16x4_t lo = vcvt_f16_f32(vmulq_f32(vld1q_f32(qb + i + 0), vinv));
                    const float16x4_t hi = vcvt_f16_f32(vmulq_f32(vld1q_f32(qb + i + 4), vinv));
                    vst1q_f16(dst_h + i, vcombine_f16(lo, hi));
                }
            }
        }
    }
    alignas(64) float sco[4][8 * 256];
    float M[4][8];
    for (int64_t qt = 0; qt < qn; ++qt)
        for (int q = 0; q < 8; ++q) M[qt][q] = -INFINITY;

    for (int64_t j = 0; j < nc; ++j) {
        const uint8_t * kb = reinterpret_cast<const uint8_t *>(kbase + (size_t) pos[j] * knb1);
        float32x4_t acc03[4], acc47[4];
        for (int64_t qt = 0; qt < qn; ++qt) acc03[qt] = acc47[qt] = vdupq_n_f32(0.0f);
        for (int64_t blk_i = 0; blk_i < HEAD_D / 32; ++blk_i) {
            const uint8_t * blk = kb + (size_t) blk_i * 34;
            float16_t dh;
            std::memcpy(&dh, blk, sizeof(dh));
            const float dk = (float) dh;
            const int8_t * qs8 = reinterpret_cast<const int8_t *>(blk + 2);
            const int64_t i0 = blk_i * 32;
            const int8x16_t k0 = vld1q_s8(qs8 + 0);
            const int8x16_t k1 = vld1q_s8(qs8 + 16);
            const float16x8_t kv0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(k0)));
            const float16x8_t kv1 = vcvtq_f16_s16(vmovl_s8(vget_high_s8(k0)));
            const float16x8_t kv2 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(k1)));
            const float16x8_t kv3 = vcvtq_f16_s16(vmovl_s8(vget_high_s8(k1)));
            auto dot_h = [&](const float16_t * qp) -> float32x4_t {
                float16x8_t b = vmulq_f16(kv0, vld1q_f16(qp + 0));
                b = vfmaq_f16(b, kv1, vld1q_f16(qp + 8));
                b = vfmaq_f16(b, kv2, vld1q_f16(qp + 16));
                b = vfmaq_f16(b, kv3, vld1q_f16(qp + 24));
                return vaddq_f32(vcvt_f32_f16(vget_low_f16(b)), vcvt_f32_f16(vget_high_f16(b)));
            };
            for (int64_t qt = 0; qt < qn; ++qt) {
                const float32x4_t r0 = dot_h(qh[qt][0] + i0);
                const float32x4_t r1 = dot_h(qh[qt][1] + i0);
                const float32x4_t r2 = dot_h(qh[qt][2] + i0);
                const float32x4_t r3 = dot_h(qh[qt][3] + i0);
                const float32x4_t r4 = dot_h(qh[qt][4] + i0);
                const float32x4_t r5 = dot_h(qh[qt][5] + i0);
                const float32x4_t r6 = dot_h(qh[qt][6] + i0);
                const float32x4_t r7 = dot_h(qh[qt][7] + i0);
                const float32x4_t sum03 = vpaddq_f32(vpaddq_f32(r0, r1), vpaddq_f32(r2, r3));
                const float32x4_t sum47 = vpaddq_f32(vpaddq_f32(r4, r5), vpaddq_f32(r6, r7));
                acc03[qt] = vfmaq_f32(acc03[qt], sum03, vmulq_n_f32(vld1q_f32(&qd[qt][blk_i][0]), dk));
                acc47[qt] = vfmaq_f32(acc47[qt], sum47, vmulq_n_f32(vld1q_f32(&qd[qt][blk_i][4]), dk));
            }
        }
        for (int64_t qt = 0; qt < qn; ++qt) {
            float s[8];
            vst1q_f32(s + 0, vmulq_n_f32(acc03[qt], scale));
            vst1q_f32(s + 4, vmulq_n_f32(acc47[qt], scale));
            for (int q = 0; q < 8; ++q) {
                sco[qt][q * nc + j] = s[q];
                if (s[q] > M[qt][q]) M[qt][q] = s[q];
            }
        }
    }

    alignas(64) float sco_t[4][256 * 8];
    for (int64_t qt = 0; qt < qn; ++qt) {
        for (int q = 0; q < 8; ++q) {
            float * sq = sco[qt] + q * nc;
            const float mq = M[qt][q];
            const float32x4_t vmq = vdupq_n_f32(mq);
            float32x4_t vsum = vdupq_n_f32(0.0f);
            int64_t j = 0;
            for (; j + 4 <= nc; j += 4) {
                const float32x4_t w = fg_neon_exp_f32x4(vsubq_f32(vld1q_f32(sq + j), vmq));
                vst1q_f32(sq + j, w);
                vsum = vaddq_f32(vsum, w);
            }
            float S = vaddvq_f32(vsum);
            for (; j < nc; ++j) {
                const float w = expf(sq[j] - mq);
                sq[j] = w;
                S += w;
            }
            out_M[qt][q] = mq;
            out_S[qt][q] = S;
        }
        for (int64_t j = 0; j < nc; ++j) {
            float * st = sco_t[qt] + j * 8;
            for (int q = 0; q < 8; ++q) st[q] = sco[qt][q * nc + j];
        }
    }

    alignas(64) float vf[16][HEAD_D];
    const uint8x16_t mask4 = vdupq_n_u8(0x0Fu);
    const int8x16_t sub8 = vdupq_n_s8(8);
    for (int64_t j0 = 0; j0 < nc; j0 += 16) {
        const int64_t nj = std::min<int64_t>(16, nc - j0);
        for (int64_t jj = 0; jj < nj; ++jj) {
            const uint8_t * vr = reinterpret_cast<const uint8_t *>(vbase + (size_t) pos[j0 + jj] * vnb1);
            float * dst_v = vf[jj];
            if (v_q40) {
                for (int64_t bi = 0; bi < HEAD_D / 32; ++bi) {
                    const uint8_t * blk = vr + (size_t) bi * 18;
                    float16_t dh;
                    std::memcpy(&dh, blk, sizeof(dh));
                    const float32x4_t vd = vdupq_n_f32((float) dh);
                    const uint8x16_t q4 = vld1q_u8(blk + 2);
                    const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, mask4)), sub8);
                    const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), sub8);
                    const int16x8_t s0 = vmovl_s8(vget_low_s8(q0));
                    const int16x8_t s1 = vmovl_s8(vget_high_s8(q0));
                    const int16x8_t s2 = vmovl_s8(vget_low_s8(q1));
                    const int16x8_t s3 = vmovl_s8(vget_high_s8(q1));
                    float * dv = dst_v + bi * 32;
                    vst1q_f32(dv + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
                    vst1q_f32(dv + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
                    vst1q_f32(dv + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
                    vst1q_f32(dv + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
                    vst1q_f32(dv + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
                    vst1q_f32(dv + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
                    vst1q_f32(dv + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
                    vst1q_f32(dv + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
                }
            } else {
                for (int64_t bi = 0; bi < HEAD_D / 32; ++bi) {
                    const uint8_t * blk = vr + (size_t) bi * 34;
                    float16_t dh;
                    std::memcpy(&dh, blk, sizeof(dh));
                    const float32x4_t vd = vdupq_n_f32((float) dh);
                    const int8_t * qs8 = reinterpret_cast<const int8_t *>(blk + 2);
                    const int8x16_t q0 = vld1q_s8(qs8 + 0);
                    const int8x16_t q1 = vld1q_s8(qs8 + 16);
                    const int16x8_t s0 = vmovl_s8(vget_low_s8(q0));
                    const int16x8_t s1 = vmovl_s8(vget_high_s8(q0));
                    const int16x8_t s2 = vmovl_s8(vget_low_s8(q1));
                    const int16x8_t s3 = vmovl_s8(vget_high_s8(q1));
                    float * dv = dst_v + bi * 32;
                    vst1q_f32(dv + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
                    vst1q_f32(dv + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
                    vst1q_f32(dv + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
                    vst1q_f32(dv + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
                    vst1q_f32(dv + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
                    vst1q_f32(dv + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
                    vst1q_f32(dv + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
                    vst1q_f32(dv + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
                }
            }
        }
        for (int64_t qt = 0; qt < qn; ++qt) {
            float * o_q = out_O[qt];
            const float * st_q = sco_t[qt];
            for (int64_t i0 = 0; i0 < HEAD_D; i0 += 8) {
                float32x4_t a00, a01, a10, a11, a20, a21, a30, a31;
                float32x4_t a40, a41, a50, a51, a60, a61, a70, a71;
                if (j0 == 0) {
                    a00 = a01 = a10 = a11 = a20 = a21 = a30 = a31 = vdupq_n_f32(0.0f);
                    a40 = a41 = a50 = a51 = a60 = a61 = a70 = a71 = vdupq_n_f32(0.0f);
                } else {
                    a00 = vld1q_f32(o_q + (size_t) 0 * out_O_stride + i0 + 0); a01 = vld1q_f32(o_q + (size_t) 0 * out_O_stride + i0 + 4);
                    a10 = vld1q_f32(o_q + (size_t) 1 * out_O_stride + i0 + 0); a11 = vld1q_f32(o_q + (size_t) 1 * out_O_stride + i0 + 4);
                    a20 = vld1q_f32(o_q + (size_t) 2 * out_O_stride + i0 + 0); a21 = vld1q_f32(o_q + (size_t) 2 * out_O_stride + i0 + 4);
                    a30 = vld1q_f32(o_q + (size_t) 3 * out_O_stride + i0 + 0); a31 = vld1q_f32(o_q + (size_t) 3 * out_O_stride + i0 + 4);
                    a40 = vld1q_f32(o_q + (size_t) 4 * out_O_stride + i0 + 0); a41 = vld1q_f32(o_q + (size_t) 4 * out_O_stride + i0 + 4);
                    a50 = vld1q_f32(o_q + (size_t) 5 * out_O_stride + i0 + 0); a51 = vld1q_f32(o_q + (size_t) 5 * out_O_stride + i0 + 4);
                    a60 = vld1q_f32(o_q + (size_t) 6 * out_O_stride + i0 + 0); a61 = vld1q_f32(o_q + (size_t) 6 * out_O_stride + i0 + 4);
                    a70 = vld1q_f32(o_q + (size_t) 7 * out_O_stride + i0 + 0); a71 = vld1q_f32(o_q + (size_t) 7 * out_O_stride + i0 + 4);
                }
                for (int64_t jj = 0; jj < nj; ++jj) {
                    const float32x4_t v0 = vld1q_f32(vf[jj] + i0 + 0);
                    const float32x4_t v1 = vld1q_f32(vf[jj] + i0 + 4);
                    const float32x4_t wlo = vld1q_f32(st_q + (j0 + jj) * 8 + 0);
                    const float32x4_t whi = vld1q_f32(st_q + (j0 + jj) * 8 + 4);
                    a00 = vfmaq_laneq_f32(a00, v0, wlo, 0); a01 = vfmaq_laneq_f32(a01, v1, wlo, 0);
                    a10 = vfmaq_laneq_f32(a10, v0, wlo, 1); a11 = vfmaq_laneq_f32(a11, v1, wlo, 1);
                    a20 = vfmaq_laneq_f32(a20, v0, wlo, 2); a21 = vfmaq_laneq_f32(a21, v1, wlo, 2);
                    a30 = vfmaq_laneq_f32(a30, v0, wlo, 3); a31 = vfmaq_laneq_f32(a31, v1, wlo, 3);
                    a40 = vfmaq_laneq_f32(a40, v0, whi, 0); a41 = vfmaq_laneq_f32(a41, v1, whi, 0);
                    a50 = vfmaq_laneq_f32(a50, v0, whi, 1); a51 = vfmaq_laneq_f32(a51, v1, whi, 1);
                    a60 = vfmaq_laneq_f32(a60, v0, whi, 2); a61 = vfmaq_laneq_f32(a61, v1, whi, 2);
                    a70 = vfmaq_laneq_f32(a70, v0, whi, 3); a71 = vfmaq_laneq_f32(a71, v1, whi, 3);
                }
                vst1q_f32(o_q + (size_t) 0 * out_O_stride + i0 + 0, a00); vst1q_f32(o_q + (size_t) 0 * out_O_stride + i0 + 4, a01);
                vst1q_f32(o_q + (size_t) 1 * out_O_stride + i0 + 0, a10); vst1q_f32(o_q + (size_t) 1 * out_O_stride + i0 + 4, a11);
                vst1q_f32(o_q + (size_t) 2 * out_O_stride + i0 + 0, a20); vst1q_f32(o_q + (size_t) 2 * out_O_stride + i0 + 4, a21);
                vst1q_f32(o_q + (size_t) 3 * out_O_stride + i0 + 0, a30); vst1q_f32(o_q + (size_t) 3 * out_O_stride + i0 + 4, a31);
                vst1q_f32(o_q + (size_t) 4 * out_O_stride + i0 + 0, a40); vst1q_f32(o_q + (size_t) 4 * out_O_stride + i0 + 4, a41);
                vst1q_f32(o_q + (size_t) 5 * out_O_stride + i0 + 0, a50); vst1q_f32(o_q + (size_t) 5 * out_O_stride + i0 + 4, a51);
                vst1q_f32(o_q + (size_t) 6 * out_O_stride + i0 + 0, a60); vst1q_f32(o_q + (size_t) 6 * out_O_stride + i0 + 4, a61);
                vst1q_f32(o_q + (size_t) 7 * out_O_stride + i0 + 0, a70); vst1q_f32(o_q + (size_t) 7 * out_O_stride + i0 + 4, a71);
            }
        }
    }
}
#endif

// Direct F16 NEON QSA indexer + top-k + compact active-pos list:
// Replaces ggml_get_rows (8 MiB F32 copy) + ggml_lightning_indexer + ggml_top_k + ggml_top_k_mask
// (64K F16 mask) + single-threaded qwen4_scan_active_mask with one ex_pure custom op producing
// dst: I32 [1 + n_sel, n_tokens] where row[0] = n_active, row[1..1+n_active] = sorted active KV positions.
static inline float fg_qsa_score_key_f16(const ggml_fp16_t * k_f16, const float * const qs[IDX_H], float inv_sqrt_d) {
#if defined(__ARM_NEON)
    const float16_t * kh = reinterpret_cast<const float16_t *>(k_f16);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    const float * q0 = qs[0], * q1 = qs[1], * q2 = qs[2], * q3 = qs[3];
    for (int64_t i = 0; i < IDX_D; i += 8) {
        const float16x8_t h = vld1q_f16(kh + i);
        const float32x4_t k0 = vcvt_f32_f16(vget_low_f16(h));
        const float32x4_t k1 = vcvt_f32_f16(vget_high_f16(h));
        a0 = vfmaq_f32(a0, k0, vld1q_f32(q0 + i)); a0 = vfmaq_f32(a0, k1, vld1q_f32(q0 + i + 4));
        a1 = vfmaq_f32(a1, k0, vld1q_f32(q1 + i)); a1 = vfmaq_f32(a1, k1, vld1q_f32(q1 + i + 4));
        a2 = vfmaq_f32(a2, k0, vld1q_f32(q2 + i)); a2 = vfmaq_f32(a2, k1, vld1q_f32(q2 + i + 4));
        a3 = vfmaq_f32(a3, k0, vld1q_f32(q3 + i)); a3 = vfmaq_f32(a3, k1, vld1q_f32(q3 + i + 4));
    }
    const float32x4_t dots = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
    const float32x4_t relu = vmaxq_f32(dots, vdupq_n_f32(0.0f));
    return vaddvq_f32(vmulq_n_f32(relu, inv_sqrt_d));
#else
    float kf[IDX_D];
    ggml_fp16_to_fp32_row(k_f16, kf, IDX_D);
    float sum = 0.0f;
    for (int h = 0; h < IDX_H; ++h) {
        float d = 0.0f;
        for (int i = 0; i < IDX_D; ++i) d += qs[h][i] * kf[i];
        if (d > 0.0f) sum += d * inv_sqrt_d;
    }
    return sum;
#endif
}

#if defined(__ARM_FEATURE_FP16_FML)
static inline float fg_qsa_score_key_f16_fml(const float16_t * kh, const float16_t qh[IDX_H][IDX_D], float inv_sqrt_d) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    const float16_t * q0 = qh[0], * q1 = qh[1], * q2 = qh[2], * q3 = qh[3];
    for (int64_t i = 0; i < IDX_D; i += 8) {
        const float16x8_t kv = vld1q_f16(kh + i);
        const float16x8_t v0 = vld1q_f16(q0 + i);
        const float16x8_t v1 = vld1q_f16(q1 + i);
        const float16x8_t v2 = vld1q_f16(q2 + i);
        const float16x8_t v3 = vld1q_f16(q3 + i);
        a0 = vfmlalq_low_f16(a0, kv, v0); a0 = vfmlalq_high_f16(a0, kv, v0);
        a1 = vfmlalq_low_f16(a1, kv, v1); a1 = vfmlalq_high_f16(a1, kv, v1);
        a2 = vfmlalq_low_f16(a2, kv, v2); a2 = vfmlalq_high_f16(a2, kv, v2);
        a3 = vfmlalq_low_f16(a3, kv, v3); a3 = vfmlalq_high_f16(a3, kv, v3);
    }
    const float32x4_t dots = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
    const float32x4_t relu = vmaxq_f32(dots, vdupq_n_f32(0.0f));
    return vaddvq_f32(vmulq_n_f32(relu, inv_sqrt_d));
}
#endif

// Build one virtual pooled indexer key for a tree-verify node's path-completed KPOOL group
// (`cells[0..KPOOL-1]`, RoPE position `pos_start`). Identical math to `fg_qsa_k_write_and_pool_op` +
// `ggml_rope_multi`, keeping Tree-DFlash2 100% bit-exact with Plain decode past 2048 tokens.
static inline bool fg_qsa_build_tree_vpool_key(
    const fg_ctx * c, int il, const int32_t * cells, uint32_t pos_start, ggml_fp16_t out_key[IDX_D]
) {
    if (!c || !c->m || il < 0 || il >= (int) c->m->shape.layers) return false;
    const ggml_tensor * ik = c->ik_l[il];
    const ggml_tensor * ikt = c->ik_tail[il];
    const bool use_ring = (ik == nullptr);
    const ggml_tensor * src_t = use_ring ? ikt : ik;
    if (!src_t || src_t->type != GGML_TYPE_F16) return false;
    const Layer & L = c->m->layers[il];
    if (!L.index_k_norm || L.index_k_norm->type != GGML_TYPE_F32) return false;
    const float * wn = (const float *) L.index_k_norm->data;
    const char * src_base = (const char *) src_t->data;
    const size_t src_nb1 = src_t->nb[1];
    const size_t ring_mask = use_ring ? ((size_t) src_t->ne[1] - 1u) : 0u;
    alignas(64) float tmp[IDX_D];
    double sum_sq = 0.0;
    for (int64_t d = 0; d < IDX_D; ++d) {
        float acc = 0.0f;
        for (int k = 0; k < KPOOL; ++k) {
            const size_t idx = use_ring ? (((size_t) cells[k]) & ring_mask) : (size_t) cells[k];
            const ggml_fp16_t * row = (const ggml_fp16_t *) (src_base + idx * src_nb1);
            acc += ggml_fp16_to_fp32(row[d]);
        }
        tmp[d] = acc * (1.0f / (float) KPOOL);
        sum_sq += (double) tmp[d] * (double) tmp[d];
    }
    const float scale = 1.0f / sqrtf((float) (sum_sq / (double) IDX_D) + EPS);
    for (int64_t d = 0; d < IDX_D; ++d) tmp[d] = tmp[d] * scale * wn[d];
    const float pos_f = (float) pos_start;
    const float theta_scale = powf(FREQ_BASE, -2.0f / (float) N_ROT);
    float freq = 1.0f;
    for (int64_t i = 0; i < N_ROT / 2; ++i) {
        const float angle = pos_f * freq;
        const float cs = cosf(angle);
        const float sn = sinf(angle);
        const float x0 = tmp[i];
        const float x1 = tmp[i + N_ROT / 2];
        tmp[i]             = x0 * cs - x1 * sn;
        tmp[i + N_ROT / 2] = x0 * sn + x1 * cs;
        freq *= theta_scale;
    }
    for (int64_t d = 0; d < IDX_D; ++d) out_key[d] = ggml_fp32_to_fp16(tmp[d]);
    return true;
}

static inline void fg_qsa_emit_from_scores(
    const float * scores, int64_t n_pool, int64_t n_top_pool, int64_t n_kv,
    const ggml_tensor * pool_idxs, const ggml_tensor * tail_idxs, int64_t t,
    int32_t * out_row, int64_t out_cap, const Qwen4AttnShared * sh = nullptr,
    int n_vpool = 0, const float * vscores = nullptr
) {
    struct Cand { float s; int32_t ip; };
    thread_local std::vector<Cand> cands;
    thread_local std::vector<int32_t> pos;
    cands.clear();
    for (int64_t ip = 0; ip < n_pool; ++ip) {
        const float s = scores[ip];
        if (s > -INFINITY) cands.push_back({s, (int32_t) ip});
    }
    for (int vp = 0; vp < n_vpool; ++vp) {
        if (vscores && vscores[vp] > -INFINITY) {
            cands.push_back({vscores[vp], (int32_t) (n_pool + vp)});
        }
    }
    if ((int64_t) cands.size() > n_top_pool) {
        auto cmp = [](const Cand & a, const Cand & b) {
            return a.s > b.s || (a.s == b.s && a.ip < b.ip);
        };
        std::nth_element(cands.begin(), cands.begin() + n_top_pool, cands.end(), cmp);
        cands.resize((size_t) n_top_pool);
    }
    // Sort the <= 512 selected pool IDs (4x fewer elements than sorting expanded cells); for contiguous
    // single-sequence caches, expanding pools in pool-ID order + tail yields strictly ascending cell IDs.
    std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) { return a.ip < b.ip; });
    pos.clear();
    pos.reserve(cands.size() * KPOOL + KPOOL + FG_GRAPH_SLOTS);
    bool strictly_inc = true;
    int32_t prev = -1;
    for (const Cand & c : cands) {
        if (c.ip < n_pool) {
            const int32_t * pi = (const int32_t *) ((const char *) pool_idxs->data + (size_t) c.ip * pool_idxs->nb[1]);
            for (int k = 0; k < KPOOL; ++k) {
                const int32_t p = pi[k];
                if (p >= 0 && p < n_kv) {
                    if (p <= prev) strictly_inc = false;
                    prev = p;
                    pos.push_back(p);
                }
            }
        } else if (sh && sh->tree_active && t < FG_GRAPH_SLOTS) {
            const int32_t vp = c.ip - (int32_t) n_pool;
            const int32_t base = vp * (int32_t) KPOOL;
            for (int k = 0; k < KPOOL; ++k) {
                const int32_t p = sh->tree_tail[t][base + k];
                if (p >= 0 && p < n_kv) {
                    if (p <= prev) strictly_inc = false;
                    prev = p;
                    pos.push_back(p);
                }
            }
        }
    }
    if (sh && sh->tree_active && t < FG_GRAPH_SLOTS) {
        const int32_t cnt = sh->tree_tail_cnt[t];
        const int32_t start = n_vpool * (int32_t) KPOOL;
        for (int32_t k = start; k < cnt; ++k) {
            const int32_t p = sh->tree_tail[t][k];
            if (p >= 0 && p < n_kv) {
                if (p <= prev) strictly_inc = false;
                prev = p;
                pos.push_back(p);
            }
        }
    } else {
        const int32_t * ti = (const int32_t *) ((const char *) tail_idxs->data + (size_t) t * tail_idxs->nb[1]);
        for (int k = KPOOL - 2; k >= 0; --k) {
            const int32_t p = ti[k];
            if (p >= 0 && p < n_kv) {
                if (p <= prev) strictly_inc = false;
                prev = p;
                pos.push_back(p);
            }
        }
    }
    if (!strictly_inc) {
        std::sort(pos.begin(), pos.end());
        pos.erase(std::unique(pos.begin(), pos.end()), pos.end());
    }
    const int64_t na = std::min<int64_t>((int64_t) pos.size(), out_cap - 1);
    out_row[0] = (int32_t) na;
    if (na > 0) std::memcpy(out_row + 1, pos.data(), (size_t) na * sizeof(int32_t));
}

static inline void fg_qsa_emit_all_valid(
    const uint16_t * pm_raw, int64_t n_pool, int64_t n_kv,
    const ggml_tensor * pool_idxs, const ggml_tensor * tail_idxs, int64_t t,
    int32_t * out_row, int64_t out_cap, const Qwen4AttnShared * sh = nullptr
) {
    thread_local std::vector<int32_t> pos;
    pos.clear();
    pos.reserve((size_t) n_pool * KPOOL + KPOOL + FG_GRAPH_SLOTS);
    bool strictly_inc = true;
    int32_t prev = -1;
    for (int64_t ip = 0; ip < n_pool; ++ip) {
        if (pm_raw[ip] == 0xFC00u) continue;
        const int32_t * pi = (const int32_t *) ((const char *) pool_idxs->data + (size_t) ip * pool_idxs->nb[1]);
        for (int k = 0; k < KPOOL; ++k) {
            const int32_t p = pi[k];
            if (p >= 0 && p < n_kv) {
                if (p <= prev) strictly_inc = false;
                prev = p;
                pos.push_back(p);
            }
        }
    }
    if (sh && sh->tree_active && t < FG_GRAPH_SLOTS) {
        const int32_t cnt = sh->tree_tail_cnt[t];
        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t p = sh->tree_tail[t][k];
            if (p >= 0 && p < n_kv) {
                if (p <= prev) strictly_inc = false;
                prev = p;
                pos.push_back(p);
            }
        }
    } else {
        const int32_t * ti = (const int32_t *) ((const char *) tail_idxs->data + (size_t) t * tail_idxs->nb[1]);
        for (int k = KPOOL - 2; k >= 0; --k) {
            const int32_t p = ti[k];
            if (p >= 0 && p < n_kv) {
                if (p <= prev) strictly_inc = false;
                prev = p;
                pos.push_back(p);
            }
        }
    }
    if (!strictly_inc) {
        std::sort(pos.begin(), pos.end());
        pos.erase(std::unique(pos.begin(), pos.end()), pos.end());
    }
    const int64_t na = std::min<int64_t>((int64_t) pos.size(), out_cap - 1);
    out_row[0] = (int32_t) na;
    if (na > 0) std::memcpy(out_row + 1, pos.data(), (size_t) na * sizeof(int32_t));
}

static void fg_qsa_select_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const ggml_tensor * pooled_st  = dst->src[0]; // F16 [IDX_D, n_cells] or contiguous pk_l [IDX_D, n_ctx/KPOOL+1]
    const ggml_tensor * q          = dst->src[1]; // F32 [IDX_D, IDX_H, n_tokens]
    const ggml_tensor * pool_cells = dst->src[2]; // I32 [n_pool]
    const ggml_tensor * pool_mask  = dst->src[3]; // F16 [n_pool, n_tokens]
    const ggml_tensor * pool_idxs  = dst->src[4]; // I32 [KPOOL, n_pool]
    const ggml_tensor * tail_idxs  = dst->src[5]; // I32 [KPOOL - 1, n_tokens]
    const int64_t n_kv       = ((const int32_t *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1];
    const int64_t n_top_pool = ((const int32_t *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 2];
    const int32_t is_pk_contig = ((const int32_t *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 3];
    const int32_t layer_il   = ((const int32_t *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 4];
    const int64_t n_pool     = pool_cells->ne[0];
    auto * sh = static_cast<Qwen4AttnShared *>(ud);
    const int64_t nt_full    = q->ne[2];
    const int64_t nt         = (sh && sh->ctx && sh->ctx->lane_drop_enabled != 0 && nt_full <= FG_GRAPH_SLOTS)
        ? std::min<int64_t>(nt_full, std::max<int64_t>(1, sh->ctx->active_lanes.load(std::memory_order_relaxed)))
        : nt_full;
    const int64_t out_cap    = dst->ne[0];
    const int32_t * pcells   = (const int32_t *) pool_cells->data;
    const float inv_sqrt_d   = 1.0f / sqrtf((float) IDX_D);
    auto pool_key_ptr = [&](int64_t ip) -> const ggml_fp16_t * {
        const int64_t row = is_pk_contig ? (pcells[ip] / KPOOL) : pcells[ip];
        return (const ggml_fp16_t *) ((const char *) pooled_st->data + (size_t) row * pooled_st->nb[1]);
    };

    const bool tree_vp_mode = (sh && sh->tree_active && sh->ctx != nullptr && nt_full <= FG_GRAPH_SLOTS);
    auto tree_vpools = [&](int64_t t) -> int {
        if (!tree_vp_mode || t >= FG_GRAPH_SLOTS) return 0;
        return (int) (sh->tree_tail_cnt[t] / (int32_t) KPOOL);
    };

    auto count_valid = [&](int64_t t) -> int64_t {
        const uint16_t * pm = (const uint16_t *) ((const char *) pool_mask->data + (size_t) t * pool_mask->nb[1]);
        int64_t nv = 0;
        for (int64_t ip = 0; ip < n_pool; ++ip) nv += (pm[ip] != 0xFC00u);
        return nv + tree_vpools(t);
    };

    constexpr int MAX_TREE_VPOOLS = (int) ((KPOOL - 1 + FG_GRAPH_SLOTS) / KPOOL) + 1;
    // Fast skip when every token has <= n_top_pool valid pools (context <= 2048): zero key reads/dots!
    if (n_pool + (tree_vp_mode ? MAX_TREE_VPOOLS : 0) <= n_top_pool) {
        for (int64_t t = ith; t < nt; t += nth) {
            const uint16_t * pm = (const uint16_t *) ((const char *) pool_mask->data + (size_t) t * pool_mask->nb[1]);
            int32_t * out_row = (int32_t *) ((char *) dst->data + (size_t) t * dst->nb[1]);
            fg_qsa_emit_all_valid(pm, n_pool, n_kv, pool_idxs, tail_idxs, t, out_row, out_cap, sh);
        }
        return;
    }

    // Parallel key-split path for decode / MTP verify (nt <= FG_GRAPH_SLOTS): shares every F16 pooled key load
    // across all nt tokens and stripes n_pool linearly across all nth cores.
    if (sh && nt <= FG_GRAPH_SLOTS && nth > 1) {
        int64_t max_nv = 0;
        int64_t nv_t[FG_GRAPH_SLOTS] = {};
        for (int64_t t = 0; t < nt; ++t) {
            nv_t[t] = count_valid(t);
            if (nv_t[t] > max_nv) max_nv = nv_t[t];
        }
        if (max_nv <= n_top_pool) {
            for (int64_t t = ith; t < nt; t += nth) {
                const uint16_t * pm = (const uint16_t *) ((const char *) pool_mask->data + (size_t) t * pool_mask->nb[1]);
                int32_t * out_row = (int32_t *) ((char *) dst->data + (size_t) t * dst->nb[1]);
                fg_qsa_emit_all_valid(pm, n_pool, n_kv, pool_idxs, tail_idxs, t, out_row, out_cap, sh);
            }
            return;
        }
        if (ith == 0) {
            const size_t need = (size_t) nt * (size_t) n_pool;
            if (sh->qsa_scores.size() < need) sh->qsa_scores.resize(need);
        }
        sh->bar.wait(ith, nth);

        const float * qs[FG_GRAPH_SLOTS][IDX_H];
        const uint16_t * pm_raw[FG_GRAPH_SLOTS];
        const ggml_fp16_t * pm_f16[FG_GRAPH_SLOTS];
#if defined(__ARM_FEATURE_FP16_FML)
        alignas(64) float16_t qh[FG_GRAPH_SLOTS][IDX_H][IDX_D];
#endif
        for (int64_t t = 0; t < nt; ++t) {
            for (int h = 0; h < IDX_H; ++h) {
                qs[t][h] = (const float *) ((const char *) q->data + (size_t) t * q->nb[2] + (size_t) h * q->nb[1]);
#if defined(__ARM_FEATURE_FP16_FML)
                for (int64_t i = 0; i < IDX_D; i += 8) {
                    const float16x4_t lo = vcvt_f16_f32(vld1q_f32(qs[t][h] + i + 0));
                    const float16x4_t hi = vcvt_f16_f32(vld1q_f32(qs[t][h] + i + 4));
                    vst1q_f16(qh[t][h] + i, vcombine_f16(lo, hi));
                }
#endif
            }
            pm_f16[t] = (const ggml_fp16_t *) ((const char *) pool_mask->data + (size_t) t * pool_mask->nb[1]);
            pm_raw[t] = reinterpret_cast<const uint16_t *>(pm_f16[t]);
        }
        const int64_t ip0 = n_pool * ith / nth;
        const int64_t ip1 = n_pool * (ith + 1) / nth;
        for (int64_t ip = ip0; ip < ip1; ++ip) {
            bool any_valid = false;
            for (int64_t t = 0; t < nt; ++t) {
                if (pm_raw[t][ip] != 0xFC00u) {
                    any_valid = true;
                } else {
                    sh->qsa_scores[(size_t) t * (size_t) n_pool + (size_t) ip] = -INFINITY;
                }
            }
            if (!any_valid) continue;
            const auto * k_f16 = pool_key_ptr(ip);
#if defined(__ARM_FEATURE_FP16_FML)
            const float16_t * kh = reinterpret_cast<const float16_t *>(k_f16);
            for (int64_t t = 0; t < nt; ++t) {
                if (pm_raw[t][ip] == 0xFC00u) continue;
                float s = fg_qsa_score_key_f16_fml(kh, qh[t], inv_sqrt_d);
                if (pm_raw[t][ip] != 0u) s += ggml_fp16_to_fp32(pm_f16[t][ip]);
                sh->qsa_scores[(size_t) t * (size_t) n_pool + (size_t) ip] = s;
            }
#else
            if (nt == 1) {
                float s = fg_qsa_score_key_f16(k_f16, qs[0], inv_sqrt_d);
                if (pm_raw[0][ip] != 0u) s += ggml_fp16_to_fp32(pm_f16[0][ip]);
                sh->qsa_scores[(size_t) ip] = s;
            } else {
#if defined(__ARM_NEON)
                alignas(64) float kf[IDX_D];
                const float16_t * kh = reinterpret_cast<const float16_t *>(k_f16);
                for (int64_t i = 0; i < IDX_D; i += 8) {
                    const float16x8_t h = vld1q_f16(kh + i);
                    vst1q_f32(kf + i + 0, vcvt_f32_f16(vget_low_f16(h)));
                    vst1q_f32(kf + i + 4, vcvt_f32_f16(vget_high_f16(h)));
                }
                for (int64_t t = 0; t < nt; ++t) {
                    if (pm_raw[t][ip] == 0xFC00u) continue;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                    const float * q0 = qs[t][0], * q1 = qs[t][1], * q2 = qs[t][2], * q3 = qs[t][3];
                    for (int64_t i = 0; i < IDX_D; i += 4) {
                        const float32x4_t kv = vld1q_f32(kf + i);
                        a0 = vfmaq_f32(a0, kv, vld1q_f32(q0 + i));
                        a1 = vfmaq_f32(a1, kv, vld1q_f32(q1 + i));
                        a2 = vfmaq_f32(a2, kv, vld1q_f32(q2 + i));
                        a3 = vfmaq_f32(a3, kv, vld1q_f32(q3 + i));
                    }
                    const float32x4_t dots = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
                    float s = vaddvq_f32(vmulq_n_f32(vmaxq_f32(dots, vdupq_n_f32(0.0f)), inv_sqrt_d));
                    if (pm_raw[t][ip] != 0u) s += ggml_fp16_to_fp32(pm_f16[t][ip]);
                    sh->qsa_scores[(size_t) t * (size_t) n_pool + (size_t) ip] = s;
                }
#else
                for (int64_t t = 0; t < nt; ++t) {
                    if (pm_raw[t][ip] == 0xFC00u) continue;
                    float s = fg_qsa_score_key_f16(k_f16, qs[t], inv_sqrt_d);
                    if (pm_raw[t][ip] != 0u) s += ggml_fp16_to_fp32(pm_f16[t][ip]);
                    sh->qsa_scores[(size_t) t * (size_t) n_pool + (size_t) ip] = s;
                }
#endif
            }
#endif
        }
        sh->bar.wait(ith, nth);

        for (int64_t t = ith; t < nt; t += nth) {
            int32_t * out_row = (int32_t *) ((char *) dst->data + (size_t) t * dst->nb[1]);
            if (nv_t[t] <= n_top_pool) {
                fg_qsa_emit_all_valid(pm_raw[t], n_pool, n_kv, pool_idxs, tail_idxs, t, out_row, out_cap, sh);
            } else {
                int nvp = tree_vpools(t);
                float vscores[MAX_TREE_VPOOLS];
                for (int vp = 0; vp < MAX_TREE_VPOOLS; ++vp) vscores[vp] = -INFINITY;
                if (nvp > 0) {
                    for (int vp = 0; vp < nvp && vp < MAX_TREE_VPOOLS; ++vp) {
                        alignas(64) ggml_fp16_t vk[IDX_D];
                        if (fg_qsa_build_tree_vpool_key(sh->ctx, layer_il,
                                                        &sh->tree_tail[t][vp * KPOOL],
                                                        sh->tree_pre_start + (uint32_t) (vp * KPOOL), vk)) {
#if defined(__ARM_FEATURE_FP16_FML)
                            vscores[vp] = fg_qsa_score_key_f16_fml(reinterpret_cast<const float16_t *>(vk), qh[t], inv_sqrt_d);
#else
                            vscores[vp] = fg_qsa_score_key_f16(vk, qs[t], inv_sqrt_d);
#endif
                        }
                    }
                }
                fg_qsa_emit_from_scores(sh->qsa_scores.data() + (size_t) t * (size_t) n_pool,
                                        n_pool, n_top_pool, n_kv, pool_idxs, tail_idxs, t, out_row, out_cap, sh,
                                        nvp, vscores);
            }
        }
        return;
    }

    // Token-parallel path (prefill & nth==1): zero barriers; tiles 4 tokens per key load!
    thread_local std::vector<float> tscores;
    const int64_t t0 = nt * ith / nth;
    const int64_t t1 = nt * (ith + 1) / nth;
    for (int64_t tb = t0; tb < t1; tb += 4) {
        const int64_t bn = std::min<int64_t>(4, t1 - tb);
        bool need_score = false;
        int64_t nv_b[4] = {};
        const uint16_t * pm_raw[4];
        const ggml_fp16_t * pm_f16[4];
        const float * qs[4][IDX_H];
#if defined(__ARM_FEATURE_FP16_FML)
        alignas(64) float16_t qh[4][IDX_H][IDX_D];
#endif
        for (int64_t j = 0; j < bn; ++j) {
            const int64_t t = tb + j;
            nv_b[j] = count_valid(t);
            if (nv_b[j] > n_top_pool) need_score = true;
            pm_f16[j] = (const ggml_fp16_t *) ((const char *) pool_mask->data + (size_t) t * pool_mask->nb[1]);
            pm_raw[j] = reinterpret_cast<const uint16_t *>(pm_f16[j]);
            for (int h = 0; h < IDX_H; ++h) {
                qs[j][h] = (const float *) ((const char *) q->data + (size_t) t * q->nb[2] + (size_t) h * q->nb[1]);
#if defined(__ARM_FEATURE_FP16_FML)
                for (int64_t i = 0; i < IDX_D; i += 8) {
                    const float16x4_t lo = vcvt_f16_f32(vld1q_f32(qs[j][h] + i + 0));
                    const float16x4_t hi = vcvt_f16_f32(vld1q_f32(qs[j][h] + i + 4));
                    vst1q_f16(qh[j][h] + i, vcombine_f16(lo, hi));
                }
#endif
            }
        }
        if (!need_score) {
            for (int64_t j = 0; j < bn; ++j) {
                int32_t * out_row = (int32_t *) ((char *) dst->data + (size_t) (tb + j) * dst->nb[1]);
                fg_qsa_emit_all_valid(pm_raw[j], n_pool, n_kv, pool_idxs, tail_idxs, tb + j, out_row, out_cap, sh);
            }
            continue;
        }
        tscores.resize((size_t) bn * (size_t) n_pool);
        for (int64_t ip = 0; ip < n_pool; ++ip) {
            bool any_valid = false;
            for (int64_t j = 0; j < bn; ++j) {
                if (nv_b[j] > n_top_pool && pm_raw[j][ip] != 0xFC00u) {
                    any_valid = true;
                } else {
                    tscores[(size_t) j * (size_t) n_pool + (size_t) ip] = -INFINITY;
                }
            }
            if (!any_valid) continue;
            const auto * k_f16 = pool_key_ptr(ip);
#if defined(__ARM_FEATURE_FP16_FML)
            const float16_t * kh = reinterpret_cast<const float16_t *>(k_f16);
            for (int64_t j = 0; j < bn; ++j) {
                if (nv_b[j] <= n_top_pool || pm_raw[j][ip] == 0xFC00u) continue;
                float s = fg_qsa_score_key_f16_fml(kh, qh[j], inv_sqrt_d);
                if (pm_raw[j][ip] != 0u) s += ggml_fp16_to_fp32(pm_f16[j][ip]);
                tscores[(size_t) j * (size_t) n_pool + (size_t) ip] = s;
            }
#elif defined(__ARM_NEON)
            alignas(64) float kf[IDX_D];
            const float16_t * kh = reinterpret_cast<const float16_t *>(k_f16);
            for (int64_t i = 0; i < IDX_D; i += 8) {
                const float16x8_t h = vld1q_f16(kh + i);
                vst1q_f32(kf + i + 0, vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(kf + i + 4, vcvt_f32_f16(vget_high_f16(h)));
            }
            for (int64_t j = 0; j < bn; ++j) {
                if (nv_b[j] <= n_top_pool || pm_raw[j][ip] == 0xFC00u) continue;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                const float * q0 = qs[j][0], * q1 = qs[j][1], * q2 = qs[j][2], * q3 = qs[j][3];
                for (int64_t i = 0; i < IDX_D; i += 4) {
                    const float32x4_t kv = vld1q_f32(kf + i);
                    a0 = vfmaq_f32(a0, kv, vld1q_f32(q0 + i));
                    a1 = vfmaq_f32(a1, kv, vld1q_f32(q1 + i));
                    a2 = vfmaq_f32(a2, kv, vld1q_f32(q2 + i));
                    a3 = vfmaq_f32(a3, kv, vld1q_f32(q3 + i));
                }
                const float32x4_t dots = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
                float s = vaddvq_f32(vmulq_n_f32(vmaxq_f32(dots, vdupq_n_f32(0.0f)), inv_sqrt_d));
                if (pm_raw[j][ip] != 0u) s += ggml_fp16_to_fp32(pm_f16[j][ip]);
                tscores[(size_t) j * (size_t) n_pool + (size_t) ip] = s;
            }
#else
            for (int64_t j = 0; j < bn; ++j) {
                if (nv_b[j] <= n_top_pool || pm_raw[j][ip] == 0xFC00u) continue;
                float s = fg_qsa_score_key_f16(k_f16, qs[j], inv_sqrt_d);
                if (pm_raw[j][ip] != 0u) s += ggml_fp16_to_fp32(pm_f16[j][ip]);
                tscores[(size_t) j * (size_t) n_pool + (size_t) ip] = s;
            }
#endif
        }
        for (int64_t j = 0; j < bn; ++j) {
            int32_t * out_row = (int32_t *) ((char *) dst->data + (size_t) (tb + j) * dst->nb[1]);
            if (nv_b[j] <= n_top_pool) {
                fg_qsa_emit_all_valid(pm_raw[j], n_pool, n_kv, pool_idxs, tail_idxs, tb + j, out_row, out_cap, sh);
            } else {
                int nvp = tree_vpools(tb + j);
                float vscores[MAX_TREE_VPOOLS];
                for (int vp = 0; vp < MAX_TREE_VPOOLS; ++vp) vscores[vp] = -INFINITY;
                if (nvp > 0) {
                    for (int vp = 0; vp < nvp && vp < MAX_TREE_VPOOLS; ++vp) {
                        alignas(64) ggml_fp16_t vk[IDX_D];
                        if (fg_qsa_build_tree_vpool_key(sh->ctx, layer_il,
                                                        &sh->tree_tail[tb + j][vp * KPOOL],
                                                        sh->tree_pre_start + (uint32_t) (vp * KPOOL), vk)) {
#if defined(__ARM_FEATURE_FP16_FML)
                            vscores[vp] = fg_qsa_score_key_f16_fml(reinterpret_cast<const float16_t *>(vk), qh[j], inv_sqrt_d);
#else
                            vscores[vp] = fg_qsa_score_key_f16(vk, qs[j], inv_sqrt_d);
#endif
                        }
                    }
                }
                fg_qsa_emit_from_scores(tscores.data() + (size_t) j * (size_t) n_pool,
                                        n_pool, n_top_pool, n_kv, pool_idxs, tail_idxs, tb + j, out_row, out_cap, sh,
                                        nvp, vscores);
            }
        }
    }
}

#include "qsa_union.inc"

// Optional async Adreno Vulkan QSA submit/wait callbacks for tri-engine DualPipe overlap.
static std::atomic<fg_vk_qsa_submit_fn> g_vk_qsa_submit_fn{nullptr};
static std::atomic<fg_vk_qsa_wait_fn> g_vk_qsa_wait_fn{nullptr};
static std::atomic<void *> g_vk_qsa_async_ud{nullptr};

extern "C" void fg_set_vk_qsa_async_fns(fg_vk_qsa_submit_fn submit_fn, fg_vk_qsa_wait_fn wait_fn, void * userdata) {
    g_vk_qsa_async_ud.store(userdata, std::memory_order_release);
    g_vk_qsa_wait_fn.store(wait_fn, std::memory_order_release);
    g_vk_qsa_submit_fn.store(submit_fn, std::memory_order_release);
}

static inline bool fg_vk_qsa_async_enabled() {
    if (!g_vk_qsa_submit_fn.load(std::memory_order_acquire) ||
        !g_vk_qsa_wait_fn.load(std::memory_order_acquire)) {
        return false;
    }
    const char * e = std::getenv("OXE_VK_QSA_ASYNC");
    if (e && e[0] == '0' && e[1] == '\0') return false;
    return true;
}

// FG_VK_QSA_LAUNCH: srcs = {q, k, v, sel}, dst = 1-element F32 token (0.0f = launched, -1.0f = fallback).
static void fg_vk_qsa_launch_op(ggml_tensor * dst, int ith, int nth, void *) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    const bool v_q40 = (v->type == GGML_TYPE_Q4_0);
    const float scale = 1.0f / sqrtf((float) HEAD_D);
    fg_vk_qsa_submit_fn submit = g_vk_qsa_submit_fn.load(std::memory_order_acquire);
    int rc = -1;
    if (submit) {
        void * async_ud = g_vk_qsa_async_ud.load(std::memory_order_acquire);
        rc = submit(
            q->ne[1], q->ne[2], k->ne[2], k->ne[1],
            (const float *) q->data, q->nb[1], q->nb[2],
            (const uint8_t *) k->data, k->nb[1], k->nb[2],
            (const uint8_t *) v->data, v->nb[1], v->nb[2],
            (const int32_t *) mask->data, mask->nb[1],
            scale, v_q40 ? 1 : 0,
            ith, nth, async_ud);
    }
    if (ith == 0) {
        ((float *) dst->data)[0] = (rc == 0) ? 0.0f : -1.0f;
    }
}

// FG_VK_QSA_WAIT: srcs = {q, k, v, sel, tok}, dst = [HEAD_D, heads, n_rows, 1] F32.
// Awaits Adreno GPU QSA fence + output copy; falls back seamlessly to CPU Union-Pool QSA if launch/wait failed.
static void fg_vk_qsa_wait_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const auto * q = dst->src[0];
    const auto * tok = dst->src[4];
    const bool launched = (((const float *) tok->data)[0] == 0.0f);
    int rc = -1;
    if (launched) {
        fg_vk_qsa_wait_fn wait_fn = g_vk_qsa_wait_fn.load(std::memory_order_acquire);
        if (wait_fn) {
            void * async_ud = g_vk_qsa_async_ud.load(std::memory_order_acquire);
            rc = wait_fn(q->ne[1], q->ne[2], (float *) dst->data, dst->nb[1], dst->nb[2], ith, nth, async_ud);
        }
    }
    if (rc != 0) {
        // dst->src[0..3] are {q, k, v, mask}: exact same contract as qwen4_attention.
        qwen4_attention(dst, ith, nth, ud);
    }
}

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static inline bool fg_qsa_verify_union_enabled() {
    static const bool on = []() {
        const char * e = std::getenv("OXE_QSA_VERIFY_UNION");
        if (!e || !*e) return true;
        std::string v(e);
        for (char & ch : v) ch = (char) std::tolower((unsigned char) ch);
        return !(v == "0" || v == "false" || v == "off" || v == "no");
    }();
    return on;
}

// Exact Union-Pool Verify QSA (`2 <= n_eff <= FG_GRAPH_SLOTS`, GQA=8, Q8_0 K, Q8_0/Q4_0 V, I32 selector).
// Reads & dequantizes every shared K and V row ONCE across all verify tree/chain lanes (7-8x less DRAM),
// while computing the exact same FP16-normalized Q * int8 K scores and FP32 V accumulation as T=1 decode.
static void qwen4_attention_verify_union(
    ggml_tensor * dst,
    const ggml_tensor * q,
    const ggml_tensor * k,
    const ggml_tensor * v,
    const ggml_tensor * mask,
    int64_t n_eff,
    int ith, int nth,
    float scale,
    bool v_q40,
    Qwen4AttnShared * sh
) {
    constexpr int64_t VBLK = 128;
    const int64_t heads = q->ne[2];
    const int64_t n_kvh = k->ne[2];
    const int64_t n_kv  = k->ne[1];

    // Step 1: Parallel Q block-normalization across all threads + exact sorted union on ith == 0.
    const int64_t total_qh = n_eff * heads;
    for (int64_t u = ith; u < total_qh; u += nth) {
        const int64_t h = u % heads;
        const int64_t t = u / heads;
        const float * qp = (const float *) ((const char *) q->data + t * q->nb[1] + h * q->nb[2]);
        for (int64_t blk_i = 0; blk_i < HEAD_D / 32; ++blk_i) {
            const float * bp = qp + blk_i * 32;
            float32x4_t vm0 = vabsq_f32(vld1q_f32(bp + 0));
            float32x4_t vm1 = vabsq_f32(vld1q_f32(bp + 4));
            float32x4_t vm2 = vabsq_f32(vld1q_f32(bp + 8));
            float32x4_t vm3 = vabsq_f32(vld1q_f32(bp + 12));
            vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(bp + 16)));
            vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(bp + 20)));
            vm2 = vmaxq_f32(vm2, vabsq_f32(vld1q_f32(bp + 24)));
            vm3 = vmaxq_f32(vm3, vabsq_f32(vld1q_f32(bp + 28)));
            const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
            sh->u_qd[t][h][blk_i] = amax;
            const float32x4_t vinv = vdupq_n_f32(amax > 0.0f ? (1.0f / amax) : 0.0f);
            float16_t * dst_h = sh->u_qh[t][h] + blk_i * 32;
            for (int off = 0; off < 32; off += 8) {
                const float16x4_t lo = vcvt_f16_f32(vmulq_f32(vld1q_f32(bp + off + 0), vinv));
                const float16x4_t hi = vcvt_f16_f32(vmulq_f32(vld1q_f32(bp + off + 4), vinv));
                vst1q_f16(dst_h + off, vcombine_f16(lo, hi));
            }
        }
    }
    if (ith == 0) {
        if ((int64_t) sh->u_seen.size() < n_kv) {
            sh->u_seen.assign((size_t) n_kv, 0u);
        }
        sh->u_pos.clear();
        for (int64_t t = 0; t < n_eff; ++t) {
            const int32_t * row = (const int32_t *) ((const char *) mask->data + (size_t) t * mask->nb[1]);
            const int64_t na = (int64_t) row[0];
            const int32_t * pos = row + 1;
            const uint16_t bit = (uint16_t) (1u << t);
            for (int64_t j = 0; j < na; ++j) {
                const int32_t p = pos[j];
                if ((uint32_t) p < (uint32_t) n_kv) {
                    if (sh->u_seen[(size_t) p] == 0u) sh->u_pos.push_back(p);
                    sh->u_seen[(size_t) p] |= bit;
                }
            }
        }
        std::sort(sh->u_pos.begin(), sh->u_pos.end());
        const size_t nu = sh->u_pos.size();
        sh->u_mask.resize(nu);
        for (size_t i = 0; i < nu; ++i) {
            const size_t p = (size_t) sh->u_pos[i];
            sh->u_mask[i] = sh->u_seen[p];
            sh->u_seen[p] = 0u;
        }
        const int64_t nb = std::max<int64_t>(1, ((int64_t) nu + VBLK - 1) / VBLK);
        const size_t nslots = (size_t) n_eff * (size_t) heads * (size_t) nb;
        sh->part_M.resize(nslots);
        sh->part_S.resize(nslots);
        sh->part_O.resize(nslots * HEAD_D);
    }
    sh->bar.wait(ith, nth);

    const int64_t n_u = (int64_t) sh->u_pos.size();
    if (n_u == 0) {
        for (int64_t uh = ith; uh < total_qh; uh += nth) {
            const int64_t h = uh % heads;
            const int64_t t = uh / heads;
            auto * out = (float *) ((char *) dst->data + h * dst->nb[1] + t * dst->nb[2]);
            std::fill(out, out + HEAD_D, 0.0f);
        }
        return;
    }

    const int64_t nb = (n_u + VBLK - 1) / VBLK;
    const int64_t total_units = n_kvh * nb;
    const int32_t * u_pos = sh->u_pos.data();
    const uint16_t * u_mask = sh->u_mask.data();
    const uint8x16_t mask4 = vdupq_n_u8(0x0Fu);
    const int8x16_t sub8   = vdupq_n_s8(8);

    // Step 2: Parallel (kv_head, chunk) pass — each K and V row loaded & widened ONCE across all active lanes.
    for (int64_t u = ith; u < total_units; u += nth) {
        const int64_t g  = u % n_kvh;
        const int64_t b  = u / n_kvh;
        const int64_t j0 = b * VBLK;
        const int64_t nc = std::min<int64_t>(VBLK, n_u - j0);
        const char * kbase = (const char *) k->data + g * k->nb[2];
        const char * vbase = (const char *) v->data + g * v->nb[2];
        const size_t knb1 = k->nb[1];
        const size_t vnb1 = v->nb[1];

        alignas(64) float sco[FG_GRAPH_SLOTS][8][VBLK];
        alignas(64) float M[FG_GRAPH_SLOTS][8];
        alignas(64) float qd_loc[FG_GRAPH_SLOTS][HEAD_D / 32][8];
        uint8_t act_j[FG_GRAPH_SLOTS][VBLK];
        int act_cnt[FG_GRAPH_SLOTS] = {};

        for (int64_t t = 0; t < n_eff; ++t) {
            for (int q_i = 0; q_i < 8; ++q_i) M[t][q_i] = -INFINITY;
            for (int64_t bi = 0; bi < HEAD_D / 32; ++bi) {
                for (int q_i = 0; q_i < 8; ++q_i) {
                    qd_loc[t][bi][q_i] = sh->u_qd[t][g * 8 + q_i][bi];
                }
            }
        }

        // 2a. QK^T: single pass over K rows in chunk.
        for (int64_t j = 0; j < nc; ++j) {
            if (j + 2 < nc) {
                fg_prfm_kv_row(kbase + (size_t) u_pos[j0 + j + 2] * knb1, 272);
            }
            const uint8_t * kb = reinterpret_cast<const uint8_t *>(kbase + (size_t) u_pos[j0 + j] * knb1);
            const uint16_t m_all = u_mask[j0 + j];
            float32x4_t acc03[FG_GRAPH_SLOTS];
            float32x4_t acc47[FG_GRAPH_SLOTS];
            {
                uint16_t mm = m_all;
                while (mm) {
                    const int t = __builtin_ctz(mm);
                    mm &= (uint16_t) (mm - 1u);
                    acc03[t] = vdupq_n_f32(0.0f);
                    acc47[t] = vdupq_n_f32(0.0f);
                    act_j[t][act_cnt[t]++] = (uint8_t) j;
                }
            }
            for (int64_t blk_i = 0; blk_i < HEAD_D / 32; ++blk_i) {
                const uint8_t * blk = kb + (size_t) blk_i * 34;
                float16_t dh;
                std::memcpy(&dh, blk, sizeof(dh));
                const float dk = (float) dh;
                const int8_t * qs8 = reinterpret_cast<const int8_t *>(blk + 2);
                const int64_t i0 = blk_i * 32;
                const int8x16_t k0 = vld1q_s8(qs8 + 0);
                const int8x16_t k1 = vld1q_s8(qs8 + 16);
                const float16x8_t kv0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(k0)));
                const float16x8_t kv1 = vcvtq_f16_s16(vmovl_s8(vget_high_s8(k0)));
                const float16x8_t kv2 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(k1)));
                const float16x8_t kv3 = vcvtq_f16_s16(vmovl_s8(vget_high_s8(k1)));
                auto dot_h = [&](const float16_t * qp) -> float32x4_t {
                    float16x8_t bb = vmulq_f16(kv0, vld1q_f16(qp + 0));
                    bb = vfmaq_f16(bb, kv1, vld1q_f16(qp + 8));
                    bb = vfmaq_f16(bb, kv2, vld1q_f16(qp + 16));
                    bb = vfmaq_f16(bb, kv3, vld1q_f16(qp + 24));
                    return vaddq_f32(vcvt_f32_f16(vget_low_f16(bb)), vcvt_f32_f16(vget_high_f16(bb)));
                };
                uint16_t mm = m_all;
                while (mm) {
                    const int t = __builtin_ctz(mm);
                    mm &= (uint16_t) (mm - 1u);
                    const float16_t (*qh_t)[HEAD_D] = sh->u_qh[t] + g * 8;
                    const float32x4_t r0 = dot_h(qh_t[0] + i0);
                    const float32x4_t r1 = dot_h(qh_t[1] + i0);
                    const float32x4_t r2 = dot_h(qh_t[2] + i0);
                    const float32x4_t r3 = dot_h(qh_t[3] + i0);
                    const float32x4_t r4 = dot_h(qh_t[4] + i0);
                    const float32x4_t r5 = dot_h(qh_t[5] + i0);
                    const float32x4_t r6 = dot_h(qh_t[6] + i0);
                    const float32x4_t r7 = dot_h(qh_t[7] + i0);
                    const float32x4_t sum03 = vpaddq_f32(vpaddq_f32(r0, r1), vpaddq_f32(r2, r3));
                    const float32x4_t sum47 = vpaddq_f32(vpaddq_f32(r4, r5), vpaddq_f32(r6, r7));
                    acc03[t] = vfmaq_f32(acc03[t], sum03, vmulq_n_f32(vld1q_f32(&qd_loc[t][blk_i][0]), dk));
                    acc47[t] = vfmaq_f32(acc47[t], sum47, vmulq_n_f32(vld1q_f32(&qd_loc[t][blk_i][4]), dk));
                }
            }
            {
                uint16_t mm = m_all;
                while (mm) {
                    const int t = __builtin_ctz(mm);
                    mm &= (uint16_t) (mm - 1u);
                    float s[8];
                    vst1q_f32(s + 0, vmulq_n_f32(acc03[t], scale));
                    vst1q_f32(s + 4, vmulq_n_f32(acc47[t], scale));
                    for (int q_i = 0; q_i < 8; ++q_i) {
                        sco[t][q_i][j] = s[q_i];
                        if (s[q_i] > M[t][q_i]) M[t][q_i] = s[q_i];
                    }
                }
            }
        }

        // 2b. Per-(token, head) exact expf over only active keys; store transposed into sco_t[j][t][8].
        alignas(64) float sco_t[VBLK][FG_GRAPH_SLOTS][8];
        for (int64_t t = 0; t < n_eff; ++t) {
            const size_t base = ((size_t) t * (size_t) heads + (size_t) (g * 8)) * (size_t) nb + (size_t) b;
            const int cnt = act_cnt[t];
            if (cnt == 0) {
                for (int q_i = 0; q_i < 8; ++q_i) {
                    sh->part_M[base + (size_t) q_i * (size_t) nb] = -INFINITY;
                    sh->part_S[base + (size_t) q_i * (size_t) nb] = 0.0f;
                }
                continue;
            }
            alignas(64) float tmp_s[VBLK];
            for (int q_i = 0; q_i < 8; ++q_i) {
                const float mq = M[t][q_i];
                for (int idx = 0; idx < cnt; ++idx) {
                    tmp_s[idx] = sco[t][q_i][act_j[t][idx]];
                }
                const float32x4_t vmq = vdupq_n_f32(mq);
                float32x4_t vsum = vdupq_n_f32(0.0f);
                int idx = 0;
                for (; idx + 4 <= cnt; idx += 4) {
                    const float32x4_t w = fg_neon_exp_f32x4(vsubq_f32(vld1q_f32(tmp_s + idx), vmq));
                    vst1q_f32(tmp_s + idx, w);
                    vsum = vaddq_f32(vsum, w);
                }
                float S = vaddvq_f32(vsum);
                for (; idx < cnt; ++idx) {
                    const float w = expf(tmp_s[idx] - mq);
                    tmp_s[idx] = w;
                    S += w;
                }
                for (int k_i = 0; k_i < cnt; ++k_i) {
                    sco_t[act_j[t][k_i]][t][q_i] = tmp_s[k_i];
                }
                sh->part_M[base + (size_t) q_i * (size_t) nb] = mq;
                sh->part_S[base + (size_t) q_i * (size_t) nb] = S;
            }
        }

        // 2c. Single-pass 16-row L1-striped V dequant shared across all active tokens in chunk!
        alignas(64) float vf[16][HEAD_D];
        bool t_written[FG_GRAPH_SLOTS] = {};
        for (int64_t j1 = 0; j1 < nc; j1 += 16) {
            const int64_t nj = std::min<int64_t>(16, nc - j1);
            uint16_t stripe_mask = 0u;
            for (int64_t jj = 0; jj < nj; ++jj) {
                stripe_mask |= u_mask[j0 + j1 + jj];
                if (j1 + jj + 2 < nc) {
                    fg_prfm_kv_row(vbase + (size_t) u_pos[j0 + j1 + jj + 2] * vnb1, v_q40 ? 144 : 272);
                }
                const uint8_t * vr = reinterpret_cast<const uint8_t *>(vbase + (size_t) u_pos[j0 + j1 + jj] * vnb1);
                float * dst_v = vf[jj];
                if (v_q40) {
                    for (int64_t bi = 0; bi < HEAD_D / 32; ++bi) {
                        const uint8_t * blk = vr + (size_t) bi * 18;
                        float16_t dh;
                        std::memcpy(&dh, blk, sizeof(dh));
                        const float32x4_t vd = vdupq_n_f32((float) dh);
                        const uint8x16_t q4 = vld1q_u8(blk + 2);
                        const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, mask4)), sub8);
                        const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), sub8);
                        const int16x8_t s0 = vmovl_s8(vget_low_s8(q0));
                        const int16x8_t s1 = vmovl_s8(vget_high_s8(q0));
                        const int16x8_t s2 = vmovl_s8(vget_low_s8(q1));
                        const int16x8_t s3 = vmovl_s8(vget_high_s8(q1));
                        float * dv = dst_v + bi * 32;
                        vst1q_f32(dv + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
                        vst1q_f32(dv + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
                        vst1q_f32(dv + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
                        vst1q_f32(dv + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
                        vst1q_f32(dv + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
                        vst1q_f32(dv + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
                        vst1q_f32(dv + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
                        vst1q_f32(dv + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
                    }
                } else {
                    for (int64_t bi = 0; bi < HEAD_D / 32; ++bi) {
                        const uint8_t * blk = vr + (size_t) bi * 34;
                        float16_t dh;
                        std::memcpy(&dh, blk, sizeof(dh));
                        const float32x4_t vd = vdupq_n_f32((float) dh);
                        const int8_t * qs8 = reinterpret_cast<const int8_t *>(blk + 2);
                        const int8x16_t q0 = vld1q_s8(qs8 + 0);
                        const int8x16_t q1 = vld1q_s8(qs8 + 16);
                        const int16x8_t s0 = vmovl_s8(vget_low_s8(q0));
                        const int16x8_t s1 = vmovl_s8(vget_high_s8(q0));
                        const int16x8_t s2 = vmovl_s8(vget_low_s8(q1));
                        const int16x8_t s3 = vmovl_s8(vget_high_s8(q1));
                        float * dv = dst_v + bi * 32;
                        vst1q_f32(dv + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
                        vst1q_f32(dv + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
                        vst1q_f32(dv + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
                        vst1q_f32(dv + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
                        vst1q_f32(dv + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
                        vst1q_f32(dv + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
                        vst1q_f32(dv + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
                        vst1q_f32(dv + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
                    }
                }
            }
            uint16_t sm = stripe_mask;
            while (sm) {
                const int t = __builtin_ctz(sm);
                sm &= (uint16_t) (sm - 1u);
                const uint16_t bit = (uint16_t) (1u << t);
                const size_t base = ((size_t) t * (size_t) heads + (size_t) (g * 8)) * (size_t) nb + (size_t) b;
                float * out_O = sh->part_O.data() + base * HEAD_D;
                const size_t out_O_stride = (size_t) nb * HEAD_D;
                const bool first_for_t = !t_written[t];
                t_written[t] = true;
                for (int64_t i0 = 0; i0 < HEAD_D; i0 += 8) {
                    float32x4_t a00, a01, a10, a11, a20, a21, a30, a31;
                    float32x4_t a40, a41, a50, a51, a60, a61, a70, a71;
                    if (first_for_t) {
                        a00 = a01 = a10 = a11 = a20 = a21 = a30 = a31 = vdupq_n_f32(0.0f);
                        a40 = a41 = a50 = a51 = a60 = a61 = a70 = a71 = vdupq_n_f32(0.0f);
                    } else {
                        a00 = vld1q_f32(out_O + (size_t) 0 * out_O_stride + i0 + 0); a01 = vld1q_f32(out_O + (size_t) 0 * out_O_stride + i0 + 4);
                        a10 = vld1q_f32(out_O + (size_t) 1 * out_O_stride + i0 + 0); a11 = vld1q_f32(out_O + (size_t) 1 * out_O_stride + i0 + 4);
                        a20 = vld1q_f32(out_O + (size_t) 2 * out_O_stride + i0 + 0); a21 = vld1q_f32(out_O + (size_t) 2 * out_O_stride + i0 + 4);
                        a30 = vld1q_f32(out_O + (size_t) 3 * out_O_stride + i0 + 0); a31 = vld1q_f32(out_O + (size_t) 3 * out_O_stride + i0 + 4);
                        a40 = vld1q_f32(out_O + (size_t) 4 * out_O_stride + i0 + 0); a41 = vld1q_f32(out_O + (size_t) 4 * out_O_stride + i0 + 4);
                        a50 = vld1q_f32(out_O + (size_t) 5 * out_O_stride + i0 + 0); a51 = vld1q_f32(out_O + (size_t) 5 * out_O_stride + i0 + 4);
                        a60 = vld1q_f32(out_O + (size_t) 6 * out_O_stride + i0 + 0); a61 = vld1q_f32(out_O + (size_t) 6 * out_O_stride + i0 + 4);
                        a70 = vld1q_f32(out_O + (size_t) 7 * out_O_stride + i0 + 0); a71 = vld1q_f32(out_O + (size_t) 7 * out_O_stride + i0 + 4);
                    }
                    for (int64_t jj = 0; jj < nj; ++jj) {
                        if ((u_mask[j0 + j1 + jj] & bit) == 0u) continue;
                        const float32x4_t v0 = vld1q_f32(vf[jj] + i0 + 0);
                        const float32x4_t v1 = vld1q_f32(vf[jj] + i0 + 4);
                        const float32x4_t wlo = vld1q_f32(sco_t[j1 + jj][t] + 0);
                        const float32x4_t whi = vld1q_f32(sco_t[j1 + jj][t] + 4);
                        a00 = vfmaq_laneq_f32(a00, v0, wlo, 0); a01 = vfmaq_laneq_f32(a01, v1, wlo, 0);
                        a10 = vfmaq_laneq_f32(a10, v0, wlo, 1); a11 = vfmaq_laneq_f32(a11, v1, wlo, 1);
                        a20 = vfmaq_laneq_f32(a20, v0, wlo, 2); a21 = vfmaq_laneq_f32(a21, v1, wlo, 2);
                        a30 = vfmaq_laneq_f32(a30, v0, wlo, 3); a31 = vfmaq_laneq_f32(a31, v1, wlo, 3);
                        a40 = vfmaq_laneq_f32(a40, v0, whi, 0); a41 = vfmaq_laneq_f32(a41, v1, whi, 0);
                        a50 = vfmaq_laneq_f32(a50, v0, whi, 1); a51 = vfmaq_laneq_f32(a51, v1, whi, 1);
                        a60 = vfmaq_laneq_f32(a60, v0, whi, 2); a61 = vfmaq_laneq_f32(a61, v1, whi, 2);
                        a70 = vfmaq_laneq_f32(a70, v0, whi, 3); a71 = vfmaq_laneq_f32(a71, v1, whi, 3);
                    }
                    vst1q_f32(out_O + (size_t) 0 * out_O_stride + i0 + 0, a00); vst1q_f32(out_O + (size_t) 0 * out_O_stride + i0 + 4, a01);
                    vst1q_f32(out_O + (size_t) 1 * out_O_stride + i0 + 0, a10); vst1q_f32(out_O + (size_t) 1 * out_O_stride + i0 + 4, a11);
                    vst1q_f32(out_O + (size_t) 2 * out_O_stride + i0 + 0, a20); vst1q_f32(out_O + (size_t) 2 * out_O_stride + i0 + 4, a21);
                    vst1q_f32(out_O + (size_t) 3 * out_O_stride + i0 + 0, a30); vst1q_f32(out_O + (size_t) 3 * out_O_stride + i0 + 4, a31);
                    vst1q_f32(out_O + (size_t) 4 * out_O_stride + i0 + 0, a40); vst1q_f32(out_O + (size_t) 4 * out_O_stride + i0 + 4, a41);
                    vst1q_f32(out_O + (size_t) 5 * out_O_stride + i0 + 0, a50); vst1q_f32(out_O + (size_t) 5 * out_O_stride + i0 + 4, a51);
                    vst1q_f32(out_O + (size_t) 6 * out_O_stride + i0 + 0, a60); vst1q_f32(out_O + (size_t) 6 * out_O_stride + i0 + 4, a61);
                    vst1q_f32(out_O + (size_t) 7 * out_O_stride + i0 + 0, a70); vst1q_f32(out_O + (size_t) 7 * out_O_stride + i0 + 4, a71);
                }
            }
        }
    }
    sh->bar.wait(ith, nth);

    // Step 3: Deterministic ascending block merge per (token, head).
    for (int64_t uh = ith; uh < total_qh; uh += nth) {
        const int64_t h = uh % heads;
        const int64_t t = uh / heads;
        auto * out = (float *) ((char *) dst->data + h * dst->nb[1] + t * dst->nb[2]);
        const size_t base = ((size_t) t * (size_t) heads + (size_t) h) * (size_t) nb;
        float M = -INFINITY;
        for (int64_t b = 0; b < nb; ++b) M = std::max(M, sh->part_M[base + (size_t) b]);
        std::fill(out, out + HEAD_D, 0.0f);
        if (M == -INFINITY) continue;
        float S = 0.0f;
        for (int64_t b = 0; b < nb; ++b) {
            const float sb = sh->part_S[base + (size_t) b];
            if (sb == 0.0f) continue;
            const float w = expf(sh->part_M[base + (size_t) b] - M);
            S += sb * w;
            const float * po = sh->part_O.data() + (base + (size_t) b) * HEAD_D;
            for (int64_t i = 0; i < HEAD_D; ++i) out[i] += po[i] * w;
        }
        if (S > 0.0f) {
            const float inv = 1.0f / S;
            for (int64_t i = 0; i < HEAD_D; ++i) out[i] *= inv;
        }
    }
}
#endif

static void qwen4_attention(ggml_tensor * dst, int ith, int nth, void * ud) {
    const auto *q = dst->src[0], *k = dst->src[1], *v = dst->src[2], *mask = dst->src[3];
    const bool is_q80 = k->type == GGML_TYPE_Q8_0;
    const bool v_q40 = v->type == GGML_TYPE_Q4_0;
    GGML_ASSERT((k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16) ||
                (is_q80 && (v->type == GGML_TYPE_Q8_0 || v_q40)));
    const bool is_compact_sel = mask->type == GGML_TYPE_I32;
    const int64_t n_rows = q->ne[1], heads = q->ne[2], n_kvh = k->ne[2];
    const int64_t groups = heads / n_kvh;
    const int64_t n_kv = k->ne[1];
    const float scale = 1.0f / sqrtf((float) HEAD_D);
    constexpr int64_t BLK = 256;

    // Parallel block-split path for short batches (decode / MTP verify: n_rows <= FG_GRAPH_SLOTS) when
    // shared scratch/barrier is provided and nth > n_rows * n_kvh.
    auto * sh = static_cast<Qwen4AttnShared *>(ud);
    const int64_t n_eff = (sh && sh->ctx && sh->ctx->lane_drop_enabled != 0 && n_rows <= FG_GRAPH_SLOTS)
        ? std::min<int64_t>(n_rows, std::max<int64_t>(1, sh->ctx->active_lanes.load(std::memory_order_relaxed)))
        : n_rows;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    // Exact Union-Pool Verify QSA (`2 <= n_eff <= FG_GRAPH_SLOTS`): reads shared KV rows ONCE across all tree/chain lanes!
    if (sh && n_eff >= 2 && n_rows <= FG_GRAPH_SLOTS && groups == 8 && heads <= 16 && is_q80 && is_compact_sel &&
        fg_qsa_verify_union_enabled()) {
        qwen4_attention_verify_union(dst, q, k, v, mask, n_eff, ith, nth, scale, v_q40, sh);
        return;
    }
#endif
    if (sh && n_rows <= FG_GRAPH_SLOTS && groups <= 16 && nth > n_eff * n_kvh && n_kv > BLK) {
        if (ith == 0) {
            int64_t max_nb = 1;
            for (int64_t t = 0; t < n_eff; ++t) {
                if (is_compact_sel) {
                    const int32_t * row = (const int32_t *) ((const char *) mask->data + (size_t) t * mask->nb[1]);
                    sh->n_active[t] = (int64_t) row[0];
                } else {
                    const auto * allowed = (const ggml_fp16_t *) ((const char *) mask->data + t * mask->nb[1]);
                    qwen4_scan_active_mask(allowed, n_kv, sh->act_pos[t], sh->act_bias[t]);
                    sh->n_active[t] = (int64_t) sh->act_pos[t].size();
                }
                const int64_t nb = (sh->n_active[t] + BLK - 1) / BLK;
                if (nb > max_nb) max_nb = nb;
            }
            const size_t nslots = (size_t) n_eff * (size_t) heads * (size_t) max_nb;
            sh->part_M.resize(nslots);
            sh->part_S.resize(nslots);
            sh->part_O.resize(nslots * HEAD_D);
        }
        sh->bar.wait(ith, nth);
        int64_t max_nb = 1;
        for (int64_t t = 0; t < n_eff; ++t) {
            const int64_t nb = (sh->n_active[t] + BLK - 1) / BLK;
            if (nb > max_nb) max_nb = nb;
        }
        const int64_t total_units = n_eff * n_kvh * max_nb;
        for (int64_t u = ith; u < total_units; u += nth) {
            const int64_t b = u % max_nb;
            const int64_t g = (u / max_nb) % n_kvh;
            const int64_t t = u / (max_nb * n_kvh);
            const int64_t na = sh->n_active[t];
            const int64_t j0 = b * BLK;
            const int64_t nc = j0 < na ? std::min<int64_t>(BLK, na - j0) : 0;
            const float * qs[16];
            for (int64_t qi = 0; qi < groups; ++qi)
                qs[qi] = (const float *) ((const char *) q->data + t * q->nb[1] + (g * groups + qi) * q->nb[2]);
            float bM[16], bS[16];
            const size_t base = ((size_t) t * (size_t) heads + (size_t) (g * groups)) * (size_t) max_nb + (size_t) b;
            const int32_t * pos_ptr = is_compact_sel
                ? ((const int32_t *) ((const char *) mask->data + (size_t) t * mask->nb[1]) + 1 + j0)
                : (sh->act_pos[t].data() + j0);
            const float * bias_ptr = is_compact_sel ? nullptr : (sh->act_bias[t].data() + j0);
            qwen4_attn_block_gqa(
                qs, groups,
                (const char *) k->data + g * k->nb[2], k->nb[1],
                (const char *) v->data + g * v->nb[2], v->nb[1],
                pos_ptr, bias_ptr, nc,
                scale, is_q80, bM, bS, sh->part_O.data() + base * HEAD_D, (size_t) max_nb * HEAD_D, v_q40);
            for (int64_t qi = 0; qi < groups; ++qi) {
                sh->part_M[base + (size_t) qi * (size_t) max_nb] = bM[qi];
                sh->part_S[base + (size_t) qi * (size_t) max_nb] = bS[qi];
            }
        }
        sh->bar.wait(ith, nth);
        // Merge blocks in deterministic ascending block order per (token, head)
        const int64_t nh_tot = n_eff * heads;
        for (int64_t uh = ith; uh < nh_tot; uh += nth) {
            const int64_t h = uh % heads;
            const int64_t t = uh / heads;
            const int64_t nb = (sh->n_active[t] + BLK - 1) / BLK;
            auto * out = (float *) ((char *) dst->data + h * dst->nb[1] + t * dst->nb[2]);
            if (nb == 0) {
                std::fill(out, out + HEAD_D, 0.0f);
                continue;
            }
            const size_t base = ((size_t) t * (size_t) heads + (size_t) h) * (size_t) max_nb;
            float M = -INFINITY;
            for (int64_t b = 0; b < nb; ++b) M = std::max(M, sh->part_M[base + (size_t) b]);
            std::fill(out, out + HEAD_D, 0.0f);
            float S = 0.0f;
            for (int64_t b = 0; b < nb; ++b) {
                const float sb = sh->part_S[base + (size_t) b];
                if (sb == 0.0f) continue;
                const float w = expf(sh->part_M[base + (size_t) b] - M);
                S += sb * w;
                const float * po = sh->part_O.data() + (base + (size_t) b) * HEAD_D;
                for (int64_t i = 0; i < HEAD_D; ++i) out[i] += po[i] * w;
            }
            if (S > 0.0f) {
                const float inv = 1.0f / S;
                for (int64_t i = 0; i < HEAD_D; ++i) out[i] *= inv;
            }
        }
        return;
    }

    // Standard per-(token, kv_head) path (prefill & selftest): zero barriers, GQA-shared NEON.
    // For prefill (n_rows >= 4, GQA=8, Q8_0, compact QSA selector), tile 4 consecutive query tokens
    // per KV head so shared 256-key blocks load & dequantize K and V ONCE across 32 query heads.
    thread_local std::vector<int32_t> act_pos;
    thread_local std::vector<float> act_bias;
    thread_local std::vector<float> acc_all;
    thread_local std::vector<float> all_M;
    thread_local std::vector<float> all_S;
    thread_local std::vector<float> all_O;
    // Optional Adreno Vulkan QSA offload (prefill only: n_rows > FG_GRAPH_SLOTS so T=1..8
    // speculative verify stays bitwise identical to T=1 FP32 decode).
    if (n_rows > FG_GRAPH_SLOTS && groups == 8 && is_q80 && is_compact_sel) {
        if (qsa_vk_try_dispatch(dst, q, k, v, mask, ith, nth, scale, v_q40) == 0) {
            return;
        }
    }
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    // Wave 3B: CPU 16-token Union-Pool QSA Turbo (`OXE_QSA_UNION=0` escape hatch).
    // Restricted to prefill (n_rows > FG_GRAPH_SLOTS) so T=1..8 verify matches T=1 FP32 decode bit-exactly.
    if (n_rows > FG_GRAPH_SLOTS && groups == 8 && is_q80 && is_compact_sel && qsa_union_enabled()) {
        qwen4_attention_qsa_union(dst, q, k, v, mask, ith, nth, scale, v_q40);
        return;
    }
    if (n_rows >= 4 && groups == 8 && is_q80 && is_compact_sel) {
        const int64_t n_tb = (n_rows + 3) / 4;
        const int64_t units_qt = n_tb * n_kvh;
        for (int64_t u = ith; u < units_qt; u += nth) {
            const int64_t g = u % n_kvh;
            const int64_t tb = (u / n_kvh) * 4;
            const int64_t qn = std::min<int64_t>(4, n_rows - tb);
            int64_t na[4] = {};
            const int32_t * pb[4] = {};
            const float * qs4[4][8];
            int64_t max_nb = 0;
            for (int64_t qt = 0; qt < qn; ++qt) {
                const int32_t * row = (const int32_t *) ((const char *) mask->data + (size_t) (tb + qt) * mask->nb[1]);
                na[qt] = (int64_t) row[0];
                pb[qt] = row + 1;
                const int64_t nb = (na[qt] + BLK - 1) / BLK;
                if (nb > max_nb) max_nb = nb;
                for (int qi = 0; qi < 8; ++qi)
                    qs4[qt][qi] = (const float *) ((const char *) q->data + (tb + qt) * q->nb[1] + (g * 8 + qi) * q->nb[2]);
            }
            if (max_nb == 0) {
                for (int64_t qt = 0; qt < qn; ++qt) {
                    for (int qi = 0; qi < 8; ++qi) {
                        auto * out = (float *) ((char *) dst->data + (g * 8 + qi) * dst->nb[1] + (tb + qt) * dst->nb[2]);
                        std::fill(out, out + HEAD_D, 0.0f);
                    }
                }
                continue;
            }
            const size_t per_tok_ms = (size_t) max_nb * 8u;
            all_M.resize((size_t) qn * per_tok_ms);
            all_S.resize((size_t) qn * per_tok_ms);
            all_O.resize((size_t) qn * per_tok_ms * HEAD_D);
            const char * kptr = (const char *) k->data + g * k->nb[2];
            const char * vptr = (const char *) v->data + g * v->nb[2];
            for (int64_t b = 0; b < max_nb; ++b) {
                const int64_t j0 = b * BLK;
                // Check if all `qn` tokens have the exact same active positions for this 256-key block.
                bool shared_blk = (qn >= 2 && j0 < na[0]);
                const int64_t nc0 = shared_blk ? std::min<int64_t>(BLK, na[0] - j0) : 0;
                if (shared_blk) {
                    for (int64_t qt = 1; qt < qn; ++qt) {
                        const int64_t ncq = (j0 < na[qt]) ? std::min<int64_t>(BLK, na[qt] - j0) : 0;
                        if (ncq != nc0 || std::memcmp(pb[qt] + j0, pb[0] + j0, (size_t) nc0 * sizeof(int32_t)) != 0) {
                            shared_blk = false;
                            break;
                        }
                    }
                }
                if (shared_blk) {
                    float bM[4][8], bS[4][8];
                    float * bO[4];
                    for (int64_t qt = 0; qt < qn; ++qt)
                        bO[qt] = all_O.data() + ((size_t) qt * per_tok_ms + (size_t) b * 8u) * HEAD_D;
                    qwen4_attn_block_gqa_qt4(qs4, qn, kptr, k->nb[1], vptr, v->nb[1], pb[0] + j0, nc0, scale, bM, bS, bO, HEAD_D, v_q40);
                    for (int64_t qt = 0; qt < qn; ++qt) {
                        std::memcpy(all_M.data() + (size_t) qt * per_tok_ms + (size_t) b * 8u, bM[qt], 8 * sizeof(float));
                        std::memcpy(all_S.data() + (size_t) qt * per_tok_ms + (size_t) b * 8u, bS[qt], 8 * sizeof(float));
                    }
                } else {
                    for (int64_t qt = 0; qt < qn; ++qt) {
                        if (j0 >= na[qt]) continue;
                        const int64_t nc = std::min<int64_t>(BLK, na[qt] - j0);
                        const size_t base = (size_t) qt * per_tok_ms + (size_t) b * 8u;
                        qwen4_attn_block_gqa(qs4[qt], 8, kptr, k->nb[1], vptr, v->nb[1], pb[qt] + j0, nullptr, nc,
                                             scale, true, all_M.data() + base, all_S.data() + base, all_O.data() + base * HEAD_D, HEAD_D, v_q40);
                    }
                }
            }
            for (int64_t qt = 0; qt < qn; ++qt) {
                const int64_t nb = (na[qt] + BLK - 1) / BLK;
                const size_t tbase = (size_t) qt * per_tok_ms;
                for (int qi = 0; qi < 8; ++qi) {
                    auto * out = (float *) ((char *) dst->data + (g * 8 + qi) * dst->nb[1] + (tb + qt) * dst->nb[2]);
                    if (nb == 0) {
                        std::fill(out, out + HEAD_D, 0.0f);
                        continue;
                    }
                    if (nb == 1) {
                        const float sb = all_S[tbase + (size_t) qi];
                        const float inv = sb > 0.0f ? 1.0f / sb : 0.0f;
                        const float * src = all_O.data() + (tbase + (size_t) qi) * HEAD_D;
                        for (int64_t i = 0; i < HEAD_D; ++i) out[i] = src[i] * inv;
                        continue;
                    }
                    float gM = -INFINITY;
                    for (int64_t b = 0; b < nb; ++b) gM = std::max(gM, all_M[tbase + (size_t) b * 8u + (size_t) qi]);
                    std::fill(out, out + HEAD_D, 0.0f);
                    float S = 0.0f;
                    for (int64_t b = 0; b < nb; ++b) {
                        const float sb = all_S[tbase + (size_t) b * 8u + (size_t) qi];
                        if (sb == 0.0f) continue;
                        const float w = expf(all_M[tbase + (size_t) b * 8u + (size_t) qi] - gM);
                        S += sb * w;
                        const float * po = all_O.data() + (tbase + (size_t) b * 8u + (size_t) qi) * HEAD_D;
                        for (int64_t i = 0; i < HEAD_D; ++i) out[i] += po[i] * w;
                    }
                    if (S > 0.0f) {
                        const float inv = 1.0f / S;
                        for (int64_t i = 0; i < HEAD_D; ++i) out[i] *= inv;
                    }
                }
            }
        }
        return;
    }
#endif
    const int64_t units = n_rows * n_kvh;
    for (int64_t u = ith; u < units; u += nth) {
        const int64_t g = u % n_kvh;
        const int64_t t = u / n_kvh;
        const int32_t * pos_base = nullptr;
        const float * bias_base = nullptr;
        int64_t na = 0;
        if (is_compact_sel) {
            const int32_t * row = (const int32_t *) ((const char *) mask->data + (size_t) t * mask->nb[1]);
            na = (int64_t) row[0];
            pos_base = row + 1;
            bias_base = nullptr;
        } else {
            const auto * allowed = (const ggml_fp16_t *) ((const char *) mask->data + t * mask->nb[1]);
            qwen4_scan_active_mask(allowed, n_kv, act_pos, act_bias);
            na = (int64_t) act_pos.size();
            pos_base = act_pos.data();
            bias_base = act_bias.data();
        }
        if (na == 0) {
            for (int64_t qi = 0; qi < groups; ++qi) {
                auto * out = (float *) ((char *) dst->data + (g * groups + qi) * dst->nb[1] + t * dst->nb[2]);
                std::fill(out, out + HEAD_D, 0.0f);
            }
            continue;
        }
        const float * qs[16];
        for (int64_t qi = 0; qi < groups; ++qi)
            qs[qi] = (const float *) ((const char *) q->data + t * q->nb[1] + (g * groups + qi) * q->nb[2]);
        const int64_t nb = (na + BLK - 1) / BLK;
        if (nb == 1) {
            float bM[16], bS[16];
            acc_all.resize((size_t) groups * HEAD_D);
            qwen4_attn_block_gqa(
                qs, groups,
                (const char *) k->data + g * k->nb[2], k->nb[1],
                (const char *) v->data + g * v->nb[2], v->nb[1],
                pos_base, bias_base, na,
                scale, is_q80, bM, bS, acc_all.data(), HEAD_D, v_q40);
            for (int64_t qi = 0; qi < groups; ++qi) {
                auto * out = (float *) ((char *) dst->data + (g * groups + qi) * dst->nb[1] + t * dst->nb[2]);
                const float inv = bS[qi] > 0.0f ? 1.0f / bS[qi] : 0.0f;
                const float * src = acc_all.data() + (size_t) qi * HEAD_D;
                for (int64_t i = 0; i < HEAD_D; ++i) out[i] = src[i] * inv;
            }
        } else {
            // Deterministic 256-cell blocks merged in order (matches the block-split path bitwise)
            float gM[16];
            for (int64_t qi = 0; qi < groups; ++qi) gM[qi] = -INFINITY;
            all_M.resize((size_t) nb * (size_t) groups);
            all_S.resize((size_t) nb * (size_t) groups);
            all_O.resize((size_t) nb * (size_t) groups * HEAD_D);
            for (int64_t b = 0; b < nb; ++b) {
                const int64_t j0 = b * BLK;
                const int64_t nc = std::min<int64_t>(BLK, na - j0);
                qwen4_attn_block_gqa(
                    qs, groups,
                    (const char *) k->data + g * k->nb[2], k->nb[1],
                    (const char *) v->data + g * v->nb[2], v->nb[1],
                    pos_base + j0, bias_base ? (bias_base + j0) : nullptr, nc,
                    scale, is_q80, all_M.data() + (size_t) b * (size_t) groups,
                    all_S.data() + (size_t) b * (size_t) groups,
                    all_O.data() + (size_t) b * (size_t) groups * HEAD_D, HEAD_D, v_q40);
                for (int64_t qi = 0; qi < groups; ++qi)
                    gM[qi] = std::max(gM[qi], all_M[(size_t) b * (size_t) groups + (size_t) qi]);
            }
            for (int64_t qi = 0; qi < groups; ++qi) {
                auto * out = (float *) ((char *) dst->data + (g * groups + qi) * dst->nb[1] + t * dst->nb[2]);
                std::fill(out, out + HEAD_D, 0.0f);
                float S = 0.0f;
                for (int64_t b = 0; b < nb; ++b) {
                    const float sb = all_S[(size_t) b * (size_t) groups + (size_t) qi];
                    if (sb == 0.0f) continue;
                    const float w = expf(all_M[(size_t) b * (size_t) groups + (size_t) qi] - gM[qi]);
                    S += sb * w;
                    const float * po = all_O.data() + ((size_t) b * (size_t) groups + (size_t) qi) * HEAD_D;
                    for (int64_t i = 0; i < HEAD_D; ++i) out[i] += po[i] * w;
                }
                if (S > 0.0f) {
                    const float inv = 1.0f / S;
                    for (int64_t i = 0; i < HEAD_D; ++i) out[i] *= inv;
                }
            }
        }
    }
}

static void attn_pv_accum(float * acc, const float * p, const int64_t * cells, int nc, const char * vbase, size_t vnb1, int64_t DV) {
#if defined(__ARM_NEON)
    if (DV % 64 == 0) {
        for (int64_t i0 = 0; i0 < DV; i0 += 64) {
            float32x4_t a[16];
            for (int q = 0; q < 16; ++q) a[q] = vdupq_n_f32(0.0f);
            for (int j = 0; j < nc; ++j) {
                const ggml_fp16_t * vr = (const ggml_fp16_t *) (vbase + (size_t) cells[j] * vnb1) + i0;
                const float16_t * vh = reinterpret_cast<const float16_t *>(vr);
                const float pj = p[j];
                for (int q = 0; q < 16; ++q) {
                    const float32x4_t vf4 = vcvt_f32_f16(vld1_f16(vh + 4 * q));
                    a[q] = vfmaq_n_f32(a[q], vf4, pj);
                }
            }
            for (int q = 0; q < 16; ++q) vst1q_f32(acc + i0 + 4 * q, a[q]);
        }
        return;
    }
#endif
    for (int64_t i = 0; i < DV; ++i) acc[i] = 0.0f;
    for (int j = 0; j < nc; ++j) {
        const ggml_fp16_t * vr = (const ggml_fp16_t *) (vbase + (size_t) cells[j] * vnb1);
        const float pj = p[j];
        for (int64_t i = 0; i < DV; ++i) acc[i] += pj * ggml_fp16_to_fp32(vr[i]);
    }
}

// Row/head-tiled mode-1 path for many-row ubatches (prefill): unit = (tile of AT_ROWS query rows, kv head, block); the
// rk query heads sharing the kv head and the tile's rows use each K row and each converted V chunk once. Per query the
// operations are exactly the untiled path's (same kq_dot score, cell-order max / expf / sum, one FMA per (cell, dim)
// in cell order starting from 0), so every output equals the untiled unit's bit for bit: thread-count, batch and
// tiling independent (decode == verify).
constexpr int64_t AT_ROWS = 8;
static void attn_part_tiled(ggml_tensor * dst, int ith, int nth) {
    if (fg_pf_attn_part(dst, ith, nth)) return; // PREFILL FP-1 (pf_attn.cpp, --attn-tile): mode 1 in register tiles, same bits
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int64_t DK = k->ne[0], DV = v->ne[0];
    const int64_t n_rows = q->ne[1], n_head = q->ne[2];
    const int64_t n_kv = k->ne[1];
    const int64_t nb = dst->ne[1];
    const int64_t rk = n_head / k->ne[2];
    const int64_t n_kvh = k->ne[2];
    const float sc = ((const float *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 1];
    const auto * tf16 = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    const ggml_vec_dot_t kq_dot = ggml_get_type_traits_cpu(k->type)->vec_dot;
    const int64_t n_rt = (n_rows + AT_ROWS - 1) / AT_ROWS;
    const int64_t QM = AT_ROWS * rk; // queries per unit
    thread_local std::vector<ggml_fp16_t> qh;
    // [cell in block][query] (aliasing sweep: the hot passes walk cells outer, queries inner -> contiguous)
    thread_local std::vector<float> pv;     // score, then p
    thread_local std::vector<uint8_t> on;   // unmasked
    thread_local std::vector<float> mk;     // [tile row][cell in block]: the tile's mask rows, converted once per unit
    mk.resize((size_t) AT_ROWS * FG_ATTN_BLOCK);
    qh.resize((size_t) QM * DK);
    pv.resize((size_t) QM * FG_ATTN_BLOCK);
    on.resize((size_t) QM * FG_ATTN_BLOCK);
    const int64_t units = n_rt * n_kvh * nb;
    for (int64_t u = ith; u < units; u += nth) {
        const int64_t b = u % nb, g = (u / nb) % n_kvh, t = u / (nb * n_kvh);
        const int64_t r0 = t * AT_ROWS, r1 = std::min(n_rows, r0 + AT_ROWS);
        const int64_t c0 = b * FG_ATTN_BLOCK, c1 = std::min(n_kv, (b + 1) * FG_ATTN_BLOCK), ncell = c1 - c0;
        const int64_t nq = (r1 - r0) * rk;
        auto qrow = [&](int64_t qi) { return r0 + qi / rk; };
        auto qhead = [&](int64_t qi) { return g * rk + qi % rk; };
        auto outp = [&](int64_t qi) {
            return (float *) ((char *) dst->data + b * dst->nb[1] + qhead(qi) * dst->nb[2] + qrow(qi) * dst->nb[3]);
        };
        // the tile's mask rows once (power-of-two n_kv rows alias in L1 when re-read per query); masks, lazy Q conversion
        for (int64_t r = r0; r < r1; ++r) {
            const ggml_fp16_t * mp = (const ggml_fp16_t *) ((const char *) mask->data + r * mask->nb[1]);
            for (int64_t j = 0; j < ncell; ++j) mk[(r - r0) * FG_ATTN_BLOCK + j] = ggml_fp16_to_fp32(mp[c0 + j]);
        }
        std::vector<int> cnt(nq, 0);
        for (int64_t qi = 0; qi < nq; ++qi) {
            const float * mr = mk.data() + (qi / rk) * FG_ATTN_BLOCK;
            for (int64_t j = 0; j < ncell; ++j) {
                const bool o = mr[j] != -INFINITY;
                on[j * QM + qi] = o;
                cnt[qi] += o;
            }
            if (cnt[qi]) {
                const float * pq = (const float *) ((const char *) q->data + qrow(qi) * q->nb[1] + qhead(qi) * q->nb[2]);
                tf16->from_float(pq, qh.data() + qi * DK, DK);
            }
        }
        // pass 1: scores, K row loaded once for all queries
        for (int64_t j = 0; j < ncell; ++j) {
            const char * kr = (const char *) k->data + (c0 + j) * k->nb[1] + g * k->nb[2];
            for (int64_t qi = 0; qi < nq; ++qi) {
                if (!on[j * QM + qi]) continue;
                float s;
                kq_dot((int) DK, &s, 0, kr, 0, qh.data() + qi * DK, 0, 1);
                pv[j * QM + qi] = s * sc + mk[(qi / rk) * FG_ATTN_BLOCK + j];
            }
        }
        if (((const float *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 2] != 3.0f) {
            // mode 1: the original online update per query in cell order (bitwise = the untiled mode-1 unit); each V
            // row converted once per cell for all queries of the tile
            std::vector<float> & vf = attn_vf(DV);
            std::vector<float> Mq(nq, -INFINITY), Sq(nq, 0.0f);
            for (int64_t qi = 0; qi < nq; ++qi) std::fill(outp(qi) + 2, outp(qi) + 2 + DV, 0.0f);
            for (int64_t j = 0; j < ncell; ++j) {
                bool conv = false;
                for (int64_t qi = 0; qi < nq; ++qi) {
                    if (!on[j * QM + qi]) continue;
                    if (!conv) {
                        ggml_fp16_to_fp32_row((const ggml_fp16_t *) ((const char *) v->data + (c0 + j) * v->nb[1] + g * v->nb[2]), vf.data(), DV);
                        conv = true;
                    }
                    const float s = pv[j * QM + qi];
                    float * acc = outp(qi) + 2;
                    float & M = Mq[qi];
                    float & S = Sq[qi];
                    const float Mold = M;
                    float ms = 1.0f, vs = 1.0f;
                    if (s > M) {
                        M = s;
                        ms = expf(Mold - M);
                    } else {
                        vs = expf(s - M);
                    }
                    if (ms != 1.0f) for (int64_t i = 0; i < DV; ++i) acc[i] *= ms;
                    for (int64_t i = 0; i < DV; ++i) acc[i] += vf[i] * vs;
                    S = S * ms + vs;
                }
            }
            for (int64_t qi = 0; qi < nq; ++qi) {
                outp(qi)[0] = Mq[qi];
                outp(qi)[1] = Sq[qi];
            }
            continue;
        }
        // mode 3 (--attn twopass): pass 2 per query: max, p, sum in cell order
        for (int64_t qi = 0; qi < nq; ++qi) {
            float * out = outp(qi);
            std::fill(out + 2, out + 2 + DV, 0.0f);
            if (!cnt[qi]) {
                out[0] = -INFINITY;
                out[1] = 0.0f;
                continue;
            }
            auto ps = [&](int64_t j) -> float & { return pv[j * QM + qi]; };
            auto os = [&](int64_t j) { return on[j * QM + qi]; };
            float Mb = -INFINITY;
            bool firstm = true;
            for (int64_t j = 0; j < ncell; ++j)
                if (os(j)) {
                    Mb = firstm ? ps(j) : std::max(Mb, ps(j));
                    firstm = false;
                }
            float Sb = 0.0f;
            for (int64_t j = 0; j < ncell; ++j)
                if (os(j)) {
                    ps(j) = expf(ps(j) - Mb);
                    Sb += ps(j);
                }
            out[0] = Mb;
            out[1] = Sb;
        }
        // pass 3: V chunk converted once per cell, FMA into every query's accumulator (cell order per query)
        for (int64_t i0 = 0; i0 < DV; i0 += 64) {
            for (int64_t j = 0; j < ncell; ++j) {
                const ggml_fp16_t * vr = (const ggml_fp16_t *) ((const char *) v->data + (c0 + j) * v->nb[1] + g * v->nb[2]) + i0;
#if defined(__ARM_NEON)
                float32x4_t vf[16];
                const float16_t * vh = reinterpret_cast<const float16_t *>(vr);
                for (int qq = 0; qq < 16; ++qq) vf[qq] = vcvt_f32_f16(vld1_f16(vh + 4 * qq));
#else
                float vf[64];
                for (int qq = 0; qq < 64; ++qq) vf[qq] = ggml_fp16_to_fp32(vr[qq]);
#endif
                for (int64_t qi = 0; qi < nq; ++qi) {
                    if (!on[j * QM + qi]) continue;
                    const float pj = pv[j * QM + qi];
                    float * acc = outp(qi) + 2 + i0;
#if defined(__ARM_NEON)
                    for (int qq = 0; qq < 16; ++qq) vst1q_f32(acc + 4 * qq, vfmaq_n_f32(vld1q_f32(acc + 4 * qq), vf[qq], pj));
#else
                    for (int qq = 0; qq < 64; ++qq) acc[qq] += pj * vf[qq];
#endif
                }
            }
        }
    }
}

void attn_part_op(ggml_tensor * dst, int ith, int nth, void *) {
    {
        // many rows (prefill, but not the precise reference mode): the tiled path, same bits per query
        const ggml_tensor * q0 = dst->src[0];
        const bool precise = ((const float *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 2] == 2.0f;
        if (!precise && q0->ne[1] >= 2 * AT_ROWS && dst->src[2]->ne[0] % 64 == 0 && q0->ne[2] / dst->src[1]->ne[2] == q0->ne[2] / dst->src[2]->ne[2]) {
            attn_part_tiled(dst, ith, nth);
            return;
        }
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int64_t DK = k->ne[0], DV = v->ne[0];
    const int64_t n_rows = q->ne[1], n_head = q->ne[2];
    const int64_t n_kv = k->ne[1];
    const int64_t nb = dst->ne[1];
    const int64_t rk = n_head / k->ne[2], rv = n_head / v->ne[2];
    const auto * tf16 = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    const ggml_vec_dot_t kq_dot = ggml_get_type_traits_cpu(k->type)->vec_dot;
    std::vector<ggml_fp16_t> qh(DK);
    const int64_t units = n_rows * n_head * nb;
    for (int64_t u = ith; u < units; u += nth) {
        const int64_t b = u % nb, h = (u / nb) % n_head, r = u / (nb * n_head);
        float * out = (float *) ((char *) dst->data + b * dst->nb[1] + h * dst->nb[2] + r * dst->nb[3]);
        float * acc = out + 2;
        std::fill(acc, acc + DV, 0.0f);
        const ggml_fp16_t * mp = (const ggml_fp16_t *) ((const char *) mask->data + r * mask->nb[1]);
        const float * pq = (const float *) ((const char *) q->data + r * q->nb[1] + h * q->nb[2]);
        bool q_ready = false;
        // the KQ scale rides in the last op_params slot (the custom-op params use the first 24 bytes),
        // the mode in the one before: 2 = precise reference (f32 Q, f64 KQ dot, f64 accumulators)
        const float sc = ((const float *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 1];
        if (((const float *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 2] == 2.0f) {
            std::vector<double> accd(DV);
            double Md = -INFINITY, Sd = 0.0;
            for (int64_t ic = b * FG_ATTN_BLOCK; ic < std::min(n_kv, (b + 1) * FG_ATTN_BLOCK); ++ic) {
                const float mv = ggml_fp16_to_fp32(mp[ic]);
                if (mv == -INFINITY) continue;
                GGML_ASSERT(k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16);
                const ggml_fp16_t * kd = (const ggml_fp16_t *) ((const char *) k->data + ic * k->nb[1] + (h / rk) * k->nb[2]);
                double sd = 0.0;
                for (int64_t i = 0; i < DK; ++i) sd += (double) pq[i] * (double) ggml_fp16_to_fp32(kd[i]);
                sd = sd * (double) sc + (double) mv;
                const double Mold = Md;
                double ms = 1.0, vs = 1.0;
                if (sd > Md) {
                    Md = sd;
                    ms = std::exp(Mold - Md);
                } else {
                    vs = std::exp(sd - Md);
                }
                const ggml_fp16_t * vd = (const ggml_fp16_t *) ((const char *) v->data + ic * v->nb[1] + (h / rv) * v->nb[2]);
                for (int64_t i = 0; i < DV; ++i) accd[i] = accd[i] * ms + (double) ggml_fp16_to_fp32(vd[i]) * vs;
                Sd = Sd * ms + vs;
            }
            // partials stored as f32 relative to the block max (rel. error ~1e-7, far below the f16 effects measured)
            out[0] = (float) Md;
            out[1] = (float) Sd;
            for (int64_t i = 0; i < DV; ++i) acc[i] = (float) accd[i];
            continue;
        }
        const float amode = ((const float *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 2];
        if (amode != 3.0f) {
            // mode 1: the original online update (f32), bitwise as at af4cda7 / tickets 002-010
            std::vector<float> & vf = attn_vf(DV);
            float M = -INFINITY, S = 0.0f;
            for (int64_t ic = b * FG_ATTN_BLOCK; ic < std::min(n_kv, (b + 1) * FG_ATTN_BLOCK); ++ic) {
                const float mv = ggml_fp16_to_fp32(mp[ic]);
                if (mv == -INFINITY) continue;
                if (!q_ready) {
                    tf16->from_float(pq, qh.data(), DK);
                    q_ready = true;
                }
                float s;
                kq_dot((int) DK, &s, 0, (const char *) k->data + ic * k->nb[1] + (h / rk) * k->nb[2], 0, qh.data(), 0, 1);
                s = s * sc + mv;
                attn_online_step(s, (const ggml_fp16_t *) ((const char *) v->data + ic * v->nb[1] + (h / rv) * v->nb[2]), vf.data(), acc, DV, M, S);
            }
            out[0] = M;
            out[1] = S;
            continue;
        }
        // mode 3 (--attn twopass): pass 1: scores of the unmasked cells of this block (same kq_dot and f16 Q)
        const int64_t c0 = b * FG_ATTN_BLOCK, c1 = std::min(n_kv, (b + 1) * FG_ATTN_BLOCK);
        float sco[FG_ATTN_BLOCK];
        int64_t cell[FG_ATTN_BLOCK];
        int nc = 0;
        for (int64_t ic = c0; ic < c1; ++ic) {
            const float mv = ggml_fp16_to_fp32(mp[ic]);
            if (mv == -INFINITY) continue;
            if (!q_ready) {
                tf16->from_float(pq, qh.data(), DK);
                q_ready = true;
            }
            float s;
            kq_dot((int) DK, &s, 0, (const char *) k->data + ic * k->nb[1] + (h / rk) * k->nb[2], 0, qh.data(), 0, 1);
            sco[nc] = s * sc + mv;
            cell[nc] = ic;
            ++nc;
        }
        if (nc == 0) {
            // fully masked block: M = -inf, S = 0, acc = 0 (attn_merge_op skips it)
            out[0] = -INFINITY;
            out[1] = 0.0f;
            continue;
        }
        // pass 2: block max, p = exp(s - M), S = sum p (cell order)
        float Mb = sco[0];
        for (int j = 1; j < nc; ++j) Mb = std::max(Mb, sco[j]);
        float Sb = 0.0f;
        for (int j = 0; j < nc; ++j) {
            sco[j] = expf(sco[j] - Mb);
            Sb += sco[j];
        }
        // pass 3: acc = sum p * V (f16 V converted on the fly)
        attn_pv_accum(acc, sco, cell, nc, (const char *) v->data + (h / rv) * v->nb[2], v->nb[1], DV);
        out[0] = Mb;
        out[1] = Sb;
    }
}

void attn_merge_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * p = dst->src[0];
    const int64_t DV = dst->ne[0], n_head = dst->ne[1], n_rows = dst->ne[2], nb = p->ne[1];
    for (int64_t u = ith; u < n_rows * n_head; u += nth) {
        const int64_t h = u % n_head, r = u / n_head;
        float * out = (float *) ((char *) dst->data + h * dst->nb[1] + r * dst->nb[2]);
        float M = -INFINITY;
        for (int64_t b = 0; b < nb; ++b) M = std::max(M, ((const float *) ((const char *) p->data + b * p->nb[1] + h * p->nb[2] + r * p->nb[3]))[0]);
        std::fill(out, out + DV, 0.0f);
        float S = 0.0f;
        for (int64_t b = 0; b < nb; ++b) {
            const float * pb = (const float *) ((const char *) p->data + b * p->nb[1] + h * p->nb[2] + r * p->nb[3]);
            if (pb[1] == 0.0f) continue; // fully masked block
            const float w = expf(pb[0] - M);
            S += pb[1] * w;
            for (int64_t i = 0; i < DV; ++i) out[i] += pb[2 + i] * w;
        }
        const float inv = S == 0.0f ? 0.0f : 1.0f / S;
        for (int64_t i = 0; i < DV; ++i) out[i] *= inv;
    }
}

// T2 (flash_mtp.inc): W x for every column of x with the one-token kernels (from_float + vec_dot nrc = 1 per row)
void mm_cols_op(ggml_tensor * dst, int ith, int nth, void *);
// T2 (fg_mtp_set_verify_cache): verify graphs of 1..FG_GRAPH_SLOTS rows are kept per width like the decode graph
// (their own slots, so a one-row verify never replaces the plain decode graph). Process-wide, default off.
int g_mtp_verify_cache = 0;

// dst: I8 [T * act_rb]; src[0] = x F32 contiguous [K, ...]; ud = 1 for Q8_0, 0 for Q8_K
void repack_pack_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const bool is_q80 = ((uintptr_t) ud) != 0;
    const ggml_tensor * x = dst->src[0];
    const int64_t K = x->ne[0];
    const int64_t T = ggml_nelements(x) / K;
    const size_t rb = is_q80 ? (size_t) (K / 32) * 34u : (size_t) (K / 256) * 292u;
    const int64_t ng = T / 4;
    const int64_t T4 = ng * 4;
    const float * xp = (const float *) x->data;
    uint8_t * yp = (uint8_t *) dst->data;
    const int64_t g0 = ng * ith / nth;
    const int64_t g1 = ng * (ith + 1) / nth;
    for (int64_t g = g0; g < g1; ++g) {
        if (is_q80) g_repack_ops.quant_mat4_q80(xp + (size_t) (g * 4) * K, yp + (size_t) (g * 4) * rb, K);
        else        g_repack_ops.quant_mat4_q8k(xp + (size_t) (g * 4) * K, yp + (size_t) (g * 4) * rb, K);
    }
    for (int64_t t = T4 + ith; t < T; t += nth) {
        if (is_q80) g_repack_ops.quant_row_q80(xp + (size_t) t * K, yp + (size_t) t * rb, K);
        else        g_repack_ops.quant_row_q8k(xp + (size_t) t * K, yp + (size_t) t * rb, K);
    }
}

// dst: F32 [R, ...]; src[0] = repacked w [K, R]; src[1] = x F32 (T<=4 or exact) OR pack I8 (T>=5)
void repack_mm_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_type wty = w->type;
    const int64_t K = w->ne[0], R = w->ne[1];
    const int64_t T = ggml_nelements(dst) / R;
    const int64_t nr_grp = repack_nr_group(wty);
    const int64_t ng_r = R / nr_grp;
    const size_t bs = (size_t) R;
    const size_t act_rb = repack_act_row_bytes(wty, K);
    float * Y = (float *) dst->data;

    // When output rows are fewer than threads (e.g. w_inject [8192, 4] has ng_r=1), parallelize across
    // 4-token blocks so all `nth` cores work instead of starving 7 cores on 80 calls/chunk.
    if (src1->type != GGML_TYPE_F32 && ng_r < nth && T >= 8) {
        const uint8_t * wp = (const uint8_t *) w->data;
        const uint8_t * pk = (const uint8_t *) src1->data;
        const int64_t n_t4 = T / 4;
        const int64_t tb0 = n_t4 * ith / nth;
        const int64_t tb1 = n_t4 * (ith + 1) / nth;
        if (tb0 < tb1) {
            const int64_t t_start = tb0 * 4;
            const int64_t t_cnt = (tb1 - tb0) * 4;
            repack_gemm(wty, (int) K, Y + (size_t) t_start * bs, bs, wp, pk + (size_t) t_start * act_rb, (int) t_cnt, (int) R);
        }
        if (ith == 0) {
            const int64_t T4 = n_t4 * 4;
            const int64_t rem = T - T4;
            if (rem == 1) {
                repack_gemv(wty, (int) K, Y + (size_t) T4 * bs, wp, pk + (size_t) T4 * act_rb, (int) R);
            } else if (rem > 1) {
                const int vl_ty = repack_vl_ty(wty);
                float * outs[4];
                const void * acts[4];
                for (int l = 0; l < rem; ++l) {
                    outs[l] = Y + (size_t) (T4 + l) * bs;
                    acts[l] = pk + (size_t) (T4 + l) * act_rb;
                }
                if (!g_repack_ops.vl_gemv || !g_repack_ops.vl_gemv(vl_ty, (int) K, outs, wp, acts, (int) rem, (int) R)) {
                    for (int l = 0; l < rem; ++l) repack_gemv(wty, (int) K, outs[l], wp, acts[l], (int) R);
                }
            }
        }
        return;
    }

    fg_ctx * am_ctx = (fg_ctx *) ud;
    const int64_t T_eff = (am_ctx && am_ctx->lane_drop_enabled != 0)
        ? std::min<int64_t>(T, std::max<int64_t>(1, am_ctx->active_lanes.load(std::memory_order_acquire)))
        : T;
    const bool do_am = am_ctx && am_ctx->fused_am.active && src1->type == GGML_TYPE_F32 &&
                       T_eff >= 1 && T_eff <= 16 && nth <= 64 && ith < nth;
    const int64_t g0 = ng_r * ith / nth;
    const int64_t g1 = ng_r * (ith + 1) / nth;
    if (!do_am && g0 >= g1) {
        return;
    }
    const int64_t r0 = g0 * nr_grp;
    const int64_t nc = (g0 < g1) ? (g1 - g0) * nr_grp : 0;
    const uint8_t * wp = (const uint8_t *) w->data + (size_t) r0 * w->nb[1];

    if (do_am) {
        // Fused L1-streaming matvec + NEON argmax + Two-Wave Conditional `Head` (`T_eff >= 5`):
        // - For `T_eff > 8`: Wave A = `0..8`, Wave B = `8..T_eff`, threshold `entry_prob <= 0.35`.
        // - For `T_eff in 5..=8`: Wave A = `0..4`, Wave B = `4..T_eff`, threshold `entry_prob <= 0.25`.
        // Evaluates Wave A first across all threads, synchronizes via `fused_am.bar`, lets thread 0
        // walk the exact greedy acceptance path over Wave A, and skips Wave B entirely if the path
        // never enters Wave B (100% bit-exact!). Otherwise runs single-wave L2-chunked `Head`.
        constexpr int64_t STRIP_BUF_FLOATS = 4096;
        alignas(64) float strip_buf[STRIP_BUF_FLOATS];
        thread_local std::vector<uint8_t> qbuf;
        const float * xp = (const float *) src1->data;
        const int vl_ty = repack_vl_ty(wty);

        auto run_wave = [&](int64_t t_beg, int64_t t_cnt, int64_t strip_sz) {
            if (nc <= 0) {
                for (int64_t j = 0; j < t_cnt; ++j) {
                    am_ctx->fused_am.idx[ith][t_beg + j] = 0;
                    am_ctx->fused_am.val[ith][t_beg + j] = -INFINITY;
                }
                return;
            }
            const size_t need = (size_t) t_cnt * act_rb;
            if (qbuf.size() < need) qbuf.resize(need);
            for (int64_t j = 0; j < t_cnt; ++j) {
                repack_quant_row(wty, xp + (size_t) (t_beg + j) * K, qbuf.data() + (size_t) j * act_rb, K);
            }
            int32_t b_idx[16];
            float   b_val[16];
            for (int64_t j = 0; j < t_cnt; ++j) {
                b_idx[j] = (int32_t) r0;
                b_val[j] = -INFINITY;
            }
            for (int64_t s0 = 0; s0 < nc; s0 += strip_sz) {
                const int64_t sc = std::min<int64_t>(strip_sz, nc - s0);
                const uint8_t * wsp = wp + (size_t) s0 * w->nb[1];
                for (int64_t lt0 = 0; lt0 < t_cnt; lt0 += 8) {
                    const int nl = (int) std::min<int64_t>(8, t_cnt - lt0);
                    float * outs[8];
                    const void * acts[8];
                    for (int l = 0; l < nl; ++l) {
                        outs[l] = strip_buf + (size_t) l * (size_t) strip_sz;
                        acts[l] = qbuf.data() + (size_t) (lt0 + l) * act_rb;
                    }
                    if (nl == 1 && !repack_vl_1lane_ok(wty)) {
                        repack_gemv(wty, (int) K, outs[0], wsp, acts[0], (int) sc);
                    } else if (!g_repack_ops.vl_gemv || !g_repack_ops.vl_gemv(vl_ty, (int) K, outs, wsp, acts, nl, (int) sc)) {
                        for (int l = 0; l < nl; ++l) repack_gemv(wty, (int) K, outs[l], wsp, acts[l], (int) sc);
                    }
                    for (int l = 0; l < nl; ++l) {
                        const int32_t loc = fg_row_argmax_neon(outs[l], sc);
                        const float v = outs[l][loc];
                        if (v > b_val[lt0 + l]) {
                            b_val[lt0 + l] = v;
                            b_idx[lt0 + l] = (int32_t) (r0 + s0) + loc;
                        }
                        fg_stream_store_f32(Y + (size_t) (t_beg + lt0 + l) * bs + r0 + s0, outs[l], sc);
                    }
                }
            }
            for (int64_t j = 0; j < t_cnt; ++j) {
                am_ctx->fused_am.idx[ith][t_beg + j] = b_idx[j];
                am_ctx->fused_am.val[ith][t_beg + j] = b_val[j];
            }
        };

        const int64_t wave_a = (T_eff > 8) ? 8 : 4;
        const float entry_thresh = (T_eff > 8) ? 0.35f : 0.25f;
        bool use_two_wave = false;
        if (T_eff >= 5 && am_ctx->fused_am.has_surv) {
            float entry_prob = 0.0f;
            for (int64_t ln = wave_a; ln < T_eff; ++ln) {
                const int32_t par = am_ctx->fused_am.parents[ln];
                if (par >= 0 && par < wave_a) {
                    entry_prob += am_ctx->fused_am.surv[ln];
                }
            }
            use_two_wave = (entry_prob <= entry_thresh);
        }

        const int64_t max_lanes_in_group = use_two_wave
            ? std::min<int64_t>(8, std::max<int64_t>(wave_a, T_eff - wave_a))
            : std::min<int64_t>(8, T_eff);
        const int64_t max_strip_l1 = ((STRIP_BUF_FLOATS / max_lanes_in_group) / nr_grp) * nr_grp;
        const int64_t strip_l1 = std::min<int64_t>(max_strip_l1, ((2048 / nr_grp) * nr_grp));

        if (use_two_wave) {
            // Wave A: lanes 0..wave_a across all threads.
            run_wave(0, wave_a, strip_l1);
            am_ctx->fused_am.bar.wait(ith, nth);
            if (ith == 0) {
                int32_t wave_a_am[8];
                for (int t = 0; t < (int) wave_a; ++t) {
                    int32_t best = am_ctx->fused_am.idx[0][t];
                    float bv = am_ctx->fused_am.val[0][t];
                    for (int th = 1; th < nth; ++th) {
                        if (am_ctx->fused_am.val[th][t] > bv) {
                            bv = am_ctx->fused_am.val[th][t];
                            best = am_ctx->fused_am.idx[th][t];
                        }
                    }
                    wave_a_am[t] = best;
                }
                bool need_wave_b = false;
                int cur = 0;
                for (;;) {
                    const int32_t pred = wave_a_am[cur];
                    int next = -1;
                    for (int ln = cur + 1; ln < (int) T_eff; ++ln) {
                        if (am_ctx->fused_am.parents[ln] == cur &&
                            am_ctx->fused_am.toks[ln] == pred) {
                            next = ln;
                            break;
                        }
                    }
                    if (next < 0) break;
                    if (next >= (int) wave_a) {
                        need_wave_b = true;
                        break;
                    }
                    cur = next;
                }
                am_ctx->fused_am.two_wave_skip_b = !need_wave_b;
                if (!need_wave_b) {
                    am_ctx->active_lanes.store((int) wave_a, std::memory_order_release);
                    am_ctx->fused_am.nth = nth;
                    am_ctx->fused_am.nt = (int) wave_a;
                    am_ctx->fused_am.done = true;
                }
            }
            am_ctx->fused_am.bar.wait(ith, nth);
            if (am_ctx->fused_am.two_wave_skip_b) {
                return;
            }
            // Wave B: greedy path entered lanes wave_a..T_eff -> evaluate remaining lanes!
            run_wave(wave_a, T_eff - wave_a, strip_l1);
            if (ith == 0) {
                am_ctx->fused_am.nth = nth;
                am_ctx->fused_am.nt = (int) T_eff;
                am_ctx->fused_am.done = true;
            }
            return;
        }

        // Single-wave L2-chunked `Head` (for `T_eff <= 4` or high Wave-B entry prob).
        const int64_t strip = (T_eff > 8)
            ? std::min<int64_t>(max_strip_l1, std::min<int64_t>(repack_l2_strip(w), std::max<int64_t>(nr_grp, ((K >= 4096 ? 64 : 128) / nr_grp) * nr_grp)))
            : strip_l1;
        run_wave(0, T_eff, strip);
        if (ith == 0) {
            am_ctx->fused_am.nth = nth;
            am_ctx->fused_am.nt = (int) T_eff;
            am_ctx->fused_am.done = true;
        }
        return;
    }

    if (src1->type == GGML_TYPE_F32) {
        thread_local std::vector<uint8_t> qbuf;
        const size_t need = (size_t) T_eff * act_rb;
        if (qbuf.size() < need) qbuf.resize(need);
        const float * xp = (const float *) src1->data;
        if (T_eff == 1) {
            repack_quant_row(wty, xp, qbuf.data(), K);
            if (repack_vl_1lane_ok(wty) && g_repack_ops.vl_gemv) {
                float * out0 = Y + r0;
                const void * act0 = qbuf.data();
                if (g_repack_ops.vl_gemv(repack_vl_ty(wty), (int) K, &out0, wp, &act0, 1, (int) nc)) {
                    return;
                }
            }
            repack_gemv(wty, (int) K, Y + r0, wp, qbuf.data(), (int) nc);
        } else {
            for (int64_t t = 0; t < T_eff; ++t) {
                repack_quant_row(wty, xp + (size_t) t * K, qbuf.data() + (size_t) t * act_rb, K);
            }
            const int vl_ty = repack_vl_ty(wty);
            // For T_eff > 8 (T=9..16 verify), strip-mine outer rows in L2-resident <= 256 KiB
            // slabs so t0=0..8 and t0=8..16 share L2 weights instead of streaming from DRAM twice.
            const int64_t strip = (T_eff > 8)
                ? std::min<int64_t>(repack_l2_strip(w), std::max<int64_t>(nr_grp, ((K >= 4096 ? 64 : 128) / nr_grp) * nr_grp))
                : nc;
            for (int64_t s0 = 0; s0 < nc; s0 += strip) {
                const int64_t sc = std::min<int64_t>(strip, nc - s0);
                const uint8_t * wsp = wp + (size_t) s0 * w->nb[1];
                for (int64_t t0 = 0; t0 < T_eff; t0 += 8) {
                    const int nl = (int) std::min<int64_t>(8, T_eff - t0);
                    float * outs[8];
                    const void * acts[8];
                    for (int l = 0; l < nl; ++l) {
                        outs[l] = Y + (size_t) (t0 + l) * bs + r0 + s0;
                        acts[l] = qbuf.data() + (size_t) (t0 + l) * act_rb;
                    }
                    if (nl == 1 && !repack_vl_1lane_ok(wty)) {
                        repack_gemv(wty, (int) K, outs[0], wsp, acts[0], (int) sc);
                    } else if (!g_repack_ops.vl_gemv || !g_repack_ops.vl_gemv(vl_ty, (int) K, outs, wsp, acts, nl, (int) sc)) {
                        for (int l = 0; l < nl; ++l) repack_gemv(wty, (int) K, outs[l], wsp, acts[l], (int) sc);
                    }
                }
            }
        }
    } else {
        const uint8_t * pk = (const uint8_t *) src1->data;
        const int64_t T4 = (T / 4) * 4;
        const int64_t rem = T - T4;
        if (T4 > 0) {
            repack_gemm(wty, (int) K, Y + r0, bs, wp, pk, (int) T4, (int) nc);
        }
        if (rem == 1) {
            repack_gemv(wty, (int) K, Y + (size_t) T4 * bs + r0, wp, pk + (size_t) T4 * act_rb, (int) nc);
        } else if (rem > 1) {
            const int vl_ty = repack_vl_ty(wty);
            float * outs[4];
            const void * acts[4];
            for (int l = 0; l < rem; ++l) {
                outs[l] = Y + (size_t) (T4 + l) * bs + r0;
                acts[l] = pk + (size_t) (T4 + l) * act_rb;
            }
            if (!g_repack_ops.vl_gemv || !g_repack_ops.vl_gemv(vl_ty, (int) K, outs, wp, acts, (int) rem, (int) nc)) {
                for (int l = 0; l < rem; ++l) repack_gemv(wty, (int) K, outs[l], wp, acts[l], (int) nc);
            }
        }
    }
}

// Output-head wrapper for `repack_mm_op`: intentionally NOT in `ex_pure` so `ex_build` always
// isolates `m.output` behind a graph barrier when Two-Wave Conditional `Head` uses `FuseBarrier`.
static void repack_mm_head_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    repack_mm_op(dst, ith, nth, ud);
}

// Fused resident repacked MoE FFN (for blk.40 MTP head): gate + up + swiglu + down in one node,
// 1 (token, expert) pair per thread with L1-resident intermediates and 8x8 i8mm gemv.
// dst: F32 [n_embd, n_used, n_tokens]; src = {gate_exps, up_exps, down_exps, cur, selected_experts}.
void repack_moe_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * wg = dst->src[0];
    const ggml_tensor * wu = dst->src[1];
    const ggml_tensor * wd = dst->src[2];
    const ggml_tensor * x = dst->src[3];
    const ggml_tensor * ids = dst->src[4];
    const int64_t n_embd = wg->ne[0];
    const int64_t ff = wg->ne[1];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t total = n_tokens * n_used;
    const size_t x_stride = (x->ne[1] == 1 && x->ne[2] == n_tokens) ? x->nb[2] : x->nb[1];
    const size_t qg_rb = repack_act_row_bytes(wg->type, n_embd);
    const size_t qu_rb = repack_act_row_bytes(wu->type, n_embd);
    const size_t qd_rb = repack_act_row_bytes(wd->type, ff);
    const bool same_gu_act = (wg->type == GGML_TYPE_Q8_0) == (wu->type == GGML_TYPE_Q8_0);

    thread_local std::vector<uint8_t> qg, qu, qd;
    thread_local std::vector<float> gbuf, ubuf, act;
    if (qg.size() < qg_rb) qg.resize(qg_rb);
    if (!same_gu_act && qu.size() < qu_rb) qu.resize(qu_rb);
    if (qd.size() < qd_rb) qd.resize(qd_rb);
    if ((int64_t) gbuf.size() < ff) gbuf.resize((size_t) ff);
    if ((int64_t) ubuf.size() < ff) ubuf.resize((size_t) ff);
    if ((int64_t) act.size() < ff) act.resize((size_t) ff);

    int64_t cached_t = -1;
    for (int64_t idx = ith; idx < total; idx += nth) {
        const int64_t t = idx / n_used;
        const int64_t u = idx % n_used;
        if (t != cached_t) {
            const float * xt = (const float *) ((const char *) x->data + (size_t) t * x_stride);
            repack_quant_row(wg->type, xt, qg.data(), n_embd);
            if (!same_gu_act) repack_quant_row(wu->type, xt, qu.data(), n_embd);
            cached_t = t;
        }
        const int32_t e = ((const int32_t *) ((const char *) ids->data + (size_t) t * ids->nb[1]))[u];
        const void * pg = (const char *) wg->data + (size_t) e * wg->nb[2];
        const void * pu = (const char *) wu->data + (size_t) e * wu->nb[2];
        const void * pd = (const char *) wd->data + (size_t) e * wd->nb[2];
        repack_gemv(wg->type, (int) n_embd, gbuf.data(), pg, qg.data(), (int) ff);
        repack_gemv(wu->type, (int) n_embd, ubuf.data(), pu, same_gu_act ? qg.data() : qu.data(), (int) ff);
        fg_vec_swiglu((int) ff, act.data(), gbuf.data(), ubuf.data());
        repack_quant_row(wd->type, act.data(), qd.data(), ff);
        float * y = (float *) ((char *) dst->data + (size_t) t * dst->nb[2] + (size_t) u * dst->nb[1]);
        repack_gemv(wd->type, (int) ff, y, pd, qd.data(), (int) n_embd);
    }
}

// Zero-barrier token-sliced i8mm GEMM for hybrid CPU + Hexagon HMX concurrent prefill:
// computes `Y[t * y_stride .. t * y_stride + R] = W @ xp[t * K .. (t+1) * K]` for `t = 0..T_cnt-1`.
// Each thread quantizes its own 4-token blocks in L1 (~8-16 KiB) and calls `repack_gemm` directly.
static inline void repack_mm_slice_f32(
    const ggml_tensor * w, const float * xp, float * Y, size_t y_stride,
    int64_t T_cnt, int ith, int nth) {
    if (T_cnt <= 0) return;
    const ggml_type wty = w->type;
    const bool is_q80 = (wty == GGML_TYPE_Q8_0);
    const int64_t K = w->ne[0], R = w->ne[1];
    const size_t act_rb = repack_act_row_bytes(wty, K);
    const uint8_t * wp = (const uint8_t *) w->data;
    const int64_t n_t4 = T_cnt / 4;
    const int64_t tb0 = n_t4 * ith / nth;
    const int64_t tb1 = n_t4 * (ith + 1) / nth;
    if (tb0 < tb1) {
        thread_local std::vector<uint8_t> pk;
        // Process up to 16 tokens (4 blocks of 4) per strip so quantized acts stay L1-resident (~32 KiB).
        for (int64_t b = tb0; b < tb1; b += 4) {
            const int64_t nb = std::min<int64_t>(4, tb1 - b);
            const int64_t t_cnt = nb * 4;
            const int64_t t_start = b * 4;
            const size_t need = (size_t) t_cnt * act_rb;
            if (pk.size() < need) pk.resize(need);
            for (int64_t g = 0; g < nb; ++g) {
                const float * x4 = xp + (size_t) (t_start + g * 4) * K;
                uint8_t * y4 = pk.data() + (size_t) (g * 4) * act_rb;
                if (is_q80) g_repack_ops.quant_mat4_q80(x4, y4, K);
                else        g_repack_ops.quant_mat4_q8k(x4, y4, K);
            }
            repack_gemm(wty, (int) K, Y + (size_t) t_start * y_stride, y_stride, wp, pk.data(), (int) t_cnt, (int) R);
        }
    }
    const int64_t T4 = n_t4 * 4;
    const int64_t rem = T_cnt - T4;
    if (rem > 0 && ith == 0) {
        thread_local std::vector<uint8_t> qrem;
        const size_t need = (size_t) rem * act_rb;
        if (qrem.size() < need) qrem.resize(need);
        float * outs[4];
        const void * acts[4];
        for (int l = 0; l < (int) rem; ++l) {
            uint8_t * dst_q = qrem.data() + (size_t) l * act_rb;
            repack_quant_row(wty, xp + (size_t) (T4 + l) * K, dst_q, K);
            outs[l] = Y + (size_t) (T4 + l) * y_stride;
            acts[l] = dst_q;
        }
        const int vl_ty = repack_vl_ty(wty);
        if (rem == 1 && !repack_vl_1lane_ok(wty)) {
            repack_gemv(wty, (int) K, outs[0], wp, acts[0], (int) R);
        } else if (!g_repack_ops.vl_gemv || !g_repack_ops.vl_gemv(vl_ty, (int) K, outs, wp, acts, (int) rem, (int) R)) {
            for (int l = 0; l < (int) rem; ++l) repack_gemv(wty, (int) K, outs[l], wp, acts[l], (int) R);
        }
    }
}

// Shared-input paired variant of `repack_mm_slice_f32`: quantizes each L1-resident 16-token activation
// strip ONCE and runs both `w1` and `w2` when they use the same activation quant format (Q8_0 or Q8_K).
static inline void repack_mm_slice_pair_f32(
    const ggml_tensor * w1, const ggml_tensor * w2, const float * xp,
    float * Y1, float * Y2, size_t y_stride, int64_t T_cnt, int ith, int nth) {
    if (T_cnt <= 0) return;
    const ggml_type wty1 = w1->type, wty2 = w2->type;
    const bool is_q80_1 = (wty1 == GGML_TYPE_Q8_0);
    const bool is_q80_2 = (wty2 == GGML_TYPE_Q8_0);
    if (is_q80_1 != is_q80_2) {
        repack_mm_slice_f32(w1, xp, Y1, y_stride, T_cnt, ith, nth);
        repack_mm_slice_f32(w2, xp, Y2, y_stride, T_cnt, ith, nth);
        return;
    }
    const int64_t K = w1->ne[0], R1 = w1->ne[1], R2 = w2->ne[1];
    const size_t act_rb = repack_act_row_bytes(wty1, K);
    const uint8_t * wp1 = (const uint8_t *) w1->data;
    const uint8_t * wp2 = (const uint8_t *) w2->data;
    const int64_t n_t4 = T_cnt / 4;
    const int64_t tb0 = n_t4 * ith / nth;
    const int64_t tb1 = n_t4 * (ith + 1) / nth;
    if (tb0 < tb1) {
        thread_local std::vector<uint8_t> pk;
        for (int64_t b = tb0; b < tb1; b += 4) {
            const int64_t nb = std::min<int64_t>(4, tb1 - b);
            const int64_t t_cnt = nb * 4;
            const int64_t t_start = b * 4;
            const size_t need = (size_t) t_cnt * act_rb;
            if (pk.size() < need) pk.resize(need);
            for (int64_t g = 0; g < nb; ++g) {
                const float * x4 = xp + (size_t) (t_start + g * 4) * K;
                uint8_t * y4 = pk.data() + (size_t) (g * 4) * act_rb;
                if (is_q80_1) g_repack_ops.quant_mat4_q80(x4, y4, K);
                else          g_repack_ops.quant_mat4_q8k(x4, y4, K);
            }
            repack_gemm(wty1, (int) K, Y1 + (size_t) t_start * y_stride, y_stride, wp1, pk.data(), (int) t_cnt, (int) R1);
            repack_gemm(wty2, (int) K, Y2 + (size_t) t_start * y_stride, y_stride, wp2, pk.data(), (int) t_cnt, (int) R2);
        }
    }
    const int64_t T4 = n_t4 * 4;
    const int64_t rem = T_cnt - T4;
    if (rem > 0 && ith == 0) {
        thread_local std::vector<uint8_t> qrem;
        const size_t need = (size_t) rem * act_rb;
        if (qrem.size() < need) qrem.resize(need);
        float * outs1[4], * outs2[4];
        const void * acts[4];
        for (int l = 0; l < (int) rem; ++l) {
            uint8_t * dst_q = qrem.data() + (size_t) l * act_rb;
            repack_quant_row(wty1, xp + (size_t) (T4 + l) * K, dst_q, K);
            outs1[l] = Y1 + (size_t) (T4 + l) * y_stride;
            outs2[l] = Y2 + (size_t) (T4 + l) * y_stride;
            acts[l] = dst_q;
        }
        auto run_rem = [&](ggml_type wty, const uint8_t * wp, int64_t R, float ** outs) {
            const int vl_ty = repack_vl_ty(wty);
            if (rem == 1 && !repack_vl_1lane_ok(wty)) {
                repack_gemv(wty, (int) K, outs[0], wp, acts[0], (int) R);
            } else if (!g_repack_ops.vl_gemv || !g_repack_ops.vl_gemv(vl_ty, (int) K, outs, wp, acts, (int) rem, (int) R)) {
                for (int l = 0; l < (int) rem; ++l) repack_gemv(wty, (int) K, outs[l], wp, acts[l], (int) R);
            }
        };
        run_rem(wty1, wp1, R1, outs1);
        run_rem(wty2, wp2, R2, outs2);
    }
}

// Compute Hexagon HMX token share `t_npu` (multiple of 32) for concurrent CPU+HMX hybrid prefill,
// using per-shape closed-loop calibrated fractions on `c` once observed.
static inline int64_t npu_cpu_split_tokens(fg_ctx * c, int64_t K, int64_t O, int64_t T, int nth, bool can_cpu, bool has_overlap) {
    if (!can_cpu || nth < 4 || T < 64) return T;
    int64_t t_npu = 0;
    if (c && T >= 256) {
        const fg_ctx::NpuSplitCal * cal = c->find_npu_cal_ro(K, O, has_overlap);
        if (cal && cal->frac > 0.0) {
            t_npu = (((int64_t) std::llround((double) T * cal->frac)) + 16) & ~31LL;
        }
    }
    if (t_npu <= 0) {
        if (has_overlap) {
            if (K == 2048 && O == 8192) {
                t_npu = ((T * 7) / 8) & ~31LL;
            } else {
                t_npu = ((T * 3) / 4) & ~31LL;
            }
        } else if (std::min(K, O) <= 512) {
            t_npu = ((T * 5) / 8) & ~31LL;
        } else {
            t_npu = ((T * 3) / 4) & ~31LL;
        }
    }
    if (t_npu < 32 || (T - t_npu) < 32) return T;
    return t_npu;
}

static bool fg_pread_exact(int fd, uint8_t * dst, size_t n, uint64_t off) {
#if defined(__linux__)
    if (fd < 0) return false;
    size_t done = 0;
    while (done < n) {
        const ssize_t r = pread(fd, dst + done, n - done, (off_t) (off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += (size_t) r;
    }
    return true;
#else
    (void) fd; (void) dst; (void) n; (void) off;
    return false;
#endif
}

// Fast zero-mmap-fault token embedding gather (replaces ggml_get_rows(ctx0, m.tok_embd, inp_tokens)
// for both trunk `model.input_embed` and `blk.40` `mtp_tok_embd`).
// Uses a pre-warmed BPE prefix [0, n_prefix) + 4096-slot direct-mapped raw-row cache (~13.5-16.5 MiB
// total) with deduplicated, offset-sorted parallel pread() on cold misses. Bitwise identical to ggml_get_rows.
static void fg_tok_embd_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_model * m = (fg_model *) ud;
    fg_tok_cache * tc = m ? m->tok_cache : nullptr;
    const ggml_tensor * emb_t = dst->src[0];
    const ggml_tensor * tok_t = dst->src[1];
    const int32_t * ids = (const int32_t *) tok_t->data;
    const int64_t T = dst->ne[1];
    const int64_t embd = dst->ne[0];
    const size_t rb = tc->row_bytes;
    const ggml_to_float_t to_float = ggml_get_type_traits(tc->ty)->to_float;
    float * dst_f = (float *) dst->data;

    auto deq_row = [&](const uint8_t * src, float * out) {
        if (to_float) {
            to_float(src, out, embd);
        } else {
            std::memcpy(out, src, (size_t) embd * sizeof(float));
        }
    };
    auto fetch_row = [&](int32_t tok, uint8_t * out_raw) {
        if (tc->fd >= 0 && fg_pread_exact(tc->fd, out_raw, rb, tc->file_off + (uint64_t) tok * (uint64_t) rb)) {
            return;
        }
        std::memcpy(out_raw, (const uint8_t *) emb_t->data + (size_t) tok * rb, rb);
    };

    if (T == 1) {
        if (ith != 0) return;
        const int32_t tok = ids[0];
        if (tok < 0 || tok >= tc->n_vocab) return;
        if (tok < tc->n_prefix) {
            deq_row(tc->prefix_raw.data() + (size_t) tok * rb, dst_f);
            return;
        }
        const int32_t slot = tok & fg_tok_cache::DYN_MASK;
        uint8_t * slot_ptr = tc->dyn_raw.data() + (size_t) slot * rb;
        if (tc->dyn_tag[slot] != tok) {
            fetch_row(tok, slot_ptr);
            tc->dyn_tag[slot] = tok;
        }
        deq_row(slot_ptr, dst_f);
        return;
    }

    // Phase 0: thread 0 identifies, sorts, and deduplicates cold cache misses across all T tokens.
    if (ith == 0) {
        tc->misses.clear();
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = ids[t];
            if (tok >= tc->n_prefix && tok < tc->n_vocab) {
                const int32_t slot = tok & fg_tok_cache::DYN_MASK;
                if (tc->dyn_tag[slot] != tok) {
                    tc->misses.push_back(tok);
                }
            }
        }
        if (!tc->misses.empty()) {
            std::sort(tc->misses.begin(), tc->misses.end());
            tc->misses.erase(std::unique(tc->misses.begin(), tc->misses.end()), tc->misses.end());
            const size_t need = tc->misses.size() * rb;
            if (tc->batch_raw.size() < need) tc->batch_raw.resize(need);
        }
        tc->cur_n_miss = tc->misses.size();
    }
    tc->bar.wait(ith, nth);

    // Phase 1: all threads fetch unique cold misses in parallel (ascending offsets, zero mmap_lock).
    const size_t n_miss = tc->cur_n_miss;
    if (n_miss > 0) {
        const size_t m0 = n_miss * (size_t) ith / (size_t) nth;
        const size_t m1 = n_miss * (size_t) (ith + 1) / (size_t) nth;
        for (size_t i = m0; i < m1; ++i) {
            fetch_row(tc->misses[i], tc->batch_raw.data() + i * rb);
        }
        tc->bar.wait(ith, nth);
    }

    // Phase 2: all threads dequantize their token slice in parallel straight from anonymous RAM.
    const int64_t t0 = T * ith / nth;
    const int64_t t1 = T * (ith + 1) / nth;
    for (int64_t t = t0; t < t1; ++t) {
        const int32_t tok = ids[t];
        if (tok < 0 || tok >= tc->n_vocab) continue;
        const uint8_t * src = nullptr;
        if (tok < tc->n_prefix) {
            src = tc->prefix_raw.data() + (size_t) tok * rb;
        } else {
            const int32_t slot = tok & fg_tok_cache::DYN_MASK;
            if (tc->dyn_tag[slot] == tok) {
                src = tc->dyn_raw.data() + (size_t) slot * rb;
            } else {
                auto it = std::lower_bound(tc->misses.begin(), tc->misses.end(), tok);
                const size_t idx = (size_t) (it - tc->misses.begin());
                src = tc->batch_raw.data() + idx * rb;
            }
        }
        deq_row(src, dst_f + (size_t) t * (size_t) embd);
    }

    // Phase 3: commit fetched misses into the persistent 4096-slot cache so blk.40 & decode hit RAM.
    if (n_miss > 0) {
        tc->bar.wait(ith, nth);
        if (ith == 0) {
            for (size_t i = 0; i < n_miss; ++i) {
                const int32_t tok = tc->misses[i];
                const int32_t slot = tok & fg_tok_cache::DYN_MASK;
                std::memcpy(tc->dyn_raw.data() + (size_t) slot * rb, tc->batch_raw.data() + i * rb, rb);
                tc->dyn_tag[slot] = tok;
            }
        }
        tc->bar.wait(ith, nth);
    }
}

// Fused L2-hot CPU `hc_up` + `hc_pre_gated` for hybrid CPU+HMX tail `[t_npu..T)` and CPU fallback:
// computes `w_up [K, 4*embd] @ lo [K, T_cnt]` in 4-token L2-hot strips (128 KiB) and immediately
// reduces `mixed[d, t] = 0.25 * sum_{s=0..3} xn[d, s, t] * sigmoid(gate[s*embd + d, t])` without
// materializing the full `[4*embd, T_cnt]` gate tensor in DRAM.
static inline void fg_hc4_reduce_rows(
    const float * xn_base, const float * gate_base, float * mixed_base,
    int64_t embd, int64_t t_cnt) {
    const int64_t O = 4 * embd;
    for (int64_t t = 0; t < t_cnt; ++t) {
        const float * xb = xn_base + (size_t) t * (size_t) O;
        const float * gb = gate_base + (size_t) t * (size_t) O;
        float * yp = mixed_base + (size_t) t * (size_t) embd;
        const float * x0 = xb + 0 * embd, * x1 = xb + 1 * embd, * x2 = xb + 2 * embd, * x3 = xb + 3 * embd;
        const float * g0 = gb + 0 * embd, * g1 = gb + 1 * embd, * g2 = gb + 2 * embd, * g3 = gb + 3 * embd;
        int64_t i = 0;
#if defined(__ARM_NEON)
        const float32x4_t vinv = vdupq_n_f32(0.25f);
        for (; i + 4 <= embd; i += 4) {
            float32x4_t acc = vmulq_f32(vld1q_f32(x0 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g0 + i)));
            acc = vfmaq_f32(acc, vld1q_f32(x1 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g1 + i)));
            acc = vfmaq_f32(acc, vld1q_f32(x2 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g2 + i)));
            acc = vfmaq_f32(acc, vld1q_f32(x3 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g3 + i)));
            vst1q_f32(yp + i, vmulq_f32(acc, vinv));
        }
#endif
        for (; i < embd; ++i) {
            const float s0 = 1.0f / (1.0f + expf(-g0[i]));
            const float s1 = 1.0f / (1.0f + expf(-g1[i]));
            const float s2 = 1.0f / (1.0f + expf(-g2[i]));
            const float s3 = 1.0f / (1.0f + expf(-g3[i]));
            yp[i] = 0.25f * (x0[i] * s0 + x1[i] * s1 + x2[i] * s2 + x3[i] * s3);
        }
    }
}

static inline void repack_hc_up_mix_slice_f32(
    const ggml_tensor * w_up, const float * lo, const float * xn, float * mixed,
    int64_t embd, int64_t T_cnt, int ith, int nth) {
    if (T_cnt <= 0) return;
    const ggml_type wty = w_up->type;
    const bool is_q80 = (wty == GGML_TYPE_Q8_0);
    const int64_t K = w_up->ne[0], O = w_up->ne[1];
    const size_t act_rb = repack_act_row_bytes(wty, K);
    const uint8_t * wp = (const uint8_t *) w_up->data;
    const int64_t n_t4 = T_cnt / 4;
    const int64_t tb0 = n_t4 * ith / nth;
    const int64_t tb1 = n_t4 * (ith + 1) / nth;
    thread_local std::vector<uint8_t> pk;
    thread_local std::vector<float> gate_tmp;
    if (tb0 < tb1) {
        const size_t need_pk = 4u * act_rb;
        const size_t need_g = (size_t) (4 * O);
        if (pk.size() < need_pk) pk.resize(need_pk);
        if (gate_tmp.size() < need_g) gate_tmp.resize(need_g);
        for (int64_t b = tb0; b < tb1; ++b) {
            const int64_t t_start = b * 4;
            const float * x4 = lo + (size_t) t_start * (size_t) K;
            if (is_q80) g_repack_ops.quant_mat4_q80(x4, pk.data(), K);
            else        g_repack_ops.quant_mat4_q8k(x4, pk.data(), K);
            repack_gemm(wty, (int) K, gate_tmp.data(), (size_t) O, wp, pk.data(), 4, (int) O);
            fg_hc4_reduce_rows(xn + (size_t) t_start * (size_t) O, gate_tmp.data(),
                               mixed + (size_t) t_start * (size_t) embd, embd, 4);
        }
    }
    const int64_t T4 = n_t4 * 4;
    const int64_t rem = T_cnt - T4;
    if (rem > 0 && ith == 0) {
        const size_t need_pk = (size_t) rem * act_rb;
        const size_t need_g = (size_t) (rem * O);
        if (pk.size() < need_pk) pk.resize(need_pk);
        if (gate_tmp.size() < need_g) gate_tmp.resize(need_g);
        float * outs[4];
        const void * acts[4];
        for (int l = 0; l < (int) rem; ++l) {
            uint8_t * dst_q = pk.data() + (size_t) l * act_rb;
            repack_quant_row(wty, lo + (size_t) (T4 + l) * (size_t) K, dst_q, K);
            outs[l] = gate_tmp.data() + (size_t) l * (size_t) O;
            acts[l] = dst_q;
        }
        const int vl_ty = repack_vl_ty(wty);
        if (rem == 1 && !repack_vl_1lane_ok(wty)) {
            repack_gemv(wty, (int) K, outs[0], wp, acts[0], (int) O);
        } else if (!g_repack_ops.vl_gemv || !g_repack_ops.vl_gemv(vl_ty, (int) K, outs, wp, acts, (int) rem, (int) O)) {
            for (int l = 0; l < (int) rem; ++l) repack_gemv(wty, (int) K, outs[l], wp, acts[l], (int) O);
        }
        fg_hc4_reduce_rows(xn + (size_t) T4 * (size_t) O, gate_tmp.data(),
                           mixed + (size_t) T4 * (size_t) embd, embd, rem);
    }
}

// Fused `hc_up` + `hc_pre_gated` NPU prefill op (src = {w_up [K, 4*embd], lo [K, T], xn [4*embd, T]} -> dst [embd, T]):
// Runs Hexagon HMX on [0..t_npu) and unpacks FP16 gate tiles directly into L1-resident 32x32 strips -> mixed,
// overlapped with L2-hot CPU `repack_hc_up_mix_slice_f32` on [t_npu..T). Never materializes 16 MiB gate in DRAM.
void npu_hc_up_mix_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * lo = dst->src[1];
    const ggml_tensor * xn = dst->src[2];
    const int64_t K = w->ne[0], O = w->ne[1];
    const int64_t embd = dst->ne[0], T = dst->ne[1];
    const bool can_cpu = fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type);
    const float * lo_f = (const float *) lo->data;
    const float * xn_f = (const float *) xn->data;
    float * dst_f = (float *) dst->data;
    int rc = -1;
    if (c && !c->npu_failed && c->npu_hc_mix_fn) {
        const int64_t t_npu = npu_cpu_split_tokens(c, K, O, T, nth, can_cpu, false);
        if (t_npu < T) {
            rc = c->npu_hc_mix_fn(w->name, K, embd, HC, t_npu, lo_f, nullptr, nullptr, ith, nth, c->npu_hc_mix_ud);
            if (rc >= 0) {
                const bool do_cal = (ith == 0 && T >= 256);
                const auto t0 = do_cal ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                repack_hc_up_mix_slice_f32(w, lo_f + (size_t) t_npu * (size_t) K,
                                           xn_f + (size_t) t_npu * (size_t) O,
                                           dst_f + (size_t) t_npu * (size_t) embd,
                                           embd, T - t_npu, ith, nth);
                const auto t1 = do_cal ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                rc = c->npu_hc_mix_fn(w->name, K, embd, HC, t_npu, nullptr, xn_f, dst_f, ith, nth, c->npu_hc_mix_ud);
                if (do_cal && rc >= 0) {
                    const double cpu_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                    c->observe_npu_cal(K, O, false, T, t_npu, cpu_us, (double) rc);
                }
            }
        } else {
            rc = c->npu_hc_mix_fn(w->name, K, embd, HC, T, lo_f, xn_f, dst_f, ith, nth, c->npu_hc_mix_ud);
        }
    }
    if (rc < 0) {
        if (c && ith == 0) c->npu_failed = true;
        if (can_cpu) {
            repack_hc_up_mix_slice_f32(w, lo_f, xn_f, dst_f, embd, T, ith, nth);
        } else {
            // Generic un-repacked fallback: per-token vec_dot into tiny L2-hot gate row -> hc_pre_gated.
            const auto * tr = ggml_get_type_traits_cpu(w->type);
            const ggml_type vdt = tr->vec_dot_type;
            const size_t qrb = ggml_row_size(vdt, K);
            thread_local std::vector<uint8_t> qrow;
            thread_local std::vector<float> grow;
            if (qrow.size() < qrb) qrow.resize(qrb);
            if ((int64_t) grow.size() < O) grow.resize((size_t) O);
            const int64_t t0 = T * ith / nth;
            const int64_t t1 = T * (ith + 1) / nth;
            for (int64_t t = t0; t < t1; ++t) {
                const float * lt = lo_f + (size_t) t * (size_t) K;
                const void * qin = lt;
                if (vdt != GGML_TYPE_F32) {
                    ggml_get_type_traits_cpu(vdt)->from_float(lt, qrow.data(), K);
                    qin = qrow.data();
                }
                for (int64_t r = 0; r < O; ++r) {
                    float s = 0.0f;
                    tr->vec_dot((int) K, &s, 0, (const char *) w->data + (size_t) r * w->nb[1], 0, qin, 0, 1);
                    grow[(size_t) r] = s;
                }
                fg_hc4_reduce_rows(xn_f + (size_t) t * (size_t) O, grow.data(),
                                   dst_f + (size_t) t * (size_t) embd, embd, 1);
            }
        }
    }
}

// Async launch half of `npu_hc_up_mix_op`: packs `lo [K, T]` on all `nth` threads and kicks off
// Hexagon HMX `w_up` (`full_hmx = true`: all `T` tokens on HMX so CPU runs the other microbatch).
void npu_hc_up_mix_launch_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w  = dst->src[0];
    const ggml_tensor * lo = dst->src[1];
    const int64_t K = w->ne[0], O = w->ne[1], embd = O / HC;
    const int64_t T = ggml_nelements(lo) / K;
    int rc = -1;
    if (c && !c->npu_failed && c->npu_hc_mix_fn) {
        rc = c->npu_hc_mix_fn(w->name, K, embd, HC, T, (const float *) lo->data, nullptr, nullptr, ith, nth, c->npu_hc_mix_ud);
    }
    if (ith == 0) {
        ((float *) dst->data)[0] = (rc == 0) ? (float) T : -1.0f;
        if (rc != 0 && c) c->npu_failed = true;
    }
}

// Async wait half of `npu_hc_up_mix_op`: awaits HMX `w_up` and performs L1-hot fused unpack into `mixed`,
// with fault-latched CPU fallback.
void npu_hc_up_mix_wait_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * lo  = dst->src[1];
    const ggml_tensor * xn  = dst->src[2];
    const ggml_tensor * tok = dst->src[3];
    const int64_t K = w->ne[0], O = w->ne[1];
    const int64_t embd = dst->ne[0], T = dst->ne[1];
    const float tok_v = ((const float *) tok->data)[0];
    const int64_t t_npu = (tok_v >= 0.0f) ? (int64_t) tok_v : -1;
    const float * lo_f = (const float *) lo->data;
    const float * xn_f = (const float *) xn->data;
    float * dst_f = (float *) dst->data;
    int rc = -1;
    if (t_npu == T && c && !c->npu_failed && c->npu_hc_mix_fn) {
        rc = c->npu_hc_mix_fn(w->name, K, embd, HC, T, nullptr, xn_f, dst_f, ith, nth, c->npu_hc_mix_ud);
    }
    if (rc < 0) {
        if (c && ith == 0) c->npu_failed = true;
        const bool can_cpu = fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type);
        if (can_cpu) {
            repack_hc_up_mix_slice_f32(w, lo_f, xn_f, dst_f, embd, T, ith, nth);
        } else {
            const auto * tr = ggml_get_type_traits_cpu(w->type);
            const ggml_type vdt = tr->vec_dot_type;
            const size_t qrb = ggml_row_size(vdt, K);
            thread_local std::vector<uint8_t> qrow;
            thread_local std::vector<float> grow;
            if (qrow.size() < qrb) qrow.resize(qrb);
            if ((int64_t) grow.size() < O) grow.resize((size_t) O);
            const int64_t t0 = T * ith / nth;
            const int64_t t1 = T * (ith + 1) / nth;
            for (int64_t t = t0; t < t1; ++t) {
                const float * lt = lo_f + (size_t) t * (size_t) K;
                const void * qin = lt;
                if (vdt != GGML_TYPE_F32) {
                    ggml_get_type_traits_cpu(vdt)->from_float(lt, qrow.data(), K);
                    qin = qrow.data();
                }
                for (int64_t r = 0; r < O; ++r) {
                    float s = 0.0f;
                    tr->vec_dot((int) K, &s, 0, (const char *) w->data + (size_t) r * w->nb[1], 0, qin, 0, 1);
                    grow[(size_t) r] = s;
                }
                fg_hc4_reduce_rows(xn_f + (size_t) t * (size_t) O, grow.data(),
                                   dst_f + (size_t) t * (size_t) embd, embd, 1);
            }
        }
    }
}

// L2-hot CPU fallback for fused `hc_down -> scale(0.25)*SiLU -> hc_up -> hc_pre_gated`:
// computes `lo [M, T]` (tiny, 1 KiB/token) and feeds straight into `repack_hc_up_mix_slice_f32` or generic vec_dot.
static void cpu_hc_chain_mix_slice_f32(
    const ggml_tensor * w_down, const ggml_tensor * w_up,
    const float * xn_f, float * dst_f, int64_t embd, int64_t T, int ith, int nth) {
    const int64_t K = w_down->ne[0], M = w_down->ne[1], O = w_up->ne[1];
    const float inv_hc = 1.0f / (float) HC;
    const int64_t t0 = T * ith / nth;
    const int64_t t1 = T * (ith + 1) / nth;
    if (t0 >= t1) return;
    const int64_t nt = t1 - t0;
    const bool dn_rep = fg_is_repacked(w_down) && g_repack_ops.gemv_q4k && repack_type_ok(w_down->type);
    const bool up_rep = fg_is_repacked(w_up) && g_repack_ops.gemv_q4k && repack_type_ok(w_up->type);
    thread_local std::vector<float> lo_buf;
    if ((int64_t) lo_buf.size() < nt * M) lo_buf.resize((size_t) (nt * M));

    // Stage 1 + 2: per-thread slice of lo = SiLU(0.25 * (xn * w_down^T))
    if (dn_rep) {
        const ggml_type wty = w_down->type;
        const bool is_q80 = (wty == GGML_TYPE_Q8_0);
        const size_t qrb = repack_act_row_bytes(wty, K);
        const auto * wp = (const uint8_t *) w_down->data;
        thread_local std::vector<uint8_t> qrow;
        if (qrow.size() < qrb) qrow.resize(qrb);
        for (int64_t i = 0; i < nt; ++i) {
            const float * xt = xn_f + (size_t) (t0 + i) * (size_t) K;
            if (is_q80) g_repack_ops.quant_row_q80(xt, qrow.data(), K);
            else        g_repack_ops.quant_row_q8k(xt, qrow.data(), K);
            repack_gemv(wty, (int) K, lo_buf.data() + (size_t) i * (size_t) M, wp, qrow.data(), (int) M);
        }
    } else {
        const auto * tr = ggml_get_type_traits_cpu(w_down->type);
        const ggml_type vdt = tr->vec_dot_type;
        const size_t qrb = ggml_row_size(vdt, K);
        thread_local std::vector<uint8_t> qrow;
        if (qrow.size() < qrb) qrow.resize(qrb);
        for (int64_t i = 0; i < nt; ++i) {
            const float * xt = xn_f + (size_t) (t0 + i) * (size_t) K;
            const void * qin = xt;
            if (vdt != GGML_TYPE_F32) {
                ggml_get_type_traits_cpu(vdt)->from_float(xt, qrow.data(), K);
                qin = qrow.data();
            }
            float * lr = lo_buf.data() + (size_t) i * (size_t) M;
            for (int64_t r = 0; r < M; ++r) {
                float s = 0.0f;
                tr->vec_dot((int) K, &s, 0, (const char *) w_down->data + (size_t) r * w_down->nb[1], 0, qin, 0, 1);
                lr[r] = s;
            }
        }
    }
    for (int64_t i = 0; i < nt * M; ++i) {
        const float g = lo_buf[(size_t) i] * inv_hc;
        lo_buf[(size_t) i] = g / (1.0f + std::exp(-g));
    }

    // Stage 3: hc_up + hc_pre_gated on this thread's slice [t0..t1)
    if (up_rep) {
        repack_hc_up_mix_slice_f32(w_up, lo_buf.data(), xn_f + (size_t) t0 * (size_t) O,
                                   dst_f + (size_t) t0 * (size_t) embd, embd, nt, 0, 1);
    } else {
        const auto * tr = ggml_get_type_traits_cpu(w_up->type);
        const ggml_type vdt = tr->vec_dot_type;
        const size_t qrb = ggml_row_size(vdt, M);
        thread_local std::vector<uint8_t> qrow;
        thread_local std::vector<float> grow;
        if (qrow.size() < qrb) qrow.resize(qrb);
        if ((int64_t) grow.size() < O) grow.resize((size_t) O);
        for (int64_t i = 0; i < nt; ++i) {
            const float * lt = lo_buf.data() + (size_t) i * (size_t) M;
            const void * qin = lt;
            if (vdt != GGML_TYPE_F32) {
                ggml_get_type_traits_cpu(vdt)->from_float(lt, qrow.data(), M);
                qin = qrow.data();
            }
            for (int64_t r = 0; r < O; ++r) {
                float s = 0.0f;
                tr->vec_dot((int) M, &s, 0, (const char *) w_up->data + (size_t) r * w_up->nb[1], 0, qin, 0, 1);
                grow[(size_t) r] = s;
            }
            fg_hc4_reduce_rows(xn_f + (size_t) (t0 + i) * (size_t) O, grow.data(),
                               dst_f + (size_t) (t0 + i) * (size_t) embd, embd, 1);
        }
    }
}

// Synchronous fused in-VTCM `OXN_OP_HC_CHAIN` + L1-hot `hc_pre_gated` op:
// src = {w_down [K, M], w_up [M, 4*embd], xn [4*embd, T]} -> dst [embd, T].
void npu_hc_chain_mix_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w_down = dst->src[0];
    const ggml_tensor * w_up   = dst->src[1];
    const ggml_tensor * xn     = dst->src[2];
    const int64_t K = w_down->ne[0], M = w_down->ne[1];
    const int64_t embd = dst->ne[0], T = dst->ne[1];
    const float * xn_f = (const float *) xn->data;
    float * dst_f = (float *) dst->data;
    int rc = -1;
    if (c && !c->npu_failed && c->npu_hc_chain_fn) {
        rc = c->npu_hc_chain_fn(FG_HC_CHAIN_SYNC, w_down->name, w_up->name, K, M, embd, HC, T,
                                xn_f, dst_f, ith, nth, c->npu_hc_chain_ud);
    }
    if (rc < 0) {
        if (c && c->npu_direct_act_fn) {
            c->npu_direct_act_fn(FG_DIRECT_ACT_UNPACK, (uintptr_t) xn->data, T, K,
                                 nullptr, nullptr, (float *) xn->data, ith, nth, c->npu_direct_act_ud);
        }
        if (c && ith == 0) c->npu_failed = true;
        cpu_hc_chain_mix_slice_f32(w_down, w_up, xn_f, dst_f, embd, T, ith, nth);
    }
}

// Async launch half of `npu_hc_chain_mix_op`: packs `xn [K, T]` on all `nth` threads and kicks off
// Hexagon `OXN_OP_HC_CHAIN` (`hc_down -> scale(0.25)*SiLU -> hc_up` in VTCM).
void npu_hc_chain_mix_launch_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w_down = dst->src[0];
    const ggml_tensor * w_up   = dst->src[1];
    const ggml_tensor * xn     = dst->src[2];
    const int64_t K = w_down->ne[0], M = w_down->ne[1], embd = w_up->ne[1] / HC;
    const int64_t T = ggml_nelements(xn) / K;
    int rc = -1;
    if (c && !c->npu_failed && c->npu_hc_chain_fn) {
        rc = c->npu_hc_chain_fn(FG_HC_CHAIN_LAUNCH, w_down->name, w_up->name, K, M, embd, HC, T,
                                (const float *) xn->data, nullptr, ith, nth, c->npu_hc_chain_ud);
    }
    if (ith == 0) {
        ((float *) dst->data)[0] = (rc == 0) ? (float) T : -1.0f;
        if (rc != 0 && c) c->npu_failed = true;
    }
}

// Async wait half of `npu_hc_chain_mix_op`: awaits `OXN_OP_HC_CHAIN` and performs L1-hot fused unpack
// into `mixed`, with fault-latched CPU fallback.
void npu_hc_chain_mix_wait_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w_down = dst->src[0];
    const ggml_tensor * w_up   = dst->src[1];
    const ggml_tensor * xn     = dst->src[2];
    const ggml_tensor * tok    = dst->src[3];
    const int64_t K = w_down->ne[0], M = w_down->ne[1];
    const int64_t embd = dst->ne[0], T = dst->ne[1];
    const float tok_v = ((const float *) tok->data)[0];
    const int64_t t_npu = (tok_v >= 0.0f) ? (int64_t) tok_v : -1;
    const float * xn_f = (const float *) xn->data;
    float * dst_f = (float *) dst->data;
    int rc = -1;
    if (t_npu == T && c && !c->npu_failed && c->npu_hc_chain_fn) {
        rc = c->npu_hc_chain_fn(FG_HC_CHAIN_WAIT, w_down->name, w_up->name, K, M, embd, HC, T,
                                xn_f, dst_f, ith, nth, c->npu_hc_chain_ud);
    }
    if (rc < 0) {
        if (c && c->npu_direct_act_fn) {
            c->npu_direct_act_fn(FG_DIRECT_ACT_UNPACK, (uintptr_t) xn->data, T, K,
                                 nullptr, nullptr, (float *) xn->data, ith, nth, c->npu_direct_act_ud);
        }
        if (c && ith == 0) c->npu_failed = true;
        cpu_hc_chain_mix_slice_f32(w_down, w_up, xn_f, dst_f, embd, T, ith, nth);
    }
}

// Optional dense prefill offload op (simultaneous Tri-Heterogeneous Oryon CPU + Hexagon HMX + Adreno GPU
// or Hybrid CPU + Hexagon HMX split for T >= 64; fault-latched CPU fallback).
void npu_mm_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const int64_t K = w->ne[0], O = w->ne[1];
    const int64_t T = ggml_nelements(dst) / O;
    const bool can_cpu = fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type);
    const bool can_gpu = c && c->gpu_mm_fn && !c->gpu_failed && c->m && c->m->gpu_tensors.count(w) &&
                         can_cpu && nth >= 4 && T >= 128;
    int rc = -1;
    if (c && !c->npu_failed && c->npu_mm_fn) {
        if (can_gpu) {
            // 3-way simultaneous split: Hexagon HMX [0..t_npu) + Oryon CPU [t_npu..t_npu+t_cpu) + Adreno GPU [t_npu+t_cpu..T).
            int64_t t_gpu = ((T / 8) & ~31LL);
            if (t_gpu < 32) t_gpu = 32;
            int64_t t_cpu = ((T / 4) & ~31LL);
            if (t_cpu < 32) t_cpu = 32;
            const int64_t t_npu = T - t_cpu - t_gpu;
            if (t_npu >= 32) {
                const int rc_gpu_l = c->gpu_mm_fn(
                    w->name, K, O, t_gpu,
                    (const float *) x->data + (size_t) (t_npu + t_cpu) * K, nullptr,
                    ith, nth, c->gpu_mm_ud);
                if (rc_gpu_l == 0) {
                    rc = c->npu_mm_fn(w->name, K, O, t_npu, (const float *) x->data, nullptr, ith, nth, c->npu_mm_ud);
                    if (rc == 0) {
                        repack_mm_slice_f32(w, (const float *) x->data + (size_t) t_npu * K,
                                            (float *) dst->data + (size_t) t_npu * O, (size_t) O, t_cpu, ith, nth);
                        rc = c->npu_mm_fn(w->name, K, O, t_npu, nullptr, (float *) dst->data, ith, nth, c->npu_mm_ud);
                    }
                    const int rc_gpu_w = c->gpu_mm_fn(
                        w->name, K, O, t_gpu, nullptr,
                        (float *) dst->data + (size_t) (t_npu + t_cpu) * O,
                        ith, nth, c->gpu_mm_ud);
                    if (rc_gpu_w != 0) {
                        if (ith == 0) c->gpu_failed = true;
                        repack_mm_slice_f32(w, (const float *) x->data + (size_t) (t_npu + t_cpu) * K,
                                            (float *) dst->data + (size_t) (t_npu + t_cpu) * O, (size_t) O, t_gpu, ith, nth);
                    }
                } else {
                    if (ith == 0) c->gpu_failed = true;
                }
            }
        }
        if (rc < 0 && !c->npu_failed) {
            const int64_t t_npu = npu_cpu_split_tokens(c, K, O, T, nth, can_cpu, false);
            if (t_npu < T) {
                rc = c->npu_mm_fn(w->name, K, O, t_npu, (const float *) x->data, nullptr, ith, nth, c->npu_mm_ud);
                if (rc >= 0) {
                    const bool do_cal = (ith == 0 && T >= 256);
                    const auto t0 = do_cal ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    repack_mm_slice_f32(w, (const float *) x->data + (size_t) t_npu * K,
                                        (float *) dst->data + (size_t) t_npu * O, (size_t) O, T - t_npu, ith, nth);
                    const auto t1 = do_cal ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    rc = c->npu_mm_fn(w->name, K, O, t_npu, nullptr, (float *) dst->data, ith, nth, c->npu_mm_ud);
                    if (do_cal && rc >= 0) {
                        const double cpu_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                        c->observe_npu_cal(K, O, false, T, t_npu, cpu_us, (double) rc);
                    }
                }
            } else {
                rc = c->npu_mm_fn(w->name, K, O, T, (const float *) x->data, (float *) dst->data, ith, nth, c->npu_mm_ud);
            }
        }
    }
    if (rc < 0) {
        if (c && ith == 0) c->npu_failed = true;
        if (can_cpu) {
            repack_mm_op(dst, ith, nth, nullptr);
        } else {
            mm_cols_op(dst, ith, nth, nullptr);
        }
    }
}

// Hybrid CPU + Vulkan GPU dense prefill op (when NPU is off): runs Adreno GPU on [0..t_gpu) (~37.5%)
// concurrently with 8 Oryon CPU cores on [t_gpu..T) (~62.5%); fault-latched CPU fallback.
void gpu_mm_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const int64_t K = w->ne[0], O = w->ne[1];
    const int64_t T = ggml_nelements(dst) / O;
    const bool can_cpu = fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type);
    int rc = -1;
    if (c && !c->gpu_failed && c->gpu_mm_fn) {
        // Adreno X1-45 (~0.71 TFLOPS FP16, BM=64 tile) vs 8x Oryon i8mm (~2.2 TFLOPS):
        // align t_gpu to 64 so zero GPU workgroups are wasted on padded rows (64/512 = 12.5%).
        int64_t t_gpu = (can_cpu && nth >= 2 && T >= 128) ? ((T / 8) & ~63LL) : T;
        if (t_gpu < 64 || (T - t_gpu) < 64) t_gpu = T;
        if (t_gpu < T) {
            rc = c->gpu_mm_fn(w->name, K, O, t_gpu, (const float *) x->data, nullptr, ith, nth, c->gpu_mm_ud);
            if (rc == 0) {
                repack_mm_slice_f32(w, (const float *) x->data + (size_t) t_gpu * K,
                                    (float *) dst->data + (size_t) t_gpu * O, (size_t) O, T - t_gpu, ith, nth);
                rc = c->gpu_mm_fn(w->name, K, O, t_gpu, nullptr, (float *) dst->data, ith, nth, c->gpu_mm_ud);
            }
        } else {
            rc = c->gpu_mm_fn(w->name, K, O, T, (const float *) x->data, (float *) dst->data, ith, nth, c->gpu_mm_ud);
        }
    }
    if (rc != 0) {
        if (c && ith == 0) c->gpu_failed = true;
        if (can_cpu) {
            repack_mm_op(dst, ith, nth, nullptr);
        } else {
            mm_cols_op(dst, ith, nth, nullptr);
        }
    }
}

// Async launch half of `npu_mm_op`: packs `x[0..t_npu)` on all `nth` threads and kicks off Hexagon HMX on the
// background RPC worker thread, returning immediately so all `nth` CPU threads can run independent CPU ops
// plus the remaining `[t_npu..T)` hybrid CPU slice before awaiting HMX.
void npu_mm_launch_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const int64_t K = w->ne[0], O = w->ne[1];
    const int64_t T = ggml_nelements(x) / K;
    const bool can_cpu = fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type);
    const bool full_hmx = (((const int32_t *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] != 0);
    const int64_t t_npu = full_hmx ? T : npu_cpu_split_tokens(c, K, O, T, nth, can_cpu, true);
    int rc = -1;
    if (c && !c->npu_failed && c->npu_mm_fn) {
        rc = c->npu_mm_fn(w->name, K, O, t_npu, (const float *) x->data, nullptr, ith, nth, c->npu_mm_ud);
    }
    if (ith == 0) {
        ((float *) dst->data)[0] = (rc == 0) ? (float) t_npu : -1.0f;
        if (rc != 0 && c) c->npu_failed = true;
    }
}

// Async wait half of `npu_mm_op`: runs any hybrid CPU tail `[t_npu..T)` concurrently while Hexagon HMX
// finishes `[0..t_npu)`, then awaits & unpacks HMX; runs fault-latched CPU fallback on error.
void npu_mm_wait_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const ggml_tensor * tok = dst->src[2];
    const int64_t K = w->ne[0], O = w->ne[1];
    const int64_t T = ggml_nelements(dst) / O;
    const float tok_v = ((const float *) tok->data)[0];
    const int64_t t_npu = (tok_v >= 0.0f) ? (int64_t) tok_v : -1;
    int rc = -1;
    if (t_npu > 0 && t_npu <= T && c && !c->npu_failed && c->npu_mm_fn) {
        const bool do_cal = (ith == 0 && T >= 256 && t_npu < T);
        const auto t0 = do_cal ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (t_npu < T) {
            repack_mm_slice_f32(w, (const float *) x->data + (size_t) t_npu * K,
                                (float *) dst->data + (size_t) t_npu * O, (size_t) O, T - t_npu, ith, nth);
        }
        const auto t1 = do_cal ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        rc = c->npu_mm_fn(w->name, K, O, t_npu, nullptr, (float *) dst->data, ith, nth, c->npu_mm_ud);
        if (do_cal && rc >= 0) {
            const double cpu_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            c->observe_npu_cal(K, O, true, T, t_npu, cpu_us, (double) rc);
        }
    }
    if (rc < 0) {
        if (c && ith == 0) c->npu_failed = true;
        if (fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type)) {
            repack_mm_op(dst, ith, nth, nullptr);
        } else {
            mm_cols_op(dst, ith, nth, nullptr);
        }
    }
}

// Async launch half of `npu_qkv_gate_op` for 30 GDN layers (with hybrid CPU+HMX split).
void npu_qkv_gate_launch_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w1 = dst->src[0];
    const ggml_tensor * w2 = dst->src[1];
    const ggml_tensor * x  = dst->src[2];
    const int64_t K = w1->ne[0], O1 = w1->ne[1], O2 = w2->ne[1], O = O1 + O2;
    const int64_t T = ggml_nelements(x) / K;
    const bool can_cpu = fg_is_repacked(w1) && fg_is_repacked(w2) && g_repack_ops.gemv_q4k &&
                         repack_type_ok(w1->type) && repack_type_ok(w2->type);
    const bool full_hmx = (((const int32_t *) dst->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] != 0);
    const int64_t t_npu = full_hmx ? T : npu_cpu_split_tokens(c, K, O, T, nth, can_cpu, true);
    char fname[128];
    const char * suff = std::strstr(w1->name, ".attn_qkv.weight");
    const bool name_ok = (suff != nullptr) && ((size_t) (suff - w1->name) + 21 < sizeof(fname));
    if (name_ok) {
        const size_t plen = (size_t) (suff - w1->name);
        std::memcpy(fname, w1->name, plen);
        std::memcpy(fname + plen, ".attn_qkv_gate.fused", 21);
    }
    int rc = -1;
    if (c && !c->npu_failed && c->npu_mm_fn && name_ok) {
        rc = c->npu_mm_fn(fname, K, O, t_npu, (const float *) x->data, nullptr, ith, nth, c->npu_mm_ud);
    }
    if (ith == 0) {
        ((float *) dst->data)[0] = (rc == 0) ? (float) t_npu : -1.0f;
        if (rc != 0 && c) c->npu_failed = true;
    }
}

// Async wait half of `npu_qkv_gate_op` for 30 GDN layers (runs hybrid CPU tail `[t_npu..T)` in parallel with HMX).
void npu_qkv_gate_wait_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w1  = dst->src[0];
    const ggml_tensor * w2  = dst->src[1];
    const ggml_tensor * x   = dst->src[2];
    const ggml_tensor * tok = dst->src[3];
    const int64_t K = w1->ne[0], O1 = w1->ne[1], O2 = w2->ne[1], O = O1 + O2;
    const int64_t T = ggml_nelements(dst) / O;
    const float tok_v = ((const float *) tok->data)[0];
    const int64_t t_npu = (tok_v >= 0.0f) ? (int64_t) tok_v : -1;
    char fname[128];
    const char * suff = std::strstr(w1->name, ".attn_qkv.weight");
    const bool name_ok = (suff != nullptr) && ((size_t) (suff - w1->name) + 21 < sizeof(fname));
    if (name_ok) {
        const size_t plen = (size_t) (suff - w1->name);
        std::memcpy(fname, w1->name, plen);
        std::memcpy(fname + plen, ".attn_qkv_gate.fused", 21);
    }
    int rc = -1;
    if (t_npu > 0 && t_npu <= T && c && !c->npu_failed && c->npu_mm_fn && name_ok) {
        const bool do_cal = (ith == 0 && T >= 256 && t_npu < T);
        const auto t0 = do_cal ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (t_npu < T) {
            const float * x_tail = (const float *) x->data + (size_t) t_npu * K;
            float * y_tail = (float *) dst->data + (size_t) t_npu * O;
            repack_mm_slice_pair_f32(w1, w2, x_tail, y_tail, y_tail + O1, (size_t) O, T - t_npu, ith, nth);
        }
        const auto t1 = do_cal ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        rc = c->npu_mm_fn(fname, K, O, t_npu, nullptr, (float *) dst->data, ith, nth, c->npu_mm_ud);
        if (do_cal && rc >= 0) {
            const double cpu_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            c->observe_npu_cal(K, O, true, T, t_npu, cpu_us, (double) rc);
        }
    }
    if (rc < 0) {
        if (ith != 0) return;
        if (c) c->npu_failed = true;
        std::vector<float> y1((size_t) (T * O1)), y2((size_t) (T * O2));
        auto run_cpu = [&](const ggml_tensor * w, float * out, int64_t ow) {
            ggml_tensor tmp = *dst;
            tmp.ne[0] = ow;
            tmp.nb[1] = (size_t) ow * sizeof(float);
            tmp.data = out;
            tmp.src[0] = const_cast<ggml_tensor *>(w);
            tmp.src[1] = const_cast<ggml_tensor *>(x);
            if (fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type)) {
                repack_mm_op(&tmp, 0, 1, nullptr);
            } else {
                mm_cols_op(&tmp, 0, 1, nullptr);
            }
        };
        run_cpu(w1, y1.data(), O1);
        run_cpu(w2, y2.data(), O2);
        float * dp = (float *) dst->data;
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(dp + t * O,      y1.data() + t * O1, (size_t) O1 * sizeof(float));
            std::memcpy(dp + t * O + O1, y2.data() + t * O2, (size_t) O2 * sizeof(float));
        }
    }
}

// Async launch half for fused shared-expert [ffn_gate_shexp || ffn_up_shexp] overlapped with CPU routed MoE.
void npu_shexp_gate_up_launch_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w1 = dst->src[0]; // blk.L.ffn_gate_shexp.weight [K, O1]
    const ggml_tensor * w2 = dst->src[1]; // blk.L.ffn_up_shexp.weight   [K, O2]
    const ggml_tensor * x  = dst->src[2]; // cur                         [K, T]
    const int64_t K = w1->ne[0], O1 = w1->ne[1], O2 = w2->ne[1], O = O1 + O2;
    const int64_t T = ggml_nelements(x) / K;
    char fname[128];
    const char * suff = std::strstr(w1->name, ".ffn_gate_shexp.weight");
    const bool name_ok = (suff != nullptr) && ((size_t) (suff - w1->name) + 25 < sizeof(fname));
    if (name_ok) {
        const size_t plen = (size_t) (suff - w1->name);
        std::memcpy(fname, w1->name, plen);
        std::memcpy(fname + plen, ".ffn_gate_up_shexp.fused", 25);
    }
    int rc = -1;
    if (c && !c->npu_failed && c->npu_mm_fn && name_ok) {
        rc = c->npu_mm_fn(fname, K, O, T, (const float *) x->data, nullptr, ith, nth, c->npu_mm_ud);
    }
    if (ith == 0) {
        ((float *) dst->data)[0] = (rc == 0) ? 0.0f : -1.0f;
        if (rc != 0 && c) c->npu_failed = true;
    }
}

// Async wait half for fused shared-expert [ffn_gate_shexp || ffn_up_shexp].
void npu_shexp_gate_up_wait_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w1  = dst->src[0];
    const ggml_tensor * w2  = dst->src[1];
    const ggml_tensor * x   = dst->src[2];
    const ggml_tensor * tok = dst->src[3];
    const int64_t K = w1->ne[0], O1 = w1->ne[1], O2 = w2->ne[1], O = O1 + O2;
    const int64_t T = ggml_nelements(dst) / O;
    const bool launched = ((const float *) tok->data)[0] == 0.0f;
    char fname[128];
    const char * suff = std::strstr(w1->name, ".ffn_gate_shexp.weight");
    const bool name_ok = (suff != nullptr) && ((size_t) (suff - w1->name) + 25 < sizeof(fname));
    if (name_ok) {
        const size_t plen = (size_t) (suff - w1->name);
        std::memcpy(fname, w1->name, plen);
        std::memcpy(fname + plen, ".ffn_gate_up_shexp.fused", 25);
    }
    int rc = -1;
    if (launched && c && !c->npu_failed && c->npu_mm_fn && name_ok) {
        rc = c->npu_mm_fn(fname, K, O, T, nullptr, (float *) dst->data, ith, nth, c->npu_mm_ud);
    }
    if (rc < 0) {
        if (ith != 0) return;
        if (c) c->npu_failed = true;
        std::vector<float> y1((size_t) (T * O1)), y2((size_t) (T * O2));
        auto run_cpu = [&](const ggml_tensor * w, float * out, int64_t ow) {
            ggml_tensor tmp = *dst;
            tmp.ne[0] = ow;
            tmp.nb[1] = (size_t) ow * sizeof(float);
            tmp.data = out;
            tmp.src[0] = const_cast<ggml_tensor *>(w);
            tmp.src[1] = const_cast<ggml_tensor *>(x);
            if (fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type)) {
                repack_mm_op(&tmp, 0, 1, nullptr);
            } else {
                mm_cols_op(&tmp, 0, 1, nullptr);
            }
        };
        run_cpu(w1, y1.data(), O1);
        run_cpu(w2, y2.data(), O2);
        float * dp = (float *) dst->data;
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(dp + t * O,      y1.data() + t * O1, (size_t) O1 * sizeof(float));
            std::memcpy(dp + t * O + O1, y2.data() + t * O2, (size_t) O2 * sizeof(float));
        }
    }
}

// Async launch half for fused in-VTCM shared-expert SwiGLU chain (`OXN_HC_F_SWIGLU`):
// srcs = {w_gate [K, M], w_up [K, M], w_down [M, O], x [K, T]}, dst = 1-element F32 token.
void npu_shexp_chain_launch_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w1 = dst->src[0]; // blk.L.ffn_gate_shexp.weight [K, M]
    const ggml_tensor * w2 = dst->src[1]; // blk.L.ffn_up_shexp.weight   [K, M]
    const ggml_tensor * wd = dst->src[2]; // blk.L.ffn_down_shexp.weight [M, O]
    const ggml_tensor * x  = dst->src[3]; // cur                         [K, T]
    const int64_t K = w1->ne[0], M = w1->ne[1], O = wd->ne[1];
    const int64_t T = ggml_nelements(x) / K;
    char fname[128];
    const char * suff = std::strstr(w1->name, ".ffn_gate_shexp.weight");
    const bool name_ok = (suff != nullptr) && ((size_t) (suff - w1->name) + 25 < sizeof(fname)) &&
                         (w2->ne[1] == M) && (wd->ne[0] == M);
    if (name_ok) {
        const size_t plen = (size_t) (suff - w1->name);
        std::memcpy(fname, w1->name, plen);
        std::memcpy(fname + plen, ".ffn_gate_up_shexp.fused", 25);
    }
    int rc = -1;
    if (c && !c->npu_failed && c->npu_shexp_chain_fn && name_ok) {
        rc = c->npu_shexp_chain_fn(FG_SHEXP_CHAIN_LAUNCH, fname, wd->name, K, M, O, T,
                                   (const float *) x->data, nullptr, ith, nth, c->npu_shexp_chain_ud);
    }
    if (ith == 0) {
        ((float *) dst->data)[0] = (rc == 0) ? 0.0f : -1.0f;
        if (rc != 0 && c) c->npu_failed = true;
    }
}

// Async wait half for fused in-VTCM shared-expert SwiGLU chain (`OXN_HC_F_SWIGLU`):
// srcs = {w_gate, w_up, w_down, x, tok}, dst = [O, T] F32. Fault-latched exact CPU fallback.
void npu_shexp_chain_wait_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w1  = dst->src[0];
    const ggml_tensor * w2  = dst->src[1];
    const ggml_tensor * wd  = dst->src[2];
    const ggml_tensor * x   = dst->src[3];
    const ggml_tensor * tok = dst->src[4];
    const int64_t K = w1->ne[0], M = w1->ne[1], O = wd->ne[1];
    const int64_t T = ggml_nelements(dst) / O;
    const bool launched = ((const float *) tok->data)[0] == 0.0f;
    char fname[128];
    const char * suff = std::strstr(w1->name, ".ffn_gate_shexp.weight");
    const bool name_ok = (suff != nullptr) && ((size_t) (suff - w1->name) + 25 < sizeof(fname));
    if (name_ok) {
        const size_t plen = (size_t) (suff - w1->name);
        std::memcpy(fname, w1->name, plen);
        std::memcpy(fname + plen, ".ffn_gate_up_shexp.fused", 25);
    }
    int rc = -1;
    if (launched && c && !c->npu_failed && c->npu_shexp_chain_fn && name_ok) {
        rc = c->npu_shexp_chain_fn(FG_SHEXP_CHAIN_WAIT, fname, wd->name, K, M, O, T,
                                   nullptr, (float *) dst->data, ith, nth, c->npu_shexp_chain_ud);
    }
    if (rc < 0) {
        if (ith != 0) return;
        if (c) c->npu_failed = true;
        std::vector<float> y1((size_t) (T * M)), y2((size_t) (T * M)), act((size_t) (T * M));
        auto run_cpu = [&](const ggml_tensor * w, const ggml_tensor * in, float * out, int64_t ow) {
            ggml_tensor tmp = *dst;
            tmp.ne[0] = ow;
            tmp.ne[1] = T;
            tmp.nb[0] = sizeof(float);
            tmp.nb[1] = (size_t) ow * sizeof(float);
            tmp.nb[2] = tmp.nb[1] * (size_t) T;
            tmp.nb[3] = tmp.nb[2];
            tmp.data = out;
            tmp.src[0] = const_cast<ggml_tensor *>(w);
            tmp.src[1] = const_cast<ggml_tensor *>(in);
            if (fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type)) {
                repack_mm_op(&tmp, 0, 1, nullptr);
            } else {
                mm_cols_op(&tmp, 0, 1, nullptr);
            }
        };
        run_cpu(w1, x, y1.data(), M);
        run_cpu(w2, x, y2.data(), M);
        for (int64_t t = 0; t < T; ++t) {
            ggml_vec_swiglu_f32((int) M, act.data() + t * M, y1.data() + t * M, y2.data() + t * M);
        }
        ggml_tensor act_t = *x;
        act_t.type = GGML_TYPE_F32;
        act_t.ne[0] = M;
        act_t.ne[1] = T;
        act_t.ne[2] = 1;
        act_t.ne[3] = 1;
        act_t.nb[0] = sizeof(float);
        act_t.nb[1] = (size_t) M * sizeof(float);
        act_t.nb[2] = act_t.nb[1] * (size_t) T;
        act_t.nb[3] = act_t.nb[2];
        act_t.data = act.data();
        run_cpu(wd, &act_t, (float *) dst->data, O);
    }
}

// Async launch half for QSA 4-way fused [attn_k || attn_v || indexer.q_proj || indexer.k_proj] on Hexagon HMX.
void npu_attn_kv_idx_launch_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w1 = dst->src[0]; // blk.L.attn_k.weight
    const ggml_tensor * w2 = dst->src[1]; // blk.L.attn_v.weight
    const ggml_tensor * w3 = dst->src[2]; // blk.L.indexer.q_proj.weight
    const ggml_tensor * w4 = dst->src[3]; // blk.L.indexer.k_proj.weight
    const ggml_tensor * x  = dst->src[4]; // attn_in [K, T]
    const int64_t K = w1->ne[0], O = w1->ne[1] + w2->ne[1] + w3->ne[1] + w4->ne[1];
    const int64_t T = ggml_nelements(x) / K;
    char fname[128];
    const char * suff = std::strstr(w1->name, ".attn_k.weight");
    const bool name_ok = (suff != nullptr) && ((size_t) (suff - w1->name) + 23 < sizeof(fname));
    if (name_ok) {
        const size_t plen = (size_t) (suff - w1->name);
        std::memcpy(fname, w1->name, plen);
        std::memcpy(fname + plen, ".attn_kv_index_qk.fused", 24);
    }
    int rc = -1;
    if (c && !c->npu_failed && c->npu_mm_fn && name_ok) {
        rc = c->npu_mm_fn(fname, K, O, T, (const float *) x->data, nullptr, ith, nth, c->npu_mm_ud);
    }
    if (ith == 0) {
        ((float *) dst->data)[0] = (rc == 0) ? 0.0f : -1.0f;
        if (rc != 0 && c) c->npu_failed = true;
    }
}

// Async wait half for QSA 4-way fused [attn_k || attn_v || indexer.q_proj || indexer.k_proj] on Hexagon HMX.
void npu_attn_kv_idx_wait_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w1  = dst->src[0];
    const ggml_tensor * w2  = dst->src[1];
    const ggml_tensor * w3  = dst->src[2];
    const ggml_tensor * w4  = dst->src[3];
    const ggml_tensor * x   = dst->src[4];
    const ggml_tensor * tok = dst->src[5];
    const int64_t K = w1->ne[0];
    const int64_t O1 = w1->ne[1], O2 = w2->ne[1], O3 = w3->ne[1], O4 = w4->ne[1];
    const int64_t O = O1 + O2 + O3 + O4;
    const int64_t T = ggml_nelements(dst) / O;
    const bool launched = ((const float *) tok->data)[0] == 0.0f;
    char fname[128];
    const char * suff = std::strstr(w1->name, ".attn_k.weight");
    const bool name_ok = (suff != nullptr) && ((size_t) (suff - w1->name) + 23 < sizeof(fname));
    if (name_ok) {
        const size_t plen = (size_t) (suff - w1->name);
        std::memcpy(fname, w1->name, plen);
        std::memcpy(fname + plen, ".attn_kv_index_qk.fused", 24);
    }
    int rc = -1;
    if (launched && c && !c->npu_failed && c->npu_mm_fn && name_ok) {
        rc = c->npu_mm_fn(fname, K, O, T, nullptr, (float *) dst->data, ith, nth, c->npu_mm_ud);
    }
    if (rc < 0) {
        if (ith != 0) return;
        if (c) c->npu_failed = true;
        std::vector<float> y1((size_t) (T * O1)), y2((size_t) (T * O2)), y3((size_t) (T * O3)), y4((size_t) (T * O4));
        auto run_cpu = [&](const ggml_tensor * w, float * out, int64_t ow) {
            ggml_tensor tmp = *dst;
            tmp.ne[0] = ow;
            tmp.nb[1] = (size_t) ow * sizeof(float);
            tmp.data = out;
            tmp.src[0] = const_cast<ggml_tensor *>(w);
            tmp.src[1] = const_cast<ggml_tensor *>(x);
            if (fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type)) {
                repack_mm_op(&tmp, 0, 1, nullptr);
            } else {
                mm_cols_op(&tmp, 0, 1, nullptr);
            }
        };
        run_cpu(w1, y1.data(), O1);
        run_cpu(w2, y2.data(), O2);
        run_cpu(w3, y3.data(), O3);
        run_cpu(w4, y4.data(), O4);
        float * dp = (float *) dst->data;
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(dp + t * O,                  y1.data() + t * O1, (size_t) O1 * sizeof(float));
            std::memcpy(dp + t * O + O1,             y2.data() + t * O2, (size_t) O2 * sizeof(float));
            std::memcpy(dp + t * O + O1 + O2,        y3.data() + t * O3, (size_t) O3 * sizeof(float));
            std::memcpy(dp + t * O + O1 + O2 + O3,   y4.data() + t * O4, (size_t) O4 * sizeof(float));
        }
    }
}

// Fused NPU op for GDN layers: computes [qkv_mixed (O1) || z (O2)] = cur [K, T] * [W_qkv || W_gate]^T
// in ONE single Hexagon HMX call (halves FastRPC round-trips and FP16 activation packs across 30 GDN layers).
void npu_qkv_gate_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * w1 = dst->src[0]; // blk.L.attn_qkv.weight  [K, O1]
    const ggml_tensor * w2 = dst->src[1]; // blk.L.attn_gate.weight [K, O2]
    const ggml_tensor * x  = dst->src[2]; // cur                    [K, T]
    const int64_t K = w1->ne[0], O1 = w1->ne[1], O2 = w2->ne[1], O = O1 + O2;
    const int64_t T = ggml_nelements(dst) / O;
    // Build fused key "blk.L.attn_qkv_gate.fused" on stack (zero heap allocation).
    char fname[128];
    const char * suff = std::strstr(w1->name, ".attn_qkv.weight");
    const bool name_ok = (suff != nullptr) && ((size_t) (suff - w1->name) + 21 < sizeof(fname));
    if (name_ok) {
        const size_t plen = (size_t) (suff - w1->name);
        std::memcpy(fname, w1->name, plen);
        std::memcpy(fname + plen, ".attn_qkv_gate.fused", 21);
    }
    int rc = -1;
    if (c && !c->npu_failed && c->npu_mm_fn && name_ok) {
        rc = c->npu_mm_fn(fname, K, O, T, (const float *) x->data, (float *) dst->data, ith, nth, c->npu_mm_ud);
    }
    if (rc != 0) {
        if (ith != 0) return;
        if (c) c->npu_failed = true;
        // Fault-latched CPU fallback into temporary buffers, then interleave into dst [O1+O2, T].
        std::vector<float> y1((size_t) (T * O1)), y2((size_t) (T * O2));
        auto run_cpu = [&](const ggml_tensor * w, float * out, int64_t ow) {
            ggml_tensor tmp = *dst;
            tmp.ne[0] = ow;
            tmp.nb[1] = (size_t) ow * sizeof(float);
            tmp.data = out;
            tmp.src[0] = const_cast<ggml_tensor *>(w);
            tmp.src[1] = const_cast<ggml_tensor *>(x);
            if (fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type)) {
                repack_mm_op(&tmp, 0, 1, nullptr);
            } else {
                mm_cols_op(&tmp, 0, 1, nullptr);
            }
        };
        run_cpu(w1, y1.data(), O1);
        run_cpu(w2, y2.data(), O2);
        float * dp = (float *) dst->data;
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(dp + t * O,      y1.data() + t * O1, (size_t) O1 * sizeof(float));
            std::memcpy(dp + t * O + O1, y2.data() + t * O2, (size_t) O2 * sizeof(float));
        }
    }
}

#if defined(__ARM_NEON)
// ---- Fast NEON ops for Qwen4 prefill + decode (Gated DeltaNet, RMSNorm, L2Norm, Sigmoid) ----

// Fused RMSNorm * W (src[1] optional) across contiguous or strided 4D F32 tensors.
// dst: F32 contiguous [ne0, ne1, ne2, ne3]; src[0] = x; src[1] = w [ne0] (optional).
static void fg_rms_norm_mul_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t r0 = nrows * ith / nth;
    const int64_t r1 = nrows * (ith + 1) / nth;
    const bool x_contig = ggml_is_contiguous(x);
    const bool w_1d = !w || (w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1);
    const bool w_2d = w && !w_1d && (w->ne[2] == 1 && w->ne[3] == 1 && w->ne[1] == ne1);
    const float * wp_base = w ? (const float *) w->data : nullptr;
    const double inv_ne0 = 1.0 / (double) ne0;
    auto scale_row = [&](const float * xp, const float * wp, float * yp) {
        const double mean = fg_neon_sum_sq_f64(xp, ne0) * inv_ne0;
        const float scale = 1.0f / sqrtf((float) mean + EPS);
        const float32x4_t vs = vdupq_n_f32(scale);
        int64_t i = 0;
        if (wp) {
            for (; i + 16 <= ne0; i += 16) {
                vst1q_f32(yp + i + 0,  vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 0),  vs), vld1q_f32(wp + i + 0)));
                vst1q_f32(yp + i + 4,  vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 4),  vs), vld1q_f32(wp + i + 4)));
                vst1q_f32(yp + i + 8,  vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 8),  vs), vld1q_f32(wp + i + 8)));
                vst1q_f32(yp + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 12), vs), vld1q_f32(wp + i + 12)));
            }
            for (; i + 4 <= ne0; i += 4) {
                vst1q_f32(yp + i, vmulq_f32(vmulq_f32(vld1q_f32(xp + i), vs), vld1q_f32(wp + i)));
            }
            for (; i < ne0; ++i) yp[i] = (xp[i] * scale) * wp[i];
        } else {
            for (; i + 16 <= ne0; i += 16) {
                vst1q_f32(yp + i + 0,  vmulq_f32(vld1q_f32(xp + i + 0),  vs));
                vst1q_f32(yp + i + 4,  vmulq_f32(vld1q_f32(xp + i + 4),  vs));
                vst1q_f32(yp + i + 8,  vmulq_f32(vld1q_f32(xp + i + 8),  vs));
                vst1q_f32(yp + i + 12, vmulq_f32(vld1q_f32(xp + i + 12), vs));
            }
            for (; i + 4 <= ne0; i += 4) {
                vst1q_f32(yp + i, vmulq_f32(vld1q_f32(xp + i), vs));
            }
            for (; i < ne0; ++i) yp[i] = xp[i] * scale;
        }
    };
    if (x_contig && w_1d) {
        const float * x_base = (const float *) x->data;
        float * y_base = (float *) dst->data;
        for (int64_t r = r0; r < r1; ++r) {
            scale_row(x_base + r * ne0, wp_base, y_base + r * ne0);
        }
        return;
    }
    if (x_contig && w_2d) {
        const float * x_base = (const float *) x->data;
        float * y_base = (float *) dst->data;
        const size_t w_nb1 = w->nb[1];
        int64_t i1 = r0 % ne1;
        for (int64_t r = r0; r < r1; ++r) {
            const float * wp = (const float *) ((const char *) w->data + (size_t) i1 * w_nb1);
            scale_row(x_base + r * ne0, wp, y_base + r * ne0);
            if (++i1 == ne1) i1 = 0;
        }
        return;
    }
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1;
        const int64_t t  = r / ne1;
        const int64_t i2 = t % ne2;
        const int64_t i3 = t / ne2;
        const float * xp = x_contig ? ((const float *) x->data + r * ne0)
            : (const float *) ((const char *) x->data + (size_t) i1 * x->nb[1] + (size_t) i2 * x->nb[2] + (size_t) i3 * x->nb[3]);
        const float * wp = w_1d ? wp_base
            : (const float *) ((const char *) w->data + (size_t) (i1 % w->ne[1]) * w->nb[1]
                               + (size_t) (i2 % w->ne[2]) * w->nb[2] + (size_t) (i3 % w->ne[3]) * w->nb[3]);
        scale_row(xp, wp, (float *) dst->data + r * ne0);
    }
}

struct fg_block_q8_0 {
    ggml_fp16_t d;
    int8_t qs[32];
};
static_assert(sizeof(fg_block_q8_0) == 34, "fg_block_q8_0 size mismatch");

struct fg_block_q8_0x4 {
    ggml_fp16_t d[4];
    int8_t qs[128];
};
static_assert(sizeof(fg_block_q8_0x4) == 136, "fg_block_q8_0x4 size mismatch");

static inline int32x4_t fg_neon_dot_s8x16(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    const int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    const int32x4_t s0 = vpaddlq_s16(p0);
    const int32x4_t s1 = vpaddlq_s16(p1);
    return vaddq_s32(acc, vpaddq_s32(s0, s1));
#endif
}

static inline float32x4_t fg_neon_load_f16x4(const ggml_fp16_t * p) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return vcvt_f32_f16(vld1_f16((const __fp16 *) p));
#else
    float tmp[4] = {
        ggml_fp16_to_fp32(p[0]), ggml_fp16_to_fp32(p[1]),
        ggml_fp16_to_fp32(p[2]), ggml_fp16_to_fp32(p[3]),
    };
    return vld1q_f32(tmp);
#endif
}

static inline float fg_neon_round_f16(float v) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return (float) ((__fp16) v);
#else
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
#endif
}

static inline bool fg_hc_norm_inject_supported(
    const ggml_tensor * x, const ggml_tensor * w_norm, const ggml_tensor * w_inject) {
    if (!x || !w_norm || !w_inject) return false;
    const int64_t E = x->ne[0];
    const int64_t hc_dim = HC * E;
    if (x->type != GGML_TYPE_F32 || x->ne[1] != HC || x->ne[3] != 1 || E <= 0 || (E % 32) != 0) return false;
    if (w_norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_norm) ||
        w_norm->ne[0] != E || w_norm->ne[1] != HC || w_norm->ne[2] != 1 || w_norm->ne[3] != 1) return false;
    if (w_inject->ne[0] != hc_dim || w_inject->ne[1] != HC || w_inject->ne[2] != 1 || w_inject->ne[3] != 1) return false;
    if (!ggml_is_contiguous(w_inject)) return false;
    switch (w_inject->type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        default:
            return false;
    }
}

// Fused NEON hc_norm + hc_inject (+ scale 1/HC) for prefill (single-batch and DualPipe):
// eliminates 80 repack_pack_q80 + 80 hc_inject_mm + 80 ggml_scale nodes and ~2.56 GiB DRAM re-reads per 1K tokens.
// src[0] = x [E, HC, nt] F32; src[1] = w_norm [E, HC] F32 contiguous; src[2] = w_inject [HC*E, HC].
// dst    = flat 1D F32 [(HC*E + HC) * nt] so zero-copy 2D views of xn [HC*E, nt] and inject [HC, nt] are both contiguous.
static void fg_hc_norm_inject_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x  = dst->src[0];
    const ggml_tensor * wn = dst->src[1];
    const ggml_tensor * wi = dst->src[2];
    const int64_t E = x->ne[0];
    const int64_t hc_dim = HC * E;
    const int64_t nt = x->ne[2];
    const int64_t t0 = nt * ith / nth;
    const int64_t t1 = nt * (ith + 1) / nth;
    if (t0 >= t1) return;

    const bool x_contig = ggml_is_contiguous(x);
    const float * x_base = (const float *) x->data;
    const float * wn_base = (const float *) wn->data;
    float * xn_base = (float *) dst->data;
    float * inj_base = xn_base + (size_t) hc_dim * (size_t) nt;
    const double inv_E = 1.0 / (double) E;
    const float32x4_t v_inv_hc = vdupq_n_f32(1.0f / (float) HC);
    const int64_t nb_stream = E / 32;
    const int64_t nb_total = hc_dim / 32;

    auto x_ptr = [&](int64_t t, int64_t h) -> const float * {
        if (x_contig) return x_base + ((size_t) t * HC + (size_t) h) * (size_t) E;
        return (const float *) ((const char *) x->data + (size_t) h * x->nb[1] + (size_t) t * x->nb[2]);
    };

    if (wi->type == GGML_TYPE_Q8_0) {
        const bool repacked = fg_is_repacked(wi);
        const fg_block_q8_0x4 * w_rp = repacked ? (const fg_block_q8_0x4 *) wi->data : nullptr;
        const fg_block_q8_0 * w_r0 = repacked ? nullptr : (const fg_block_q8_0 *) wi->data;
        const fg_block_q8_0 * w_r1 = repacked ? nullptr : w_r0 + nb_total;
        const fg_block_q8_0 * w_r2 = repacked ? nullptr : w_r0 + 2 * nb_total;
        const fg_block_q8_0 * w_r3 = repacked ? nullptr : w_r0 + 3 * nb_total;

        for (int64_t t = t0; t < t1; ++t) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            float * yn_t = xn_base + (size_t) t * (size_t) hc_dim;
            for (int64_t h = 0; h < HC; ++h) {
                const float * xp = x_ptr(t, h);
                const float * wp = wn_base + (size_t) h * (size_t) E;
                float * yp = yn_t + (size_t) h * (size_t) E;
                const double mean = fg_neon_sum_sq_f64(xp, E) * inv_E;
                const float scale = 1.0f / sqrtf((float) mean + EPS);
                const float32x4_t vs = vdupq_n_f32(scale);
                const int64_t blk_off = h * nb_stream;
                for (int64_t bi = 0; bi < nb_stream; ++bi) {
                    const int64_t i = bi * 32;
                    const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  0), vs), vld1q_f32(wp + i +  0));
                    const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  4), vs), vld1q_f32(wp + i +  4));
                    const float32x4_t y2 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  8), vs), vld1q_f32(wp + i +  8));
                    const float32x4_t y3 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 12), vs), vld1q_f32(wp + i + 12));
                    const float32x4_t y4 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 16), vs), vld1q_f32(wp + i + 16));
                    const float32x4_t y5 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 20), vs), vld1q_f32(wp + i + 20));
                    const float32x4_t y6 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 24), vs), vld1q_f32(wp + i + 24));
                    const float32x4_t y7 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 28), vs), vld1q_f32(wp + i + 28));
                    vst1q_f32(yp + i +  0, y0); vst1q_f32(yp + i +  4, y1);
                    vst1q_f32(yp + i +  8, y2); vst1q_f32(yp + i + 12, y3);
                    vst1q_f32(yp + i + 16, y4); vst1q_f32(yp + i + 20, y5);
                    vst1q_f32(yp + i + 24, y6); vst1q_f32(yp + i + 28, y7);

                    const float32x4_t m0 = vmaxq_f32(vabsq_f32(y0), vabsq_f32(y1));
                    const float32x4_t m1 = vmaxq_f32(vabsq_f32(y2), vabsq_f32(y3));
                    const float32x4_t m2 = vmaxq_f32(vabsq_f32(y4), vabsq_f32(y5));
                    const float32x4_t m3 = vmaxq_f32(vabsq_f32(y6), vabsq_f32(y7));
                    const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
                    const float d_raw = amax / 127.0f;
                    const float id = (d_raw != 0.0f) ? (1.0f / d_raw) : 0.0f;
                    const float dx = fg_neon_round_f16(d_raw);
                    const float32x4_t vid = vdupq_n_f32(id);
                    const int8x16_t qx0 = vcombine_s8(
                        vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y0, vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y1, vid))))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y2, vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y3, vid))))));
                    const int8x16_t qx1 = vcombine_s8(
                        vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y4, vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y5, vid))))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y6, vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y7, vid))))));

                    const int64_t b = blk_off + bi;
                    if (repacked) {
                        const fg_block_q8_0x4 & wb = w_rp[b];
                        const float32x4_t wd = fg_neon_load_f16x4(wb.d);
                        const int8x16_t xk0 = vcombine_s8(vget_low_s8(qx0),  vget_low_s8(qx0));
                        const int8x16_t xk1 = vcombine_s8(vget_high_s8(qx0), vget_high_s8(qx0));
                        const int8x16_t xk2 = vcombine_s8(vget_low_s8(qx1),  vget_low_s8(qx1));
                        const int8x16_t xk3 = vcombine_s8(vget_high_s8(qx1), vget_high_s8(qx1));
                        int32x4_t s01 = vdupq_n_s32(0);
                        int32x4_t s23 = vdupq_n_s32(0);
                        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +   0), xk0);
                        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs +  16), xk0);
                        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +  32), xk1);
                        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs +  48), xk1);
                        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +  64), xk2);
                        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs +  80), xk2);
                        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +  96), xk3);
                        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs + 112), xk3);
                        const int32x4_t isum = vpaddq_s32(s01, s23);
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(isum), vmulq_f32(vdupq_n_f32(dx), wd));
                    } else {
                        const fg_block_q8_0 & b0 = w_r0[b];
                        const fg_block_q8_0 & b1 = w_r1[b];
                        const fg_block_q8_0 & b2 = w_r2[b];
                        const fg_block_q8_0 & b3 = w_r3[b];
                        const int32x4_t z = vdupq_n_s32(0);
                        const int32x4_t s0 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b0.qs), qx0), vld1q_s8(b0.qs + 16), qx1);
                        const int32x4_t s1 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b1.qs), qx0), vld1q_s8(b1.qs + 16), qx1);
                        const int32x4_t s2 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b2.qs), qx0), vld1q_s8(b2.qs + 16), qx1);
                        const int32x4_t s3 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b3.qs), qx0), vld1q_s8(b3.qs + 16), qx1);
                        const int32x4_t isum = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                        ggml_fp16_t ds[4];
                        std::memcpy(&ds[0], &b0.d, sizeof(ggml_fp16_t));
                        std::memcpy(&ds[1], &b1.d, sizeof(ggml_fp16_t));
                        std::memcpy(&ds[2], &b2.d, sizeof(ggml_fp16_t));
                        std::memcpy(&ds[3], &b3.d, sizeof(ggml_fp16_t));
                        const float32x4_t wd = fg_neon_load_f16x4(ds);
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(isum), vmulq_f32(vdupq_n_f32(dx), wd));
                    }
                }
            }
            vst1q_f32(inj_base + (size_t) t * HC, vmulq_f32(acc, v_inv_hc));
        }
        return;
    }

    if (wi->type == GGML_TYPE_F32) {
        const float * r0 = (const float *) wi->data;
        const float * r1 = r0 + hc_dim;
        const float * r2 = r0 + 2 * hc_dim;
        const float * r3 = r0 + 3 * hc_dim;
        for (int64_t t = t0; t < t1; ++t) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            float * yn_t = xn_base + (size_t) t * (size_t) hc_dim;
            for (int64_t h = 0; h < HC; ++h) {
                const float * xp = x_ptr(t, h);
                const float * wp = wn_base + (size_t) h * (size_t) E;
                float * yp = yn_t + (size_t) h * (size_t) E;
                const double mean = fg_neon_sum_sq_f64(xp, E) * inv_E;
                const float scale = 1.0f / sqrtf((float) mean + EPS);
                const float32x4_t vs = vdupq_n_f32(scale);
                const int64_t col_off = h * E;
                for (int64_t i = 0; i < E; i += 16) {
                    const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  0), vs), vld1q_f32(wp + i +  0));
                    const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  4), vs), vld1q_f32(wp + i +  4));
                    const float32x4_t y2 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  8), vs), vld1q_f32(wp + i +  8));
                    const float32x4_t y3 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 12), vs), vld1q_f32(wp + i + 12));
                    vst1q_f32(yp + i +  0, y0); vst1q_f32(yp + i +  4, y1);
                    vst1q_f32(yp + i +  8, y2); vst1q_f32(yp + i + 12, y3);
                    const int64_t c = col_off + i;
                    a0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(a0, y0, vld1q_f32(r0 + c + 0)), y1, vld1q_f32(r0 + c + 4)), y2, vld1q_f32(r0 + c + 8)), y3, vld1q_f32(r0 + c + 12));
                    a1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(a1, y0, vld1q_f32(r1 + c + 0)), y1, vld1q_f32(r1 + c + 4)), y2, vld1q_f32(r1 + c + 8)), y3, vld1q_f32(r1 + c + 12));
                    a2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(a2, y0, vld1q_f32(r2 + c + 0)), y1, vld1q_f32(r2 + c + 4)), y2, vld1q_f32(r2 + c + 8)), y3, vld1q_f32(r2 + c + 12));
                    a3 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(a3, y0, vld1q_f32(r3 + c + 0)), y1, vld1q_f32(r3 + c + 4)), y2, vld1q_f32(r3 + c + 8)), y3, vld1q_f32(r3 + c + 12));
                }
            }
            const float32x4_t sum = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
            vst1q_f32(inj_base + (size_t) t * HC, vmulq_f32(sum, v_inv_hc));
        }
        return;
    }

    if (wi->type == GGML_TYPE_F16) {
        const ggml_fp16_t * r0 = (const ggml_fp16_t *) wi->data;
        const ggml_fp16_t * r1 = r0 + hc_dim;
        const ggml_fp16_t * r2 = r0 + 2 * hc_dim;
        const ggml_fp16_t * r3 = r0 + 3 * hc_dim;
        for (int64_t t = t0; t < t1; ++t) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            float * yn_t = xn_base + (size_t) t * (size_t) hc_dim;
            for (int64_t h = 0; h < HC; ++h) {
                const float * xp = x_ptr(t, h);
                const float * wp = wn_base + (size_t) h * (size_t) E;
                float * yp = yn_t + (size_t) h * (size_t) E;
                const double mean = fg_neon_sum_sq_f64(xp, E) * inv_E;
                const float scale = 1.0f / sqrtf((float) mean + EPS);
                const float32x4_t vs = vdupq_n_f32(scale);
                const int64_t col_off = h * E;
                for (int64_t i = 0; i < E; i += 8) {
                    const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 0), vs), vld1q_f32(wp + i + 0));
                    const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 4), vs), vld1q_f32(wp + i + 4));
                    vst1q_f32(yp + i + 0, y0); vst1q_f32(yp + i + 4, y1);
                    const int64_t c = col_off + i;
                    a0 = vfmaq_f32(vfmaq_f32(a0, y0, fg_neon_load_f16x4(r0 + c + 0)), y1, fg_neon_load_f16x4(r0 + c + 4));
                    a1 = vfmaq_f32(vfmaq_f32(a1, y0, fg_neon_load_f16x4(r1 + c + 0)), y1, fg_neon_load_f16x4(r1 + c + 4));
                    a2 = vfmaq_f32(vfmaq_f32(a2, y0, fg_neon_load_f16x4(r2 + c + 0)), y1, fg_neon_load_f16x4(r2 + c + 4));
                    a3 = vfmaq_f32(vfmaq_f32(a3, y0, fg_neon_load_f16x4(r3 + c + 0)), y1, fg_neon_load_f16x4(r3 + c + 4));
                }
            }
            const float32x4_t sum = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
            vst1q_f32(inj_base + (size_t) t * HC, vmulq_f32(sum, v_inv_hc));
        }
        return;
    }

    if (wi->type == GGML_TYPE_BF16) {
        const uint16_t * r0 = (const uint16_t *) wi->data;
        const uint16_t * r1 = r0 + hc_dim;
        const uint16_t * r2 = r0 + 2 * hc_dim;
        const uint16_t * r3 = r0 + 3 * hc_dim;
        auto load_bf16x4 = [](const uint16_t * p) -> float32x4_t {
            return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
        };
        for (int64_t t = t0; t < t1; ++t) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            float * yn_t = xn_base + (size_t) t * (size_t) hc_dim;
            for (int64_t h = 0; h < HC; ++h) {
                const float * xp = x_ptr(t, h);
                const float * wp = wn_base + (size_t) h * (size_t) E;
                float * yp = yn_t + (size_t) h * (size_t) E;
                const double mean = fg_neon_sum_sq_f64(xp, E) * inv_E;
                const float scale = 1.0f / sqrtf((float) mean + EPS);
                const float32x4_t vs = vdupq_n_f32(scale);
                const int64_t col_off = h * E;
                for (int64_t i = 0; i < E; i += 8) {
                    const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 0), vs), vld1q_f32(wp + i + 0));
                    const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 4), vs), vld1q_f32(wp + i + 4));
                    vst1q_f32(yp + i + 0, y0); vst1q_f32(yp + i + 4, y1);
                    const int64_t c = col_off + i;
                    a0 = vfmaq_f32(vfmaq_f32(a0, y0, load_bf16x4(r0 + c + 0)), y1, load_bf16x4(r0 + c + 4));
                    a1 = vfmaq_f32(vfmaq_f32(a1, y0, load_bf16x4(r1 + c + 0)), y1, load_bf16x4(r1 + c + 4));
                    a2 = vfmaq_f32(vfmaq_f32(a2, y0, load_bf16x4(r2 + c + 0)), y1, load_bf16x4(r2 + c + 4));
                    a3 = vfmaq_f32(vfmaq_f32(a3, y0, load_bf16x4(r3 + c + 0)), y1, load_bf16x4(r3 + c + 4));
                }
            }
            const float32x4_t sum = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
            vst1q_f32(inj_base + (size_t) t * HC, vmulq_f32(sum, v_inv_hc));
        }
        return;
    }
}

// Per-stream helper shared by fg_hc_post_norm_inject_op & fg_hc_post_ffn_norm_inject_op:
// given L1-hot `ybuf[0..E]` for stream `h`, computes RMSNorm * w_norm -> `yn_h` and accumulates
// into `acc` (Q8_0) or `a0..a3` (F32/F16/BF16) with bitwise-identical arithmetic to fg_hc_norm_inject_op.
static inline void fg_hc_norm_inject_stream_q80(
    const float * xp, const float * wp, float * yp, int64_t E, int64_t blk_off,
    bool repacked, const fg_block_q8_0x4 * w_rp,
    const fg_block_q8_0 * w_r0, const fg_block_q8_0 * w_r1,
    const fg_block_q8_0 * w_r2, const fg_block_q8_0 * w_r3,
    float32x4_t & acc) {
    const double mean = fg_neon_sum_sq_f64(xp, E) / (double) E;
    const float scale = 1.0f / sqrtf((float) mean + EPS);
    const float32x4_t vs = vdupq_n_f32(scale);
    const int64_t nb_stream = E / 32;
    for (int64_t bi = 0; bi < nb_stream; ++bi) {
        const int64_t i = bi * 32;
        const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  0), vs), vld1q_f32(wp + i +  0));
        const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  4), vs), vld1q_f32(wp + i +  4));
        const float32x4_t y2 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  8), vs), vld1q_f32(wp + i +  8));
        const float32x4_t y3 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 12), vs), vld1q_f32(wp + i + 12));
        const float32x4_t y4 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 16), vs), vld1q_f32(wp + i + 16));
        const float32x4_t y5 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 20), vs), vld1q_f32(wp + i + 20));
        const float32x4_t y6 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 24), vs), vld1q_f32(wp + i + 24));
        const float32x4_t y7 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 28), vs), vld1q_f32(wp + i + 28));
        vst1q_f32(yp + i +  0, y0); vst1q_f32(yp + i +  4, y1);
        vst1q_f32(yp + i +  8, y2); vst1q_f32(yp + i + 12, y3);
        vst1q_f32(yp + i + 16, y4); vst1q_f32(yp + i + 20, y5);
        vst1q_f32(yp + i + 24, y6); vst1q_f32(yp + i + 28, y7);
        const float32x4_t m0 = vmaxq_f32(vabsq_f32(y0), vabsq_f32(y1));
        const float32x4_t m1 = vmaxq_f32(vabsq_f32(y2), vabsq_f32(y3));
        const float32x4_t m2 = vmaxq_f32(vabsq_f32(y4), vabsq_f32(y5));
        const float32x4_t m3 = vmaxq_f32(vabsq_f32(y6), vabsq_f32(y7));
        const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        const float d_raw = amax / 127.0f;
        const float id = (d_raw != 0.0f) ? (1.0f / d_raw) : 0.0f;
        const float dx = fg_neon_round_f16(d_raw);
        const float32x4_t vid = vdupq_n_f32(id);
        const int8x16_t qx0 = vcombine_s8(
            vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y0, vid))),
                                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y1, vid))))),
            vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y2, vid))),
                                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y3, vid))))));
        const int8x16_t qx1 = vcombine_s8(
            vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y4, vid))),
                                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y5, vid))))),
            vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y6, vid))),
                                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y7, vid))))));
        const int64_t b = blk_off + bi;
        if (repacked) {
            const fg_block_q8_0x4 & wb = w_rp[b];
            const float32x4_t wd = fg_neon_load_f16x4(wb.d);
            const int8x16_t xk0 = vcombine_s8(vget_low_s8(qx0),  vget_low_s8(qx0));
            const int8x16_t xk1 = vcombine_s8(vget_high_s8(qx0), vget_high_s8(qx0));
            const int8x16_t xk2 = vcombine_s8(vget_low_s8(qx1),  vget_low_s8(qx1));
            const int8x16_t xk3 = vcombine_s8(vget_high_s8(qx1), vget_high_s8(qx1));
            int32x4_t s01 = vdupq_n_s32(0);
            int32x4_t s23 = vdupq_n_s32(0);
            s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +   0), xk0);
            s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs +  16), xk0);
            s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +  32), xk1);
            s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs +  48), xk1);
            s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +  64), xk2);
            s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs +  80), xk2);
            s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +  96), xk3);
            s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs + 112), xk3);
            const int32x4_t isum = vpaddq_s32(s01, s23);
            acc = vfmaq_f32(acc, vcvtq_f32_s32(isum), vmulq_f32(vdupq_n_f32(dx), wd));
        } else {
            const fg_block_q8_0 & b0 = w_r0[b];
            const fg_block_q8_0 & b1 = w_r1[b];
            const fg_block_q8_0 & b2 = w_r2[b];
            const fg_block_q8_0 & b3 = w_r3[b];
            const int32x4_t z = vdupq_n_s32(0);
            const int32x4_t s0 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b0.qs), qx0), vld1q_s8(b0.qs + 16), qx1);
            const int32x4_t s1 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b1.qs), qx0), vld1q_s8(b1.qs + 16), qx1);
            const int32x4_t s2 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b2.qs), qx0), vld1q_s8(b2.qs + 16), qx1);
            const int32x4_t s3 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b3.qs), qx0), vld1q_s8(b3.qs + 16), qx1);
            const int32x4_t isum = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            ggml_fp16_t ds[4];
            std::memcpy(&ds[0], &b0.d, sizeof(ggml_fp16_t));
            std::memcpy(&ds[1], &b1.d, sizeof(ggml_fp16_t));
            std::memcpy(&ds[2], &b2.d, sizeof(ggml_fp16_t));
            std::memcpy(&ds[3], &b3.d, sizeof(ggml_fp16_t));
            const float32x4_t wd = fg_neon_load_f16x4(ds);
            acc = vfmaq_f32(acc, vcvtq_f32_s32(isum), vmulq_f32(vdupq_n_f32(dx), wd));
        }
    }
}

static inline void fg_hc_norm_inject_from_res_tok(
    const float * res_tok, const float * wn_base, const ggml_tensor * wi,
    int64_t E, float * yn_t, float * inj_t) {
    const int64_t hc_dim = HC * E;
    const double inv_E = 1.0 / (double) E;
    const float32x4_t v_inv_hc = vdupq_n_f32(1.0f / (float) HC);
    if (wi->type == GGML_TYPE_Q8_0) {
        const int64_t nb_stream = E / 32;
        const int64_t nb_total = hc_dim / 32;
        const bool repacked = fg_is_repacked(wi);
        const fg_block_q8_0x4 * w_rp = repacked ? (const fg_block_q8_0x4 *) wi->data : nullptr;
        const fg_block_q8_0 * w_r0 = repacked ? nullptr : (const fg_block_q8_0 *) wi->data;
        const fg_block_q8_0 * w_r1 = repacked ? nullptr : w_r0 + nb_total;
        const fg_block_q8_0 * w_r2 = repacked ? nullptr : w_r0 + 2 * nb_total;
        const fg_block_q8_0 * w_r3 = repacked ? nullptr : w_r0 + 3 * nb_total;
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int64_t h = 0; h < HC; ++h) {
            fg_hc_norm_inject_stream_q80(
                res_tok + (size_t) h * (size_t) E, wn_base + (size_t) h * (size_t) E,
                yn_t + (size_t) h * (size_t) E, E, h * nb_stream,
                repacked, w_rp, w_r0, w_r1, w_r2, w_r3, acc);
        }
        vst1q_f32(inj_t, vmulq_f32(acc, v_inv_hc));
    } else if (wi->type == GGML_TYPE_F32) {
        const float * r0 = (const float *) wi->data;
        const float * r1 = r0 + hc_dim;
        const float * r2 = r0 + 2 * hc_dim;
        const float * r3 = r0 + 3 * hc_dim;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int64_t h = 0; h < HC; ++h) {
            const float * xp = res_tok + (size_t) h * (size_t) E;
            const float * wp = wn_base + (size_t) h * (size_t) E;
            float * yp = yn_t + (size_t) h * (size_t) E;
            const float32x4_t vs = vdupq_n_f32(1.0f / sqrtf((float) (fg_neon_sum_sq_f64(xp, E) * inv_E) + EPS));
            const int64_t col_off = h * E;
            for (int64_t i = 0; i < E; i += 16) {
                const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  0), vs), vld1q_f32(wp + i +  0));
                const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  4), vs), vld1q_f32(wp + i +  4));
                const float32x4_t y2 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i +  8), vs), vld1q_f32(wp + i +  8));
                const float32x4_t y3 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 12), vs), vld1q_f32(wp + i + 12));
                vst1q_f32(yp + i +  0, y0); vst1q_f32(yp + i +  4, y1);
                vst1q_f32(yp + i +  8, y2); vst1q_f32(yp + i + 12, y3);
                const int64_t c = col_off + i;
                a0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(a0, y0, vld1q_f32(r0 + c + 0)), y1, vld1q_f32(r0 + c + 4)), y2, vld1q_f32(r0 + c + 8)), y3, vld1q_f32(r0 + c + 12));
                a1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(a1, y0, vld1q_f32(r1 + c + 0)), y1, vld1q_f32(r1 + c + 4)), y2, vld1q_f32(r1 + c + 8)), y3, vld1q_f32(r1 + c + 12));
                a2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(a2, y0, vld1q_f32(r2 + c + 0)), y1, vld1q_f32(r2 + c + 4)), y2, vld1q_f32(r2 + c + 8)), y3, vld1q_f32(r2 + c + 12));
                a3 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(a3, y0, vld1q_f32(r3 + c + 0)), y1, vld1q_f32(r3 + c + 4)), y2, vld1q_f32(r3 + c + 8)), y3, vld1q_f32(r3 + c + 12));
            }
        }
        vst1q_f32(inj_t, vmulq_f32(vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)), v_inv_hc));
    } else if (wi->type == GGML_TYPE_F16) {
        const ggml_fp16_t * r0 = (const ggml_fp16_t *) wi->data;
        const ggml_fp16_t * r1 = r0 + hc_dim;
        const ggml_fp16_t * r2 = r0 + 2 * hc_dim;
        const ggml_fp16_t * r3 = r0 + 3 * hc_dim;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int64_t h = 0; h < HC; ++h) {
            const float * xp = res_tok + (size_t) h * (size_t) E;
            const float * wp = wn_base + (size_t) h * (size_t) E;
            float * yp = yn_t + (size_t) h * (size_t) E;
            const float32x4_t vs = vdupq_n_f32(1.0f / sqrtf((float) (fg_neon_sum_sq_f64(xp, E) * inv_E) + EPS));
            const int64_t col_off = h * E;
            for (int64_t i = 0; i < E; i += 8) {
                const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 0), vs), vld1q_f32(wp + i + 0));
                const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 4), vs), vld1q_f32(wp + i + 4));
                vst1q_f32(yp + i + 0, y0); vst1q_f32(yp + i + 4, y1);
                const int64_t c = col_off + i;
                a0 = vfmaq_f32(vfmaq_f32(a0, y0, fg_neon_load_f16x4(r0 + c + 0)), y1, fg_neon_load_f16x4(r0 + c + 4));
                a1 = vfmaq_f32(vfmaq_f32(a1, y0, fg_neon_load_f16x4(r1 + c + 0)), y1, fg_neon_load_f16x4(r1 + c + 4));
                a2 = vfmaq_f32(vfmaq_f32(a2, y0, fg_neon_load_f16x4(r2 + c + 0)), y1, fg_neon_load_f16x4(r2 + c + 4));
                a3 = vfmaq_f32(vfmaq_f32(a3, y0, fg_neon_load_f16x4(r3 + c + 0)), y1, fg_neon_load_f16x4(r3 + c + 4));
            }
        }
        vst1q_f32(inj_t, vmulq_f32(vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)), v_inv_hc));
    } else if (wi->type == GGML_TYPE_BF16) {
        const uint16_t * r0 = (const uint16_t *) wi->data;
        const uint16_t * r1 = r0 + hc_dim;
        const uint16_t * r2 = r0 + 2 * hc_dim;
        const uint16_t * r3 = r0 + 3 * hc_dim;
        auto load_bf16x4 = [](const uint16_t * p) -> float32x4_t {
            return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
        };
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int64_t h = 0; h < HC; ++h) {
            const float * xp = res_tok + (size_t) h * (size_t) E;
            const float * wp = wn_base + (size_t) h * (size_t) E;
            float * yp = yn_t + (size_t) h * (size_t) E;
            const float32x4_t vs = vdupq_n_f32(1.0f / sqrtf((float) (fg_neon_sum_sq_f64(xp, E) * inv_E) + EPS));
            const int64_t col_off = h * E;
            for (int64_t i = 0; i < E; i += 8) {
                const float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 0), vs), vld1q_f32(wp + i + 0));
                const float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(xp + i + 4), vs), vld1q_f32(wp + i + 4));
                vst1q_f32(yp + i + 0, y0); vst1q_f32(yp + i + 4, y1);
                const int64_t c = col_off + i;
                a0 = vfmaq_f32(vfmaq_f32(a0, y0, load_bf16x4(r0 + c + 0)), y1, load_bf16x4(r0 + c + 4));
                a1 = vfmaq_f32(vfmaq_f32(a1, y0, load_bf16x4(r1 + c + 0)), y1, load_bf16x4(r1 + c + 4));
                a2 = vfmaq_f32(vfmaq_f32(a2, y0, load_bf16x4(r2 + c + 0)), y1, load_bf16x4(r2 + c + 4));
                a3 = vfmaq_f32(vfmaq_f32(a3, y0, load_bf16x4(r3 + c + 0)), y1, load_bf16x4(r3 + c + 4));
            }
        }
        vst1q_f32(inj_t, vmulq_f32(vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)), v_inv_hc));
    }
}

// Megafusion 4.4a: Fused fg_hc_post_op + next fg_hc_norm_inject_op in ONE L1-hot streaming NEON pass!
// Eliminates writing new_res to DRAM and immediately re-reading it (~18+ GiB DRAM saved in DualPipe).
// src = {res [E, HC, nt], blk [E, nt], inj [HC, nt], next_w_norm [E, HC], next_w_inject [HC*E, HC]}.
// dst = flat 1D F32 [(2*HC*E + HC) * nt]: [0..HC*E*nt) = new_res, [HC*E*nt..2*HC*E*nt) = next_xn, tail = next_inj.
static void fg_hc_post_norm_inject_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * res = dst->src[0];
    const ggml_tensor * blk = dst->src[1];
    const ggml_tensor * inj = dst->src[2];
    const ggml_tensor * wn  = dst->src[3];
    const ggml_tensor * wi  = dst->src[4];
    const int64_t E = res->ne[0];
    const int64_t hc_dim = HC * E;
    const int64_t nt = res->ne[2];
    const int64_t t0 = nt * ith / nth;
    const int64_t t1 = nt * (ith + 1) / nth;
    if (t0 >= t1) return;

    float * new_res_base = (float *) dst->data;
    float * next_xn_base = new_res_base + (size_t) hc_dim * (size_t) nt;
    float * next_inj_base = next_xn_base + (size_t) hc_dim * (size_t) nt;
    const float * wn_base = (const float *) wn->data;

    for (int64_t t = t0; t < t1; ++t) {
        const float * bp = (const float *) ((const char *) blk->data + (size_t) t * blk->nb[1]);
        const char * r_tok = (const char *) res->data + (size_t) t * res->nb[2];
        const char * i_tok = (const char *) inj->data + (size_t) t * inj->nb[1];
        float * y_tok = new_res_base + (size_t) t * (size_t) hc_dim;
        for (int64_t s = 0; s < HC; ++s) {
            const float iv = *(const float *) (i_tok + (size_t) s * inj->nb[0]);
            const float32x4_t vw = vdupq_n_f32(2.0f / (1.0f + expf(-iv)));
            const float * rp = (const float *) (r_tok + (size_t) s * res->nb[1]);
            float * yp = y_tok + (size_t) s * (size_t) E;
            for (int64_t i = 0; i < E; i += 4) {
                vst1q_f32(yp + i, vfmaq_f32(vld1q_f32(rp + i), vld1q_f32(bp + i), vw));
            }
        }
        // `y_tok` (32 KiB for E=2048) is hot in L1! Immediately compute next RMSNorm + inject.
        fg_hc_norm_inject_from_res_tok(
            y_tok, wn_base, wi, E,
            next_xn_base + (size_t) t * (size_t) hc_dim,
            next_inj_base + (size_t) t * HC);
    }
}

// Megafusion 4.4b: Fused (moe_out + shexp_dn * sh_gate) + fg_hc_post_op + next fg_hc_norm_inject_op!
// Runs overlapped with HMX #1 (hc_ffn_chain) in DualPipe: zero DRAM round-trip for ffn_out OR new_res!
// src = {res [E, HC, nt], moe [E, nt], shexp_dn [E, nt], sh_gate [1, nt], inj [HC, nt], next_w_norm [E, HC], next_w_inject [HC*E, HC]}.
// dst = flat 1D F32 [(2*HC*E + HC) * nt]: [0..HC*E*nt) = new_res, [HC*E*nt..2*HC*E*nt) = next_xn, tail = next_inj.
static void fg_hc_post_ffn_norm_inject_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * res   = dst->src[0];
    const ggml_tensor * moe   = dst->src[1];
    const ggml_tensor * shexp = dst->src[2];
    const ggml_tensor * sgate = dst->src[3];
    const ggml_tensor * inj   = dst->src[4];
    const ggml_tensor * wn    = dst->src[5];
    const ggml_tensor * wi    = dst->src[6];
    const int64_t E = res->ne[0];
    const int64_t hc_dim = HC * E;
    const int64_t nt = res->ne[2];
    const int64_t t0 = nt * ith / nth;
    const int64_t t1 = nt * (ith + 1) / nth;
    if (t0 >= t1) return;

    float * new_res_base = (float *) dst->data;
    float * next_xn_base = new_res_base + (size_t) hc_dim * (size_t) nt;
    float * next_inj_base = next_xn_base + (size_t) hc_dim * (size_t) nt;
    const float * wn_base = (const float *) wn->data;

    for (int64_t t = t0; t < t1; ++t) {
        const float * mp = (const float *) ((const char *) moe->data + (size_t) t * moe->nb[1]);
        const float * sp = (const float *) ((const char *) shexp->data + (size_t) t * shexp->nb[1]);
        const float sg   = *(const float *) ((const char *) sgate->data + (size_t) t * sgate->nb[1]);
        const float32x4_t vsg = vdupq_n_f32(sg);
        const char * r_tok = (const char *) res->data + (size_t) t * res->nb[2];
        const char * i_tok = (const char *) inj->data + (size_t) t * inj->nb[1];
        float * y_tok = new_res_base + (size_t) t * (size_t) hc_dim;
        const float * rp0 = (const float *) (r_tok + (size_t) 0 * res->nb[1]);
        const float * rp1 = (const float *) (r_tok + (size_t) 1 * res->nb[1]);
        const float * rp2 = (const float *) (r_tok + (size_t) 2 * res->nb[1]);
        const float * rp3 = (const float *) (r_tok + (size_t) 3 * res->nb[1]);
        const float32x4_t vw0 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 0 * inj->nb[0]))));
        const float32x4_t vw1 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 1 * inj->nb[0]))));
        const float32x4_t vw2 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 2 * inj->nb[0]))));
        const float32x4_t vw3 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 3 * inj->nb[0]))));
        float * yp0 = y_tok + (size_t) 0 * (size_t) E;
        float * yp1 = y_tok + (size_t) 1 * (size_t) E;
        float * yp2 = y_tok + (size_t) 2 * (size_t) E;
        float * yp3 = y_tok + (size_t) 3 * (size_t) E;
        for (int64_t i = 0; i < E; i += 4) {
            const float32x4_t bo = vfmaq_f32(vld1q_f32(mp + i), vld1q_f32(sp + i), vsg);
            vst1q_f32(yp0 + i, vfmaq_f32(vld1q_f32(rp0 + i), bo, vw0));
            vst1q_f32(yp1 + i, vfmaq_f32(vld1q_f32(rp1 + i), bo, vw1));
            vst1q_f32(yp2 + i, vfmaq_f32(vld1q_f32(rp2 + i), bo, vw2));
            vst1q_f32(yp3 + i, vfmaq_f32(vld1q_f32(rp3 + i), bo, vw3));
        }
        fg_hc_norm_inject_from_res_tok(
            y_tok, wn_base, wi, E,
            next_xn_base + (size_t) t * (size_t) hc_dim,
            next_inj_base + (size_t) t * HC);
    }
}

// Wave 5A: Direct-to-NpuAct FP16 HMX 32x32 tile packer (bit-identical to oxn::tiles::write_act_tile_rows_checked).
// Converts 8 F32 elements of even row (ea, eb) and odd row (oa, ob) via fcvtn + fcvtn2, checks both exact
// 0x7c00 FP16 NaN/Inf and |x| > 65504.0f overflow guards, and writes interleaved pairs with vst2q_u16.
static inline void fg_neon_f32x8_pair_to_hmx(
    float32x4_t ea, float32x4_t eb,
    float32x4_t oa, float32x4_t ob,
    uint16_t * dst16,
    uint16x8_t & bad_h,
    uint32x4_t & bad_f) {
    const uint32x4_t abs_mask = vdupq_n_u32(0x7fffffffu);
    const uint32x4_t max_fp16 = vdupq_n_u32(0x477fe000u); // 65504.0f
    const uint16x8_t exp_mask = vdupq_n_u16(0x7c00u);
    const uint32x4_t f0 = vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(ea), abs_mask), max_fp16);
    const uint32x4_t f1 = vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(eb), abs_mask), max_fp16);
    const uint32x4_t f2 = vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(oa), abs_mask), max_fp16);
    const uint32x4_t f3 = vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(ob), abs_mask), max_fp16);
    bad_f = vorrq_u32(bad_f, vorrq_u32(vorrq_u32(f0, f1), vorrq_u32(f2, f3)));
    uint16x8_t he, ho;
    __asm__(
        "fcvtn  %0.4h, %2.4s\n"
        "fcvtn2 %0.8h, %3.4s\n"
        "fcvtn  %1.4h, %4.4s\n"
        "fcvtn2 %1.8h, %5.4s\n"
        : "=&w"(he), "=&w"(ho)
        : "w"(ea), "w"(eb), "w"(oa), "w"(ob));
    bad_h = vorrq_u16(bad_h, vceqq_u16(vandq_u16(he, exp_mask), exp_mask));
    bad_h = vorrq_u16(bad_h, vceqq_u16(vandq_u16(ho, exp_mask), exp_mask));
    uint16x8x2_t pair;
    pair.val[0] = he;
    pair.val[1] = ho;
    vst2q_u16(dst16, pair);
}

static inline void fg_hc_inject_q80_blk32(
    const float32x4_t y[8], int64_t b, bool repacked,
    const fg_block_q8_0x4 * w_rp,
    const fg_block_q8_0 * w_r0, const fg_block_q8_0 * w_r1,
    const fg_block_q8_0 * w_r2, const fg_block_q8_0 * w_r3,
    float32x4_t & acc) {
    const float32x4_t m0 = vmaxq_f32(vabsq_f32(y[0]), vabsq_f32(y[1]));
    const float32x4_t m1 = vmaxq_f32(vabsq_f32(y[2]), vabsq_f32(y[3]));
    const float32x4_t m2 = vmaxq_f32(vabsq_f32(y[4]), vabsq_f32(y[5]));
    const float32x4_t m3 = vmaxq_f32(vabsq_f32(y[6]), vabsq_f32(y[7]));
    const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    const float d_raw = amax / 127.0f;
    const float id = (d_raw != 0.0f) ? (1.0f / d_raw) : 0.0f;
    const float dx = fg_neon_round_f16(d_raw);
    const float32x4_t vid = vdupq_n_f32(id);
    const int8x16_t qx0 = vcombine_s8(
        vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[0], vid))),
                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[1], vid))))),
        vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[2], vid))),
                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[3], vid))))));
    const int8x16_t qx1 = vcombine_s8(
        vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[4], vid))),
                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[5], vid))))),
        vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[6], vid))),
                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y[7], vid))))));
    if (repacked) {
        const fg_block_q8_0x4 & wb = w_rp[b];
        const float32x4_t wd = fg_neon_load_f16x4(wb.d);
        const int8x16_t xk0 = vcombine_s8(vget_low_s8(qx0),  vget_low_s8(qx0));
        const int8x16_t xk1 = vcombine_s8(vget_high_s8(qx0), vget_high_s8(qx0));
        const int8x16_t xk2 = vcombine_s8(vget_low_s8(qx1),  vget_low_s8(qx1));
        const int8x16_t xk3 = vcombine_s8(vget_high_s8(qx1), vget_high_s8(qx1));
        int32x4_t s01 = vdupq_n_s32(0);
        int32x4_t s23 = vdupq_n_s32(0);
        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +   0), xk0);
        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs +  16), xk0);
        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +  32), xk1);
        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs +  48), xk1);
        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +  64), xk2);
        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs +  80), xk2);
        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(wb.qs +  96), xk3);
        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(wb.qs + 112), xk3);
        const int32x4_t isum = vpaddq_s32(s01, s23);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(isum), vmulq_f32(vdupq_n_f32(dx), wd));
    } else {
        const fg_block_q8_0 & b0 = w_r0[b];
        const fg_block_q8_0 & b1 = w_r1[b];
        const fg_block_q8_0 & b2 = w_r2[b];
        const fg_block_q8_0 & b3 = w_r3[b];
        const int32x4_t z = vdupq_n_s32(0);
        const int32x4_t s0 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b0.qs), qx0), vld1q_s8(b0.qs + 16), qx1);
        const int32x4_t s1 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b1.qs), qx0), vld1q_s8(b1.qs + 16), qx1);
        const int32x4_t s2 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b2.qs), qx0), vld1q_s8(b2.qs + 16), qx1);
        const int32x4_t s3 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(b3.qs), qx0), vld1q_s8(b3.qs + 16), qx1);
        const int32x4_t isum = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        ggml_fp16_t ds[4];
        std::memcpy(&ds[0], &b0.d, sizeof(ggml_fp16_t));
        std::memcpy(&ds[1], &b1.d, sizeof(ggml_fp16_t));
        std::memcpy(&ds[2], &b2.d, sizeof(ggml_fp16_t));
        std::memcpy(&ds[3], &b3.d, sizeof(ggml_fp16_t));
        const float32x4_t wd = fg_neon_load_f16x4(ds);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(isum), vmulq_f32(vdupq_n_f32(dx), wd));
    }
}

// Pair-aligned Direct-to-NpuAct RMSNorm + inject: computes RMSNorm(res_e/o) * w_norm in registers,
// accumulates next_inj bit-identically to fg_hc_norm_inject_from_res_tok, and writes FP16 HMX 32x32
// tiles directly into `act_u16` (skipping F32 `next_xn` DRAM writes completely).
static inline void fg_hc_norm_inject_pair_direct(
    const float * res_e, const float * res_o, const float * wn_base, const ggml_tensor * wi,
    int64_t E, int64_t t_e, uint16_t * act_u16,
    float * inj_e, float * inj_o,
    uint16x8_t & bad_h, uint32x4_t & bad_f) {
    const int64_t hc_dim = HC * E;
    const int64_t nb_stream = E / 32;
    const int64_t kct = hc_dim / 32;
    const int64_t rt = t_e / 32;
    const int64_t line = (t_e % 32) / 2;
    const double inv_E = 1.0 / (double) E;
    const float32x4_t v_inv_hc = vdupq_n_f32(1.0f / (float) HC);
    const float32x4_t vz = vdupq_n_f32(0.0f);
    const bool has_odd = (res_o != nullptr);

    if (wi->type == GGML_TYPE_Q8_0) {
        const bool repacked = fg_is_repacked(wi);
        const fg_block_q8_0x4 * w_rp = repacked ? (const fg_block_q8_0x4 *) wi->data : nullptr;
        const fg_block_q8_0 * w_r0 = repacked ? nullptr : (const fg_block_q8_0 *) wi->data;
        const fg_block_q8_0 * w_r1 = repacked ? nullptr : w_r0 + kct;
        const fg_block_q8_0 * w_r2 = repacked ? nullptr : w_r0 + 2 * kct;
        const fg_block_q8_0 * w_r3 = repacked ? nullptr : w_r0 + 3 * kct;
        float32x4_t acc_e = vz, acc_o = vz;
        for (int64_t h = 0; h < HC; ++h) {
            const float * xpe = res_e + (size_t) h * (size_t) E;
            const float * xpo = has_odd ? (res_o + (size_t) h * (size_t) E) : nullptr;
            const float * wp = wn_base + (size_t) h * (size_t) E;
            const float32x4_t vse = vdupq_n_f32(1.0f / sqrtf((float) (fg_neon_sum_sq_f64(xpe, E) * inv_E) + EPS));
            const float32x4_t vso = has_odd ? vdupq_n_f32(1.0f / sqrtf((float) (fg_neon_sum_sq_f64(xpo, E) * inv_E) + EPS)) : vz;
            const int64_t blk_off = h * nb_stream;
            for (int64_t bi = 0; bi < nb_stream; ++bi) {
                const int64_t i = bi * 32;
                float32x4_t ye[8], yo[8];
                for (int g = 0; g < 8; ++g) {
                    const float32x4_t wv = vld1q_f32(wp + i + g * 4);
                    ye[g] = vmulq_f32(vmulq_f32(vld1q_f32(xpe + i + g * 4), vse), wv);
                    yo[g] = has_odd ? vmulq_f32(vmulq_f32(vld1q_f32(xpo + i + g * 4), vso), wv) : vz;
                }
                const int64_t kt = blk_off + bi;
                uint16_t * dst_line = act_u16 + (size_t) (rt * kct + kt) * 1024 + (size_t) line * 64;
                for (int g = 0; g < 4; ++g) {
                    fg_neon_f32x8_pair_to_hmx(ye[2 * g], ye[2 * g + 1], yo[2 * g], yo[2 * g + 1],
                                              dst_line + 16 * g, bad_h, bad_f);
                }
                fg_hc_inject_q80_blk32(ye, kt, repacked, w_rp, w_r0, w_r1, w_r2, w_r3, acc_e);
                if (has_odd) {
                    fg_hc_inject_q80_blk32(yo, kt, repacked, w_rp, w_r0, w_r1, w_r2, w_r3, acc_o);
                }
            }
        }
        vst1q_f32(inj_e, vmulq_f32(acc_e, v_inv_hc));
        if (has_odd) vst1q_f32(inj_o, vmulq_f32(acc_o, v_inv_hc));
    } else if (wi->type == GGML_TYPE_F32) {
        const float * r0 = (const float *) wi->data;
        const float * r1 = r0 + hc_dim;
        const float * r2 = r0 + 2 * hc_dim;
        const float * r3 = r0 + 3 * hc_dim;
        float32x4_t ae0 = vz, ae1 = vz, ae2 = vz, ae3 = vz;
        float32x4_t ao0 = vz, ao1 = vz, ao2 = vz, ao3 = vz;
        for (int64_t h = 0; h < HC; ++h) {
            const float * xpe = res_e + (size_t) h * (size_t) E;
            const float * xpo = has_odd ? (res_o + (size_t) h * (size_t) E) : nullptr;
            const float * wp = wn_base + (size_t) h * (size_t) E;
            const float32x4_t vse = vdupq_n_f32(1.0f / sqrtf((float) (fg_neon_sum_sq_f64(xpe, E) * inv_E) + EPS));
            const float32x4_t vso = has_odd ? vdupq_n_f32(1.0f / sqrtf((float) (fg_neon_sum_sq_f64(xpo, E) * inv_E) + EPS)) : vz;
            const int64_t blk_off = h * nb_stream;
            for (int64_t bi = 0; bi < nb_stream; ++bi) {
                const int64_t i = bi * 32;
                const int64_t kt = blk_off + bi;
                uint16_t * dst_line = act_u16 + (size_t) (rt * kct + kt) * 1024 + (size_t) line * 64;
                for (int g = 0; g < 4; ++g) {
                    const int64_t off = i + g * 8;
                    const int64_t c = h * E + off;
                    const float32x4_t w0 = vld1q_f32(wp + off + 0);
                    const float32x4_t w1 = vld1q_f32(wp + off + 4);
                    const float32x4_t ye0 = vmulq_f32(vmulq_f32(vld1q_f32(xpe + off + 0), vse), w0);
                    const float32x4_t ye1 = vmulq_f32(vmulq_f32(vld1q_f32(xpe + off + 4), vse), w1);
                    const float32x4_t yo0 = has_odd ? vmulq_f32(vmulq_f32(vld1q_f32(xpo + off + 0), vso), w0) : vz;
                    const float32x4_t yo1 = has_odd ? vmulq_f32(vmulq_f32(vld1q_f32(xpo + off + 4), vso), w1) : vz;
                    fg_neon_f32x8_pair_to_hmx(ye0, ye1, yo0, yo1, dst_line + 16 * g, bad_h, bad_f);
                    const float32x4_t r0a = vld1q_f32(r0 + c + 0), r0b = vld1q_f32(r0 + c + 4);
                    const float32x4_t r1a = vld1q_f32(r1 + c + 0), r1b = vld1q_f32(r1 + c + 4);
                    const float32x4_t r2a = vld1q_f32(r2 + c + 0), r2b = vld1q_f32(r2 + c + 4);
                    const float32x4_t r3a = vld1q_f32(r3 + c + 0), r3b = vld1q_f32(r3 + c + 4);
                    ae0 = vfmaq_f32(vfmaq_f32(ae0, ye0, r0a), ye1, r0b);
                    ae1 = vfmaq_f32(vfmaq_f32(ae1, ye0, r1a), ye1, r1b);
                    ae2 = vfmaq_f32(vfmaq_f32(ae2, ye0, r2a), ye1, r2b);
                    ae3 = vfmaq_f32(vfmaq_f32(ae3, ye0, r3a), ye1, r3b);
                    if (has_odd) {
                        ao0 = vfmaq_f32(vfmaq_f32(ao0, yo0, r0a), yo1, r0b);
                        ao1 = vfmaq_f32(vfmaq_f32(ao1, yo0, r1a), yo1, r1b);
                        ao2 = vfmaq_f32(vfmaq_f32(ao2, yo0, r2a), yo1, r2b);
                        ao3 = vfmaq_f32(vfmaq_f32(ao3, yo0, r3a), yo1, r3b);
                    }
                }
            }
        }
        vst1q_f32(inj_e, vmulq_f32(vpaddq_f32(vpaddq_f32(ae0, ae1), vpaddq_f32(ae2, ae3)), v_inv_hc));
        if (has_odd) vst1q_f32(inj_o, vmulq_f32(vpaddq_f32(vpaddq_f32(ao0, ao1), vpaddq_f32(ao2, ao3)), v_inv_hc));
    } else if (wi->type == GGML_TYPE_F16) {
        const ggml_fp16_t * r0 = (const ggml_fp16_t *) wi->data;
        const ggml_fp16_t * r1 = r0 + hc_dim;
        const ggml_fp16_t * r2 = r0 + 2 * hc_dim;
        const ggml_fp16_t * r3 = r0 + 3 * hc_dim;
        float32x4_t ae0 = vz, ae1 = vz, ae2 = vz, ae3 = vz;
        float32x4_t ao0 = vz, ao1 = vz, ao2 = vz, ao3 = vz;
        for (int64_t h = 0; h < HC; ++h) {
            const float * xpe = res_e + (size_t) h * (size_t) E;
            const float * xpo = has_odd ? (res_o + (size_t) h * (size_t) E) : nullptr;
            const float * wp = wn_base + (size_t) h * (size_t) E;
            const float32x4_t vse = vdupq_n_f32(1.0f / sqrtf((float) (fg_neon_sum_sq_f64(xpe, E) * inv_E) + EPS));
            const float32x4_t vso = has_odd ? vdupq_n_f32(1.0f / sqrtf((float) (fg_neon_sum_sq_f64(xpo, E) * inv_E) + EPS)) : vz;
            const int64_t blk_off = h * nb_stream;
            for (int64_t bi = 0; bi < nb_stream; ++bi) {
                const int64_t i = bi * 32;
                const int64_t kt = blk_off + bi;
                uint16_t * dst_line = act_u16 + (size_t) (rt * kct + kt) * 1024 + (size_t) line * 64;
                for (int g = 0; g < 4; ++g) {
                    const int64_t off = i + g * 8;
                    const int64_t c = h * E + off;
                    const float32x4_t w0 = vld1q_f32(wp + off + 0);
                    const float32x4_t w1 = vld1q_f32(wp + off + 4);
                    const float32x4_t ye0 = vmulq_f32(vmulq_f32(vld1q_f32(xpe + off + 0), vse), w0);
                    const float32x4_t ye1 = vmulq_f32(vmulq_f32(vld1q_f32(xpe + off + 4), vse), w1);
                    const float32x4_t yo0 = has_odd ? vmulq_f32(vmulq_f32(vld1q_f32(xpo + off + 0), vso), w0) : vz;
                    const float32x4_t yo1 = has_odd ? vmulq_f32(vmulq_f32(vld1q_f32(xpo + off + 4), vso), w1) : vz;
                    fg_neon_f32x8_pair_to_hmx(ye0, ye1, yo0, yo1, dst_line + 16 * g, bad_h, bad_f);
                    const float32x4_t r0a = fg_neon_load_f16x4(r0 + c + 0), r0b = fg_neon_load_f16x4(r0 + c + 4);
                    const float32x4_t r1a = fg_neon_load_f16x4(r1 + c + 0), r1b = fg_neon_load_f16x4(r1 + c + 4);
                    const float32x4_t r2a = fg_neon_load_f16x4(r2 + c + 0), r2b = fg_neon_load_f16x4(r2 + c + 4);
                    const float32x4_t r3a = fg_neon_load_f16x4(r3 + c + 0), r3b = fg_neon_load_f16x4(r3 + c + 4);
                    ae0 = vfmaq_f32(vfmaq_f32(ae0, ye0, r0a), ye1, r0b);
                    ae1 = vfmaq_f32(vfmaq_f32(ae1, ye0, r1a), ye1, r1b);
                    ae2 = vfmaq_f32(vfmaq_f32(ae2, ye0, r2a), ye1, r2b);
                    ae3 = vfmaq_f32(vfmaq_f32(ae3, ye0, r3a), ye1, r3b);
                    if (has_odd) {
                        ao0 = vfmaq_f32(vfmaq_f32(ao0, yo0, r0a), yo1, r0b);
                        ao1 = vfmaq_f32(vfmaq_f32(ao1, yo0, r1a), yo1, r1b);
                        ao2 = vfmaq_f32(vfmaq_f32(ao2, yo0, r2a), yo1, r2b);
                        ao3 = vfmaq_f32(vfmaq_f32(ao3, yo0, r3a), yo1, r3b);
                    }
                }
            }
        }
        vst1q_f32(inj_e, vmulq_f32(vpaddq_f32(vpaddq_f32(ae0, ae1), vpaddq_f32(ae2, ae3)), v_inv_hc));
        if (has_odd) vst1q_f32(inj_o, vmulq_f32(vpaddq_f32(vpaddq_f32(ao0, ao1), vpaddq_f32(ao2, ao3)), v_inv_hc));
    } else if (wi->type == GGML_TYPE_BF16) {
        const uint16_t * r0 = (const uint16_t *) wi->data;
        const uint16_t * r1 = r0 + hc_dim;
        const uint16_t * r2 = r0 + 2 * hc_dim;
        const uint16_t * r3 = r0 + 3 * hc_dim;
        auto load_bf16x4 = [](const uint16_t * p) -> float32x4_t {
            return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
        };
        float32x4_t ae0 = vz, ae1 = vz, ae2 = vz, ae3 = vz;
        float32x4_t ao0 = vz, ao1 = vz, ao2 = vz, ao3 = vz;
        for (int64_t h = 0; h < HC; ++h) {
            const float * xpe = res_e + (size_t) h * (size_t) E;
            const float * xpo = has_odd ? (res_o + (size_t) h * (size_t) E) : nullptr;
            const float * wp = wn_base + (size_t) h * (size_t) E;
            const float32x4_t vse = vdupq_n_f32(1.0f / sqrtf((float) (fg_neon_sum_sq_f64(xpe, E) * inv_E) + EPS));
            const float32x4_t vso = has_odd ? vdupq_n_f32(1.0f / sqrtf((float) (fg_neon_sum_sq_f64(xpo, E) * inv_E) + EPS)) : vz;
            const int64_t blk_off = h * nb_stream;
            for (int64_t bi = 0; bi < nb_stream; ++bi) {
                const int64_t i = bi * 32;
                const int64_t kt = blk_off + bi;
                uint16_t * dst_line = act_u16 + (size_t) (rt * kct + kt) * 1024 + (size_t) line * 64;
                for (int g = 0; g < 4; ++g) {
                    const int64_t off = i + g * 8;
                    const int64_t c = h * E + off;
                    const float32x4_t w0 = vld1q_f32(wp + off + 0);
                    const float32x4_t w1 = vld1q_f32(wp + off + 4);
                    const float32x4_t ye0 = vmulq_f32(vmulq_f32(vld1q_f32(xpe + off + 0), vse), w0);
                    const float32x4_t ye1 = vmulq_f32(vmulq_f32(vld1q_f32(xpe + off + 4), vse), w1);
                    const float32x4_t yo0 = has_odd ? vmulq_f32(vmulq_f32(vld1q_f32(xpo + off + 0), vso), w0) : vz;
                    const float32x4_t yo1 = has_odd ? vmulq_f32(vmulq_f32(vld1q_f32(xpo + off + 4), vso), w1) : vz;
                    fg_neon_f32x8_pair_to_hmx(ye0, ye1, yo0, yo1, dst_line + 16 * g, bad_h, bad_f);
                    const float32x4_t r0a = load_bf16x4(r0 + c + 0), r0b = load_bf16x4(r0 + c + 4);
                    const float32x4_t r1a = load_bf16x4(r1 + c + 0), r1b = load_bf16x4(r1 + c + 4);
                    const float32x4_t r2a = load_bf16x4(r2 + c + 0), r2b = load_bf16x4(r2 + c + 4);
                    const float32x4_t r3a = load_bf16x4(r3 + c + 0), r3b = load_bf16x4(r3 + c + 4);
                    ae0 = vfmaq_f32(vfmaq_f32(ae0, ye0, r0a), ye1, r0b);
                    ae1 = vfmaq_f32(vfmaq_f32(ae1, ye0, r1a), ye1, r1b);
                    ae2 = vfmaq_f32(vfmaq_f32(ae2, ye0, r2a), ye1, r2b);
                    ae3 = vfmaq_f32(vfmaq_f32(ae3, ye0, r3a), ye1, r3b);
                    if (has_odd) {
                        ao0 = vfmaq_f32(vfmaq_f32(ao0, yo0, r0a), yo1, r0b);
                        ao1 = vfmaq_f32(vfmaq_f32(ao1, yo0, r1a), yo1, r1b);
                        ao2 = vfmaq_f32(vfmaq_f32(ao2, yo0, r2a), yo1, r2b);
                        ao3 = vfmaq_f32(vfmaq_f32(ao3, yo0, r3a), yo1, r3b);
                    }
                }
            }
        }
        vst1q_f32(inj_e, vmulq_f32(vpaddq_f32(vpaddq_f32(ae0, ae1), vpaddq_f32(ae2, ae3)), v_inv_hc));
        if (has_odd) vst1q_f32(inj_o, vmulq_f32(vpaddq_f32(vpaddq_f32(ao0, ao1), vpaddq_f32(ao2, ao3)), v_inv_hc));
    }
}

// Direct-to-NpuAct variant of fg_hc_post_norm_inject_op (intentionally NOT in ex_pure so ex_build
// orders it cleanly around NPU ping-pong ops). Falls back transparently to F32 if acquire fails.
static void fg_hc_post_norm_inject_direct_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * res = dst->src[0];
    const ggml_tensor * blk = dst->src[1];
    const ggml_tensor * inj = dst->src[2];
    const ggml_tensor * wn  = dst->src[3];
    const ggml_tensor * wi  = dst->src[4];
    const int64_t E = res->ne[0];
    const int64_t hc_dim = HC * E;
    const int64_t nt = res->ne[2];
    float * new_res_base = (float *) dst->data;
    float * next_xn_base = new_res_base + (size_t) hc_dim * (size_t) nt;
    float * next_inj_base = next_xn_base + (size_t) hc_dim * (size_t) nt;
    uint16_t * act_u16 = nullptr;
    volatile uint8_t * ov_flag = nullptr;
    if (fg_npu_acquire_act_ptr(c, (uintptr_t) next_xn_base, nt, hc_dim, &act_u16, &ov_flag, ith, nth) != 0 ||
        !act_u16 || !ov_flag) {
        fg_hc_post_norm_inject_op(dst, ith, nth, nullptr);
        return;
    }
    const int64_t npairs = (nt + 1) / 2;
    const int64_t p0 = npairs * ith / nth;
    const int64_t p1 = npairs * (ith + 1) / nth;
    if (p0 >= p1) return;
    const float * wn_base = (const float *) wn->data;
    uint16x8_t bad_h = vdupq_n_u16(0);
    uint32x4_t bad_f = vdupq_n_u32(0);
    auto compute_res_tok = [&](int64_t t, float * y_tok) {
        const float * bp = (const float *) ((const char *) blk->data + (size_t) t * blk->nb[1]);
        const char * r_tok = (const char *) res->data + (size_t) t * res->nb[2];
        const char * i_tok = (const char *) inj->data + (size_t) t * inj->nb[1];
        for (int64_t s = 0; s < HC; ++s) {
            const float iv = *(const float *) (i_tok + (size_t) s * inj->nb[0]);
            const float32x4_t vw = vdupq_n_f32(2.0f / (1.0f + expf(-iv)));
            const float * rp = (const float *) (r_tok + (size_t) s * res->nb[1]);
            float * yp = y_tok + (size_t) s * (size_t) E;
            for (int64_t i = 0; i < E; i += 4) {
                vst1q_f32(yp + i, vfmaq_f32(vld1q_f32(rp + i), vld1q_f32(bp + i), vw));
            }
        }
    };
    for (int64_t p = p0; p < p1; ++p) {
        const int64_t t_e = 2 * p;
        const int64_t t_o = t_e + 1;
        float * y_e = new_res_base + (size_t) t_e * (size_t) hc_dim;
        compute_res_tok(t_e, y_e);
        float * y_o = nullptr;
        if (t_o < nt) {
            y_o = new_res_base + (size_t) t_o * (size_t) hc_dim;
            compute_res_tok(t_o, y_o);
        }
        fg_hc_norm_inject_pair_direct(
            y_e, y_o, wn_base, wi, E, t_e, act_u16,
            next_inj_base + (size_t) t_e * HC,
            y_o ? (next_inj_base + (size_t) t_o * HC) : nullptr,
            bad_h, bad_f);
    }
    if (vmaxvq_u16(bad_h) != 0 || vmaxvq_u32(bad_f) != 0) {
        __atomic_store_n((uint8_t *) ov_flag, (uint8_t) 1, __ATOMIC_RELEASE);
    }
}

// Direct-to-NpuAct variant of fg_hc_post_ffn_norm_inject_op (not in ex_pure; zero DRAM traffic for next_xn).
static void fg_hc_post_ffn_norm_inject_direct_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    const ggml_tensor * res   = dst->src[0];
    const ggml_tensor * moe   = dst->src[1];
    const ggml_tensor * shexp = dst->src[2];
    const ggml_tensor * sgate = dst->src[3];
    const ggml_tensor * inj   = dst->src[4];
    const ggml_tensor * wn    = dst->src[5];
    const ggml_tensor * wi    = dst->src[6];
    const int64_t E = res->ne[0];
    const int64_t hc_dim = HC * E;
    const int64_t nt = res->ne[2];
    float * new_res_base = (float *) dst->data;
    float * next_xn_base = new_res_base + (size_t) hc_dim * (size_t) nt;
    float * next_inj_base = next_xn_base + (size_t) hc_dim * (size_t) nt;
    uint16_t * act_u16 = nullptr;
    volatile uint8_t * ov_flag = nullptr;
    if (fg_npu_acquire_act_ptr(c, (uintptr_t) next_xn_base, nt, hc_dim, &act_u16, &ov_flag, ith, nth) != 0 ||
        !act_u16 || !ov_flag) {
        fg_hc_post_ffn_norm_inject_op(dst, ith, nth, nullptr);
        return;
    }
    const int64_t npairs = (nt + 1) / 2;
    const int64_t p0 = npairs * ith / nth;
    const int64_t p1 = npairs * (ith + 1) / nth;
    if (p0 >= p1) return;
    const float * wn_base = (const float *) wn->data;
    uint16x8_t bad_h = vdupq_n_u16(0);
    uint32x4_t bad_f = vdupq_n_u32(0);
    auto compute_res_tok = [&](int64_t t, float * y_tok) {
        const float * mp = (const float *) ((const char *) moe->data + (size_t) t * moe->nb[1]);
        const float * sp = (const float *) ((const char *) shexp->data + (size_t) t * shexp->nb[1]);
        const float sg   = *(const float *) ((const char *) sgate->data + (size_t) t * sgate->nb[1]);
        const float32x4_t vsg = vdupq_n_f32(sg);
        const char * r_tok = (const char *) res->data + (size_t) t * res->nb[2];
        const char * i_tok = (const char *) inj->data + (size_t) t * inj->nb[1];
        const float * rp0 = (const float *) (r_tok + (size_t) 0 * res->nb[1]);
        const float * rp1 = (const float *) (r_tok + (size_t) 1 * res->nb[1]);
        const float * rp2 = (const float *) (r_tok + (size_t) 2 * res->nb[1]);
        const float * rp3 = (const float *) (r_tok + (size_t) 3 * res->nb[1]);
        const float32x4_t vw0 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 0 * inj->nb[0]))));
        const float32x4_t vw1 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 1 * inj->nb[0]))));
        const float32x4_t vw2 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 2 * inj->nb[0]))));
        const float32x4_t vw3 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 3 * inj->nb[0]))));
        float * yp0 = y_tok + (size_t) 0 * (size_t) E;
        float * yp1 = y_tok + (size_t) 1 * (size_t) E;
        float * yp2 = y_tok + (size_t) 2 * (size_t) E;
        float * yp3 = y_tok + (size_t) 3 * (size_t) E;
        for (int64_t i = 0; i < E; i += 4) {
            const float32x4_t bo = vfmaq_f32(vld1q_f32(mp + i), vld1q_f32(sp + i), vsg);
            vst1q_f32(yp0 + i, vfmaq_f32(vld1q_f32(rp0 + i), bo, vw0));
            vst1q_f32(yp1 + i, vfmaq_f32(vld1q_f32(rp1 + i), bo, vw1));
            vst1q_f32(yp2 + i, vfmaq_f32(vld1q_f32(rp2 + i), bo, vw2));
            vst1q_f32(yp3 + i, vfmaq_f32(vld1q_f32(rp3 + i), bo, vw3));
        }
    };
    for (int64_t p = p0; p < p1; ++p) {
        const int64_t t_e = 2 * p;
        const int64_t t_o = t_e + 1;
        float * y_e = new_res_base + (size_t) t_e * (size_t) hc_dim;
        compute_res_tok(t_e, y_e);
        float * y_o = nullptr;
        if (t_o < nt) {
            y_o = new_res_base + (size_t) t_o * (size_t) hc_dim;
            compute_res_tok(t_o, y_o);
        }
        fg_hc_norm_inject_pair_direct(
            y_e, y_o, wn_base, wi, E, t_e, act_u16,
            next_inj_base + (size_t) t_e * HC,
            y_o ? (next_inj_base + (size_t) t_o * HC) : nullptr,
            bad_h, bad_f);
    }
    if (vmaxvq_u16(bad_h) != 0 || vmaxvq_u32(bad_f) != 0) {
        __atomic_store_n((uint8_t *) ov_flag, (uint8_t) 1, __ATOMIC_RELEASE);
    }
}

// Fused L2 norm: ggml_scale(ggml_rms_norm(x, EPS / ne0), 1 / sqrt(ne0)) in one pass (handles strided views).
static void fg_l2_norm_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x = dst->src[0];
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t r0 = nrows * ith / nth;
    const int64_t r1 = nrows * (ith + 1) / nth;
    const float eps_n = EPS / (float) ne0;
    const float inv_sqrt_n = 1.0f / sqrtf((float) ne0);
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1;
        const int64_t t  = r / ne1;
        const int64_t i2 = t % ne2;
        const int64_t i3 = t / ne2;
        const float * xp = (const float *) ((const char *) x->data + (size_t) i1 * x->nb[1] + (size_t) i2 * x->nb[2] + (size_t) i3 * x->nb[3]);
        float * yp = (float *) dst->data + r * ne0;
        const double mean = fg_neon_sum_sq_f64(xp, ne0) / (double) ne0;
        const float scale = (1.0f / sqrtf((float) mean + eps_n)) * inv_sqrt_n;
        const float32x4_t vs = vdupq_n_f32(scale);
        int64_t i = 0;
        for (; i + 4 <= ne0; i += 4) {
            vst1q_f32(yp + i, vmulq_f32(vld1q_f32(xp + i), vs));
        }
        for (; i < ne0; ++i) yp[i] = xp[i] * scale;
    }
}

// Fused NEON scale + SiLU: dst[i] = (x[i] * scale) * sigmoid(x[i] * scale) in one streaming pass.
// Replaces ggml_scale(lo_raw, 1/HC) + ggml_silu in build_hc_mix (eliminates 80+ graph barriers/chunk).
static void fg_scale_silu_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const ggml_tensor * x = dst->src[0];
    uint32_t sb = (uint32_t) (uintptr_t) ud;
    float scale = 1.0f;
    std::memcpy(&scale, &sb, sizeof(float));
    const int64_t n = ggml_nelements(dst);
    const int64_t n4 = n / 4;
    const int64_t g0 = n4 * ith / nth;
    const int64_t g1 = n4 * (ith + 1) / nth;
    const float * xp = (const float *) x->data;
    float * yp = (float *) dst->data;
    const float32x4_t vs = vdupq_n_f32(scale);
    int64_t g = g0;
    for (; g + 2 <= g1; g += 2) {
        const float32x4_t v0 = vmulq_f32(vld1q_f32(xp + (g + 0) * 4), vs);
        const float32x4_t v1 = vmulq_f32(vld1q_f32(xp + (g + 1) * 4), vs);
        vst1q_f32(yp + (g + 0) * 4, vmulq_f32(v0, fg_neon_sigmoid_f32x4(v0)));
        vst1q_f32(yp + (g + 1) * 4, vmulq_f32(v1, fg_neon_sigmoid_f32x4(v1)));
    }
    for (; g < g1; ++g) {
        const float32x4_t v = vmulq_f32(vld1q_f32(xp + g * 4), vs);
        vst1q_f32(yp + g * 4, vmulq_f32(v, fg_neon_sigmoid_f32x4(v)));
    }
    if (ith == nth - 1) {
        for (int64_t i = n4 * 4; i < n; ++i) {
            const float v = xp[i] * scale;
            yp[i] = v / (1.0f + expf(-v));
        }
    }
}

// Vectorized NEON sigmoid(x) (contiguous or strided 4D F32).
static void fg_sigmoid_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x = dst->src[0];
    if (ggml_is_contiguous(x)) {
        const int64_t n = ggml_nelements(dst);
        const float * xp = (const float *) x->data;
        float * yp = (float *) dst->data;
        // Small vectors (shared_expert_gate [1, 1..8] and ple_gate [1, 4, 1..8]) stay on exact
        // scalar expf so verify widths n = 1..8 are bit-identical to T=1 and fuse_shexp_combine_op.
        if (n <= 32) {
            if (ith == 0) {
                for (int64_t i = 0; i < n; ++i) yp[i] = 1.0f / (1.0f + expf(-xp[i]));
            }
            return;
        }
        const int64_t n4 = n / 4;
        const int64_t g0 = n4 * ith / nth;
        const int64_t g1 = n4 * (ith + 1) / nth;
        for (int64_t g = g0; g < g1; ++g) {
            vst1q_f32(yp + g * 4, fg_neon_sigmoid_f32x4(vld1q_f32(xp + g * 4)));
        }
        if (ith == nth - 1) {
            for (int64_t i = n4 * 4; i < n; ++i) yp[i] = 1.0f / (1.0f + expf(-xp[i]));
        }
        return;
    }
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t r0 = nrows * ith / nth;
    const int64_t r1 = nrows * (ith + 1) / nth;
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1;
        const int64_t t  = r / ne1;
        const int64_t i2 = t % ne2;
        const int64_t i3 = t / ne2;
        const float * xp = (const float *) ((const char *) x->data + (size_t) i1 * x->nb[1] + (size_t) i2 * x->nb[2] + (size_t) i3 * x->nb[3]);
        float * yp = (float *) dst->data + r * ne0;
        int64_t i = 0;
        for (; i + 4 <= ne0; i += 4) vst1q_f32(yp + i, fg_neon_sigmoid_f32x4(vld1q_f32(xp + i)));
        for (; i < ne0; ++i) yp[i] = 1.0f / (1.0f + expf(-xp[i]));
    }
}

// Fused NEON x * sigmoid(gate) (handles contiguous or strided 4D F32 tensors).
static void fg_mul_sigmoid_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * g = dst->src[1];
    if (ggml_is_contiguous(x) && ggml_is_contiguous(g)) {
        const int64_t n = ggml_nelements(dst);
        const int64_t n4 = n / 4;
        const int64_t g0 = n4 * ith / nth;
        const int64_t g1 = n4 * (ith + 1) / nth;
        const float * xp = (const float *) x->data;
        const float * gp = (const float *) g->data;
        float * yp = (float *) dst->data;
        for (int64_t i = g0; i < g1; ++i) {
            float32x4_t s = fg_neon_sigmoid_f32x4(vld1q_f32(gp + i * 4));
            vst1q_f32(yp + i * 4, vmulq_f32(vld1q_f32(xp + i * 4), s));
        }
        if (ith == nth - 1) {
            for (int64_t i = n4 * 4; i < n; ++i) yp[i] = xp[i] * (1.0f / (1.0f + expf(-gp[i])));
        }
        return;
    }
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t r0 = nrows * ith / nth;
    const int64_t r1 = nrows * (ith + 1) / nth;
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1;
        const int64_t t  = r / ne1;
        const int64_t i2 = t % ne2;
        const int64_t i3 = t / ne2;
        const float * xp = (const float *) ((const char *) x->data + (size_t) i1 * x->nb[1] + (size_t) i2 * x->nb[2] + (size_t) i3 * x->nb[3]);
        const float * gp = (const float *) ((const char *) g->data + (size_t) i1 * g->nb[1] + (size_t) i2 * g->nb[2] + (size_t) i3 * g->nb[3]);
        float * yp = (float *) dst->data + r * ne0;
        int64_t i = 0;
        for (; i + 4 <= ne0; i += 4) {
            float32x4_t s = fg_neon_sigmoid_f32x4(vld1q_f32(gp + i));
            vst1q_f32(yp + i, vmulq_f32(vld1q_f32(xp + i), s));
        }
        for (; i < ne0; ++i) yp[i] = xp[i] * (1.0f / (1.0f + expf(-gp[i])));
    }
}

// Fused GDN output gate: ((rms_norm(output, EPS) * ssm_norm) * sigmoid(z)) in ONE pass.
// dst: F32 contiguous [S_v, H_v, T, B]; src = {output, ssm_norm [S_v], z [S_v, H_v, T, B]}.
static void fg_norm_gated_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const ggml_tensor * z = dst->src[2];
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t r0 = nrows * ith / nth;
    const int64_t r1 = nrows * (ith + 1) / nth;
    const float * wp = (const float *) w->data;
    const bool x_contig = ggml_is_contiguous(x);
    const bool z_contig = ggml_is_contiguous(z);
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1;
        const int64_t t  = r / ne1;
        const int64_t i2 = t % ne2;
        const int64_t i3 = t / ne2;
        const float * xp = x_contig ? ((const float *) x->data + r * ne0)
            : (const float *) ((const char *) x->data + (size_t) i1 * x->nb[1] + (size_t) i2 * x->nb[2] + (size_t) i3 * x->nb[3]);
        const float * zp = z_contig ? ((const float *) z->data + r * ne0)
            : (const float *) ((const char *) z->data + (size_t) i1 * z->nb[1] + (size_t) i2 * z->nb[2] + (size_t) i3 * z->nb[3]);
        float * yp = (float *) dst->data + r * ne0;
        const double mean = fg_neon_sum_sq_f64(xp, ne0) / (double) ne0;
        const float scale = 1.0f / sqrtf((float) mean + EPS);
        const float32x4_t vs = vdupq_n_f32(scale);
        int64_t i = 0;
        for (; i + 4 <= ne0; i += 4) {
            float32x4_t n = vmulq_f32(vmulq_f32(vld1q_f32(xp + i), vs), vld1q_f32(wp + i));
            float32x4_t s = fg_neon_sigmoid_f32x4(vld1q_f32(zp + i));
            vst1q_f32(yp + i, vmulq_f32(n, s));
        }
        for (; i < ne0; ++i) {
            yp[i] = ((xp[i] * scale) * wp[i]) * (1.0f / (1.0f + expf(-zp[i])));
        }
    }
}

// Single 4-row slab step of the exact 2-pass NEON Gated DeltaNet recurrence (bitwise-identical
// to ggml_gated_delta_net on AArch64 NEON with GGML_F32_STEP=16, GGML_F32_ARR=4).
// When UseStnp == true, Pass 2 streams the updated 4 rows directly to DRAM via non-temporal `stnp`
// (avoiding L2 pollution & RFO on evicted GDN state banks, 100% bitwise identical).
template <bool UseStnp = false>
static inline __attribute__((always_inline)) void fg_gdn_slab4_step(
    float * row0, float * row1, float * row2, float * row3,
    float * mid0, float * mid1, float * mid2, float * mid3,
    const float * rin0, const float * rin1, const float * rin2, const float * rin3,
    const float * q_d, const float * k_d, const float * v_d,
    float32x4_t vg, float beta_val, float scale, int64_t j0, int n, float * attn_out) {
    float32x4_t s00 = vdupq_n_f32(0.0f), s01 = vdupq_n_f32(0.0f), s02 = vdupq_n_f32(0.0f), s03 = vdupq_n_f32(0.0f);
    float32x4_t s10 = vdupq_n_f32(0.0f), s11 = vdupq_n_f32(0.0f), s12 = vdupq_n_f32(0.0f), s13 = vdupq_n_f32(0.0f);
    float32x4_t s20 = vdupq_n_f32(0.0f), s21 = vdupq_n_f32(0.0f), s22 = vdupq_n_f32(0.0f), s23 = vdupq_n_f32(0.0f);
    float32x4_t s30 = vdupq_n_f32(0.0f), s31 = vdupq_n_f32(0.0f), s32 = vdupq_n_f32(0.0f), s33 = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 16) {
        const float32x4_t k0 = vld1q_f32(k_d + i + 0);
        const float32x4_t k1 = vld1q_f32(k_d + i + 4);
        const float32x4_t k2 = vld1q_f32(k_d + i + 8);
        const float32x4_t k3 = vld1q_f32(k_d + i + 12);

        float32x4_t a;
        a = vmulq_f32(vld1q_f32(rin0 + i + 0),  vg); vst1q_f32(mid0 + i + 0,  a); s00 = vfmaq_f32(s00, a, k0);
        a = vmulq_f32(vld1q_f32(rin1 + i + 0),  vg); vst1q_f32(mid1 + i + 0,  a); s10 = vfmaq_f32(s10, a, k0);
        a = vmulq_f32(vld1q_f32(rin2 + i + 0),  vg); vst1q_f32(mid2 + i + 0,  a); s20 = vfmaq_f32(s20, a, k0);
        a = vmulq_f32(vld1q_f32(rin3 + i + 0),  vg); vst1q_f32(mid3 + i + 0,  a); s30 = vfmaq_f32(s30, a, k0);

        a = vmulq_f32(vld1q_f32(rin0 + i + 4),  vg); vst1q_f32(mid0 + i + 4,  a); s01 = vfmaq_f32(s01, a, k1);
        a = vmulq_f32(vld1q_f32(rin1 + i + 4),  vg); vst1q_f32(mid1 + i + 4,  a); s11 = vfmaq_f32(s11, a, k1);
        a = vmulq_f32(vld1q_f32(rin2 + i + 4),  vg); vst1q_f32(mid2 + i + 4,  a); s21 = vfmaq_f32(s21, a, k1);
        a = vmulq_f32(vld1q_f32(rin3 + i + 4),  vg); vst1q_f32(mid3 + i + 4,  a); s31 = vfmaq_f32(s31, a, k1);

        a = vmulq_f32(vld1q_f32(rin0 + i + 8),  vg); vst1q_f32(mid0 + i + 8,  a); s02 = vfmaq_f32(s02, a, k2);
        a = vmulq_f32(vld1q_f32(rin1 + i + 8),  vg); vst1q_f32(mid1 + i + 8,  a); s12 = vfmaq_f32(s12, a, k2);
        a = vmulq_f32(vld1q_f32(rin2 + i + 8),  vg); vst1q_f32(mid2 + i + 8,  a); s22 = vfmaq_f32(s22, a, k2);
        a = vmulq_f32(vld1q_f32(rin3 + i + 8),  vg); vst1q_f32(mid3 + i + 8,  a); s32 = vfmaq_f32(s32, a, k2);

        a = vmulq_f32(vld1q_f32(rin0 + i + 12), vg); vst1q_f32(mid0 + i + 12, a); s03 = vfmaq_f32(s03, a, k3);
        a = vmulq_f32(vld1q_f32(rin1 + i + 12), vg); vst1q_f32(mid1 + i + 12, a); s13 = vfmaq_f32(s13, a, k3);
        a = vmulq_f32(vld1q_f32(rin2 + i + 12), vg); vst1q_f32(mid2 + i + 12, a); s23 = vfmaq_f32(s23, a, k3);
        a = vmulq_f32(vld1q_f32(rin3 + i + 12), vg); vst1q_f32(mid3 + i + 12, a); s33 = vfmaq_f32(s33, a, k3);
    }
    auto red4 = [](float32x4_t a0, float32x4_t a1, float32x4_t a2, float32x4_t a3) -> float {
        float32x4_t t0 = vaddq_f32(a0, a2);
        float32x4_t t1 = vaddq_f32(a1, a3);
        return vaddvq_f32(vaddq_f32(t0, t1));
    };
    const float32x4_t vd0 = vdupq_n_f32((v_d[j0 + 0] - red4(s00, s01, s02, s03)) * beta_val);
    const float32x4_t vd1 = vdupq_n_f32((v_d[j0 + 1] - red4(s10, s11, s12, s13)) * beta_val);
    const float32x4_t vd2 = vdupq_n_f32((v_d[j0 + 2] - red4(s20, s21, s22, s23)) * beta_val);
    const float32x4_t vd3 = vdupq_n_f32((v_d[j0 + 3] - red4(s30, s31, s32, s33)) * beta_val);

    auto store_pair = [](float * dst, float32x4_t v0, float32x4_t v1) {
#if defined(__aarch64__)
        if constexpr (UseStnp) {
            asm volatile("stnp %q0, %q1, [%2]" :: "w"(v0), "w"(v1), "r"(dst) : "memory");
            return;
        }
#endif
        vst1q_f32(dst + 0, v0);
        vst1q_f32(dst + 4, v1);
    };

    if (!attn_out) {
        for (int i = 0; i < n; i += 16) {
            const float32x4_t k0 = vld1q_f32(k_d + i + 0);
            const float32x4_t k1 = vld1q_f32(k_d + i + 4);
            const float32x4_t k2 = vld1q_f32(k_d + i + 8);
            const float32x4_t k3 = vld1q_f32(k_d + i + 12);

            store_pair(row0 + i + 0, vfmaq_f32(vld1q_f32(mid0 + i + 0), k0, vd0), vfmaq_f32(vld1q_f32(mid0 + i + 4), k1, vd0));
            store_pair(row1 + i + 0, vfmaq_f32(vld1q_f32(mid1 + i + 0), k0, vd1), vfmaq_f32(vld1q_f32(mid1 + i + 4), k1, vd1));
            store_pair(row2 + i + 0, vfmaq_f32(vld1q_f32(mid2 + i + 0), k0, vd2), vfmaq_f32(vld1q_f32(mid2 + i + 4), k1, vd2));
            store_pair(row3 + i + 0, vfmaq_f32(vld1q_f32(mid3 + i + 0), k0, vd3), vfmaq_f32(vld1q_f32(mid3 + i + 4), k1, vd3));

            store_pair(row0 + i + 8, vfmaq_f32(vld1q_f32(mid0 + i + 8), k2, vd0), vfmaq_f32(vld1q_f32(mid0 + i + 12), k3, vd0));
            store_pair(row1 + i + 8, vfmaq_f32(vld1q_f32(mid1 + i + 8), k2, vd1), vfmaq_f32(vld1q_f32(mid1 + i + 12), k3, vd1));
            store_pair(row2 + i + 8, vfmaq_f32(vld1q_f32(mid2 + i + 8), k2, vd2), vfmaq_f32(vld1q_f32(mid2 + i + 12), k3, vd2));
            store_pair(row3 + i + 8, vfmaq_f32(vld1q_f32(mid3 + i + 8), k2, vd3), vfmaq_f32(vld1q_f32(mid3 + i + 12), k3, vd3));
        }
        return;
    }
    s00 = s01 = s02 = s03 = vdupq_n_f32(0.0f);
    s10 = s11 = s12 = s13 = vdupq_n_f32(0.0f);
    s20 = s21 = s22 = s23 = vdupq_n_f32(0.0f);
    s30 = s31 = s32 = s33 = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 16) {
        const float32x4_t k0 = vld1q_f32(k_d + i + 0);
        const float32x4_t k1 = vld1q_f32(k_d + i + 4);
        const float32x4_t k2 = vld1q_f32(k_d + i + 8);
        const float32x4_t k3 = vld1q_f32(k_d + i + 12);
        const float32x4_t q0 = vld1q_f32(q_d + i + 0);
        const float32x4_t q1 = vld1q_f32(q_d + i + 4);
        const float32x4_t q2 = vld1q_f32(q_d + i + 8);
        const float32x4_t q3 = vld1q_f32(q_d + i + 12);

        float32x4_t a0, a1;
        a0 = vfmaq_f32(vld1q_f32(mid0 + i + 0), k0, vd0); a1 = vfmaq_f32(vld1q_f32(mid0 + i + 4), k1, vd0);
        store_pair(row0 + i + 0, a0, a1); s00 = vfmaq_f32(s00, a0, q0); s01 = vfmaq_f32(s01, a1, q1);
        a0 = vfmaq_f32(vld1q_f32(mid1 + i + 0), k0, vd1); a1 = vfmaq_f32(vld1q_f32(mid1 + i + 4), k1, vd1);
        store_pair(row1 + i + 0, a0, a1); s10 = vfmaq_f32(s10, a0, q0); s11 = vfmaq_f32(s11, a1, q1);
        a0 = vfmaq_f32(vld1q_f32(mid2 + i + 0), k0, vd2); a1 = vfmaq_f32(vld1q_f32(mid2 + i + 4), k1, vd2);
        store_pair(row2 + i + 0, a0, a1); s20 = vfmaq_f32(s20, a0, q0); s21 = vfmaq_f32(s21, a1, q1);
        a0 = vfmaq_f32(vld1q_f32(mid3 + i + 0), k0, vd3); a1 = vfmaq_f32(vld1q_f32(mid3 + i + 4), k1, vd3);
        store_pair(row3 + i + 0, a0, a1); s30 = vfmaq_f32(s30, a0, q0); s31 = vfmaq_f32(s31, a1, q1);

        a0 = vfmaq_f32(vld1q_f32(mid0 + i + 8), k2, vd0); a1 = vfmaq_f32(vld1q_f32(mid0 + i + 12), k3, vd0);
        store_pair(row0 + i + 8, a0, a1); s02 = vfmaq_f32(s02, a0, q2); s03 = vfmaq_f32(s03, a1, q3);
        a0 = vfmaq_f32(vld1q_f32(mid1 + i + 8), k2, vd1); a1 = vfmaq_f32(vld1q_f32(mid1 + i + 12), k3, vd1);
        store_pair(row1 + i + 8, a0, a1); s12 = vfmaq_f32(s12, a0, q2); s13 = vfmaq_f32(s13, a1, q3);
        a0 = vfmaq_f32(vld1q_f32(mid2 + i + 8), k2, vd2); a1 = vfmaq_f32(vld1q_f32(mid2 + i + 12), k3, vd2);
        store_pair(row2 + i + 8, a0, a1); s22 = vfmaq_f32(s22, a0, q2); s23 = vfmaq_f32(s23, a1, q3);
        a0 = vfmaq_f32(vld1q_f32(mid3 + i + 8), k2, vd3); a1 = vfmaq_f32(vld1q_f32(mid3 + i + 12), k3, vd3);
        store_pair(row3 + i + 8, a0, a1); s32 = vfmaq_f32(s32, a0, q2); s33 = vfmaq_f32(s33, a1, q3);
    }
    attn_out[j0 + 0] = red4(s00, s01, s02, s03) * scale;
    attn_out[j0 + 1] = red4(s10, s11, s12, s13) * scale;
    attn_out[j0 + 2] = red4(s20, s21, s22, s23) * scale;
    attn_out[j0 + 3] = red4(s30, s31, s32, s33) * scale;
}

static inline void fg_gdn_prfm_slab4(const float * s_in, int64_t j_next, int64_t S_v) {
    if (j_next >= S_v) return;
    const size_t row_bytes = (size_t) S_v * sizeof(float);
    const uint8_t * base = reinterpret_cast<const uint8_t *>(s_in + j_next * S_v);
    for (int r = 0; r < 4; ++r) {
        const uint8_t * rp = base + (size_t) r * row_bytes;
        for (size_t off = 0; off < row_bytes; off += 64) {
            fg_prfm_l1strm(rp + off);
        }
    }
}

// Exact 2-pass 4-row-interleaved NEON Gated DeltaNet step (bitwise-identical to ggml_gated_delta_net
// on AArch64 NEON with GGML_F32_STEP=16, GGML_F32_ARR=4; S_v must be a multiple of 16).
static inline void fg_gdn_step_x4_from(
    float * s_out, const float * s_in,
    const float * q_d, const float * k_d, const float * v_d,
    float g, float beta_val, int64_t S_v, float * attn_out,
    bool stage_tmp = true) {
    const float scale = 1.0f / sqrtf((float) S_v);
    const float32x4_t vg = vdupq_n_f32(expf(g));
    const int n = (int) S_v;
    const bool use_stnp = stage_tmp && (((uintptr_t) s_out & 15u) == 0) && ((n & 7) == 0);
    alignas(64) float tmp0[128], tmp1[128], tmp2[128], tmp3[128];
    for (int64_t j0 = 0; j0 < S_v; j0 += 4) {
        fg_gdn_prfm_slab4(s_in, j0 + 4, S_v);
        float * row0 = s_out + (j0 + 0) * S_v;
        float * row1 = s_out + (j0 + 1) * S_v;
        float * row2 = s_out + (j0 + 2) * S_v;
        float * row3 = s_out + (j0 + 3) * S_v;
        const float * rin0 = s_in + (j0 + 0) * S_v;
        const float * rin1 = s_in + (j0 + 1) * S_v;
        const float * rin2 = s_in + (j0 + 2) * S_v;
        const float * rin3 = s_in + (j0 + 3) * S_v;
        float * mid0 = stage_tmp ? tmp0 : row0;
        float * mid1 = stage_tmp ? tmp1 : row1;
        float * mid2 = stage_tmp ? tmp2 : row2;
        float * mid3 = stage_tmp ? tmp3 : row3;
        if (use_stnp) {
            fg_gdn_slab4_step<true>(row0, row1, row2, row3, mid0, mid1, mid2, mid3,
                                    rin0, rin1, rin2, rin3, q_d, k_d, v_d, vg, beta_val, scale, j0, n, attn_out);
        } else {
            fg_gdn_slab4_step<false>(row0, row1, row2, row3, mid0, mid1, mid2, mid3,
                                     rin0, rin1, rin2, rin3, q_d, k_d, v_d, vg, beta_val, scale, j0, n, attn_out);
        }
    }
}

// Row-slab fused multi-step linear GDN (S_v <= 128, m >= 1): loops j0 outer, step t inner so a
// single 2 KiB L1D slab holds all m steps (reads s_in ONCE, streams s_out ONCE via stnp, bitwise-identical).
static inline void fg_gdn_steps_x4_linear(
    float * s_out, const float * s_in,
    const float * const * q_ptrs, const float * const * k_ptrs, const float * const * v_ptrs,
    const float * g_vals, const float * b_vals, float * const * aout_ptrs,
    int m, int64_t S_v) {
    const float scale = 1.0f / sqrtf((float) S_v);
    const int n = (int) S_v;
    const bool use_stnp = (((uintptr_t) s_out & 15u) == 0) && ((n & 7) == 0);
    float32x4_t vgs[16];
    for (int t = 0; t < m; ++t) {
        vgs[t] = vdupq_n_f32(expf(g_vals[t]));
    }
    alignas(64) float cur[4][128];
    for (int64_t j0 = 0; j0 < S_v; j0 += 4) {
        fg_gdn_prfm_slab4(s_in, j0 + 4, S_v);
        const float * in0 = s_in + (j0 + 0) * S_v;
        const float * in1 = s_in + (j0 + 1) * S_v;
        const float * in2 = s_in + (j0 + 2) * S_v;
        const float * in3 = s_in + (j0 + 3) * S_v;
        float * out0 = s_out + (j0 + 0) * S_v;
        float * out1 = s_out + (j0 + 1) * S_v;
        float * out2 = s_out + (j0 + 2) * S_v;
        float * out3 = s_out + (j0 + 3) * S_v;
        for (int t = 0; t < m; ++t) {
            const float * rin0 = (t == 0) ? in0 : cur[0];
            const float * rin1 = (t == 0) ? in1 : cur[1];
            const float * rin2 = (t == 0) ? in2 : cur[2];
            const float * rin3 = (t == 0) ? in3 : cur[3];
            const bool is_last = (t == m - 1);
            float * row0 = is_last ? out0 : cur[0];
            float * row1 = is_last ? out1 : cur[1];
            float * row2 = is_last ? out2 : cur[2];
            float * row3 = is_last ? out3 : cur[3];
            if (is_last && use_stnp) {
                fg_gdn_slab4_step<true>(row0, row1, row2, row3, cur[0], cur[1], cur[2], cur[3],
                                        rin0, rin1, rin2, rin3,
                                        q_ptrs ? q_ptrs[t] : nullptr, k_ptrs[t], v_ptrs[t],
                                        vgs[t], b_vals[t], scale, j0, n,
                                        aout_ptrs ? aout_ptrs[t] : nullptr);
            } else {
                fg_gdn_slab4_step<false>(row0, row1, row2, row3, cur[0], cur[1], cur[2], cur[3],
                                         rin0, rin1, rin2, rin3,
                                         q_ptrs ? q_ptrs[t] : nullptr, k_ptrs[t], v_ptrs[t],
                                         vgs[t], b_vals[t], scale, j0, n,
                                         aout_ptrs ? aout_ptrs[t] : nullptr);
            }
        }
    }
}

// Row-slab fused tree-verify GDN (T <= FG_GRAPH_SLOTS, S_v <= 128): keeps all branch states in
// 14 KiB of L1D stack instead of 448 KiB of heap/L2 buffers (100% bitwise-identical).
static inline void fg_gdn_steps_x4_tree(
    float * s_out, const float * s_in,
    const float * const * q_ptrs, const float * const * k_ptrs, const float * const * v_ptrs,
    const float * g_vals, const float * b_vals, float * const * aout_ptrs,
    const int32_t * parent, const int32_t * branch_slot, int primary_leaf,
    int T, int64_t S_v) {
    const float scale = 1.0f / sqrtf((float) S_v);
    const int n = (int) S_v;
    const bool use_stnp = (s_out != s_in) && (((uintptr_t) s_out & 15u) == 0) && ((n & 7) == 0);
    float32x4_t vgs[FG_GRAPH_SLOTS];
    for (int t = 0; t < T; ++t) {
        vgs[t] = vdupq_n_f32(expf(g_vals[t]));
    }
    alignas(64) float cur[4][128];
    alignas(64) float br[FG_GRAPH_SLOTS][4][128];
    for (int64_t j0 = 0; j0 < S_v; j0 += 4) {
        fg_gdn_prfm_slab4(s_in, j0 + 4, S_v);
        const float * in0 = s_in + (j0 + 0) * S_v;
        const float * in1 = s_in + (j0 + 1) * S_v;
        const float * in2 = s_in + (j0 + 2) * S_v;
        const float * in3 = s_in + (j0 + 3) * S_v;
        float * out0 = s_out + (j0 + 0) * S_v;
        float * out1 = s_out + (j0 + 1) * S_v;
        float * out2 = s_out + (j0 + 2) * S_v;
        float * out3 = s_out + (j0 + 3) * S_v;
        for (int t = 0; t < T; ++t) {
            const int32_t par = parent[t];
            const float * rin0 = (par < 0) ? in0 : br[branch_slot[par]][0];
            const float * rin1 = (par < 0) ? in1 : br[branch_slot[par]][1];
            const float * rin2 = (par < 0) ? in2 : br[branch_slot[par]][2];
            const float * rin3 = (par < 0) ? in3 : br[branch_slot[par]][3];
            const int32_t my_slot = branch_slot[t];
            const bool is_prim = (t == primary_leaf);
            const bool direct_out = is_prim && my_slot < 0;
            float * row0 = (my_slot >= 0) ? br[my_slot][0] : (direct_out ? out0 : cur[0]);
            float * row1 = (my_slot >= 0) ? br[my_slot][1] : (direct_out ? out1 : cur[1]);
            float * row2 = (my_slot >= 0) ? br[my_slot][2] : (direct_out ? out2 : cur[2]);
            float * row3 = (my_slot >= 0) ? br[my_slot][3] : (direct_out ? out3 : cur[3]);
            float * mid0 = direct_out ? cur[0] : row0;
            float * mid1 = direct_out ? cur[1] : row1;
            float * mid2 = direct_out ? cur[2] : row2;
            float * mid3 = direct_out ? cur[3] : row3;
            if (direct_out && use_stnp) {
                fg_gdn_slab4_step<true>(row0, row1, row2, row3, mid0, mid1, mid2, mid3,
                                        rin0, rin1, rin2, rin3,
                                        q_ptrs[t], k_ptrs[t], v_ptrs[t],
                                        vgs[t], b_vals[t], scale, j0, n, aout_ptrs[t]);
            } else {
                fg_gdn_slab4_step<false>(row0, row1, row2, row3, mid0, mid1, mid2, mid3,
                                         rin0, rin1, rin2, rin3,
                                         q_ptrs[t], k_ptrs[t], v_ptrs[t],
                                         vgs[t], b_vals[t], scale, j0, n, aout_ptrs[t]);
            }
        }
    }
}

// Fused GDN alpha gate: dst[h, t] = softplus(alpha[h, t] + dt[h]) * ssm_a[h].
// Replaces ggml_add + ggml_softplus + ggml_mul (3 barriers -> 1 op across 30 GDN layers).
// src = {alpha [H, T, S] F32, ssm_dt [H] F32, ssm_a [H] F32}. dst = [1, H, T, S] F32.
static void fg_gdn_alpha_gate_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * alpha = dst->src[0];
    const ggml_tensor * dt    = dst->src[1];
    const ggml_tensor * sa    = dst->src[2];
    const int64_t H = alpha->ne[0];
    const int64_t T = alpha->ne[1] * alpha->ne[2];
    const float * ap  = (const float *) alpha->data;
    const float * dtp = (const float *) dt->data;
    const float * sap = (const float *) sa->data;
    float * dp        = (float *) dst->data;
    if (T <= 8) {
        if (ith != 0) return;
        for (int64_t t = 0; t < T; ++t) {
            const float * ar = ap + t * H;
            float * dr       = dp + t * H;
            for (int64_t h = 0; h < H; ++h) {
                const float x = ar[h] + dtp[h];
                const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                dr[h] = sp * sap[h];
            }
        }
        return;
    }
    const int64_t t0 = T * ith / nth;
    const int64_t t1 = T * (ith + 1) / nth;
    for (int64_t t = t0; t < t1; ++t) {
        const float * ar = ap + t * H;
        float * dr       = dp + t * H;
        for (int64_t h = 0; h < H; ++h) {
            const float x = ar[h] + dtp[h];
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            dr[h] = sp * sap[h];
        }
    }
}

// Megafusion 4.5: Fused ssm_beta + ssm_alpha ([K -> 2*HV]) + sigmoid(beta) + softplus(alpha + dt) * a
// in ONE NEON pass (quantizes/reads attn_in ONCE instead of twice, eliminates 180 graph nodes & barriers!).
// src = {w_beta [K, HV], w_alpha [K, HV], x [K, T], dt [HV], sa [HV]}.
// dst = flat 1D F32 [2 * HV * T]: [0..HV*T) = beta_sigmoid, [HV*T..2*HV*T) = gate.
static inline bool fg_ssm_beta_alpha_supported(
    const ggml_tensor * wb, const ggml_tensor * wa, const ggml_tensor * x,
    const ggml_tensor * dt, const ggml_tensor * sa) {
    if (!wb || !wa || !x || !dt || !sa) return false;
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) return false;
    if (dt->type != GGML_TYPE_F32 || sa->type != GGML_TYPE_F32) return false;
    if (wb->type != wa->type || wb->ne[0] != wa->ne[0] || wb->ne[1] != wa->ne[1]) return false;
    if (wb->ne[0] != x->ne[0] || (wb->ne[0] & 31) != 0 || wb->ne[0] > 4096) return false;
    if ((wb->ne[1] & 3) != 0 || wb->ne[1] <= 0 || wb->ne[1] > 128) return false;
    return wb->type == GGML_TYPE_Q8_0 || wb->type == GGML_TYPE_F32 ||
           wb->type == GGML_TYPE_F16  || wb->type == GGML_TYPE_BF16;
}

static void fg_ssm_beta_alpha_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * wb = dst->src[0];
    const ggml_tensor * wa = dst->src[1];
    const ggml_tensor * x  = dst->src[2];
    const ggml_tensor * dt = dst->src[3];
    const ggml_tensor * sa = dst->src[4];
    const int64_t K  = wb->ne[0];
    const int64_t HV = wb->ne[1];
    const int64_t T  = x->ne[1];
    const int64_t t0 = T * ith / nth;
    const int64_t t1 = T * (ith + 1) / nth;
    if (t0 >= t1) return;

    const float * xbase  = (const float *) x->data;
    const float * dtp    = (const float *) dt->data;
    const float * sap    = (const float *) sa->data;
    float * beta_out     = (float *) dst->data;
    float * gate_out     = beta_out + (size_t) HV * (size_t) T;

    auto finish_gate = [&](float * dst_g, const float * raw_a) {
        for (int64_t h = 0; h < HV; ++h) {
            const float v = raw_a[h] + dtp[h];
            const float sp = (v > 20.0f) ? v : log1pf(expf(v));
            dst_g[h] = sp * sap[h];
        }
    };

    if (wb->type == GGML_TYPE_Q8_0) {
        const int64_t nb = K / 32;
        const bool rep_b = fg_is_repacked(wb);
        const bool rep_a = fg_is_repacked(wa);
        alignas(64) int8_t qx[4096];
        alignas(64) float  dx[128];
        alignas(64) float  abuf[128];
        auto dot_q80_mat = [&](const ggml_tensor * w, bool rep, float * out_row, bool apply_sig) {
            if (rep) {
                const fg_block_q8_0x4 * wrp = (const fg_block_q8_0x4 *) w->data;
                for (int64_t r = 0; r < HV; r += 4) {
                    const fg_block_q8_0x4 * brow = wrp + (size_t) (r / 4) * (size_t) nb;
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (int64_t b = 0; b < nb; ++b) {
                        const fg_block_q8_0x4 & blk = brow[b];
                        const int8x16_t q0 = vld1q_s8(qx + b * 32 +  0);
                        const int8x16_t q1 = vld1q_s8(qx + b * 32 + 16);
                        const int8x16_t xk0 = vcombine_s8(vget_low_s8(q0),  vget_low_s8(q0));
                        const int8x16_t xk1 = vcombine_s8(vget_high_s8(q0), vget_high_s8(q0));
                        const int8x16_t xk2 = vcombine_s8(vget_low_s8(q1),  vget_low_s8(q1));
                        const int8x16_t xk3 = vcombine_s8(vget_high_s8(q1), vget_high_s8(q1));
                        int32x4_t s01 = vdupq_n_s32(0);
                        int32x4_t s23 = vdupq_n_s32(0);
                        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(blk.qs +   0), xk0);
                        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(blk.qs +  16), xk0);
                        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(blk.qs +  32), xk1);
                        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(blk.qs +  48), xk1);
                        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(blk.qs +  64), xk2);
                        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(blk.qs +  80), xk2);
                        s01 = fg_neon_dot_s8x16(s01, vld1q_s8(blk.qs +  96), xk3);
                        s23 = fg_neon_dot_s8x16(s23, vld1q_s8(blk.qs + 112), xk3);
                        const int32x4_t isum = vpaddq_s32(s01, s23);
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(isum), vmulq_f32(vdupq_n_f32(dx[b]), fg_neon_load_f16x4(blk.d)));
                    }
                    vst1q_f32(out_row + r, apply_sig ? fg_neon_sigmoid_f32x4(acc) : acc);
                }
            } else {
                const fg_block_q8_0 * wraw = (const fg_block_q8_0 *) w->data;
                for (int64_t r = 0; r < HV; r += 4) {
                    const fg_block_q8_0 * r0 = wraw + (size_t) (r + 0) * (size_t) nb;
                    const fg_block_q8_0 * r1 = wraw + (size_t) (r + 1) * (size_t) nb;
                    const fg_block_q8_0 * r2 = wraw + (size_t) (r + 2) * (size_t) nb;
                    const fg_block_q8_0 * r3 = wraw + (size_t) (r + 3) * (size_t) nb;
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (int64_t b = 0; b < nb; ++b) {
                        const int8x16_t q0 = vld1q_s8(qx + b * 32 +  0);
                        const int8x16_t q1 = vld1q_s8(qx + b * 32 + 16);
                        const int32x4_t z = vdupq_n_s32(0);
                        const int32x4_t s0 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(r0[b].qs), q0), vld1q_s8(r0[b].qs + 16), q1);
                        const int32x4_t s1 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(r1[b].qs), q0), vld1q_s8(r1[b].qs + 16), q1);
                        const int32x4_t s2 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(r2[b].qs), q0), vld1q_s8(r2[b].qs + 16), q1);
                        const int32x4_t s3 = fg_neon_dot_s8x16(fg_neon_dot_s8x16(z, vld1q_s8(r3[b].qs), q0), vld1q_s8(r3[b].qs + 16), q1);
                        const int32x4_t isum = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                        ggml_fp16_t ds[4];
                        std::memcpy(&ds[0], &r0[b].d, sizeof(ggml_fp16_t));
                        std::memcpy(&ds[1], &r1[b].d, sizeof(ggml_fp16_t));
                        std::memcpy(&ds[2], &r2[b].d, sizeof(ggml_fp16_t));
                        std::memcpy(&ds[3], &r3[b].d, sizeof(ggml_fp16_t));
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(isum), vmulq_f32(vdupq_n_f32(dx[b]), fg_neon_load_f16x4(ds)));
                    }
                    vst1q_f32(out_row + r, apply_sig ? fg_neon_sigmoid_f32x4(acc) : acc);
                }
            }
        };
        for (int64_t t = t0; t < t1; ++t) {
            const float * xp = xbase + (size_t) t * (size_t) K;
            for (int64_t b = 0; b < nb; ++b) {
                const int64_t i = b * 32;
                const float32x4_t y0 = vld1q_f32(xp + i +  0), y1 = vld1q_f32(xp + i +  4);
                const float32x4_t y2 = vld1q_f32(xp + i +  8), y3 = vld1q_f32(xp + i + 12);
                const float32x4_t y4 = vld1q_f32(xp + i + 16), y5 = vld1q_f32(xp + i + 20);
                const float32x4_t y6 = vld1q_f32(xp + i + 24), y7 = vld1q_f32(xp + i + 28);
                const float32x4_t m0 = vmaxq_f32(vabsq_f32(y0), vabsq_f32(y1));
                const float32x4_t m1 = vmaxq_f32(vabsq_f32(y2), vabsq_f32(y3));
                const float32x4_t m2 = vmaxq_f32(vabsq_f32(y4), vabsq_f32(y5));
                const float32x4_t m3 = vmaxq_f32(vabsq_f32(y6), vabsq_f32(y7));
                const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
                const float d_raw = amax / 127.0f;
                const float id = (d_raw != 0.0f) ? (1.0f / d_raw) : 0.0f;
                dx[b] = fg_neon_round_f16(d_raw);
                const float32x4_t vid = vdupq_n_f32(id);
                const int8x16_t q0 = vcombine_s8(
                    vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y0, vid))),
                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y1, vid))))),
                    vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y2, vid))),
                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y3, vid))))));
                const int8x16_t q1 = vcombine_s8(
                    vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y4, vid))),
                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y5, vid))))),
                    vqmovn_s16(vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y6, vid))),
                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(y7, vid))))));
                vst1q_s8(qx + i +  0, q0);
                vst1q_s8(qx + i + 16, q1);
            }
            dot_q80_mat(wb, rep_b, beta_out + (size_t) t * (size_t) HV, true);
            dot_q80_mat(wa, rep_a, abuf, false);
            finish_gate(gate_out + (size_t) t * (size_t) HV, abuf);
        }
        return;
    }

    if (wb->type == GGML_TYPE_F32) {
        const float * wbp = (const float *) wb->data;
        const float * wap = (const float *) wa->data;
        alignas(64) float abuf[128];
        auto dot_f32 = [&](const float * wp, const float * xp, float * out_row, bool apply_sig) {
            for (int64_t r = 0; r < HV; r += 4) {
                const float * r0 = wp + (size_t) (r + 0) * (size_t) K;
                const float * r1 = wp + (size_t) (r + 1) * (size_t) K;
                const float * r2 = wp + (size_t) (r + 2) * (size_t) K;
                const float * r3 = wp + (size_t) (r + 3) * (size_t) K;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                for (int64_t i = 0; i < K; i += 8) {
                    const float32x4_t x0 = vld1q_f32(xp + i + 0);
                    const float32x4_t x1 = vld1q_f32(xp + i + 4);
                    a0 = vfmaq_f32(vfmaq_f32(a0, x0, vld1q_f32(r0 + i + 0)), x1, vld1q_f32(r0 + i + 4));
                    a1 = vfmaq_f32(vfmaq_f32(a1, x0, vld1q_f32(r1 + i + 0)), x1, vld1q_f32(r1 + i + 4));
                    a2 = vfmaq_f32(vfmaq_f32(a2, x0, vld1q_f32(r2 + i + 0)), x1, vld1q_f32(r2 + i + 4));
                    a3 = vfmaq_f32(vfmaq_f32(a3, x0, vld1q_f32(r3 + i + 0)), x1, vld1q_f32(r3 + i + 4));
                }
                const float32x4_t sum = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
                vst1q_f32(out_row + r, apply_sig ? fg_neon_sigmoid_f32x4(sum) : sum);
            }
        };
        for (int64_t t = t0; t < t1; ++t) {
            const float * xp = xbase + (size_t) t * (size_t) K;
            dot_f32(wbp, xp, beta_out + (size_t) t * (size_t) HV, true);
            dot_f32(wap, xp, abuf, false);
            finish_gate(gate_out + (size_t) t * (size_t) HV, abuf);
        }
        return;
    }

    if (wb->type == GGML_TYPE_F16 || wb->type == GGML_TYPE_BF16) {
        const bool is_f16 = (wb->type == GGML_TYPE_F16);
        const uint16_t * wbp = (const uint16_t *) wb->data;
        const uint16_t * wap = (const uint16_t *) wa->data;
        alignas(64) float abuf[128];
        auto load4 = [is_f16](const uint16_t * p) -> float32x4_t {
            if (is_f16) return fg_neon_load_f16x4((const ggml_fp16_t *) p);
            return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
        };
        auto dot_16 = [&](const uint16_t * wp, const float * xp, float * out_row, bool apply_sig) {
            for (int64_t r = 0; r < HV; r += 4) {
                const uint16_t * r0 = wp + (size_t) (r + 0) * (size_t) K;
                const uint16_t * r1 = wp + (size_t) (r + 1) * (size_t) K;
                const uint16_t * r2 = wp + (size_t) (r + 2) * (size_t) K;
                const uint16_t * r3 = wp + (size_t) (r + 3) * (size_t) K;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                for (int64_t i = 0; i < K; i += 8) {
                    const float32x4_t x0 = vld1q_f32(xp + i + 0);
                    const float32x4_t x1 = vld1q_f32(xp + i + 4);
                    a0 = vfmaq_f32(vfmaq_f32(a0, x0, load4(r0 + i + 0)), x1, load4(r0 + i + 4));
                    a1 = vfmaq_f32(vfmaq_f32(a1, x0, load4(r1 + i + 0)), x1, load4(r1 + i + 4));
                    a2 = vfmaq_f32(vfmaq_f32(a2, x0, load4(r2 + i + 0)), x1, load4(r2 + i + 4));
                    a3 = vfmaq_f32(vfmaq_f32(a3, x0, load4(r3 + i + 0)), x1, load4(r3 + i + 4));
                }
                const float32x4_t sum = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
                vst1q_f32(out_row + r, apply_sig ? fg_neon_sigmoid_f32x4(sum) : sum);
            }
        };
        for (int64_t t = t0; t < t1; ++t) {
            const float * xp = xbase + (size_t) t * (size_t) K;
            dot_16(wbp, xp, beta_out + (size_t) t * (size_t) HV, true);
            dot_16(wap, xp, abuf, false);
            finish_gate(gate_out + (size_t) t * (size_t) HV, abuf);
        }
    }
}

// (fg_qsa_k_write_and_pool_op and fg_qsa_pool_write_op live below #endif // __ARM_NEON so compact indexer works on all arches.)

// Fused NEON 4-tap depthwise conv1d + SiLU + in-place conv state update (vmode != 1).
// Replaces ggml_transpose + ggml_concat + ggml_ssm_conv + ggml_silu + ggml_cpy in ONE streaming pass!
// src = {qkv_mixed [CONV_CH, T] (contiguous or strided nb[1]), conv_state [3 * CONV_CH, 1], conv_kernel [4, CONV_CH]}.
// ud = (void *)(uintptr_t) fresh_flag (1 if rs_z >= 0 -> treat old conv_state as zeros, else 0).
static void fg_ssm_conv_silu_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const ggml_tensor * qkv   = dst->src[0];
    ggml_tensor * cstate      = dst->src[1];
    const ggml_tensor * ckern = dst->src[2];
    const int64_t ch_tot = dst->ne[0];
    const int64_t T      = dst->ne[1];
    const bool fresh     = ((uintptr_t) ud) != 0;
    const size_t qkv_nb1 = qkv->nb[1];
    const char * qbase   = (const char *) qkv->data;
    float * sbase        = (float *) cstate->data;
    const float * wbase  = (const float *) ckern->data;
    float * dbase        = (float *) dst->data;

    // Split channels across threads in multiples of 4 (each 4-channel group is 100% independent).
    const int64_t ng = ch_tot / 4;
    const int64_t g0 = ng * ith / nth;
    const int64_t g1 = ng * (ith + 1) / nth;
    const int64_t ch0 = g0 * 4;
    const int64_t ch1 = (ith == nth - 1) ? ch_tot : (g1 * 4);

    // For prefill (T >= 16), tile channels in 256-float L1-resident blocks and walk `t` OUTER
    // so every token streams `qkv[t]` and `dst[t]` contiguously instead of thrashing 48 KiB strides.
    if (T >= 16) {
        constexpr int64_t CB = 256;
        alignas(64) float s0_b[CB], s1_b[CB], s2_b[CB];
        alignas(64) float w0_b[CB], w1_b[CB], w2_b[CB], w3_b[CB];
        for (int64_t cb0 = ch0; cb0 < ch1; cb0 += CB) {
            const int64_t cb1 = std::min<int64_t>(cb0 + CB, ch1);
            const int64_t cn = cb1 - cb0;
            const int64_t cn4 = cn & ~int64_t(3);
            for (int64_t i = 0; i < cn4; i += 4) {
                const float32x4x4_t w4 = vld4q_f32(wbase + (cb0 + i) * 4);
                vst1q_f32(w0_b + i, w4.val[0]);
                vst1q_f32(w1_b + i, w4.val[1]);
                vst1q_f32(w2_b + i, w4.val[2]);
                vst1q_f32(w3_b + i, w4.val[3]);
                if (fresh) {
                    const float32x4_t z = vdupq_n_f32(0.0f);
                    vst1q_f32(s0_b + i, z);
                    vst1q_f32(s1_b + i, z);
                    vst1q_f32(s2_b + i, z);
                } else {
                    const float32x4x3_t st3 = vld3q_f32(sbase + (cb0 + i) * 3);
                    vst1q_f32(s0_b + i, st3.val[0]);
                    vst1q_f32(s1_b + i, st3.val[1]);
                    vst1q_f32(s2_b + i, st3.val[2]);
                }
            }
            for (int64_t i = cn4; i < cn; ++i) {
                const int64_t c = cb0 + i;
                w0_b[i] = wbase[c * 4 + 0]; w1_b[i] = wbase[c * 4 + 1];
                w2_b[i] = wbase[c * 4 + 2]; w3_b[i] = wbase[c * 4 + 3];
                s0_b[i] = fresh ? 0.0f : sbase[c * 3 + 0];
                s1_b[i] = fresh ? 0.0f : sbase[c * 3 + 1];
                s2_b[i] = fresh ? 0.0f : sbase[c * 3 + 2];
            }
            // For t = 0..2, history taps come from initial state s0_b..s2_b and early xrows;
            // for t >= 3, all 4 taps read directly from qbase[t-3..t] with ZERO state-shift stores!
            for (int64_t t = 0; t < T; ++t) {
                const float * xrow = (const float *) (qbase + (size_t) t * qkv_nb1) + cb0;
                const float * r0p = (t >= 3) ? ((const float *) (qbase + (size_t) (t - 3) * qkv_nb1) + cb0)
                                             : (t == 0 ? s0_b : (t == 1 ? s1_b : s2_b));
                const float * r1p = (t >= 2) ? ((const float *) (qbase + (size_t) (t - 2) * qkv_nb1) + cb0)
                                             : (t == 0 ? s1_b : s2_b);
                const float * r2p = (t >= 1) ? ((const float *) (qbase + (size_t) (t - 1) * qkv_nb1) + cb0)
                                             : s2_b;
                float * drow = dbase + (size_t) t * (size_t) ch_tot + cb0;
                int64_t i = 0;
                for (; i + 8 <= cn4; i += 8) {
                    float32x4_t a0 = vmulq_f32(vld1q_f32(r0p + i + 0), vld1q_f32(w0_b + i + 0));
                    float32x4_t a1 = vmulq_f32(vld1q_f32(r0p + i + 4), vld1q_f32(w0_b + i + 4));
                    a0 = vfmaq_f32(a0, vld1q_f32(r1p + i + 0), vld1q_f32(w1_b + i + 0));
                    a1 = vfmaq_f32(a1, vld1q_f32(r1p + i + 4), vld1q_f32(w1_b + i + 4));
                    a0 = vfmaq_f32(a0, vld1q_f32(r2p + i + 0), vld1q_f32(w2_b + i + 0));
                    a1 = vfmaq_f32(a1, vld1q_f32(r2p + i + 4), vld1q_f32(w2_b + i + 4));
                    a0 = vfmaq_f32(a0, vld1q_f32(xrow + i + 0), vld1q_f32(w3_b + i + 0));
                    a1 = vfmaq_f32(a1, vld1q_f32(xrow + i + 4), vld1q_f32(w3_b + i + 4));
                    vst1q_f32(drow + i + 0, vmulq_f32(a0, fg_neon_sigmoid_f32x4(a0)));
                    vst1q_f32(drow + i + 4, vmulq_f32(a1, fg_neon_sigmoid_f32x4(a1)));
                }
                for (; i < cn4; i += 4) {
                    float32x4_t acc = vmulq_f32(vld1q_f32(r0p + i), vld1q_f32(w0_b + i));
                    acc = vfmaq_f32(acc, vld1q_f32(r1p + i), vld1q_f32(w1_b + i));
                    acc = vfmaq_f32(acc, vld1q_f32(r2p + i), vld1q_f32(w2_b + i));
                    acc = vfmaq_f32(acc, vld1q_f32(xrow + i), vld1q_f32(w3_b + i));
                    vst1q_f32(drow + i, vmulq_f32(acc, fg_neon_sigmoid_f32x4(acc)));
                }
                for (int64_t j = cn4; j < cn; ++j) {
                    const float acc = r0p[j] * w0_b[j] + r1p[j] * w1_b[j] + r2p[j] * w2_b[j] + xrow[j] * w3_b[j];
                    drow[j] = acc / (1.0f + expf(-acc));
                }
            }
            const float * f0 = (const float *) (qbase + (size_t) (T - 3) * qkv_nb1) + cb0;
            const float * f1 = (const float *) (qbase + (size_t) (T - 2) * qkv_nb1) + cb0;
            const float * f2 = (const float *) (qbase + (size_t) (T - 1) * qkv_nb1) + cb0;
            for (int64_t i = 0; i < cn4; i += 4) {
                float32x4x3_t st_out;
                st_out.val[0] = vld1q_f32(f0 + i);
                st_out.val[1] = vld1q_f32(f1 + i);
                st_out.val[2] = vld1q_f32(f2 + i);
                vst3q_f32(sbase + (cb0 + i) * 3, st_out);
            }
            for (int64_t i = cn4; i < cn; ++i) {
                const int64_t c = cb0 + i;
                sbase[c * 3 + 0] = f0[i];
                sbase[c * 3 + 1] = f1[i];
                sbase[c * 3 + 2] = f2[i];
            }
        }
        return;
    }

    int64_t ch = ch0;
    for (; ch + 4 <= ch1; ch += 4) {
        // Load 4 taps x 4 channels of kernel via one vld4q_f32 (deinterleaves [4, 4] -> w0..w3).
        const float32x4x4_t w4 = vld4q_f32(wbase + ch * 4);
        float32x4_t s0, s1, s2;
        if (fresh) {
            s0 = s1 = s2 = vdupq_n_f32(0.0f);
        } else {
            const float32x4x3_t st3 = vld3q_f32(sbase + ch * 3);
            s0 = st3.val[0];
            s1 = st3.val[1];
            s2 = st3.val[2];
        }
        for (int64_t t = 0; t < T; ++t) {
            const float * xptr = (const float *) (qbase + (size_t) t * qkv_nb1) + ch;
            const float32x4_t x = vld1q_f32(xptr);
            float32x4_t acc = vmulq_f32(s0, w4.val[0]);
            acc = vfmaq_f32(acc, s1, w4.val[1]);
            acc = vfmaq_f32(acc, s2, w4.val[2]);
            acc = vfmaq_f32(acc, x,  w4.val[3]);
            const float32x4_t y = vmulq_f32(acc, fg_neon_sigmoid_f32x4(acc));
            vst1q_f32(dbase + (size_t) t * (size_t) ch_tot + ch, y);
            s0 = s1;
            s1 = s2;
            s2 = x;
        }
        float32x4x3_t st_out;
        st_out.val[0] = s0;
        st_out.val[1] = s1;
        st_out.val[2] = s2;
        vst3q_f32(sbase + ch * 3, st_out);
    }
    for (; ch < ch1; ++ch) {
        const float w0 = wbase[ch * 4 + 0], w1 = wbase[ch * 4 + 1], w2 = wbase[ch * 4 + 2], w3 = wbase[ch * 4 + 3];
        float s0 = fresh ? 0.0f : sbase[ch * 3 + 0];
        float s1 = fresh ? 0.0f : sbase[ch * 3 + 1];
        float s2 = fresh ? 0.0f : sbase[ch * 3 + 2];
        for (int64_t t = 0; t < T; ++t) {
            const float x = ((const float *) (qbase + (size_t) t * qkv_nb1))[ch];
            const float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
            dbase[(size_t) t * (size_t) ch_tot + ch] = acc / (1.0f + expf(-acc));
            s0 = s1; s1 = s2; s2 = x;
        }
        sbase[ch * 3 + 0] = s0; sbase[ch * 3 + 1] = s1; sbase[ch * 3 + 2] = s2;
    }
}

// Megafusion 4.3: Fused 4-tap depthwise conv1d + SiLU + in-place conv state update + L2-norm(q, k) in ONE NEON pass!
// Eliminates 120 fg_l2_norm_op nodes & ~10 GiB DRAM traffic across DualPipe GDN layers.
// src = {qkv_mixed [CONV_CH, T], conv_state [3 * CONV_CH, 1], conv_kernel [4, CONV_CH]}.
// op_params[-1] = l2_ch_end (e.g. 2 * head_k_dim * num_k_heads = 4096), op_params[-2] = head_k_dim (128).
// ud = (void *)(uintptr_t) fresh_flag (1 if fresh -> zero initial conv state).
static void fg_ssm_conv_silu_l2_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const ggml_tensor * qkv   = dst->src[0];
    ggml_tensor * cstate      = dst->src[1];
    const ggml_tensor * ckern = dst->src[2];
    const int64_t ch_tot = dst->ne[0];
    const int64_t T      = dst->ne[1];
    const bool fresh     = ((uintptr_t) ud) != 0;
    const int32_t * op_i = (const int32_t *) dst->op_params;
    const int64_t l2_ch_end = (int64_t) op_i[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1];
    const int64_t head_d    = (int64_t) op_i[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 2];
    const size_t qkv_nb1 = qkv->nb[1];
    const char * qbase   = (const char *) qkv->data;
    float * sbase        = (float *) cstate->data;
    const float * wbase  = (const float *) ckern->data;
    float * dbase        = (float *) dst->data;

    const int64_t n_heads = ch_tot / head_d;
    const int64_t h0 = n_heads * ith / nth;
    const int64_t h1 = n_heads * (ith + 1) / nth;
    if (h0 >= h1) return;

    const float eps_n = EPS / (float) head_d;
    const float inv_sqrt_n = 1.0f / sqrtf((float) head_d);
    const double inv_hd = 1.0 / (double) head_d;

    alignas(64) float s0_b[256], s1_b[256], s2_b[256];
    alignas(64) float w0_b[256], w1_b[256], w2_b[256], w3_b[256];
    alignas(64) float tmp_b[256];

    for (int64_t h = h0; h < h1; ++h) {
        const int64_t cb0 = h * head_d;
        const bool do_l2 = (cb0 < l2_ch_end);
        for (int64_t i = 0; i < head_d; i += 4) {
            const float32x4x4_t w4 = vld4q_f32(wbase + (cb0 + i) * 4);
            vst1q_f32(w0_b + i, w4.val[0]);
            vst1q_f32(w1_b + i, w4.val[1]);
            vst1q_f32(w2_b + i, w4.val[2]);
            vst1q_f32(w3_b + i, w4.val[3]);
            if (fresh) {
                const float32x4_t z = vdupq_n_f32(0.0f);
                vst1q_f32(s0_b + i, z);
                vst1q_f32(s1_b + i, z);
                vst1q_f32(s2_b + i, z);
            } else {
                const float32x4x3_t st3 = vld3q_f32(sbase + (cb0 + i) * 3);
                vst1q_f32(s0_b + i, st3.val[0]);
                vst1q_f32(s1_b + i, st3.val[1]);
                vst1q_f32(s2_b + i, st3.val[2]);
            }
        }
        for (int64_t t = 0; t < T; ++t) {
            const float * xrow = (const float *) (qbase + (size_t) t * qkv_nb1) + cb0;
            const float * r0p = (t >= 3) ? ((const float *) (qbase + (size_t) (t - 3) * qkv_nb1) + cb0)
                                         : (t == 0 ? s0_b : (t == 1 ? s1_b : s2_b));
            const float * r1p = (t >= 2) ? ((const float *) (qbase + (size_t) (t - 2) * qkv_nb1) + cb0)
                                         : (t == 0 ? s1_b : s2_b);
            const float * r2p = (t >= 1) ? ((const float *) (qbase + (size_t) (t - 1) * qkv_nb1) + cb0)
                                         : s2_b;
            float * drow = dbase + (size_t) t * (size_t) ch_tot + cb0;
            float * outp = do_l2 ? tmp_b : drow;
            for (int64_t i = 0; i < head_d; i += 8) {
                float32x4_t a0 = vmulq_f32(vld1q_f32(r0p + i + 0), vld1q_f32(w0_b + i + 0));
                float32x4_t a1 = vmulq_f32(vld1q_f32(r0p + i + 4), vld1q_f32(w0_b + i + 4));
                a0 = vfmaq_f32(a0, vld1q_f32(r1p + i + 0), vld1q_f32(w1_b + i + 0));
                a1 = vfmaq_f32(a1, vld1q_f32(r1p + i + 4), vld1q_f32(w1_b + i + 4));
                a0 = vfmaq_f32(a0, vld1q_f32(r2p + i + 0), vld1q_f32(w2_b + i + 0));
                a1 = vfmaq_f32(a1, vld1q_f32(r2p + i + 4), vld1q_f32(w2_b + i + 4));
                a0 = vfmaq_f32(a0, vld1q_f32(xrow + i + 0), vld1q_f32(w3_b + i + 0));
                a1 = vfmaq_f32(a1, vld1q_f32(xrow + i + 4), vld1q_f32(w3_b + i + 4));
                vst1q_f32(outp + i + 0, vmulq_f32(a0, fg_neon_sigmoid_f32x4(a0)));
                vst1q_f32(outp + i + 4, vmulq_f32(a1, fg_neon_sigmoid_f32x4(a1)));
            }
            if (do_l2) {
                const double mean = fg_neon_sum_sq_f64(tmp_b, head_d) * inv_hd;
                const float scale = (1.0f / sqrtf((float) mean + eps_n)) * inv_sqrt_n;
                const float32x4_t vs = vdupq_n_f32(scale);
                for (int64_t i = 0; i < head_d; i += 8) {
                    vst1q_f32(drow + i + 0, vmulq_f32(vld1q_f32(tmp_b + i + 0), vs));
                    vst1q_f32(drow + i + 4, vmulq_f32(vld1q_f32(tmp_b + i + 4), vs));
                }
            }
        }
        const float * f0 = (T >= 3) ? ((const float *) (qbase + (size_t) (T - 3) * qkv_nb1) + cb0)
                                    : (T == 1 ? s1_b : s2_b);
        const float * f1 = (T >= 2) ? ((const float *) (qbase + (size_t) (T - 2) * qkv_nb1) + cb0)
                                    : s2_b;
        const float * f2 = (const float *) (qbase + (size_t) (T - 1) * qkv_nb1) + cb0;
        for (int64_t i = 0; i < head_d; i += 4) {
            float32x4x3_t st_out;
            st_out.val[0] = vld1q_f32(f0 + i);
            st_out.val[1] = vld1q_f32(f1 + i);
            st_out.val[2] = vld1q_f32(f2 + i);
            vst3q_f32(sbase + (cb0 + i) * 3, st_out);
        }
    }
}

// NEON 4x4 block transpose of 128x128 matrix: dst[i, j] = src[j, i].
static inline void fg_transpose_128x128(float * dst, const float * src) {
    for (int64_t j = 0; j < 128; j += 4) {
        const float * s0 = src + (j + 0) * 128;
        const float * s1 = src + (j + 1) * 128;
        const float * s2 = src + (j + 2) * 128;
        const float * s3 = src + (j + 3) * 128;
        for (int64_t i = 0; i < 128; i += 4) {
            const float32x4_t r0 = vld1q_f32(s0 + i);
            const float32x4_t r1 = vld1q_f32(s1 + i);
            const float32x4_t r2 = vld1q_f32(s2 + i);
            const float32x4_t r3 = vld1q_f32(s3 + i);
            const float32x4_t t0 = vtrn1q_f32(r0, r1);
            const float32x4_t t1 = vtrn2q_f32(r0, r1);
            const float32x4_t t2 = vtrn1q_f32(r2, r3);
            const float32x4_t t3 = vtrn2q_f32(r2, r3);
            vst1q_f32(dst + (i + 0) * 128 + j, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
            vst1q_f32(dst + (i + 1) * 128 + j, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
            vst1q_f32(dst + (i + 2) * 128 + j, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
            vst1q_f32(dst + (i + 3) * 128 + j, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
        }
    }
}

// Pack A[M, 128] into 4-row-interleaved A_p[128 * M_pad] for 4x16 vfmaq_laneq_f32 outer-product SGEMM.
static inline void fg_gdn_pack_a4_128(float * Ap, const float * A, int64_t M) {
    int64_t m = 0;
    for (; m + 4 <= M; m += 4) {
        const float * a0 = A + (m + 0) * 128;
        const float * a1 = A + (m + 1) * 128;
        const float * a2 = A + (m + 2) * 128;
        const float * a3 = A + (m + 3) * 128;
        float * out = Ap + m * 128;
        for (int i = 0; i < 128; i += 4) {
            const float32x4_t r0 = vld1q_f32(a0 + i);
            const float32x4_t r1 = vld1q_f32(a1 + i);
            const float32x4_t r2 = vld1q_f32(a2 + i);
            const float32x4_t r3 = vld1q_f32(a3 + i);
            const float32x4_t t0 = vtrn1q_f32(r0, r1);
            const float32x4_t t1 = vtrn2q_f32(r0, r1);
            const float32x4_t t2 = vtrn1q_f32(r2, r3);
            const float32x4_t t3 = vtrn2q_f32(r2, r3);
            vst1q_f32(out + (i + 0) * 4, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
            vst1q_f32(out + (i + 1) * 4, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
            vst1q_f32(out + (i + 2) * 4, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
            vst1q_f32(out + (i + 3) * 4, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
        }
    }
}

// Fused 4x16 outer-product NEON FMA SGEMM over transposed state S_T[i, j] = S[j, i]:
// computes C1[m, j] = s1[m] * (A1[m] . S[j]) and C2[m, j] = s2[m] * (A2[m] . S[j]).
// Uses 5 loads per 16 FMAs (vs 8 loads/16 FMAs in 4x4 dot), zero vpaddq_f32 reductions,
// reuses pre-packed A1_p/A2_p from the chunk caller, and keeps each 128x16 strip of S_T (8 KiB)
// L1-hot across both A1 and A2.
static inline void fg_gdn_dual_mat_st_t_128(
    float * C1, float * C2,
    const float * A1_p, const float * A1, const float * s1,
    const float * A2_p, const float * A2, const float * s2,
    const float * S_T, int64_t M) {
    const int64_t M4 = M & ~int64_t(3);
    for (int64_t j = 0; j < 128; j += 16) {
        auto run_mat = [&](float * C, const float * Ap, const float * A_raw, const float * sc) {
            for (int64_t m = 0; m < M4; m += 4) {
                const float * ap = Ap + m * 128;
                float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                for (int i = 0; i < 128; ++i) {
                    const float32x4_t av = vld1q_f32(ap + i * 4);
                    const float * sr = S_T + i * 128 + j;
                    const float32x4_t b0 = vld1q_f32(sr + 0);
                    const float32x4_t b1 = vld1q_f32(sr + 4);
                    const float32x4_t b2 = vld1q_f32(sr + 8);
                    const float32x4_t b3 = vld1q_f32(sr + 12);
                    c00 = vfmaq_laneq_f32(c00, b0, av, 0); c01 = vfmaq_laneq_f32(c01, b1, av, 0); c02 = vfmaq_laneq_f32(c02, b2, av, 0); c03 = vfmaq_laneq_f32(c03, b3, av, 0);
                    c10 = vfmaq_laneq_f32(c10, b0, av, 1); c11 = vfmaq_laneq_f32(c11, b1, av, 1); c12 = vfmaq_laneq_f32(c12, b2, av, 1); c13 = vfmaq_laneq_f32(c13, b3, av, 1);
                    c20 = vfmaq_laneq_f32(c20, b0, av, 2); c21 = vfmaq_laneq_f32(c21, b1, av, 2); c22 = vfmaq_laneq_f32(c22, b2, av, 2); c23 = vfmaq_laneq_f32(c23, b3, av, 2);
                    c30 = vfmaq_laneq_f32(c30, b0, av, 3); c31 = vfmaq_laneq_f32(c31, b1, av, 3); c32 = vfmaq_laneq_f32(c32, b2, av, 3); c33 = vfmaq_laneq_f32(c33, b3, av, 3);
                }
                const float k0 = sc[m + 0], k1 = sc[m + 1], k2 = sc[m + 2], k3 = sc[m + 3];
                float * r0 = C + (m + 0) * 128 + j;
                float * r1 = C + (m + 1) * 128 + j;
                float * r2 = C + (m + 2) * 128 + j;
                float * r3 = C + (m + 3) * 128 + j;
                vst1q_f32(r0 + 0, vmulq_n_f32(c00, k0)); vst1q_f32(r0 + 4, vmulq_n_f32(c01, k0)); vst1q_f32(r0 + 8, vmulq_n_f32(c02, k0)); vst1q_f32(r0 + 12, vmulq_n_f32(c03, k0));
                vst1q_f32(r1 + 0, vmulq_n_f32(c10, k1)); vst1q_f32(r1 + 4, vmulq_n_f32(c11, k1)); vst1q_f32(r1 + 8, vmulq_n_f32(c12, k1)); vst1q_f32(r1 + 12, vmulq_n_f32(c13, k1));
                vst1q_f32(r2 + 0, vmulq_n_f32(c20, k2)); vst1q_f32(r2 + 4, vmulq_n_f32(c21, k2)); vst1q_f32(r2 + 8, vmulq_n_f32(c22, k2)); vst1q_f32(r2 + 12, vmulq_n_f32(c23, k2));
                vst1q_f32(r3 + 0, vmulq_n_f32(c30, k3)); vst1q_f32(r3 + 4, vmulq_n_f32(c31, k3)); vst1q_f32(r3 + 8, vmulq_n_f32(c32, k3)); vst1q_f32(r3 + 12, vmulq_n_f32(c33, k3));
            }
            for (int64_t m = M4; m < M; ++m) {
                const float * am = A_raw + m * 128;
                float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
                for (int i = 0; i < 128; ++i) {
                    const float a = am[i];
                    const float * sr = S_T + i * 128 + j;
                    c0 = vfmaq_n_f32(c0, vld1q_f32(sr + 0),  a);
                    c1 = vfmaq_n_f32(c1, vld1q_f32(sr + 4),  a);
                    c2 = vfmaq_n_f32(c2, vld1q_f32(sr + 8),  a);
                    c3 = vfmaq_n_f32(c3, vld1q_f32(sr + 12), a);
                }
                const float km = sc[m];
                float * rm = C + m * 128 + j;
                vst1q_f32(rm + 0, vmulq_n_f32(c0, km)); vst1q_f32(rm + 4, vmulq_n_f32(c1, km));
                vst1q_f32(rm + 8, vmulq_n_f32(c2, km)); vst1q_f32(rm + 12, vmulq_n_f32(c3, km));
            }
        };
        run_mat(C1, A1_p, A1, s1);
        run_mat(C2, A2_p, A2, s2);
    }
}

// 4x16 / 4x8 / 4x4 outer-product NEON FMA SGEMM for lower-triangular Gram matrix
// G[M, M] = A[M, 128] @ B[M, 128]^T (r <= t), reusing 4-row-interleaved packed Ap/Bp.
// Uses 5 loads per 16 FMAs with zero horizontal vpaddq_f32 reductions in the main body.
static inline void fg_gdn_gram_lower_128(
    float * G, int64_t ldg,
    const float * Ap, const float * A_raw,
    const float * Bp, const float * B_raw,
    int64_t M) {
    const int64_t M4 = M & ~int64_t(3);
    for (int64_t t = 0; t < M4; t += 4) {
        const float * ap = Ap + t * 128;
        float * g0 = G + (t + 0) * ldg;
        float * g1 = G + (t + 1) * ldg;
        float * g2 = G + (t + 2) * ldg;
        float * g3 = G + (t + 3) * ldg;
        int64_t r = 0;
        for (; r + 16 <= t + 4; r += 16) {
            const float * bp0 = Bp + (r + 0) * 128;
            const float * bp1 = Bp + (r + 4) * 128;
            const float * bp2 = Bp + (r + 8) * 128;
            const float * bp3 = Bp + (r + 12) * 128;
            float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
            float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
            float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
            float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
            for (int i = 0; i < 128; ++i) {
                const float32x4_t av = vld1q_f32(ap + i * 4);
                const float32x4_t b0 = vld1q_f32(bp0 + i * 4);
                const float32x4_t b1 = vld1q_f32(bp1 + i * 4);
                const float32x4_t b2 = vld1q_f32(bp2 + i * 4);
                const float32x4_t b3 = vld1q_f32(bp3 + i * 4);
                c00 = vfmaq_laneq_f32(c00, b0, av, 0); c01 = vfmaq_laneq_f32(c01, b1, av, 0); c02 = vfmaq_laneq_f32(c02, b2, av, 0); c03 = vfmaq_laneq_f32(c03, b3, av, 0);
                c10 = vfmaq_laneq_f32(c10, b0, av, 1); c11 = vfmaq_laneq_f32(c11, b1, av, 1); c12 = vfmaq_laneq_f32(c12, b2, av, 1); c13 = vfmaq_laneq_f32(c13, b3, av, 1);
                c20 = vfmaq_laneq_f32(c20, b0, av, 2); c21 = vfmaq_laneq_f32(c21, b1, av, 2); c22 = vfmaq_laneq_f32(c22, b2, av, 2); c23 = vfmaq_laneq_f32(c23, b3, av, 2);
                c30 = vfmaq_laneq_f32(c30, b0, av, 3); c31 = vfmaq_laneq_f32(c31, b1, av, 3); c32 = vfmaq_laneq_f32(c32, b2, av, 3); c33 = vfmaq_laneq_f32(c33, b3, av, 3);
            }
            vst1q_f32(g0 + r + 0, c00); vst1q_f32(g0 + r + 4, c01); vst1q_f32(g0 + r + 8, c02); vst1q_f32(g0 + r + 12, c03);
            vst1q_f32(g1 + r + 0, c10); vst1q_f32(g1 + r + 4, c11); vst1q_f32(g1 + r + 8, c12); vst1q_f32(g1 + r + 12, c13);
            vst1q_f32(g2 + r + 0, c20); vst1q_f32(g2 + r + 4, c21); vst1q_f32(g2 + r + 8, c22); vst1q_f32(g2 + r + 12, c23);
            vst1q_f32(g3 + r + 0, c30); vst1q_f32(g3 + r + 4, c31); vst1q_f32(g3 + r + 8, c32); vst1q_f32(g3 + r + 12, c33);
        }
        if (r + 8 <= t + 4) {
            const float * bp0 = Bp + (r + 0) * 128;
            const float * bp1 = Bp + (r + 4) * 128;
            float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
            float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
            float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
            float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
            for (int i = 0; i < 128; ++i) {
                const float32x4_t av = vld1q_f32(ap + i * 4);
                const float32x4_t b0 = vld1q_f32(bp0 + i * 4);
                const float32x4_t b1 = vld1q_f32(bp1 + i * 4);
                c00 = vfmaq_laneq_f32(c00, b0, av, 0); c01 = vfmaq_laneq_f32(c01, b1, av, 0);
                c10 = vfmaq_laneq_f32(c10, b0, av, 1); c11 = vfmaq_laneq_f32(c11, b1, av, 1);
                c20 = vfmaq_laneq_f32(c20, b0, av, 2); c21 = vfmaq_laneq_f32(c21, b1, av, 2);
                c30 = vfmaq_laneq_f32(c30, b0, av, 3); c31 = vfmaq_laneq_f32(c31, b1, av, 3);
            }
            vst1q_f32(g0 + r + 0, c00); vst1q_f32(g0 + r + 4, c01);
            vst1q_f32(g1 + r + 0, c10); vst1q_f32(g1 + r + 4, c11);
            vst1q_f32(g2 + r + 0, c20); vst1q_f32(g2 + r + 4, c21);
            vst1q_f32(g3 + r + 0, c30); vst1q_f32(g3 + r + 4, c31);
            r += 8;
        }
        if (r <= t) {
            const float * bp0 = Bp + r * 128;
            float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
            float32x4_t c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
            for (int i = 0; i < 128; ++i) {
                const float32x4_t av = vld1q_f32(ap + i * 4);
                const float32x4_t b0 = vld1q_f32(bp0 + i * 4);
                c0 = vfmaq_laneq_f32(c0, b0, av, 0);
                c1 = vfmaq_laneq_f32(c1, b0, av, 1);
                c2 = vfmaq_laneq_f32(c2, b0, av, 2);
                c3 = vfmaq_laneq_f32(c3, b0, av, 3);
            }
            vst1q_f32(g0 + r, c0);
            vst1q_f32(g1 + r, c1);
            vst1q_f32(g2 + r, c2);
            vst1q_f32(g3 + r, c3);
        }
    }
    for (int64_t t = M4; t < M; ++t) {
        const float * at = A_raw + t * 128;
        float * gt = G + t * ldg;
        for (int64_t r = 0; r < M4; r += 4) {
            const float * bp = Bp + r * 128;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int i = 0; i < 128; ++i) {
                acc = vfmaq_n_f32(acc, vld1q_f32(bp + i * 4), at[i]);
            }
            vst1q_f32(gt + r, acc);
        }
        for (int64_t r = M4; r <= t; ++r) {
            const float * br = B_raw + r * 128;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            for (int i = 0; i < 128; i += 8) {
                s0 = vfmaq_f32(s0, vld1q_f32(at + i + 0), vld1q_f32(br + i + 0));
                s1 = vfmaq_f32(s1, vld1q_f32(at + i + 4), vld1q_f32(br + i + 4));
            }
            gt[r] = vaddvq_f32(vaddq_f32(s0, s1));
        }
    }
}

// Outer-product 4x16 NEON FMA SGEMM: S[128, 128] = e_end * S + Delta[M, 128]^T @ K_c[M, 128].
static inline void fg_gdn_state_update_128(float * S, float e_end, const float * Delta, const float * K_c, int64_t M) {
    const float32x4_t ve = vdupq_n_f32(e_end);
    for (int64_t j = 0; j < 128; j += 4) {
        float * s0 = S + (j + 0) * 128;
        float * s1 = S + (j + 1) * 128;
        float * s2 = S + (j + 2) * 128;
        float * s3 = S + (j + 3) * 128;
        for (int64_t i = 0; i < 128; i += 16) {
            float32x4_t r00 = vmulq_f32(vld1q_f32(s0 + i + 0),  ve);
            float32x4_t r01 = vmulq_f32(vld1q_f32(s0 + i + 4),  ve);
            float32x4_t r02 = vmulq_f32(vld1q_f32(s0 + i + 8),  ve);
            float32x4_t r03 = vmulq_f32(vld1q_f32(s0 + i + 12), ve);
            float32x4_t r10 = vmulq_f32(vld1q_f32(s1 + i + 0),  ve);
            float32x4_t r11 = vmulq_f32(vld1q_f32(s1 + i + 4),  ve);
            float32x4_t r12 = vmulq_f32(vld1q_f32(s1 + i + 8),  ve);
            float32x4_t r13 = vmulq_f32(vld1q_f32(s1 + i + 12), ve);
            float32x4_t r20 = vmulq_f32(vld1q_f32(s2 + i + 0),  ve);
            float32x4_t r21 = vmulq_f32(vld1q_f32(s2 + i + 4),  ve);
            float32x4_t r22 = vmulq_f32(vld1q_f32(s2 + i + 8),  ve);
            float32x4_t r23 = vmulq_f32(vld1q_f32(s2 + i + 12), ve);
            float32x4_t r30 = vmulq_f32(vld1q_f32(s3 + i + 0),  ve);
            float32x4_t r31 = vmulq_f32(vld1q_f32(s3 + i + 4),  ve);
            float32x4_t r32 = vmulq_f32(vld1q_f32(s3 + i + 8),  ve);
            float32x4_t r33 = vmulq_f32(vld1q_f32(s3 + i + 12), ve);
            for (int64_t r = 0; r < M; ++r) {
                const float32x4_t dv = vld1q_f32(Delta + r * 128 + j);
                const float * kr = K_c + r * 128 + i;
                const float32x4_t k0 = vld1q_f32(kr + 0);
                const float32x4_t k1 = vld1q_f32(kr + 4);
                const float32x4_t k2 = vld1q_f32(kr + 8);
                const float32x4_t k3 = vld1q_f32(kr + 12);
                r00 = vfmaq_laneq_f32(r00, k0, dv, 0); r01 = vfmaq_laneq_f32(r01, k1, dv, 0); r02 = vfmaq_laneq_f32(r02, k2, dv, 0); r03 = vfmaq_laneq_f32(r03, k3, dv, 0);
                r10 = vfmaq_laneq_f32(r10, k0, dv, 1); r11 = vfmaq_laneq_f32(r11, k1, dv, 1); r12 = vfmaq_laneq_f32(r12, k2, dv, 1); r13 = vfmaq_laneq_f32(r13, k3, dv, 1);
                r20 = vfmaq_laneq_f32(r20, k0, dv, 2); r21 = vfmaq_laneq_f32(r21, k1, dv, 2); r22 = vfmaq_laneq_f32(r22, k2, dv, 2); r23 = vfmaq_laneq_f32(r23, k3, dv, 2);
                r30 = vfmaq_laneq_f32(r30, k0, dv, 3); r31 = vfmaq_laneq_f32(r31, k1, dv, 3); r32 = vfmaq_laneq_f32(r32, k2, dv, 3); r33 = vfmaq_laneq_f32(r33, k3, dv, 3);
            }
            vst1q_f32(s0 + i + 0,  r00); vst1q_f32(s0 + i + 4,  r01); vst1q_f32(s0 + i + 8,  r02); vst1q_f32(s0 + i + 12, r03);
            vst1q_f32(s1 + i + 0,  r10); vst1q_f32(s1 + i + 4,  r11); vst1q_f32(s1 + i + 8,  r12); vst1q_f32(s1 + i + 12, r13);
            vst1q_f32(s2 + i + 0,  r20); vst1q_f32(s2 + i + 4,  r21); vst1q_f32(s2 + i + 8,  r22); vst1q_f32(s2 + i + 12, r23);
            vst1q_f32(s3 + i + 0,  r30); vst1q_f32(s3 + i + 4,  r31); vst1q_f32(s3 + i + 8,  r32); vst1q_f32(s3 + i + 12, r33);
        }
    }
}

// Chunked WY Gated DeltaNet with lossless C=64 fast path (halving 64 KiB S_T state reads/writes vs
// C=32 whenever |acc_g| <= 40.0 across 64 tokens, with automatic C=32 -> C=16 -> scalar fallback to
// guarantee expf never overflows/underflows FP32). Keeps S_T transposed across all consecutive chunks
// inside the head loop (1 transpose in + 1 out per head; 0 transposes on fresh zero initial state).
static void fg_gdn_chunked_head_128(
    const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
    const ggml_tensor * gt, const ggml_tensor * bt,
    const float * st_in, float * st_out, float * dst_f,
    int64_t b, int64_t h, int64_t hk, int64_t H_v, int64_t T,
    bool st_is_zero = false) {
    constexpr int64_t C_MAX = 64;
    const float scale = 1.0f / sqrtf(128.0f);
    alignas(64) float S_T[128 * 128];
    alignas(64) float Q_c[C_MAX * 128], K_c[C_MAX * 128], Delta[C_MAX * 128], O_c[C_MAX * 128];
    alignas(64) float Q_p[C_MAX * 128], K_p[C_MAX * 128];
    alignas(64) float A_mat[C_MAX * C_MAX], P_mat[C_MAX * C_MAX];
    float e_pos[C_MAX], e_neg[C_MAX], beta_c[C_MAX], s_wk[C_MAX], s_qs[C_MAX];
    bool s_zero = st_is_zero;
    if (s_zero) {
        std::memset(S_T, 0, sizeof(S_T));
    } else {
        fg_transpose_128x128(S_T, st_in);
    }

    auto run_chunk = [&](int64_t t0, int64_t cl) -> bool {
        float acc_g = 0.0f;
        bool safe = (cl >= 4 && cl <= C_MAX);
        for (int64_t t = 0; t < cl; ++t) {
            const float gv = *(const float *) ((const char *) gt->data + (size_t) h * gt->nb[1] + (size_t) (t0 + t) * gt->nb[2] + (size_t) b * gt->nb[3]);
            const float bv = *(const float *) ((const char *) bt->data + (size_t) h * bt->nb[1] + (size_t) (t0 + t) * bt->nb[2] + (size_t) b * bt->nb[3]);
            acc_g += gv;
            beta_c[t] = bv;
            if (!std::isfinite(acc_g) || std::fabs(acc_g) > 40.0f) {
                safe = false;
            } else {
                const float ep = expf(acc_g);
                e_pos[t] = ep;
                e_neg[t] = 1.0f / ep;
                s_wk[t] = bv * ep;
                s_qs[t] = scale * ep;
            }
        }
        if (!safe) return false;
        for (int64_t t = 0; t < cl; ++t) {
            const float * qp = (const float *) ((const char *) q->data + (size_t) hk * q->nb[1] + (size_t) (t0 + t) * q->nb[2] + (size_t) b * q->nb[3]);
            const float * kp = (const float *) ((const char *) k->data + (size_t) hk * k->nb[1] + (size_t) (t0 + t) * k->nb[2] + (size_t) b * k->nb[3]);
            std::memcpy(Q_c + t * 128, qp, 128 * sizeof(float));
            std::memcpy(K_c + t * 128, kp, 128 * sizeof(float));
        }

        // Pack K_c and Q_c once per chunk for both S_T dual-GEMM and 4x16 outer-product Gram matrices.
        fg_gdn_pack_a4_128(K_p, K_c, cl);
        fg_gdn_pack_a4_128(Q_p, Q_c, cl);

        // 1. Single pass over transposed state S_T for both M_c (into Delta) and O_c (4x16 vfmaq_laneq_f32):
        if (s_zero) {
            std::memset(Delta, 0, (size_t) cl * 128u * sizeof(float));
            std::memset(O_c, 0, (size_t) cl * 128u * sizeof(float));
        } else {
            fg_gdn_dual_mat_st_t_128(Delta, O_c, K_p, K_c, s_wk, Q_p, Q_c, s_qs, S_T, cl);
        }

        // 2. Lower-triangular Gram matrices via 4x16 outer-product NEON SGEMM (zero inner expf calls):
        fg_gdn_gram_lower_128(A_mat, C_MAX, K_p, K_c, K_p, K_c, cl);
        fg_gdn_gram_lower_128(P_mat, C_MAX, Q_p, Q_c, K_p, K_c, cl);
        for (int64_t t = 0; t < cl; ++t) {
            const float bt_t = beta_c[t];
            const float ep = e_pos[t];
            for (int64_t r = 0; r < t; ++r) {
                const float decay = ep * e_neg[r];
                A_mat[t * C_MAX + r] *= bt_t * decay;
                P_mat[t * C_MAX + r] *= scale * decay;
            }
            P_mat[t * C_MAX + t] *= scale;
            for (int64_t r = t + 1; r < cl; ++r) P_mat[t * C_MAX + r] = 0.0f;
        }

        // 3. Register-blocked triangular WY solve (32 cols in 8 NEON regs):
        for (int64_t t = 0; t < cl; ++t) {
            const float * vp = (const float *) ((const char *) v->data + (size_t) h * v->nb[1] + (size_t) (t0 + t) * v->nb[2] + (size_t) b * v->nb[3]);
            const float32x4_t vb = vdupq_n_f32(beta_c[t]);
            float * dt = Delta + t * 128;
            const float * at = A_mat + t * C_MAX;
            for (int i = 0; i < 128; i += 32) {
                float32x4_t d0 = vsubq_f32(vmulq_f32(vld1q_f32(vp + i + 0),  vb), vld1q_f32(dt + i + 0));
                float32x4_t d1 = vsubq_f32(vmulq_f32(vld1q_f32(vp + i + 4),  vb), vld1q_f32(dt + i + 4));
                float32x4_t d2 = vsubq_f32(vmulq_f32(vld1q_f32(vp + i + 8),  vb), vld1q_f32(dt + i + 8));
                float32x4_t d3 = vsubq_f32(vmulq_f32(vld1q_f32(vp + i + 12), vb), vld1q_f32(dt + i + 12));
                float32x4_t d4 = vsubq_f32(vmulq_f32(vld1q_f32(vp + i + 16), vb), vld1q_f32(dt + i + 16));
                float32x4_t d5 = vsubq_f32(vmulq_f32(vld1q_f32(vp + i + 20), vb), vld1q_f32(dt + i + 20));
                float32x4_t d6 = vsubq_f32(vmulq_f32(vld1q_f32(vp + i + 24), vb), vld1q_f32(dt + i + 24));
                float32x4_t d7 = vsubq_f32(vmulq_f32(vld1q_f32(vp + i + 28), vb), vld1q_f32(dt + i + 28));
                for (int64_t r = 0; r < t; ++r) {
                    const float c = at[r];
                    const float * dr = Delta + r * 128 + i;
                    d0 = vfmsq_n_f32(d0, vld1q_f32(dr + 0),  c);
                    d1 = vfmsq_n_f32(d1, vld1q_f32(dr + 4),  c);
                    d2 = vfmsq_n_f32(d2, vld1q_f32(dr + 8),  c);
                    d3 = vfmsq_n_f32(d3, vld1q_f32(dr + 12), c);
                    d4 = vfmsq_n_f32(d4, vld1q_f32(dr + 16), c);
                    d5 = vfmsq_n_f32(d5, vld1q_f32(dr + 20), c);
                    d6 = vfmsq_n_f32(d6, vld1q_f32(dr + 24), c);
                    d7 = vfmsq_n_f32(d7, vld1q_f32(dr + 28), c);
                }
                vst1q_f32(dt + i + 0,  d0); vst1q_f32(dt + i + 4,  d1);
                vst1q_f32(dt + i + 8,  d2); vst1q_f32(dt + i + 12, d3);
                vst1q_f32(dt + i + 16, d4); vst1q_f32(dt + i + 20, d5);
                vst1q_f32(dt + i + 24, d6); vst1q_f32(dt + i + 28, d7);
            }
        }

        // 4. Intra-chunk 4x16 NEON SGEMM directly into dst_f (no intermediate memcpy):
        int64_t t = 0;
        for (; t + 4 <= cl; t += 4) {
            const float * p0 = P_mat + (t + 0) * C_MAX;
            const float * p1 = P_mat + (t + 1) * C_MAX;
            const float * p2 = P_mat + (t + 2) * C_MAX;
            const float * p3 = P_mat + (t + 3) * C_MAX;
            float * o0 = dst_f + (size_t) ((b * T + t0 + t + 0) * H_v + h) * 128u;
            float * o1 = dst_f + (size_t) ((b * T + t0 + t + 1) * H_v + h) * 128u;
            float * o2 = dst_f + (size_t) ((b * T + t0 + t + 2) * H_v + h) * 128u;
            float * o3 = dst_f + (size_t) ((b * T + t0 + t + 3) * H_v + h) * 128u;
            const float * c0 = O_c + (t + 0) * 128;
            const float * c1 = O_c + (t + 1) * 128;
            const float * c2 = O_c + (t + 2) * 128;
            const float * c3 = O_c + (t + 3) * 128;
            for (int i = 0; i < 128; i += 16) {
                float32x4_t a00 = vld1q_f32(c0 + i + 0), a01 = vld1q_f32(c0 + i + 4), a02 = vld1q_f32(c0 + i + 8), a03 = vld1q_f32(c0 + i + 12);
                float32x4_t a10 = vld1q_f32(c1 + i + 0), a11 = vld1q_f32(c1 + i + 4), a12 = vld1q_f32(c1 + i + 8), a13 = vld1q_f32(c1 + i + 12);
                float32x4_t a20 = vld1q_f32(c2 + i + 0), a21 = vld1q_f32(c2 + i + 4), a22 = vld1q_f32(c2 + i + 8), a23 = vld1q_f32(c2 + i + 12);
                float32x4_t a30 = vld1q_f32(c3 + i + 0), a31 = vld1q_f32(c3 + i + 4), a32 = vld1q_f32(c3 + i + 8), a33 = vld1q_f32(c3 + i + 12);
                for (int64_t r = 0; r <= t + 3; ++r) {
                    const float * dr = Delta + r * 128 + i;
                    const float32x4_t d0 = vld1q_f32(dr + 0), d1 = vld1q_f32(dr + 4), d2 = vld1q_f32(dr + 8), d3 = vld1q_f32(dr + 12);
                    const float w0 = p0[r], w1 = p1[r], w2 = p2[r], w3 = p3[r];
                    a00 = vfmaq_n_f32(a00, d0, w0); a01 = vfmaq_n_f32(a01, d1, w0); a02 = vfmaq_n_f32(a02, d2, w0); a03 = vfmaq_n_f32(a03, d3, w0);
                    a10 = vfmaq_n_f32(a10, d0, w1); a11 = vfmaq_n_f32(a11, d1, w1); a12 = vfmaq_n_f32(a12, d2, w1); a13 = vfmaq_n_f32(a13, d3, w1);
                    a20 = vfmaq_n_f32(a20, d0, w2); a21 = vfmaq_n_f32(a21, d1, w2); a22 = vfmaq_n_f32(a22, d2, w2); a23 = vfmaq_n_f32(a23, d3, w2);
                    a30 = vfmaq_n_f32(a30, d0, w3); a31 = vfmaq_n_f32(a31, d1, w3); a32 = vfmaq_n_f32(a32, d2, w3); a33 = vfmaq_n_f32(a33, d3, w3);
                }
                vst1q_f32(o0 + i + 0, a00); vst1q_f32(o0 + i + 4, a01); vst1q_f32(o0 + i + 8, a02); vst1q_f32(o0 + i + 12, a03);
                vst1q_f32(o1 + i + 0, a10); vst1q_f32(o1 + i + 4, a11); vst1q_f32(o1 + i + 8, a12); vst1q_f32(o1 + i + 12, a13);
                vst1q_f32(o2 + i + 0, a20); vst1q_f32(o2 + i + 4, a21); vst1q_f32(o2 + i + 8, a22); vst1q_f32(o2 + i + 12, a23);
                vst1q_f32(o3 + i + 0, a30); vst1q_f32(o3 + i + 4, a31); vst1q_f32(o3 + i + 8, a32); vst1q_f32(o3 + i + 12, a33);
            }
        }
        for (; t < cl; ++t) {
            const float * pt = P_mat + t * C_MAX;
            float * ot = dst_f + (size_t) ((b * T + t0 + t) * H_v + h) * 128u;
            const float * ct = O_c + t * 128;
            for (int i = 0; i < 128; i += 16) {
                float32x4_t a0 = vld1q_f32(ct + i + 0), a1 = vld1q_f32(ct + i + 4), a2 = vld1q_f32(ct + i + 8), a3 = vld1q_f32(ct + i + 12);
                for (int64_t r = 0; r <= t; ++r) {
                    const float w = pt[r];
                    const float * dr = Delta + r * 128 + i;
                    a0 = vfmaq_n_f32(a0, vld1q_f32(dr + 0), w);
                    a1 = vfmaq_n_f32(a1, vld1q_f32(dr + 4), w);
                    a2 = vfmaq_n_f32(a2, vld1q_f32(dr + 8), w);
                    a3 = vfmaq_n_f32(a3, vld1q_f32(dr + 12), w);
                }
                vst1q_f32(ot + i + 0, a0); vst1q_f32(ot + i + 4, a1); vst1q_f32(ot + i + 8, a2); vst1q_f32(ot + i + 12, a3);
            }
        }

        // 5. Scale Delta[r] in-place by exp(g_last - g_cum[r]) = e_last * e_neg[r], then S_T = e_last * S_T + K_c^T @ Delta:
        const float e_last = e_pos[cl - 1];
        for (int64_t r = 0; r < cl - 1; ++r) {
            const float32x4_t vs = vdupq_n_f32(e_last * e_neg[r]);
            float * dr = Delta + r * 128;
            for (int i = 0; i < 128; i += 16) {
                vst1q_f32(dr + i + 0,  vmulq_f32(vld1q_f32(dr + i + 0),  vs));
                vst1q_f32(dr + i + 4,  vmulq_f32(vld1q_f32(dr + i + 4),  vs));
                vst1q_f32(dr + i + 8,  vmulq_f32(vld1q_f32(dr + i + 8),  vs));
                vst1q_f32(dr + i + 12, vmulq_f32(vld1q_f32(dr + i + 12), vs));
            }
        }
        fg_gdn_state_update_128(S_T, s_zero ? 0.0f : e_last, K_c, Delta, cl);
        s_zero = false;
        return true;
    };

    auto run_scalar = [&](int64_t t0, int64_t cl) {
        alignas(64) float S[128 * 128];
        if (s_zero) {
            std::memset(S, 0, sizeof(S));
        } else {
            fg_transpose_128x128(S, S_T);
        }
        for (int64_t t = 0; t < cl; ++t) {
            const float gv = *(const float *) ((const char *) gt->data + (size_t) h * gt->nb[1] + (size_t) (t0 + t) * gt->nb[2] + (size_t) b * gt->nb[3]);
            const float bv = *(const float *) ((const char *) bt->data + (size_t) h * bt->nb[1] + (size_t) (t0 + t) * bt->nb[2] + (size_t) b * bt->nb[3]);
            const float * qp = (const float *) ((const char *) q->data + (size_t) hk * q->nb[1] + (size_t) (t0 + t) * q->nb[2] + (size_t) b * q->nb[3]);
            const float * kp = (const float *) ((const char *) k->data + (size_t) hk * k->nb[1] + (size_t) (t0 + t) * k->nb[2] + (size_t) b * k->nb[3]);
            const float * vp = (const float *) ((const char *) v->data + (size_t) h  * v->nb[1] + (size_t) (t0 + t) * v->nb[2] + (size_t) b * v->nb[3]);
            float * aout = dst_f + (size_t) ((b * T + t0 + t) * H_v + h) * 128u;
            fg_gdn_step_x4_from(S, S, qp, kp, vp, gv, bv, 128, aout, false);
        }
        fg_transpose_128x128(S_T, S);
        s_zero = false;
    };

    for (int64_t t0 = 0; t0 < T; ) {
        const int64_t rem = T - t0;
        if (rem >= 64 && run_chunk(t0, 64)) {
            t0 += 64;
            continue;
        }
        const int64_t cl = std::min<int64_t>(32, rem);
        if (run_chunk(t0, cl)) {
            t0 += cl;
            continue;
        }
        // Fallback: try 16-token sub-chunks before scalar recurrence.
        for (int64_t s0 = t0; s0 < t0 + cl; s0 += 16) {
            const int64_t sl = std::min<int64_t>(16, t0 + cl - s0);
            if (!run_chunk(s0, sl)) run_scalar(s0, sl);
        }
        t0 += cl;
    }
    fg_transpose_128x128(st_out, S_T);
}

// L1-hot NEON Gated DeltaNet custom op matching ggml_gated_delta_net(..., K_snaps) layout exactly.
// Uses Chunked WY 4x4 NEON FMA SGEMM for prefill (T >= 32, K_snaps == 1, S_v == 128) and bitwise-identical
// 2-pass 4-row-interleaved NEON recurrence for decode / MTP verify.
// src = {q [S_v, H_k, T, B], k [S_v, H_k, T, B], v [S_v, H_v, T, B], gate [1, H_v, T, B], beta [1, H_v, T, B], state [S_v, S_v, H_v, B]}.
// ud: either small integer <= 64 (legacy K_snaps = 1 or T, writes attn_out + snapshots to dst),
//     or pointer to fg_ctx::GdnOpUd (2-bank zero-copy mode: dst holds attn_out ONLY; updates bank in-place
//     for normal decode/prefill, or writes final state to alt bank + saves (q,k,v,g,b) for verify).
static void fg_gdn_x4_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const ggml_tensor * q  = dst->src[0];
    const ggml_tensor * k  = dst->src[1];
    const ggml_tensor * v  = dst->src[2];
    const ggml_tensor * gt = dst->src[3];
    const ggml_tensor * bt = dst->src[4];
    const ggml_tensor * st = dst->src[5];
    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const int64_t T   = v->ne[2];
    const int64_t B   = v->ne[3];
    const int64_t H_k = q->ne[1];
    const size_t state_elems = (size_t) (S_v * S_v);
    float * dst_f = (float *) dst->data;

    const int64_t total_heads = H_v * B;
    const int64_t h0 = total_heads * ith / nth;
    const int64_t h1 = total_heads * (ith + 1) / nth;

    // 64 KiB L1-resident scratch for S_v == 128.
    alignas(64) float l1_state[128 * 128];

    if ((uintptr_t) ud > 64u) {
        const auto * gu = (const fg_ctx::GdnOpUd *) ud;
        fg_ctx * c = gu->c;
        const int il = gu->il;
        const bool is_verify = (gu->is_verify != 0);
        const bool is_fresh = c->fresh && (gu->ignore_fresh == 0);
        float * bank_cur = c->gdn_bank_ptr(il, c->gdn_bank);
        float * bank_alt = is_verify ? c->gdn_bank_ptr(il, c->gdn_bank ^ 1) : bank_cur;
        auto & pq = c->pend_qkv[il];
        const bool is_tree_gdn = is_verify && c->tree.active && T <= FG_GRAPH_SLOTS;
        const int64_t T_eff = (is_verify && c->lane_drop_enabled != 0)
            ? std::min<int64_t>(T, std::max<int64_t>(1, c->active_lanes.load(std::memory_order_relaxed)))
            : T;
        if (is_verify && ith == 0) {
            pq.T = T_eff;
            pq.H_k = H_k;
            pq.H_v = H_v;
            pq.S_v = S_v;
            c->pend.layer_n[il] = (int) T_eff;
        }
        thread_local std::vector<float> branch_buf;
        if (is_tree_gdn && c->tree.n_branch_slots > 0) {
            const size_t need = (size_t) c->tree.n_branch_slots * state_elems;
            if (branch_buf.size() < need) branch_buf.resize(need);
        }
        for (int64_t hb = h0; hb < h1; ++hb) {
            const int64_t b = hb / H_v;
            const int64_t h = hb % H_v;
            const int64_t hk = h % H_k;
            const float * st_in = bank_cur + (size_t) (b * H_v + h) * state_elems;
            const bool chunked_fresh = is_fresh && !is_verify && T >= 16 && S_v == 128;
            if (is_fresh && !chunked_fresh) {
                std::memset(l1_state, 0, state_elems * sizeof(float));
                st_in = l1_state;
            }
            float * st_out = bank_alt + (size_t) (b * H_v + h) * state_elems;

            if (is_verify) {
                const bool is_tree = is_tree_gdn;
                if (T_eff <= 16 && S_v <= 128 && (!is_tree || (T_eff <= FG_GRAPH_SLOTS && c->tree.n_branch_slots <= FG_GRAPH_SLOTS))) {
                    const float * q_ptrs[16];
                    const float * k_ptrs[16];
                    const float * v_ptrs[16];
                    float g_vals[16];
                    float b_vals[16];
                    float * aout_ptrs[16];
                    for (int64_t t = 0; t < T_eff; ++t) {
                        const float * qp = (const float *) ((const char *) q->data  + (size_t) hk * q->nb[1]  + (size_t) t * q->nb[2]  + (size_t) b * q->nb[3]);
                        const float * kp = (const float *) ((const char *) k->data  + (size_t) hk * k->nb[1]  + (size_t) t * k->nb[2]  + (size_t) b * k->nb[3]);
                        const float * vp = (const float *) ((const char *) v->data  + (size_t) h  * v->nb[1]  + (size_t) t * v->nb[2]  + (size_t) b * v->nb[3]);
                        const float gv   = *(const float *) ((const char *) gt->data + (size_t) h * gt->nb[1] + (size_t) t * gt->nb[2] + (size_t) b * gt->nb[3]);
                        const float bv   = *(const float *) ((const char *) bt->data + (size_t) h * bt->nb[1] + (size_t) t * bt->nb[2] + (size_t) b * bt->nb[3]);
                        if (h < H_k) {
                            std::memcpy(pq.q.data() + ((size_t) t * (size_t) H_k + (size_t) h) * (size_t) S_v, qp, (size_t) S_v * sizeof(float));
                            std::memcpy(pq.k.data() + ((size_t) t * (size_t) H_k + (size_t) h) * (size_t) S_v, kp, (size_t) S_v * sizeof(float));
                        }
                        std::memcpy(pq.v.data() + ((size_t) t * (size_t) H_v + (size_t) h) * (size_t) S_v, vp, (size_t) S_v * sizeof(float));
                        pq.g[(size_t) t * (size_t) H_v + (size_t) h] = gv;
                        pq.b[(size_t) t * (size_t) H_v + (size_t) h] = bv;
                        q_ptrs[t] = qp;
                        k_ptrs[t] = kp;
                        v_ptrs[t] = vp;
                        g_vals[t] = gv;
                        b_vals[t] = bv;
                        aout_ptrs[t] = dst_f + (size_t) ((b * T + t) * H_v + h) * (size_t) S_v;
                    }
                    if (is_tree) {
                        fg_gdn_steps_x4_tree(st_out, st_in, q_ptrs, k_ptrs, v_ptrs, g_vals, b_vals, aout_ptrs,
                                             c->tree.parent, c->tree.branch_slot, c->tree.primary_leaf, (int) T_eff, S_v);
                    } else {
                        fg_gdn_steps_x4_linear(st_out, st_in, q_ptrs, k_ptrs, v_ptrs, g_vals, b_vals, aout_ptrs, (int) T_eff, S_v);
                    }
                } else {
                    for (int64_t t = 0; t < T_eff; ++t) {
                        const float * qp = (const float *) ((const char *) q->data  + (size_t) hk * q->nb[1]  + (size_t) t * q->nb[2]  + (size_t) b * q->nb[3]);
                        const float * kp = (const float *) ((const char *) k->data  + (size_t) hk * k->nb[1]  + (size_t) t * k->nb[2]  + (size_t) b * k->nb[3]);
                        const float * vp = (const float *) ((const char *) v->data  + (size_t) h  * v->nb[1]  + (size_t) t * v->nb[2]  + (size_t) b * v->nb[3]);
                        const float gv   = *(const float *) ((const char *) gt->data + (size_t) h * gt->nb[1] + (size_t) t * gt->nb[2] + (size_t) b * gt->nb[3]);
                        const float bv   = *(const float *) ((const char *) bt->data + (size_t) h * bt->nb[1] + (size_t) t * bt->nb[2] + (size_t) b * bt->nb[3]);
                        if (h < H_k) {
                            std::memcpy(pq.q.data() + ((size_t) t * (size_t) H_k + (size_t) h) * (size_t) S_v, qp, (size_t) S_v * sizeof(float));
                            std::memcpy(pq.k.data() + ((size_t) t * (size_t) H_k + (size_t) h) * (size_t) S_v, kp, (size_t) S_v * sizeof(float));
                        }
                        std::memcpy(pq.v.data() + ((size_t) t * (size_t) H_v + (size_t) h) * (size_t) S_v, vp, (size_t) S_v * sizeof(float));
                        pq.g[(size_t) t * (size_t) H_v + (size_t) h] = gv;
                        pq.b[(size_t) t * (size_t) H_v + (size_t) h] = bv;

                        float * aout = dst_f + (size_t) ((b * T + t) * H_v + h) * (size_t) S_v;
                        if (is_tree) {
                            const int32_t par = c->tree.parent[t];
                            const float * sin_t = (par < 0)
                                ? st_in
                                : (branch_buf.data() + (size_t) c->tree.branch_slot[par] * state_elems);
                            const int32_t my_slot = c->tree.branch_slot[t];
                            const bool is_prim = (t == c->tree.primary_leaf);
                            float * sout_t = (my_slot >= 0)
                                ? (branch_buf.data() + (size_t) my_slot * state_elems)
                                : (is_prim ? st_out : l1_state);
                            fg_gdn_step_x4_from(sout_t, sin_t, qp, kp, vp, gv, bv, S_v, aout, /*stage_tmp=*/is_prim);
                        } else {
                            const float * sin_t = (t == 0) ? st_in : l1_state;
                            float * sout_t = (t == T_eff - 1) ? st_out : l1_state;
                            fg_gdn_step_x4_from(sout_t, sin_t, qp, kp, vp, gv, bv, S_v, aout, /*stage_tmp=*/(t == T_eff - 1));
                        }
                    }
                }
            } else if (T >= 16 && S_v == 128) {
                fg_gdn_chunked_head_128(q, k, v, gt, bt, st_in, st_out, dst_f, b, h, hk, H_v, T, chunked_fresh);
            } else if (T == 1) {
                const float * qp = (const float *) ((const char *) q->data  + (size_t) hk * q->nb[1]  + (size_t) b * q->nb[3]);
                const float * kp = (const float *) ((const char *) k->data  + (size_t) hk * k->nb[1]  + (size_t) b * k->nb[3]);
                const float * vp = (const float *) ((const char *) v->data  + (size_t) h  * v->nb[1]  + (size_t) b * v->nb[3]);
                const float gv   = *(const float *) ((const char *) gt->data + (size_t) h * gt->nb[1] + (size_t) b * gt->nb[3]);
                const float bv   = *(const float *) ((const char *) bt->data + (size_t) h * bt->nb[1] + (size_t) b * bt->nb[3]);
                float * aout = dst_f + (size_t) (b * H_v + h) * (size_t) S_v;
                fg_gdn_step_x4_from(st_out, st_in, qp, kp, vp, gv, bv, S_v, aout, /*stage_tmp=*/true);
            } else if (T <= 16 && S_v <= 128) {
                const float * q_ptrs[16];
                const float * k_ptrs[16];
                const float * v_ptrs[16];
                float g_vals[16];
                float b_vals[16];
                float * aout_ptrs[16];
                for (int64_t t = 0; t < T; ++t) {
                    q_ptrs[t] = (const float *) ((const char *) q->data  + (size_t) hk * q->nb[1]  + (size_t) t * q->nb[2]  + (size_t) b * q->nb[3]);
                    k_ptrs[t] = (const float *) ((const char *) k->data  + (size_t) hk * k->nb[1]  + (size_t) t * k->nb[2]  + (size_t) b * k->nb[3]);
                    v_ptrs[t] = (const float *) ((const char *) v->data  + (size_t) h  * v->nb[1]  + (size_t) t * v->nb[2]  + (size_t) b * v->nb[3]);
                    g_vals[t] = *(const float *) ((const char *) gt->data + (size_t) h * gt->nb[1] + (size_t) t * gt->nb[2] + (size_t) b * gt->nb[3]);
                    b_vals[t] = *(const float *) ((const char *) bt->data + (size_t) h * bt->nb[1] + (size_t) t * bt->nb[2] + (size_t) b * bt->nb[3]);
                    aout_ptrs[t] = dst_f + (size_t) ((b * T + t) * H_v + h) * (size_t) S_v;
                }
                fg_gdn_steps_x4_linear(st_out, st_in, q_ptrs, k_ptrs, v_ptrs, g_vals, b_vals, aout_ptrs, (int) T, S_v);
            } else {
                for (int64_t t = 0; t < T; ++t) {
                    const float * qp = (const float *) ((const char *) q->data  + (size_t) hk * q->nb[1]  + (size_t) t * q->nb[2]  + (size_t) b * q->nb[3]);
                    const float * kp = (const float *) ((const char *) k->data  + (size_t) hk * k->nb[1]  + (size_t) t * k->nb[2]  + (size_t) b * k->nb[3]);
                    const float * vp = (const float *) ((const char *) v->data  + (size_t) h  * v->nb[1]  + (size_t) t * v->nb[2]  + (size_t) b * v->nb[3]);
                    const float gv   = *(const float *) ((const char *) gt->data + (size_t) h * gt->nb[1] + (size_t) t * gt->nb[2] + (size_t) b * gt->nb[3]);
                    const float bv   = *(const float *) ((const char *) bt->data + (size_t) h * bt->nb[1] + (size_t) t * bt->nb[2] + (size_t) b * bt->nb[3]);
                    float * aout = dst_f + (size_t) ((b * T + t) * H_v + h) * (size_t) S_v;
                    const float * sin_t = (t == 0) ? st_in : l1_state;
                    float * sout_t = (t == T - 1) ? st_out : l1_state;
                    fg_gdn_step_x4_from(sout_t, sin_t, qp, kp, vp, gv, bv, S_v, aout, /*stage_tmp=*/(t == T - 1));
                }
            }
        }
        return;
    }

    const int64_t K_snaps = (int64_t) (uintptr_t) ud;
    float * snaps_base = dst_f + (size_t) (S_v * H_v * T * B);

    for (int64_t hb = h0; hb < h1; ++hb) {
        const int64_t b = hb / H_v;
        const int64_t h = hb % H_v;
        const int64_t hk = h % H_k;
        const float * st_in = (const float *) ((const char *) st->data + (size_t) h * st->nb[2] + (size_t) b * st->nb[3]);

        if (K_snaps == 1) {
            float * st_out = snaps_base + (size_t) (b * H_v + h) * state_elems;
            if (T >= 16 && S_v == 128) {
                fg_gdn_chunked_head_128(q, k, v, gt, bt, st_in, st_out, dst_f, b, h, hk, H_v, T);
            } else if (T == 1) {
                const float * qp = (const float *) ((const char *) q->data  + (size_t) hk * q->nb[1]  + (size_t) b * q->nb[3]);
                const float * kp = (const float *) ((const char *) k->data  + (size_t) hk * k->nb[1]  + (size_t) b * k->nb[3]);
                const float * vp = (const float *) ((const char *) v->data  + (size_t) h  * v->nb[1]  + (size_t) b * v->nb[3]);
                const float gv   = *(const float *) ((const char *) gt->data + (size_t) h * gt->nb[1] + (size_t) b * gt->nb[3]);
                const float bv   = *(const float *) ((const char *) bt->data + (size_t) h * bt->nb[1] + (size_t) b * bt->nb[3]);
                float * aout = dst_f + (size_t) (b * H_v + h) * (size_t) S_v;
                fg_gdn_step_x4_from(st_out, st_in, qp, kp, vp, gv, bv, S_v, aout, true);
            } else {
                float * buf = (S_v == 128) ? l1_state : st_out;
                for (int64_t t = 0; t < T; ++t) {
                    const float * qp = (const float *) ((const char *) q->data  + (size_t) hk * q->nb[1]  + (size_t) t * q->nb[2]  + (size_t) b * q->nb[3]);
                    const float * kp = (const float *) ((const char *) k->data  + (size_t) hk * k->nb[1]  + (size_t) t * k->nb[2]  + (size_t) b * k->nb[3]);
                    const float * vp = (const float *) ((const char *) v->data  + (size_t) h  * v->nb[1]  + (size_t) t * v->nb[2]  + (size_t) b * v->nb[3]);
                    const float gv   = *(const float *) ((const char *) gt->data + (size_t) h * gt->nb[1] + (size_t) t * gt->nb[2] + (size_t) b * gt->nb[3]);
                    const float bv   = *(const float *) ((const char *) bt->data + (size_t) h * bt->nb[1] + (size_t) t * bt->nb[2] + (size_t) b * bt->nb[3]);
                    float * aout = dst_f + (size_t) ((b * T + t) * H_v + h) * (size_t) S_v;
                    const float * sin_t = (t == 0) ? st_in : buf;
                    float * sout_t = (t == T - 1) ? st_out : buf;
                    fg_gdn_step_x4_from(sout_t, sin_t, qp, kp, vp, gv, bv, S_v, aout, (t == T - 1));
                }
            }
        } else {
            // MTP verify (K_snaps == T): slot s = (T - 1) - t holds the state after token t.
            if (S_v == 128 && T >= 2) {
                for (int64_t t = 0; t < T; ++t) {
                    const int64_t slot = (T - 1) - t;
                    float * cur_out = snaps_base + ((size_t) slot * (size_t) (B * H_v) + (size_t) (b * H_v + h)) * state_elems;
                    const float * qp = (const float *) ((const char *) q->data  + (size_t) hk * q->nb[1]  + (size_t) t * q->nb[2]  + (size_t) b * q->nb[3]);
                    const float * kp = (const float *) ((const char *) k->data  + (size_t) hk * k->nb[1]  + (size_t) t * k->nb[2]  + (size_t) b * k->nb[3]);
                    const float * vp = (const float *) ((const char *) v->data  + (size_t) h  * v->nb[1]  + (size_t) t * v->nb[2]  + (size_t) b * v->nb[3]);
                    const float gv   = *(const float *) ((const char *) gt->data + (size_t) h * gt->nb[1] + (size_t) t * gt->nb[2] + (size_t) b * gt->nb[3]);
                    const float bv   = *(const float *) ((const char *) bt->data + (size_t) h * bt->nb[1] + (size_t) t * bt->nb[2] + (size_t) b * bt->nb[3]);
                    float * aout = dst_f + (size_t) ((b * T + t) * H_v + h) * (size_t) S_v;
                    const float * sin_t = (t == 0) ? st_in : l1_state;
                    float * sout_t = (t == T - 1) ? cur_out : l1_state;
                    fg_gdn_step_x4_from(sout_t, sin_t, qp, kp, vp, gv, bv, S_v, aout, (t == T - 1));
                    if (t < T - 1) {
                        std::memcpy(cur_out, l1_state, state_elems * sizeof(float));
                    }
                }
            } else {
                const float * prev = st_in;
                for (int64_t t = 0; t < T; ++t) {
                    const int64_t slot = (T - 1) - t;
                    float * cur_out = snaps_base + ((size_t) slot * (size_t) (B * H_v) + (size_t) (b * H_v + h)) * state_elems;
                    const float * qp = (const float *) ((const char *) q->data  + (size_t) hk * q->nb[1]  + (size_t) t * q->nb[2]  + (size_t) b * q->nb[3]);
                    const float * kp = (const float *) ((const char *) k->data  + (size_t) hk * k->nb[1]  + (size_t) t * k->nb[2]  + (size_t) b * k->nb[3]);
                    const float * vp = (const float *) ((const char *) v->data  + (size_t) h  * v->nb[1]  + (size_t) t * v->nb[2]  + (size_t) b * v->nb[3]);
                    const float gv   = *(const float *) ((const char *) gt->data + (size_t) h * gt->nb[1] + (size_t) t * gt->nb[2] + (size_t) b * gt->nb[3]);
                    const float bv   = *(const float *) ((const char *) bt->data + (size_t) h * bt->nb[1] + (size_t) t * bt->nb[2] + (size_t) b * bt->nb[3]);
                    float * aout = dst_f + (size_t) ((b * T + t) * H_v + h) * (size_t) S_v;
                    fg_gdn_step_x4_from(cur_out, prev, qp, kp, vp, gv, bv, S_v, aout, true);
                    prev = cur_out;
                }
            }
        }
    }
}

// Fast NEON replacement for ggml_dsv4_hc_pre_gated(xn, gate, 1/HC):
// dst[e, t] = (1/HC) * sum_{s=0..HC-1} xn[e, s, t] * sigmoid(gate[e, s, t]) (handles strided xn/gate).
static void fg_hc_pre_gated_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * xn   = dst->src[0]; // [embd, HC, nt]
    const ggml_tensor * gate = dst->src[1]; // [embd, HC, nt]
    const int64_t embd = dst->ne[0];
    const int64_t nt   = dst->ne[1];
    const int64_t hc   = xn->ne[1];
    const float inv_hc = 1.0f / (float) hc;
    const float32x4_t vinv = vdupq_n_f32(inv_hc);
    if (hc == 4 && (embd & 3) == 0) {
        const int64_t nvec = embd / 4;
        const int64_t total = nt * nvec;
        const int64_t u0 = total * ith / nth;
        const int64_t u1 = total * (ith + 1) / nth;
        int64_t u = u0;
        while (u < u1) {
            const int64_t t = u / nvec;
            const int64_t v0 = u - t * nvec;
            const int64_t v1 = std::min(nvec, v0 + (u1 - u));
            const char * x_base = (const char *) xn->data + (size_t) t * xn->nb[2];
            const char * g_base = (const char *) gate->data + (size_t) t * gate->nb[2];
            float * yp = (float *) dst->data + (size_t) t * (size_t) embd;
            const float * x0 = (const float *) (x_base + 0 * xn->nb[1]);
            const float * x1 = (const float *) (x_base + 1 * xn->nb[1]);
            const float * x2 = (const float *) (x_base + 2 * xn->nb[1]);
            const float * x3 = (const float *) (x_base + 3 * xn->nb[1]);
            const float * g0 = (const float *) (g_base + 0 * gate->nb[1]);
            const float * g1 = (const float *) (g_base + 1 * gate->nb[1]);
            const float * g2 = (const float *) (g_base + 2 * gate->nb[1]);
            const float * g3 = (const float *) (g_base + 3 * gate->nb[1]);
            for (int64_t v = v0; v < v1; ++v) {
                const int64_t i = v * 4;
                float32x4_t acc = vmulq_f32(vld1q_f32(x0 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g0 + i)));
                acc = vfmaq_f32(acc, vld1q_f32(x1 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g1 + i)));
                acc = vfmaq_f32(acc, vld1q_f32(x2 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g2 + i)));
                acc = vfmaq_f32(acc, vld1q_f32(x3 + i), fg_neon_sigmoid_f32x4(vld1q_f32(g3 + i)));
                vst1q_f32(yp + i, vmulq_f32(acc, vinv));
            }
            u += (v1 - v0);
        }
        return;
    }
    const int64_t t0 = nt * ith / nth;
    const int64_t t1 = nt * (ith + 1) / nth;
    for (int64_t t = t0; t < t1; ++t) {
        const char * x_base = (const char *) xn->data + (size_t) t * xn->nb[2];
        const char * g_base = (const char *) gate->data + (size_t) t * gate->nb[2];
        float * yp = (float *) dst->data + (size_t) t * (size_t) embd;
        for (int64_t i = 0; i < embd; ++i) {
            float acc = 0.0f;
            for (int64_t s = 0; s < hc; ++s) {
                const float xv = ((const float *) (x_base + (size_t) s * xn->nb[1]))[i];
                const float gv = ((const float *) (g_base + (size_t) s * gate->nb[1]))[i];
                acc += xv * (1.0f / (1.0f + expf(-gv)));
            }
            yp[i] = acc * inv_hc;
        }
    }
}

// Fast NEON fused hc_combine for arbitrary nt (prefill + decode):
// dst[e, s, t] = residual[e, s, t] + block_out[e, t] * (2 * sigmoid(inject[s, t])).
// When ud != nullptr (fg_ctx::TapUd *), also piggybacks DFlash2 hc_stream_mean = 0.25 * sum_{s=0..3} dst[e, s, t].
static void fg_hc_post_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const ggml_tensor * res = dst->src[0]; // [embd, HC, nt]
    const ggml_tensor * blk = dst->src[1]; // [embd, nt]
    const ggml_tensor * inj = dst->src[2]; // [HC, nt]
    const int64_t embd = dst->ne[0];
    const int64_t hc   = dst->ne[1];
    const int64_t nt   = dst->ne[2];
    const auto * tap_u = (const fg_ctx::TapUd *) ud;
    fg_ctx * tap_c = (tap_u && tap_u->c && tap_u->tap_slot >= 0) ? tap_u->c : nullptr;
    const bool do_tap = tap_c && tap_c->dflash_taps.active && tap_u->tap_slot < tap_c->dflash_taps.n_taps &&
                        !tap_c->dflash_taps.buf.empty() && hc == 4;
    const int64_t tap_stride = do_tap ? (int64_t) tap_c->dflash_taps.n_taps * embd : 0;
    const int64_t tap_skip = do_tap ? tap_c->dflash_taps.last_skip : 0;
    const int64_t tap_tok_off = do_tap ? tap_u->tok_off : 0;
    float * tap_base = do_tap ? (tap_c->dflash_taps.buf.data() + (size_t) tap_u->tap_slot * (size_t) embd) : nullptr;

    if (!do_tap && (embd & 3) == 0 && nt < nth) {
        const int64_t nvec = embd / 4;
        const int64_t total = nt * hc * nvec;
        const int64_t u0 = total * ith / nth;
        const int64_t u1 = total * (ith + 1) / nth;
        int64_t u = u0;
        while (u < u1) {
            const int64_t ts = u / nvec;
            const int64_t t = ts / hc;
            const int64_t s = ts % hc;
            const int64_t v0 = u - ts * nvec;
            const int64_t v1 = std::min(nvec, v0 + (u1 - u));
            const float * bp = (const float *) ((const char *) blk->data + (size_t) t * blk->nb[1]);
            const char * r_tok = (const char *) res->data + (size_t) t * res->nb[2];
            const char * i_tok = (const char *) inj->data + (size_t) t * inj->nb[1];
            const float iv = *(const float *) (i_tok + (size_t) s * inj->nb[0]);
            const float32x4_t vw = vdupq_n_f32(2.0f / (1.0f + expf(-iv)));
            const float * rp = (const float *) (r_tok + (size_t) s * res->nb[1]);
            float * yp = (float *) dst->data + (size_t) (t * hc + s) * (size_t) embd;
            for (int64_t v = v0; v < v1; ++v) {
                const int64_t i = v * 4;
                vst1q_f32(yp + i, vfmaq_f32(vld1q_f32(rp + i), vld1q_f32(bp + i), vw));
            }
            u += (v1 - v0);
        }
        return;
    }
    const int64_t t0 = nt * ith / nth;
    const int64_t t1 = nt * (ith + 1) / nth;
    const float32x4_t vq = vdupq_n_f32(0.25f);
    for (int64_t t = t0; t < t1; ++t) {
        const float * bp = (const float *) ((const char *) blk->data + (size_t) t * blk->nb[1]);
        const char * r_tok = (const char *) res->data + (size_t) t * res->nb[2];
        const char * i_tok = (const char *) inj->data + (size_t) t * inj->nb[1];
        float * y_tok = (float *) dst->data + (size_t) t * (size_t) (hc * embd);
        for (int64_t s = 0; s < hc; ++s) {
            const float iv = *(const float *) (i_tok + (size_t) s * inj->nb[0]);
            const float w = 2.0f / (1.0f + expf(-iv));
            const float32x4_t vw = vdupq_n_f32(w);
            const float * rp = (const float *) (r_tok + (size_t) s * res->nb[1]);
            float * yp = y_tok + (size_t) s * (size_t) embd;
            int64_t i = 0;
            for (; i + 4 <= embd; i += 4) {
                vst1q_f32(yp + i, vfmaq_f32(vld1q_f32(rp + i), vld1q_f32(bp + i), vw));
            }
            for (; i < embd; ++i) yp[i] = rp[i] + bp[i] * w;
        }
        if (do_tap) {
            const int64_t gtok = tap_tok_off + t;
            if (gtok >= tap_skip) {
                float * tp = tap_base + (size_t) (gtok - tap_skip) * (size_t) tap_stride;
                const float * y0 = y_tok + 0 * embd;
                const float * y1 = y_tok + 1 * embd;
                const float * y2 = y_tok + 2 * embd;
                const float * y3 = y_tok + 3 * embd;
                int64_t i = 0;
                for (; i + 4 <= embd; i += 4) {
                    float32x4_t sum = vaddq_f32(vaddq_f32(vld1q_f32(y0 + i), vld1q_f32(y1 + i)),
                                                vaddq_f32(vld1q_f32(y2 + i), vld1q_f32(y3 + i)));
                    vst1q_f32(tp + i, vmulq_f32(sum, vq));
                }
                for (; i < embd; ++i) tp[i] = 0.25f * (y0[i] + y1[i] + y2[i] + y3[i]);
            }
        }
    }
}

// Standalone DFlash2 `hc_stream_mean` tap op (used for dual-microbatch NPU prefill slices or non-fused fallback).
static void fg_dflash_tap_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const ggml_tensor * res = dst->src[0]; // [embd, HC, nt]
    const auto * tap_u = (const fg_ctx::TapUd *) ud;
    if (!tap_u || !tap_u->c || tap_u->tap_slot < 0) return;
    fg_ctx * tap_c = tap_u->c;
    if (!tap_c->dflash_taps.active || tap_u->tap_slot >= tap_c->dflash_taps.n_taps || tap_c->dflash_taps.buf.empty()) return;
    const int64_t embd = res->ne[0];
    const int64_t nt = res->ne[2];
    const int64_t tap_stride = (int64_t) tap_c->dflash_taps.n_taps * embd;
    const int64_t tap_skip = tap_c->dflash_taps.last_skip;
    const int64_t tap_tok_off = tap_u->tok_off;
    float * tap_base = tap_c->dflash_taps.buf.data() + (size_t) tap_u->tap_slot * (size_t) embd;
    const int64_t t0 = nt * ith / nth;
    const int64_t t1 = nt * (ith + 1) / nth;
    const float32x4_t vq = vdupq_n_f32(0.25f);
    for (int64_t t = t0; t < t1; ++t) {
        const int64_t gtok = tap_tok_off + t;
        if (gtok < tap_skip) continue;
        const char * r_tok = (const char *) res->data + (size_t) t * res->nb[2];
        const float * y0 = (const float *) (r_tok + 0 * res->nb[1]);
        const float * y1 = (const float *) (r_tok + 1 * res->nb[1]);
        const float * y2 = (const float *) (r_tok + 2 * res->nb[1]);
        const float * y3 = (const float *) (r_tok + 3 * res->nb[1]);
        float * tp = tap_base + (size_t) (gtok - tap_skip) * (size_t) tap_stride;
        int64_t i = 0;
        for (; i + 4 <= embd; i += 4) {
            float32x4_t sum = vaddq_f32(vaddq_f32(vld1q_f32(y0 + i), vld1q_f32(y1 + i)),
                                        vaddq_f32(vld1q_f32(y2 + i), vld1q_f32(y3 + i)));
            vst1q_f32(tp + i, vmulq_f32(sum, vq));
        }
        for (; i < embd; ++i) tp[i] = 0.25f * (y0[i] + y1[i] + y2[i] + y3[i]);
    }
}

// Standalone DFlash2 `hc_mixed` tap op: copies `[embd, nt]` F32 `attn_mix.cur` into `dflash_taps.buf`.
static void fg_dflash_tap_vec_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const ggml_tensor * src = dst->src[0]; // [embd, nt] F32
    const auto * tap_u = (const fg_ctx::TapUd *) ud;
    if (!tap_u || !tap_u->c || tap_u->tap_slot < 0) return;
    fg_ctx * tap_c = tap_u->c;
    if (!tap_c->dflash_taps.active || tap_u->tap_slot >= tap_c->dflash_taps.n_taps || tap_c->dflash_taps.buf.empty()) return;
    const int64_t embd = src->ne[0];
    const int64_t nt = src->ne[1];
    const int64_t tap_stride = (int64_t) tap_c->dflash_taps.n_taps * embd;
    const int64_t tap_skip = tap_c->dflash_taps.last_skip;
    const int64_t tap_tok_off = tap_u->tok_off;
    float * tap_base = tap_c->dflash_taps.buf.data() + (size_t) tap_u->tap_slot * (size_t) embd;
    const int64_t t0 = nt * ith / nth;
    const int64_t t1 = nt * (ith + 1) / nth;
    for (int64_t t = t0; t < t1; ++t) {
        const int64_t gtok = tap_tok_off + t;
        if (gtok < tap_skip) continue;
        const float * sp = (const float *) ((const char *) src->data + (size_t) t * src->nb[1]);
        float * tp = tap_base + (size_t) (gtok - tap_skip) * (size_t) tap_stride;
        std::memcpy(tp, sp, (size_t) embd * sizeof(float));
    }
}

// Megafusion 4.2: Fold (moe_out + shexp_dn * sh_gate) directly into fg_hc_post_op in ONE NEON pass!
// Eliminates 160 ggml_mul/ggml_add nodes & ~11 GiB DRAM traffic across 40-layer prefill.
// src = {res [embd, HC, nt], moe_out [embd, nt], shexp_dn [embd, nt], sh_gate [1, nt], inj [HC, nt]}.
static void fg_hc_post_ffn_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * res   = dst->src[0];
    const ggml_tensor * moe   = dst->src[1];
    const ggml_tensor * shexp = dst->src[2];
    const ggml_tensor * sgate = dst->src[3];
    const ggml_tensor * inj   = dst->src[4];
    const int64_t embd = dst->ne[0];
    const int64_t hc   = dst->ne[1];
    const int64_t nt   = dst->ne[2];
    const int64_t t0 = nt * ith / nth;
    const int64_t t1 = nt * (ith + 1) / nth;
    for (int64_t t = t0; t < t1; ++t) {
        const float * mp = (const float *) ((const char *) moe->data + (size_t) t * moe->nb[1]);
        const float * sp = (const float *) ((const char *) shexp->data + (size_t) t * shexp->nb[1]);
        const float sg   = *(const float *) ((const char *) sgate->data + (size_t) t * sgate->nb[1]);
        const float32x4_t vsg = vdupq_n_f32(sg);
        const char * r_tok = (const char *) res->data + (size_t) t * res->nb[2];
        const char * i_tok = (const char *) inj->data + (size_t) t * inj->nb[1];
        float * y_tok = (float *) dst->data + (size_t) t * (size_t) (hc * embd);
        if (hc == HC && (embd & 3) == 0) {
            const float * rp0 = (const float *) (r_tok + (size_t) 0 * res->nb[1]);
            const float * rp1 = (const float *) (r_tok + (size_t) 1 * res->nb[1]);
            const float * rp2 = (const float *) (r_tok + (size_t) 2 * res->nb[1]);
            const float * rp3 = (const float *) (r_tok + (size_t) 3 * res->nb[1]);
            const float32x4_t vw0 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 0 * inj->nb[0]))));
            const float32x4_t vw1 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 1 * inj->nb[0]))));
            const float32x4_t vw2 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 2 * inj->nb[0]))));
            const float32x4_t vw3 = vdupq_n_f32(2.0f / (1.0f + expf(-*(const float *) (i_tok + (size_t) 3 * inj->nb[0]))));
            float * yp0 = y_tok + (size_t) 0 * (size_t) embd;
            float * yp1 = y_tok + (size_t) 1 * (size_t) embd;
            float * yp2 = y_tok + (size_t) 2 * (size_t) embd;
            float * yp3 = y_tok + (size_t) 3 * (size_t) embd;
            for (int64_t i = 0; i < embd; i += 4) {
                const float32x4_t bo = vfmaq_f32(vld1q_f32(mp + i), vld1q_f32(sp + i), vsg);
                vst1q_f32(yp0 + i, vfmaq_f32(vld1q_f32(rp0 + i), bo, vw0));
                vst1q_f32(yp1 + i, vfmaq_f32(vld1q_f32(rp1 + i), bo, vw1));
                vst1q_f32(yp2 + i, vfmaq_f32(vld1q_f32(rp2 + i), bo, vw2));
                vst1q_f32(yp3 + i, vfmaq_f32(vld1q_f32(rp3 + i), bo, vw3));
            }
        } else {
            for (int64_t s = 0; s < hc; ++s) {
                const float iv = *(const float *) (i_tok + (size_t) s * inj->nb[0]);
                const float w = 2.0f / (1.0f + expf(-iv));
                const float32x4_t vw = vdupq_n_f32(w);
                const float * rp = (const float *) (r_tok + (size_t) s * res->nb[1]);
                float * yp = y_tok + (size_t) s * (size_t) embd;
                int64_t i = 0;
                for (; i + 4 <= embd; i += 4) {
                    const float32x4_t bo = vfmaq_f32(vld1q_f32(mp + i), vld1q_f32(sp + i), vsg);
                    vst1q_f32(yp + i, vfmaq_f32(vld1q_f32(rp + i), bo, vw));
                }
                for (; i < embd; ++i) yp[i] = rp[i] + (mp[i] + sp[i] * sg) * w;
            }
        }
    }
}

// Fast NEON weighted reduction of routed experts:
// dst[e, t] = sum_{k=0..active-1} experts[e, k, t] * weights[0, k, t]
// Replaces 1 MUL + active VIEWs + (active-1) ADDs (800 nodes & barriers per 40-layer prefill) with 1 node/layer!
static void fg_moe_combine_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * exp = dst->src[0]; // [embd, active, nt]
    const ggml_tensor * wgt = dst->src[1]; // [1, active, nt]
    const int64_t embd   = dst->ne[0];
    // src[2] may be either optional [embd, nt] shexp_pre to add OR a 1-float ordering token (ne[0] == 1).
    const ggml_tensor * sh  = (dst->src[2] && dst->src[2]->ne[0] == embd) ? dst->src[2] : nullptr;
    const int64_t nt     = dst->ne[1];
    const int64_t active = exp->ne[1];
    if ((embd & 3) == 0 && nt < nth) {
        const int64_t nvec = embd / 4;
        const int64_t total = nt * nvec;
        const int64_t u0 = total * ith / nth;
        const int64_t u1 = total * (ith + 1) / nth;
        int64_t u = u0;
        while (u < u1) {
            const int64_t t = u / nvec;
            const int64_t v0 = u - t * nvec;
            const int64_t v1 = std::min(nvec, v0 + (u1 - u));
            const char * e_tok = (const char *) exp->data + (size_t) t * exp->nb[2];
            const char * w_tok = (const char *) wgt->data + (size_t) t * wgt->nb[2];
            const float * sp   = sh ? (const float *) ((const char *) sh->data + (size_t) t * sh->nb[1]) : nullptr;
            float * yp = (float *) dst->data + (size_t) t * (size_t) embd;
            float ws[N_USED];
            const float * ep[N_USED];
            for (int64_t k = 0; k < active; ++k) {
                ws[k] = *(const float *) (w_tok + (size_t) k * wgt->nb[1]);
                ep[k] = (const float *) (e_tok + (size_t) k * exp->nb[1]);
            }
            for (int64_t v = v0; v < v1; ++v) {
                const int64_t i = v * 4;
                float32x4_t acc = vmulq_f32(vld1q_f32(ep[0] + i), vdupq_n_f32(ws[0]));
                for (int64_t k = 1; k < active; ++k) {
                    float32x4_t prod = vmulq_f32(vld1q_f32(ep[k] + i), vdupq_n_f32(ws[k]));
                    asm("" : "+w"(prod)); // prevent FMA contraction so shexp_first=1 == fuse_shexp_combine_op bitwise
                    acc = vaddq_f32(acc, prod);
                }
                if (sp) acc = vaddq_f32(acc, vld1q_f32(sp + i));
                vst1q_f32(yp + i, acc);
            }
            u += (v1 - v0);
        }
        return;
    }
    const int64_t t0 = nt * ith / nth;
    const int64_t t1 = nt * (ith + 1) / nth;
    for (int64_t t = t0; t < t1; ++t) {
        const char * e_tok = (const char *) exp->data + (size_t) t * exp->nb[2];
        const char * w_tok = (const char *) wgt->data + (size_t) t * wgt->nb[2];
        const float * sp   = sh ? (const float *) ((const char *) sh->data + (size_t) t * sh->nb[1]) : nullptr;
        float * yp = (float *) dst->data + (size_t) t * (size_t) embd;
        float ws[N_USED];
        const float * ep[N_USED];
        for (int64_t k = 0; k < active; ++k) {
            ws[k] = *(const float *) (w_tok + (size_t) k * wgt->nb[1]);
            ep[k] = (const float *) (e_tok + (size_t) k * exp->nb[1]);
        }
        int64_t i = 0;
        for (; i + 4 <= embd; i += 4) {
            float32x4_t acc = vmulq_f32(vld1q_f32(ep[0] + i), vdupq_n_f32(ws[0]));
            for (int64_t k = 1; k < active; ++k) {
                float32x4_t prod = vmulq_f32(vld1q_f32(ep[k] + i), vdupq_n_f32(ws[k]));
                asm("" : "+w"(prod));
                acc = vaddq_f32(acc, prod);
            }
            if (sp) acc = vaddq_f32(acc, vld1q_f32(sp + i));
            vst1q_f32(yp + i, acc);
        }
        for (; i < embd; ++i) {
            float acc = ep[0][i] * ws[0];
            for (int64_t k = 1; k < active; ++k) acc += ep[k][i] * ws[k];
            if (sp) acc += sp[i];
            yp[i] = acc;
        }
    }
}
#endif // __ARM_NEON

// Fused QSA indexer K-cache write + 4-way F16 mean pool + RMSNorm (replaces 8 ggml nodes/layer).
// Supports BOTH:
//   - Compact ring mode (`kst->ne[0] == IDX_D`, i.e., `ik_tail[il] [IDX_D, IK_RING]` F16):
//     pools directly from `k_raw` (for in-batch positions, with exact F32->F16->F32 rounding) + old
//     `ik_tail` (for <= 3 pre-batch tail rows), then writes only the last `min(nt, IK_RING)` rows to `ik_tail`!
//     Eliminates the dead 512 B/tok `ik_l` cache (-352 MiB @ 64K / -1.41 GiB @ 256K) AND eliminates
//     10 MiB/chunk of dead DRAM writes during prefill.
//   - Legacy mode (`kst->ne[0] == 2 * IDX_D`, i.e., `ik_l[il] [2*IDX_D, n_ctx]` F16): unchanged.
// src = {k_raw [IDX_D, nt] F32, kst, idx_k_idxs [nt] I64, new_pool_flat [KPOOL * n_new_g] I32, index_k_norm [IDX_D] F32}.
// dst = [IDX_D, n_new_g] F32. ud = FuseBarrier* (nullptr when nt <= 5 -> single-threaded zero-barrier).
static void fg_qsa_k_write_and_pool_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const ggml_tensor * k_raw = dst->src[0];
    ggml_tensor * ik_l        = dst->src[1];
    const ggml_tensor * idxs  = dst->src[2];
    const ggml_tensor * pflat = dst->src[3];
    const ggml_tensor * knorm = dst->src[4];
    const int64_t nt      = k_raw->ne[1];
    const int64_t n_new_g = dst->ne[1];
    const float * kp      = (const float *) k_raw->data;
    const size_t k_nb1    = k_raw->nb[1];
    char * ik_base        = (char *) ik_l->data;
    const size_t ik_nb1   = ik_l->nb[1];
    const int64_t * ii    = (const int64_t *) idxs->data;
    const int32_t * pf    = (const int32_t *) pflat->data;
    const float * wn      = (const float *) knorm->data;
    float * out_base      = (float *) dst->data;
    const bool is_ring    = (ik_l->ne[0] == IDX_D);

    if (is_ring) {
        const int64_t ring_cap  = ik_l->ne[1];
        const int64_t ring_mask = ring_cap - 1;
        const int64_t ii0       = (nt > 0) ? ii[0] : 0;
        bool is_contig          = (nt > 0) && (nt == 1 || ii[nt - 1] == ii0 + nt - 1);
        if (is_contig && nt > 1 && nt <= FG_GRAPH_SLOTS) {
            for (int64_t t = 1; t < nt; ++t) {
                if (ii[t] != ii0 + t) {
                    is_contig = false;
                    break;
                }
            }
        }
        auto find_in_batch = [&](int64_t pos) -> int64_t {
            if (is_contig) {
                return (pos >= ii0 && pos < ii0 + nt) ? (pos - ii0) : -1;
            }
            for (int64_t t = 0; t < nt; ++t) {
                if (ii[t] == pos) return t;
            }
            return -1;
        };

        auto pool_norm_ring = [&](int64_t g) {
            const float * ksrc[KPOOL];
            const ggml_fp16_t * rsrc[KPOOL];
            for (int k = 0; k < KPOOL; ++k) {
                const int64_t pos = (int64_t) pf[g * KPOOL + k];
                const int64_t bt  = find_in_batch(pos);
                if (bt >= 0) {
                    ksrc[k] = (const float *) ((const char *) kp + (size_t) bt * k_nb1);
                    rsrc[k] = nullptr;
                } else {
                    ksrc[k] = nullptr;
                    rsrc[k] = (const ggml_fp16_t *) (ik_base + (size_t) (pos & ring_mask) * ik_nb1);
                }
            }
            alignas(64) float tmp[IDX_D];
            double sum_sq = 0.0;
#if defined(__ARM_NEON)
            const float32x4_t inv4 = vdupq_n_f32(1.0f / (float) KPOOL);
            auto load_h8 = [&](int k, int64_t d) -> float16x8_t {
                if (ksrc[k]) {
                    const float16x4_t h0 = vcvt_f16_f32(vld1q_f32(ksrc[k] + d + 0));
                    const float16x4_t h1 = vcvt_f16_f32(vld1q_f32(ksrc[k] + d + 4));
                    return vcombine_f16(h0, h1);
                }
                return vld1q_f16(reinterpret_cast<const float16_t *>(rsrc[k] + d));
            };
            for (int64_t d = 0; d < IDX_D; d += 8) {
                const float16x8_t h0 = load_h8(0, d), h1 = load_h8(1, d);
                const float16x8_t h2 = load_h8(2, d), h3 = load_h8(3, d);
                const float32x4_t lo = vmulq_f32(
                    vaddq_f32(vaddq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(h0)), vcvt_f32_f16(vget_low_f16(h1))),
                                        vcvt_f32_f16(vget_low_f16(h2))),
                              vcvt_f32_f16(vget_low_f16(h3))),
                    inv4);
                const float32x4_t hi = vmulq_f32(
                    vaddq_f32(vaddq_f32(vaddq_f32(vcvt_f32_f16(vget_high_f16(h0)), vcvt_f32_f16(vget_high_f16(h1))),
                                        vcvt_f32_f16(vget_high_f16(h2))),
                              vcvt_f32_f16(vget_high_f16(h3))),
                    inv4);
                vst1q_f32(tmp + d + 0, lo);
                vst1q_f32(tmp + d + 4, hi);
                for (int k = 0; k < 8; ++k) sum_sq += (double) tmp[d + k] * (double) tmp[d + k];
            }
            const float scale = 1.0f / sqrtf((float) (sum_sq / (double) IDX_D) + EPS);
            const float32x4_t vs = vdupq_n_f32(scale);
            float * dst_row = out_base + g * IDX_D;
            for (int64_t d = 0; d < IDX_D; d += 4) {
                vst1q_f32(dst_row + d, vmulq_f32(vmulq_f32(vld1q_f32(tmp + d), vs), vld1q_f32(wn + d)));
            }
#else
            for (int64_t d = 0; d < IDX_D; ++d) {
                float acc = 0.0f;
                for (int k = 0; k < KPOOL; ++k) {
                    const ggml_fp16_t h = ksrc[k] ? ggml_fp32_to_fp16(ksrc[k][d]) : rsrc[k][d];
                    acc += ggml_fp16_to_fp32(h);
                }
                tmp[d] = acc * (1.0f / (float) KPOOL);
                sum_sq += (double) tmp[d] * (double) tmp[d];
            }
            const float scale = 1.0f / sqrtf((float) (sum_sq / (double) IDX_D) + EPS);
            float * dst_row = out_base + g * IDX_D;
            for (int64_t d = 0; d < IDX_D; ++d) dst_row[d] = tmp[d] * scale * wn[d];
#endif
        };

        auto write_tail_row = [&](int64_t t) {
            const float * src = (const float *) ((const char *) kp + (size_t) t * k_nb1);
            const size_t slot = (size_t) (ii[t] & ring_mask);
#if defined(__ARM_NEON)
            float16_t * row = reinterpret_cast<float16_t *>(ik_base + slot * ik_nb1);
            for (int64_t d = 0; d < IDX_D; d += 8) {
                const float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + d + 0));
                const float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + d + 4));
                vst1q_f16(row + d, vcombine_f16(h0, h1));
            }
#else
            ggml_fp16_t * row = (ggml_fp16_t *) (ik_base + slot * ik_nb1);
            for (int64_t d = 0; d < IDX_D; ++d) row[d] = ggml_fp32_to_fp16(src[d]);
#endif
        };

        const int64_t t_keep  = std::min<int64_t>(nt, ring_cap);
        const int64_t t_start = nt - t_keep;
        FuseBarrier * bar = (FuseBarrier *) ud;
        if (!bar || nth <= 1) {
            if (ith != 0) return;
            for (int64_t g = 0; g < n_new_g; ++g) pool_norm_ring(g);
            for (int64_t t = t_start; t < nt; ++t) write_tail_row(t);
            return;
        }
        const int64_t g0 = n_new_g * ith / nth, g1 = n_new_g * (ith + 1) / nth;
        for (int64_t g = g0; g < g1; ++g) pool_norm_ring(g);
        bar->wait(ith, nth);
        if (ith == 0) {
            for (int64_t t = t_start; t < nt; ++t) write_tail_row(t);
        }
        return;
    }

    auto write_k_row = [&](int64_t t) {
        const float * src = (const float *) ((const char *) kp + (size_t) t * k_nb1);
#if defined(__ARM_NEON)
        float16_t * row = reinterpret_cast<float16_t *>(ik_base + (size_t) ii[t] * ik_nb1);
        const float16x8_t zero = vdupq_n_f16((float16_t) 0.0f);
        for (int64_t d = 0; d < IDX_D; d += 8) {
            const float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + d + 0));
            const float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + d + 4));
            vst1q_f16(row + d, vcombine_f16(h0, h1));
            vst1q_f16(row + IDX_D + d, zero);
        }
#else
        ggml_fp16_t * row = (ggml_fp16_t *) (ik_base + (size_t) ii[t] * ik_nb1);
        const ggml_fp16_t z = ggml_fp32_to_fp16(0.0f);
        for (int64_t d = 0; d < IDX_D; ++d) {
            row[d] = ggml_fp32_to_fp16(src[d]);
            row[IDX_D + d] = z;
        }
#endif
    };

    auto pool_norm_row = [&](int64_t g) {
        alignas(64) float tmp[IDX_D];
        double sum_sq = 0.0;
#if defined(__ARM_NEON)
        const float16_t * r0 = reinterpret_cast<const float16_t *>(ik_base + (size_t) pf[g * KPOOL + 0] * ik_nb1);
        const float16_t * r1 = reinterpret_cast<const float16_t *>(ik_base + (size_t) pf[g * KPOOL + 1] * ik_nb1);
        const float16_t * r2 = reinterpret_cast<const float16_t *>(ik_base + (size_t) pf[g * KPOOL + 2] * ik_nb1);
        const float16_t * r3 = reinterpret_cast<const float16_t *>(ik_base + (size_t) pf[g * KPOOL + 3] * ik_nb1);
        const float32x4_t inv4 = vdupq_n_f32(1.0f / (float) KPOOL);
        for (int64_t d = 0; d < IDX_D; d += 8) {
            const float16x8_t h0 = vld1q_f16(r0 + d), h1 = vld1q_f16(r1 + d);
            const float16x8_t h2 = vld1q_f16(r2 + d), h3 = vld1q_f16(r3 + d);
            const float32x4_t lo = vmulq_f32(
                vaddq_f32(vaddq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(h0)), vcvt_f32_f16(vget_low_f16(h1))),
                                    vcvt_f32_f16(vget_low_f16(h2))),
                          vcvt_f32_f16(vget_low_f16(h3))),
                inv4);
            const float32x4_t hi = vmulq_f32(
                vaddq_f32(vaddq_f32(vaddq_f32(vcvt_f32_f16(vget_high_f16(h0)), vcvt_f32_f16(vget_high_f16(h1))),
                                    vcvt_f32_f16(vget_high_f16(h2))),
                          vcvt_f32_f16(vget_high_f16(h3))),
                inv4);
            vst1q_f32(tmp + d + 0, lo);
            vst1q_f32(tmp + d + 4, hi);
            for (int k = 0; k < 8; ++k) sum_sq += (double) tmp[d + k] * (double) tmp[d + k];
        }
        const float scale = 1.0f / sqrtf((float) (sum_sq / (double) IDX_D) + EPS);
        const float32x4_t vs = vdupq_n_f32(scale);
        float * dst_row = out_base + g * IDX_D;
        for (int64_t d = 0; d < IDX_D; d += 4) {
            vst1q_f32(dst_row + d, vmulq_f32(vmulq_f32(vld1q_f32(tmp + d), vs), vld1q_f32(wn + d)));
        }
#else
        const ggml_fp16_t * r0 = (const ggml_fp16_t *) (ik_base + (size_t) pf[g * KPOOL + 0] * ik_nb1);
        const ggml_fp16_t * r1 = (const ggml_fp16_t *) (ik_base + (size_t) pf[g * KPOOL + 1] * ik_nb1);
        const ggml_fp16_t * r2 = (const ggml_fp16_t *) (ik_base + (size_t) pf[g * KPOOL + 2] * ik_nb1);
        const ggml_fp16_t * r3 = (const ggml_fp16_t *) (ik_base + (size_t) pf[g * KPOOL + 3] * ik_nb1);
        for (int64_t d = 0; d < IDX_D; ++d) {
            tmp[d] = (ggml_fp16_to_fp32(r0[d]) + ggml_fp16_to_fp32(r1[d]) +
                      ggml_fp16_to_fp32(r2[d]) + ggml_fp16_to_fp32(r3[d])) * (1.0f / (float) KPOOL);
            sum_sq += (double) tmp[d] * (double) tmp[d];
        }
        const float scale = 1.0f / sqrtf((float) (sum_sq / (double) IDX_D) + EPS);
        float * dst_row = out_base + g * IDX_D;
        for (int64_t d = 0; d < IDX_D; ++d) dst_row[d] = tmp[d] * scale * wn[d];
#endif
    };

    FuseBarrier * bar = (FuseBarrier *) ud;
    if (!bar || nth <= 1) {
        if (ith != 0) return;
        for (int64_t t = 0; t < nt; ++t) write_k_row(t);
        for (int64_t g = 0; g < n_new_g; ++g) pool_norm_row(g);
        return;
    }
    const int64_t t0 = nt * ith / nth, t1 = nt * (ith + 1) / nth;
    for (int64_t t = t0; t < t1; ++t) write_k_row(t);
    bar->wait(ith, nth);
    const int64_t g0 = n_new_g * ith / nth, g1 = n_new_g * (ith + 1) / nth;
    for (int64_t g = g0; g < g1; ++g) pool_norm_row(g);
}

// Writes newly RoPE'd pooled indexer keys (F32 [IDX_D, n_new_g]) as F16 into:
//   - Compact 3-src mode (`src = {pk_l, pooled_new, new_pool_rep}`): writes only `pk_l[il]` [IDX_D, n_ctx/KPOOL+1].
//   - Legacy 4-src mode  (`src = {pooled_st, pooled_new, new_pool_rep, pk_l}`): writes both `pooled_st` and `pk_l`.
// dst = F32 [1] (explicit dependency token for fg_qsa_select_op).
static void fg_qsa_pool_write_op(ggml_tensor * dst, int ith, int nth, void *) {
    const bool compact_only    = (dst->src[3] == nullptr);
    ggml_tensor * pooled_st    = compact_only ? nullptr : dst->src[0];
    const ggml_tensor * pnew   = dst->src[1];
    const ggml_tensor * nrep   = dst->src[2];
    ggml_tensor * pk           = compact_only ? dst->src[0] : dst->src[3];
    const int64_t n_new_g      = pnew->ne[1];
    const int64_t * reps       = (const int64_t *) nrep->data;
    const char * src_base      = (const char *) pnew->data;
    const size_t src_nb1       = pnew->nb[1];
    char * st_base             = pooled_st ? (char *) pooled_st->data : nullptr;
    const size_t st_nb1        = pooled_st ? pooled_st->nb[1] : 0;
    char * pk_base             = pk ? (char *) pk->data : nullptr;
    const size_t pk_nb1        = pk ? pk->nb[1] : 0;
    const int64_t pk_cap       = pk ? pk->ne[1] : 0;
    const int64_t g0 = (n_new_g <= 4) ? (ith == 0 ? 0 : n_new_g) : (n_new_g * ith / nth);
    const int64_t g1 = (n_new_g <= 4) ? (ith == 0 ? n_new_g : n_new_g) : (n_new_g * (ith + 1) / nth);
    for (int64_t g = g0; g < g1; ++g) {
        const int64_t rep = reps[g];
        const float * src = (const float *) (src_base + (size_t) g * src_nb1);
        const bool write_pk = pk_base && ((rep % KPOOL) == (KPOOL - 1)) && ((rep / KPOOL) < pk_cap);
        if (!st_base && !write_pk) continue;
#if defined(__ARM_NEON)
        float16_t * dst_st = st_base ? reinterpret_cast<float16_t *>(st_base + (size_t) rep * st_nb1) : nullptr;
        float16_t * dst_pk = write_pk ? reinterpret_cast<float16_t *>(pk_base + (size_t) (rep / KPOOL) * pk_nb1) : nullptr;
        for (int64_t d = 0; d < IDX_D; d += 8) {
            const float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + d + 0));
            const float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + d + 4));
            const float16x8_t v = vcombine_f16(h0, h1);
            if (dst_st) vst1q_f16(dst_st + d, v);
            if (dst_pk) vst1q_f16(dst_pk + d, v);
        }
#else
        ggml_fp16_t * dst_st = st_base ? (ggml_fp16_t *) (st_base + (size_t) rep * st_nb1) : nullptr;
        ggml_fp16_t * dst_pk = write_pk ? (ggml_fp16_t *) (pk_base + (size_t) (rep / KPOOL) * pk_nb1) : nullptr;
        for (int64_t d = 0; d < IDX_D; ++d) {
            const ggml_fp16_t v = ggml_fp32_to_fp16(src[d]);
            if (dst_st) dst_st[d] = v;
            if (dst_pk) dst_pk[d] = v;
        }
#endif
    }
    if (ith == 0) ((float *) dst->data)[0] = 0.0f;
}

#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
// dst: I8 [((T+7)/8) * K * 8 * sizeof(uint16_t)]; src[0] = x F32 contiguous [K, ...]
void bf16_pack_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * x = dst->src[0];
    const int64_t K = x->ne[0];
    const int64_t T = ggml_nelements(x) / K;
    const int64_t G = (T + 7) / 8;
    const int64_t n4 = K / 4;
    const float * xp = (const float *) x->data;
    uint16_t * yp = (uint16_t *) dst->data;
    const int64_t g0 = G * ith / nth;
    const int64_t g1 = G * (ith + 1) / nth;
    for (int64_t g = g0; g < g1; ++g) {
        uint16_t * gy = yp + (size_t) g * (size_t) K * 8u;
        if (g * 8 + 8 > T) std::memset(gy, 0, (size_t) K * 8u * sizeof(uint16_t));
        for (int j = 0; j < 8 && g * 8 + j < T; ++j) {
            const float * xr = xp + (size_t) (g * 8 + j) * (size_t) K;
            for (int64_t k4 = 0; k4 < n4; ++k4) {
                const bfloat16x4_t bv = vcvt_bf16_f32(vld1q_f32(xr + k4 * 4));
                vst1_bf16((bfloat16_t *) (gy + ((size_t) k4 * 8u + (size_t) j) * 4u), bv);
            }
        }
    }
}

// dst: F32 [R, ...]; src[0] = BF16 w [K, R] (K % 8 == 0, R % 4 == 0); src[1] = x F32 (T<=4) or packed BF16 I8 (T>=5)
void bf16_mm_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int64_t K = w->ne[0], R = w->ne[1];
    const int64_t T = ggml_nelements(dst) / R;
    const int64_t ng_r = R / 4;
    const int64_t g0 = ng_r * ith / nth;
    const int64_t g1 = ng_r * (ith + 1) / nth;
    if (g0 >= g1) return;
    const uint16_t * wp = (const uint16_t *) w->data;
    float * Y = (float *) dst->data;
    const size_t bs = (size_t) R;

    if (src1->type == GGML_TYPE_F32) {
        thread_local std::vector<uint16_t> xbf;
        if (xbf.size() < (size_t) T * (size_t) K) xbf.resize((size_t) T * (size_t) K);
        const float * xp = (const float *) src1->data;
        for (int64_t t = 0; t < T; ++t) {
            const float * xr = xp + (size_t) t * (size_t) K;
            bfloat16_t * xb = (bfloat16_t *) (xbf.data() + (size_t) t * (size_t) K);
            for (int64_t k = 0; k < K; k += 8) {
                const bfloat16x8_t bv = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(xr + k)), vld1q_f32(xr + k + 4));
                vst1q_bf16(xb + k, bv);
            }
        }
        for (int64_t gr = g0; gr < g1; ++gr) {
            const int64_t r = gr * 4;
            const bfloat16_t * w0 = (const bfloat16_t *) (wp + (size_t) (r + 0) * (size_t) K);
            const bfloat16_t * w1 = (const bfloat16_t *) (wp + (size_t) (r + 1) * (size_t) K);
            const bfloat16_t * w2 = (const bfloat16_t *) (wp + (size_t) (r + 2) * (size_t) K);
            const bfloat16_t * w3 = (const bfloat16_t *) (wp + (size_t) (r + 3) * (size_t) K);
            for (int64_t t0 = 0; t0 < T; t0 += 4) {
                const int64_t nl = std::min<int64_t>(4, T - t0);
                float32x4_t acc[4][4];
                for (int64_t l = 0; l < nl; ++l)
                    for (int rr = 0; rr < 4; ++rr) acc[l][rr] = vdupq_n_f32(0.0f);
                const bfloat16_t * xpt[4];
                for (int64_t l = 0; l < nl; ++l) xpt[l] = (const bfloat16_t *) (xbf.data() + (size_t) (t0 + l) * (size_t) K);
                for (int64_t k = 0; k < K; k += 8) {
                    const bfloat16x8_t r0v = vld1q_bf16(w0 + k);
                    const bfloat16x8_t r1v = vld1q_bf16(w1 + k);
                    const bfloat16x8_t r2v = vld1q_bf16(w2 + k);
                    const bfloat16x8_t r3v = vld1q_bf16(w3 + k);
                    for (int64_t l = 0; l < nl; ++l) {
                        const bfloat16x8_t xv = vld1q_bf16(xpt[l] + k);
                        acc[l][0] = vbfdotq_f32(acc[l][0], r0v, xv);
                        acc[l][1] = vbfdotq_f32(acc[l][1], r1v, xv);
                        acc[l][2] = vbfdotq_f32(acc[l][2], r2v, xv);
                        acc[l][3] = vbfdotq_f32(acc[l][3], r3v, xv);
                    }
                }
                for (int64_t l = 0; l < nl; ++l) {
                    float * yr = Y + (size_t) (t0 + l) * bs + (size_t) r;
                    yr[0] = vaddvq_f32(acc[l][0]);
                    yr[1] = vaddvq_f32(acc[l][1]);
                    yr[2] = vaddvq_f32(acc[l][2]);
                    yr[3] = vaddvq_f32(acc[l][3]);
                }
            }
        }
        return;
    }

    // Batched BFMMLA path (T >= 5): 8 tokens x 4 rows per tile, row blocks of 16 groups (64 rows) in L2
    const int64_t G = (T + 7) / 8;
    const int64_t n4 = K / 4;
    const bfloat16_t * xb_all = (const bfloat16_t *) src1->data;
    constexpr int64_t BH = 16;
    thread_local std::vector<uint16_t> wpack;
    if (wpack.size() < (size_t) BH * (size_t) K * 4u) wpack.resize((size_t) BH * (size_t) K * 4u);

    for (int64_t hb = g0; hb < g1; hb += BH) {
        const int64_t he = std::min(hb + BH, g1);
        for (int64_t h = hb; h < he; ++h) {
            uint16_t * dst_w = wpack.data() + (size_t) (h - hb) * (size_t) K * 4u;
            const uint16_t * r0 = wp + (size_t) (h * 4 + 0) * (size_t) K;
            const uint16_t * r1 = wp + (size_t) (h * 4 + 1) * (size_t) K;
            const uint16_t * r2 = wp + (size_t) (h * 4 + 2) * (size_t) K;
            const uint16_t * r3 = wp + (size_t) (h * 4 + 3) * (size_t) K;
            for (int64_t k4 = 0; k4 < n4; ++k4) {
                uint16_t * o = dst_w + (size_t) k4 * 16u;
                std::memcpy(o + 0,  r0 + k4 * 4, 8);
                std::memcpy(o + 4,  r1 + k4 * 4, 8);
                std::memcpy(o + 8,  r2 + k4 * 4, 8);
                std::memcpy(o + 12, r3 + k4 * 4, 8);
            }
        }
        for (int64_t g = 0; g < G; ++g) {
            const bfloat16_t * gx = xb_all + (size_t) g * (size_t) K * 8u;
            const bool tfull = g * 8 + 8 <= T;
            for (int64_t h = hb; h < he; ++h) {
                const bfloat16_t * gw = (const bfloat16_t *) (wpack.data() + (size_t) (h - hb) * (size_t) K * 4u);
                float32x4_t c0 = vdupq_n_f32(0.0f), c1 = c0, c2 = c0, c3 = c0;
                float32x4_t c4 = c0, c5 = c0, c6 = c0, c7 = c0;
                const bfloat16_t * xp = gx;
                const bfloat16_t * wq = gw;
                for (int64_t k4 = 0; k4 < n4; ++k4, xp += 32, wq += 16) {
                    const bfloat16x8_t x0 = vld1q_bf16(xp + 0);
                    const bfloat16x8_t x1 = vld1q_bf16(xp + 8);
                    const bfloat16x8_t x2 = vld1q_bf16(xp + 16);
                    const bfloat16x8_t x3 = vld1q_bf16(xp + 24);
                    const bfloat16x8_t w0 = vld1q_bf16(wq + 0);
                    const bfloat16x8_t w1 = vld1q_bf16(wq + 8);
                    c0 = vbfmmlaq_f32(c0, x0, w0);
                    c1 = vbfmmlaq_f32(c1, x0, w1);
                    c2 = vbfmmlaq_f32(c2, x1, w0);
                    c3 = vbfmmlaq_f32(c3, x1, w1);
                    c4 = vbfmmlaq_f32(c4, x2, w0);
                    c5 = vbfmmlaq_f32(c5, x2, w1);
                    c6 = vbfmmlaq_f32(c6, x3, w0);
                    c7 = vbfmmlaq_f32(c7, x3, w1);
                }
                const float32x4_t cv[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
                const int64_t r = h * 4;
                if (tfull) {
                    for (int p = 0; p < 4; ++p) {
                        for (int q = 0; q < 2; ++q) {
                            vst1_f32(Y + (size_t) (g * 8 + 2 * p) * bs + (size_t) (r + 2 * q), vget_low_f32(cv[2 * p + q]));
                            vst1_f32(Y + (size_t) (g * 8 + 2 * p + 1) * bs + (size_t) (r + 2 * q), vget_high_f32(cv[2 * p + q]));
                        }
                    }
                } else {
                    float tile[32];
                    for (int p = 0; p < 4; ++p) {
                        for (int q = 0; q < 2; ++q) {
                            vst1_f32(tile + (2 * p) * 4 + 2 * q, vget_low_f32(cv[2 * p + q]));
                            vst1_f32(tile + (2 * p + 1) * 4 + 2 * q, vget_high_f32(cv[2 * p + q]));
                        }
                    }
                    for (int t = 0; t < 8 && g * 8 + t < T; ++t) {
                        std::memcpy(Y + (size_t) (g * 8 + t) * bs + (size_t) r, tile + t * 4, 4 * sizeof(float));
                    }
                }
            }
        }
    }
}
#endif

// Tree-aware & lane-drop-aware GDN ssm_conv1d fallback for verify (especially T=9..16 or opts.fuse == 0).
// Bitwise identical to ggml_compute_forward_ssm_conv_f32 (sumf = fmaf(row[tap], wt[k], sumf) from 0.0f).
// src = {conv_input [SSM_CONV - 1 + nt, conv_ch] F32, conv_kernel [SSM_CONV, conv_ch] F32}.
// dst = [conv_ch, nt, 1, 1] F32. ud = fg_ctx *.
static void fg_ssm_conv_tree_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const fg_ctx * c = (const fg_ctx *) ud;
    const ggml_tensor * inp = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const int64_t conv_ch = dst->ne[0];
    const int64_t nt = dst->ne[1];
    const int64_t ch0 = conv_ch * ith / nth;
    const int64_t ch1 = conv_ch * (ith + 1) / nth;
    if (ch0 >= ch1) return;

    const bool is_tree = c && c->tree.active && nt <= FG_GRAPH_SLOTS;
    const int64_t t_eff = (c && c->lane_drop_enabled != 0 && nt <= FG_GRAPH_SLOTS)
        ? std::min<int64_t>(nt, std::max<int64_t>(1, c->active_lanes.load(std::memory_order_relaxed)))
        : nt;
    const char * ibase = (const char *) inp->data;
    const size_t inb1 = inp->nb[1];
    const char * wbase = (const char *) w->data;
    const size_t wnb1 = w->nb[1];
    char * dbase = (char *) dst->data;
    const size_t dnb1 = dst->nb[1];

    for (int64_t ch = ch0; ch < ch1; ++ch) {
        const float * row = (const float *) (ibase + (size_t) ch * inb1);
        const float * wt = (const float *) (wbase + (size_t) ch * wnb1);
        for (int64_t t = 0; t < t_eff; ++t) {
            float sumf = 0.0f;
            if (is_tree) {
                const int32_t * tp = c->tree.conv_tap[t];
                for (int64_t k = 0; k < SSM_CONV; ++k) {
                    sumf = std::fmaf(row[tp[k]], wt[k], sumf);
                }
            } else {
                for (int64_t k = 0; k < SSM_CONV; ++k) {
                    sumf = std::fmaf(row[t + k], wt[k], sumf);
                }
            }
            ((float *) (dbase + (size_t) t * dnb1))[ch] = sumf;
        }
        for (int64_t t = t_eff; t < nt; ++t) {
            ((float *) (dbase + (size_t) t * dnb1))[ch] = 0.0f;
        }
    }
}

// one ubatch's graph: the llm_graph_context pieces qwen4exp uses, nothing else
// Tree-aware & prefill-vectorized PLE dilated conv1d + SiLU (Qwen4-35B-A3B decode, verify, and prefill).
// src = {padded [hist + nt, hc_dim] F32, w [kern, hc_dim] (F32, F16, or BF16)}.
// dst = [hc_dim, nt] F32. ud = fg_ctx * (may be nullptr in standalone tests).
static void fg_ple_conv_silu_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const fg_ctx * c = (const fg_ctx *) ud;
    const ggml_tensor * padded = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const int64_t hc_dim = dst->ne[0];
    const int64_t nt = dst->ne[1];
    // Align channel slices to multiples of 4 so ggml_vec_silu_f32 takes the identical 4-wide NEON
    // path as ggml_silu across all thread counts.
    const int64_t n_groups = (hc_dim + 3) / 4;
    const int64_t ch0 = std::min<int64_t>(hc_dim, (n_groups * ith / nth) * 4);
    const int64_t ch1 = std::min<int64_t>(hc_dim, (n_groups * (ith + 1) / nth) * 4);
    if (ch0 >= ch1) return;

    const bool is_tree = c && c->tree.active && nt <= FG_GRAPH_SLOTS;
    const char * pbase = (const char *) padded->data;
    const size_t pnb1 = padded->nb[1];
    const char * wbase = (const char *) w->data;
    const size_t wnb1 = w->nb[1];
    float * dbase = (float *) dst->data;

    auto load_wk = [&](int64_t ch, float wk[PLE_KERN]) {
        if (w->type == GGML_TYPE_F32) {
            const float * wr = (const float *) (wbase + (size_t) ch * wnb1);
            for (int k = 0; k < PLE_KERN; ++k) wk[k] = wr[k];
        } else if (w->type == GGML_TYPE_F16) {
            const ggml_fp16_t * wr = (const ggml_fp16_t *) (wbase + (size_t) ch * wnb1);
            for (int k = 0; k < PLE_KERN; ++k) wk[k] = ggml_fp16_to_fp32(wr[k]);
        } else {
            const ggml_bf16_t * wr = (const ggml_bf16_t *) (wbase + (size_t) ch * wnb1);
            for (int k = 0; k < PLE_KERN; ++k) wk[k] = ggml_bf16_to_fp32(wr[k]);
        }
    };

    static_assert(PLE_KERN == 4 && PLE_NGRAM == 3 && PLE_HIST == 9, "PLE kernel geometry mismatch");

    if (is_tree) {
        for (int64_t ch = ch0; ch < ch1; ++ch) {
            const float * prow = (const float *) (pbase + (size_t) ch * pnb1);
            float wk[PLE_KERN];
            load_wk(ch, wk);
            for (int64_t t = 0; t < nt; ++t) {
                const int32_t * tp = c->tree.ple_tap[t];
                float acc = prow[tp[0]] * wk[0];
                acc = std::fmaf(prow[tp[1]], wk[1], acc);
                acc = std::fmaf(prow[tp[2]], wk[2], acc);
                acc = std::fmaf(prow[tp[3]], wk[3], acc);
                dbase[t * hc_dim + ch] = acc;
            }
        }
        const int64_t nch = ch1 - ch0;
        for (int64_t t = 0; t < nt; ++t) {
            float * drow = dbase + t * hc_dim + ch0;
            ggml_vec_silu_f32((int) nch, drow, drow);
        }
        return;
    }

    // Linear path (decode, linear verify, and prefill):
    // Tile CH_BLK=16 channels x T_BLK=64 tokens in L1 so reads along padded [hist + nt] are
    // contiguous (NEON 4-wide over t), stores into dst [hc_dim, nt] are contiguous cache-line
    // writes along ch (avoiding 32 KiB-stride L1 aliasing on prefill), and ggml_vec_silu_f32
    // runs batched in-place on each contiguous channel block.
    constexpr int64_t CH_BLK = 16;
    constexpr int64_t T_BLK = 64;
    alignas(64) float tile[CH_BLK][T_BLK];
    float wk_blk[CH_BLK][PLE_KERN];

    for (int64_t cb0 = ch0; cb0 < ch1; cb0 += CH_BLK) {
        const int64_t cb = std::min<int64_t>(CH_BLK, ch1 - cb0);
        for (int64_t ci = 0; ci < cb; ++ci) {
            load_wk(cb0 + ci, wk_blk[ci]);
        }
        for (int64_t t0 = 0; t0 < nt; t0 += T_BLK) {
            const int64_t tb = std::min<int64_t>(T_BLK, nt - t0);
            for (int64_t ci = 0; ci < cb; ++ci) {
                const float * prow = (const float *) (pbase + (size_t) (cb0 + ci) * pnb1) + t0;
                const float w0 = wk_blk[ci][0];
                const float w1 = wk_blk[ci][1];
                const float w2 = wk_blk[ci][2];
                const float w3 = wk_blk[ci][3];
                float * dst_t = tile[ci];
                int64_t j = 0;
#if defined(__ARM_NEON)
                const float32x4_t vw0 = vdupq_n_f32(w0);
                const float32x4_t vw1 = vdupq_n_f32(w1);
                const float32x4_t vw2 = vdupq_n_f32(w2);
                const float32x4_t vw3 = vdupq_n_f32(w3);
                for (; j + 4 <= tb; j += 4) {
                    float32x4_t acc = vmulq_f32(vld1q_f32(prow + j + 0), vw0);
                    acc = vfmaq_f32(acc, vld1q_f32(prow + j + 3), vw1);
                    acc = vfmaq_f32(acc, vld1q_f32(prow + j + 6), vw2);
                    acc = vfmaq_f32(acc, vld1q_f32(prow + j + 9), vw3);
                    vst1q_f32(dst_t + j, acc);
                }
#endif
                for (; j < tb; ++j) {
                    float acc = prow[j + 0] * w0;
                    acc = std::fmaf(prow[j + 3], w1, acc);
                    acc = std::fmaf(prow[j + 6], w2, acc);
                    acc = std::fmaf(prow[j + 9], w3, acc);
                    dst_t[j] = acc;
                }
            }
            for (int64_t j = 0; j < tb; ++j) {
                float * drow = dbase + (t0 + j) * hc_dim + cb0;
                for (int64_t ci = 0; ci < cb; ++ci) {
                    drow[ci] = tile[ci][j];
                }
                ggml_vec_silu_f32((int) cb, drow, drow);
            }
        }
    }
}

// Async PLE launch (runs before Layer 0): submits O_DIRECT io_uring reads for ple_rows[0..n_rows).
// src = {per_layer_tok_embd, ple_rows}. dst = [1] F32 status token (1.0 = async ok, 0.0 = fallback).
static void fg_ple_launch_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const fg_model * m = (const fg_model *) ud;
    if (ith != 0) return;
    const ggml_tensor * rows_t = dst->src[1];
    const int64_t n_rows = ggml_nelements(rows_t);
    int rc = -1;
    if (m && m->ple_fn) {
        rc = m->ple_fn(FG_PLE_LAUNCH, (const int32_t *) rows_t->data, n_rows, nullptr, 0, nth, m->ple_ud);
    }
    ((float *) dst->data)[0] = (rc == 0) ? 1.0f : 0.0f;
}

// Context-aware async PLE launch node used by G::build(): if fg_decode_impl already pre-launched
// PLE ahead of graph build / gallocr / k-pool setup, consume the latch in 1 ns with zero double-launch.
static void fg_ple_launch_ctx_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    fg_ctx * c = (fg_ctx *) ud;
    if (ith != 0) return;
    if (c && c->ple_prelaunched) {
        c->ple_prelaunched = false;
        ((float *) dst->data)[0] = 1.0f;
        return;
    }
    const fg_model * m = c ? c->m : nullptr;
    const ggml_tensor * rows_t = dst->src[1];
    const int64_t n_rows = ggml_nelements(rows_t);
    int rc = -1;
    if (m && m->ple_fn) {
        rc = m->ple_fn(FG_PLE_LAUNCH, (const int32_t *) rows_t->data, n_rows, nullptr, 0, nth, m->ple_ud);
    }
    ((float *) dst->data)[0] = (rc == 0) ? 1.0f : 0.0f;
}

static void fg_compute_ple_rows(
    const fg_model & m, const fg_ctx & c, const int32_t * tokens, int n_tokens,
    uint32_t p0, bool is_tree, int32_t * rows) {
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctxw[PLE_NGRAM];
        ctxw[0] = tokens[i];
        bool cut = false;
        if (is_tree) {
            int32_t node = c.tree.parent[i];
            int64_t hist_pos = (int64_t) p0 - 1;
            for (int64_t s = 1; s < PLE_NGRAM; ++s) {
                int64_t t = -1;
                if (!cut) {
                    if (node >= 0) {
                        t = tokens[node];
                        node = c.tree.parent[node];
                    } else if (hist_pos >= 0) {
                        t = c.toks[(size_t) hist_pos];
                        --hist_pos;
                    }
                }
                cut = cut || t < 0 || t == m.ple_eos;
                ctxw[s] = cut ? m.ple_eos : t;
            }
        } else {
            const int64_t p = (int64_t) p0 + i;
            for (int64_t s = 1; s < PLE_NGRAM; ++s) {
                const int64_t t = (cut || p - s < 0) ? -1 : c.toks[(size_t) (p - s)];
                cut = cut || t < 0 || t == m.ple_eos;
                ctxw[s] = cut ? m.ple_eos : t;
            }
        }
        for (int64_t ng = 2; ng <= PLE_NGRAM; ++ng) {
            uint64_t mixed = (uint64_t) ctxw[0] * m.ple_mult[0];
            for (int64_t j = 1; j < ng; ++j) mixed ^= (uint64_t) ctxw[j] * m.ple_mult[j];
            const int64_t base = (ng - 2) * PLE_PER_GRAM;
            for (int64_t gi = 0; gi < PLE_PER_GRAM; ++gi) {
                const int64_t h = base + gi;
                rows[i * PLE_HEADS + h] = (int32_t) (mixed % m.ple_voc[h] + m.ple_off[h]);
            }
        }
    }
}

// Async PLE wait + parallel dequant (runs at Layer 1 right before build_ple):
// awaits async O_DIRECT io_uring batch and dequantizes all rows across nth threads via ggml's
// type traits (bitwise identical to ggml_get_rows for every ggml type), falling back to mmap on error.
// src = {per_layer_tok_embd, ple_rows, ple_tok}. dst = [ne0, n_rows] F32.
static void fg_ple_gather_op(ggml_tensor * dst, int ith, int nth, void * ud) {
    const fg_model * m = (const fg_model *) ud;
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * rows_t = dst->src[1];
    const ggml_tensor * tok = dst->src[2];
    const int64_t ne0 = w->ne[0];
    const int64_t n_rows = ggml_nelements(rows_t);
    const int32_t * rows = (const int32_t *) rows_t->data;
    const size_t row_bytes = w->nb[1];
    const uint8_t * raw_rows = nullptr;
    int rc = -1;
    if (m && m->ple_fn && ((const float *) tok->data)[0] > 0.5f) {
        rc = m->ple_fn(FG_PLE_WAIT, rows, n_rows, &raw_rows, ith, nth, m->ple_ud);
    }
    const bool use_raw = (rc == 0 && raw_rows != nullptr);
    const ggml_to_float_t to_float = (w->type == GGML_TYPE_F32) ? nullptr : ggml_get_type_traits(w->type)->to_float;
    const int64_t r0 = n_rows * ith / nth;
    const int64_t r1 = n_rows * (ith + 1) / nth;
    const char * wbase = (const char *) w->data;
    char * dbase = (char *) dst->data;
    const size_t dnb1 = dst->nb[1];
    for (int64_t r = r0; r < r1; ++r) {
        float * dst_row = (float *) (dbase + (size_t) r * dnb1);
        const void * src_row = use_raw
            ? (const void *) (raw_rows + (size_t) r * row_bytes)
            : (const void *) (wbase + (size_t) rows[r] * row_bytes);
        if (w->type == GGML_TYPE_F32) {
            std::memcpy(dst_row, src_row, (size_t) ne0 * sizeof(float));
        } else {
            to_float(src_row, dst_row, ne0);
        }
    }
}

struct G {
    fg_model & m;
    fg_ctx & c;
    ggml_context * ctx0;
    ggml_cgraph * gf;
    int64_t n_tokens;
    int64_t n_outputs;
    uint32_t n_kv;        // attention cells visible to this ubatch (padded to 256)
    uint32_t n_pool;      // kpool_pad(n_pool_real)
    uint32_t n_new_g;     // new pools to (re)pool, padded
    uint32_t n_sel;
    // inputs
    ggml_tensor *inp_tokens, *inp_pos, *inp_pos_last = nullptr, *inp_out_ids, *ple_rows, *k_idxs, *v_idxs, *idx_k_idxs, *s_copy;
    ggml_tensor *pool_cells, *pool_idxs, *pool_mask, *tail_idxs, *new_pool_idxs, *new_pool_flat, *new_pool_rep, *new_pool_pos;
    std::map<ggml_tensor *, ggml_tensor *> rs_rows;
    ggml_tensor * shexp_pre = nullptr; // shared expert built ahead of the routed experts (opts.shexp_first)
    ggml_tensor * fused_ffn_out = nullptr; // S-c P6: ffn_out produced by the fused combine node
    int32_t rs_z;
    // T2: vmode 1 = verify (all rows out, recurrent state provisional, per-column matmuls), 2 = prefill that also
    // returns h of every row (the crop to the output row moves behind layer 47; per-column matmuls from there on)
    int vmode = 0;
    bool cols_exact = false;
    bool skip_output = false;
    int cols_fallback = 0;
    ggml_tensor * h_src = nullptr; // [m.shape.embedding, HC, rows] pre-head residual (output-flagged)
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pend_gdn; // (state tensor, GDN result)
    std::vector<int> pend_gdn_two_bank; // layer indices using 2-bank zero-copy GDN verify
    struct PConv { ggml_tensor * state; ggml_tensor * input; int64_t cols, ch; };
    std::vector<PConv> pend_conv;
    // Two-microbatch CPU<->HMX pipelining (DeepSeek-style DualPipe overlap across Layers 2..layers-1)
    bool dual_mb = false;
    int64_t n_a = 0, n_b = 0;
    uint32_t n_new_g_a = 1, n_new_g_b = 1;
    ggml_tensor * inp_pos_a = nullptr, * inp_pos_b = nullptr;
    ggml_tensor * new_pool_idxs_a = nullptr, * new_pool_flat_a = nullptr, * new_pool_rep_a = nullptr, * new_pool_pos_a = nullptr;
    ggml_tensor * new_pool_idxs_b = nullptr, * new_pool_flat_b = nullptr, * new_pool_rep_b = nullptr, * new_pool_pos_b = nullptr;

    void cb(ggml_tensor * t, const char * name, int il) {
        if (il >= 0) ggml_format_name(t, "%s-%d", name, il);
        else ggml_set_name(t, name);
    }
    fg_pf_cache pf_packs; // PREFILL: activation packs of the multi-column matmul (flash_dense.cpp); off => plain ggml_mul_mat
    bool npu_fits(int64_t T, int64_t K, int64_t O) const {
        const int64_t t_pad = (T + 31) & ~31LL;
        return T >= c.npu_min_tokens &&
               t_pad * K * 2 <= c.npu_max_act_bytes &&
               t_pad * O * 2 <= c.npu_max_out_bytes;
    }

    ggml_tensor * mm(ggml_tensor * w, ggml_tensor * x) {
        if (!cols_exact && c.npu_mm_fn && !c.npu_failed && m.npu_tensors.count(w) &&
            x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && w->ne[2] == 1 && w->ne[3] == 1) {
            const int64_t K = w->ne[0], R = w->ne[1];
            const int64_t T = ggml_nelements(x) / K;
            if (npu_fits(T, K, R)) {
                ggml_tensor * a[2] = {w, x};
                return ggml_custom_4d(ctx0, GGML_TYPE_F32, R, x->ne[1], x->ne[2], x->ne[3], a, 2, npu_mm_op, GGML_N_TASKS_MAX, &c);
            }
        }
        if (!cols_exact && c.gpu_mm_fn && !c.gpu_failed && m.gpu_tensors.count(w) &&
            x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && w->ne[2] == 1 && w->ne[3] == 1) {
            const int64_t K = w->ne[0], R = w->ne[1];
            const int64_t T = ggml_nelements(x) / K;
            if (T >= c.gpu_min_tokens) {
                ggml_tensor * a[2] = {w, x};
                return ggml_custom_4d(ctx0, GGML_TYPE_F32, R, x->ne[1], x->ne[2], x->ne[3], a, 2, gpu_mm_op, GGML_N_TASKS_MAX, &c);
            }
        }
        if (fg_is_repacked(w) && g_repack_ops.gemv_q4k && repack_type_ok(w->type) &&
            x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && w->ne[2] == 1 && w->ne[3] == 1) {
            const int64_t K = w->ne[0], R = w->ne[1];
            const int64_t T = ggml_nelements(x) / K;
            if (!cols_exact && T >= 9) {
                const bool is_q80 = w->type == GGML_TYPE_Q8_0;
                const int key_ty = is_q80 ? 101 : 100;
                ggml_tensor * pack = nullptr;
                const std::pair<ggml_tensor *, int> key{x, key_ty};
                auto it = pf_packs.find(key);
                if (it != pf_packs.end()) pack = it->second;
                if (!pack) {
                    const size_t bytes = (size_t) T * repack_act_row_bytes(w->type, K);
                    ggml_tensor * pa[1] = {x};
                    pack = ggml_custom_4d(ctx0, GGML_TYPE_I8, (int64_t) bytes, 1, 1, 1, pa, 1, repack_pack_op,
                                          GGML_N_TASKS_MAX, (void *) (uintptr_t) (is_q80 ? 1u : 0u));
                    ggml_set_name(pack, is_q80 ? "repack_pack_q80" : "repack_pack_q8k");
                    pf_packs[key] = pack;
                }
                ggml_tensor * a[2] = {w, pack};
                return ggml_custom_4d(ctx0, GGML_TYPE_F32, R, x->ne[1], x->ne[2], x->ne[3], a, 2, repack_mm_op,
                                      GGML_N_TASKS_MAX, nullptr);
            }
            ggml_tensor * a[2] = {w, x};
            if (w == m.output) {
                return ggml_custom_4d(ctx0, GGML_TYPE_F32, R, x->ne[1], x->ne[2], x->ne[3], a, 2, repack_mm_head_op,
                                      GGML_N_TASKS_MAX, (void *) &c);
            }
            return ggml_custom_4d(ctx0, GGML_TYPE_F32, R, x->ne[1], x->ne[2], x->ne[3], a, 2, repack_mm_op,
                                  GGML_N_TASKS_MAX, nullptr);
        }
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
        if (w->type == GGML_TYPE_BF16 && w->ne[0] % 8 == 0 && w->ne[1] % 4 == 0 &&
            w->ne[2] == 1 && w->ne[3] == 1 && x->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(w) && ggml_is_contiguous(x)) {
            const int64_t K = w->ne[0], R = w->ne[1];
            const int64_t T = ggml_nelements(x) / K;
            if (!cols_exact && T >= 9) {
                ggml_tensor * pack = nullptr;
                const std::pair<ggml_tensor *, int> key{x, 102};
                auto it = pf_packs.find(key);
                if (it != pf_packs.end()) pack = it->second;
                if (!pack) {
                    const size_t bytes = (size_t) ((T + 7) / 8) * (size_t) K * 8u * sizeof(uint16_t);
                    ggml_tensor * pa[1] = {x};
                    pack = ggml_custom_4d(ctx0, GGML_TYPE_I8, (int64_t) bytes, 1, 1, 1, pa, 1, bf16_pack_op,
                                          GGML_N_TASKS_MAX, nullptr);
                    ggml_set_name(pack, "bf16_pack");
                    pf_packs[key] = pack;
                }
                ggml_tensor * a[2] = {w, pack};
                return ggml_custom_4d(ctx0, GGML_TYPE_F32, R, x->ne[1], x->ne[2], x->ne[3], a, 2, bf16_mm_op,
                                      GGML_N_TASKS_MAX, nullptr);
            }
            ggml_tensor * a[2] = {w, x};
            return ggml_custom_4d(ctx0, GGML_TYPE_F32, R, x->ne[1], x->ne[2], x->ne[3], a, 2, bf16_mm_op,
                                  GGML_N_TASKS_MAX, nullptr);
        }
#endif
        // T2 verify (cols_exact, 2-16 columns): per-column vec_dot so every row equals its one-token decode
        if (cols_exact && x->ne[1] > 1) {
            if (x->ne[2] == 1 && x->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1 && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
                ggml_tensor * a[2] = {w, x};
                return ggml_custom_4d(ctx0, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, a, 2, mm_cols_op, GGML_N_TASKS_MAX, nullptr);
            }
            ++cols_fallback;
        }
        return fg_pf_mm(ctx0, w, x, &pf_packs); // PREFILL dispatch (plain ggml_mul_mat when its switch is off)
    }
    ggml_tensor * build_norm(ggml_tensor * cur, ggml_tensor * mw, int il) {
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && cur->type == GGML_TYPE_F32 &&
            (!mw || (mw->type == GGML_TYPE_F32 && mw->ne[0] == cur->ne[0] && ggml_is_contiguous(mw)))) {
            ggml_tensor * a[2] = {cur, mw};
            ggml_tensor * y = ggml_custom_4d(ctx0, GGML_TYPE_F32, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3],
                                             a, mw ? 2 : 1, fg_rms_norm_mul_op, GGML_N_TASKS_MAX, nullptr);
            cb(y, "norm", il);
            return y;
        }
#endif
        cur = ggml_rms_norm(ctx0, cur, EPS);
        if (mw) {
            cb(cur, "norm", il);
            cur = ggml_mul(ctx0, cur, mw);
        }
        return cur;
    }

    ggml_tensor * build_sigmoid(ggml_tensor * x) {
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && x->type == GGML_TYPE_F32) {
            ggml_tensor * a[1] = {x};
            return ggml_custom_4d(ctx0, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                                  a, 1, fg_sigmoid_op, GGML_N_TASKS_MAX, nullptr);
        }
#endif
        return ggml_sigmoid(ctx0, x);
    }

    ggml_tensor * build_mul_sigmoid(ggml_tensor * x, ggml_tensor * gate) {
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && x->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 &&
            x->ne[0] == gate->ne[0] && x->ne[1] == gate->ne[1] && x->ne[2] == gate->ne[2] && x->ne[3] == gate->ne[3]) {
            ggml_tensor * a[2] = {x, gate};
            return ggml_custom_4d(ctx0, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                                  a, 2, fg_mul_sigmoid_op, GGML_N_TASKS_MAX, nullptr);
        }
#endif
        return ggml_mul(ctx0, x, ggml_sigmoid(ctx0, gate));
    }

    struct hc_mix { ggml_tensor * cur; ggml_tensor * inject; };

    bool try_build_hc_norm_inject(
        ggml_tensor * x, ggml_tensor * w_norm, ggml_tensor * w_inject, int64_t nt, int il,
        const char * norm_name, const char * inj_name,
        ggml_tensor *& out_xn, ggml_tensor *& out_inject) {
#if defined(__ARM_NEON)
        const int64_t hc_dim = HC * m.shape.embedding;
        if (fg_is_qwen4_fast(m) && !c.trace &&
            w_inject && !m.npu_tensors.count(w_inject) &&
            fg_hc_norm_inject_supported(x, w_norm, w_inject)) {
            ggml_tensor * fa[3] = {x, w_norm, w_inject};
            ggml_tensor * fused = ggml_custom_4d(
                ctx0, GGML_TYPE_F32, (hc_dim + HC) * nt, 1, 1, 1,
                fa, 3, fg_hc_norm_inject_op, GGML_N_TASKS_MAX, nullptr);
            cb(fused, "hc_norm_inject", il);
            out_xn = ggml_view_2d(ctx0, fused, hc_dim, nt, (size_t) hc_dim * sizeof(float), 0);
            cb(out_xn, norm_name, il);
            out_inject = ggml_view_2d(ctx0, fused, HC, nt, (size_t) HC * sizeof(float),
                                      (size_t) hc_dim * (size_t) nt * sizeof(float));
            cb(out_inject, inj_name, il);
            return true;
        }
#else
        (void) x; (void) w_norm; (void) w_inject; (void) nt; (void) il;
        (void) norm_name; (void) inj_name; (void) out_xn; (void) out_inject;
#endif
        return false;
    }

    hc_mix build_hc_mix(ggml_tensor * x, ggml_tensor * w_norm, ggml_tensor * w_down, ggml_tensor * w_up, ggml_tensor * w_inject, int il, bool is_attn = false) {
        const int64_t hc_dim = HC * m.shape.embedding;
        const int64_t nt = x->ne[2];
        const int tap_slot = (is_attn && c.dflash_taps.tap_mode == 1) ? c.dflash_taps.slot_for_layer(il) : -1;
        auto maybe_tap_mixed = [&](ggml_tensor * mixed) {
            if (tap_slot >= 0) {
                ggml_tensor * ta[1] = {mixed};
                ggml_tensor * tn = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, ta, 1, fg_dflash_tap_vec_op,
                                                  GGML_N_TASKS_MAX, c.alloc_tap_ud(tap_slot, 0));
                ggml_build_forward_expand(gf, tn);
            }
        };
        if ((c.opts.fuse & FG_FUSE_HC) && !fuse_hc_mix_supported(nt, w_down, w_up, w_inject, cols_exact)) c.fuse_fallback[0]++;
        if ((c.opts.fuse & FG_FUSE_HC) && fuse_hc_mix_supported(nt, w_down, w_up, w_inject, cols_exact)) {
            c.fuse_built[0]++;
#if defined(__ARM_NEON)
            if (m.shape.layers == qwen4_35b_shape.layers && (m.shape.embedding % 256) == 0 && !c.trace) {
                // Folded megakernel P1: RMSNorm + quant + w_down/w_inject + SiLU + quant + w_up + hc_pre_gated
                // in ONE node (3 spin barriers total, eliminates 80 fg_hc_pre_gated_op nodes & 12.8 MB gate DRAM!).
                FuseBarrier * bar = c.fuse_barrier();
                bar->param = 1;
                if (tap_slot >= 0) {
                    bar->tap_ctx = &c;
                    bar->tap_slot = tap_slot;
                    bar->tap_tok_off = 0;
                }
                ggml_tensor * f = fuse_build_hc_mix(ctx0, bar, x, w_norm, w_down, w_up, w_inject, cols_exact);
                cb(f, "hc_mix_fused", il);
                ggml_tensor * mixed = ggml_view_2d(ctx0, f, m.shape.embedding, nt, m.shape.embedding * sizeof(float), 0);
                cb(mixed, "hc_mixed", il);
                ggml_tensor * inject = nullptr;
                if (w_inject) {
                    const int64_t n_inj = w_inject->ne[1];
                    inject = ggml_view_2d(ctx0, f, n_inj, nt, (size_t) n_inj * sizeof(float),
                                          (size_t) m.shape.embedding * (size_t) nt * sizeof(float));
                }
                return {mixed, inject};
            }
#endif
            // S-c P1: one fused node for norm, down, silu, up and inject (bitwise = the nodes below); hc_pre stays
            ggml_tensor * f = fuse_build_hc_mix(ctx0, c.fuse_barrier(), x, w_norm, w_down, w_up, w_inject, cols_exact);
            cb(f, "hc_mix_fused", il);
            ggml_tensor * xn3 = ggml_view_3d(ctx0, f, m.shape.embedding, HC, nt, m.shape.embedding * sizeof(float), f->nb[1], 0);
            ggml_tensor * gate3 = ggml_view_3d(ctx0, f, m.shape.embedding, HC, nt, m.shape.embedding * sizeof(float), f->nb[1], hc_dim * sizeof(float));
            ggml_tensor * mixed = nullptr;
#if defined(__ARM_NEON)
            if (m.shape.layers == qwen4_35b_shape.layers) {
                ggml_tensor * ha[2] = {xn3, gate3};
                mixed = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, nt, 1, 1, ha, 2, fg_hc_pre_gated_op, GGML_N_TASKS_MAX, nullptr);
            }
#endif
            if (!mixed) mixed = ggml_dsv4_hc_pre_gated(ctx0, xn3, gate3, 1.0f / (float) HC);
            cb(mixed, "hc_mixed", il);
            maybe_tap_mixed(mixed);
            ggml_tensor * inject = nullptr;
            if (w_inject) inject = ggml_view_2d(ctx0, f, w_inject->ne[1], nt, f->nb[1], 2 * hc_dim * sizeof(float));
            return {mixed, inject};
        }
        ggml_tensor * xn = nullptr;
        ggml_tensor * inject = nullptr;
        if (!try_build_hc_norm_inject(x, w_norm, w_inject, nt, il, "hc_norm", "hc_inject", xn, inject)) {
            xn = build_norm(x, w_norm, -1);
            xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
            cb(xn, "hc_norm", il);
        }
        if (can_npu_hc_chain(w_down, w_up, xn)) {
            if (w_inject && !inject) {
                // Single-RPC in-VTCM `hc_down -> scale*SiLU -> hc_up` overlapped with CPU `w_inject`!
                ggml_tensor * la[3] = {w_down, w_up, xn};
                ggml_tensor * c_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 3,
                                                     npu_hc_chain_mix_launch_op, GGML_N_TASKS_MAX, &c);
                cb(c_tok, "npu_hc_chain_launch", il);
                ggml_build_forward_expand(gf, c_tok);
                ggml_tensor * inj_mm = mm(w_inject, xn);
                cb(inj_mm, "hc_inject_mm", il);
                inject = ggml_scale(ctx0, inj_mm, 1.0f / (float) HC);
                cb(inject, "hc_inject", il);
                ggml_build_forward_expand(gf, inject);
                ggml_tensor * wa[4] = {w_down, w_up, xn, c_tok};
                ggml_tensor * mixed = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, nt, 1, 1,
                                                     wa, 4, npu_hc_chain_mix_wait_op, GGML_N_TASKS_MAX, &c);
                cb(mixed, "hc_chain_mixed", il);
                ggml_build_forward_expand(gf, mixed);
                maybe_tap_mixed(mixed);
                return {mixed, inject};
            } else {
                ggml_tensor * ca[3] = {w_down, w_up, xn};
                ggml_tensor * mixed = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, nt, 1, 1,
                                                     ca, 3, npu_hc_chain_mix_op, GGML_N_TASKS_MAX, &c);
                cb(mixed, "hc_chain_mixed", il);
                maybe_tap_mixed(mixed);
                return {mixed, inject};
            }
        }
        ggml_tensor * lo_raw = nullptr;
        if (!inject && !cols_exact && c.npu_mm_fn && !c.npu_failed && w_inject &&
            m.npu_tensors.count(w_down) && xn->type == GGML_TYPE_F32 && ggml_is_contiguous(xn) &&
            npu_fits(nt, w_down->ne[0], w_down->ne[1])) {
            // Overlap Hexagon HMX hc_down [8192 -> 256] with CPU hc_inject [8192 -> 4].
            ggml_tensor * la[2] = {w_down, xn};
            ggml_tensor * d_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 2, npu_mm_launch_op, GGML_N_TASKS_MAX, &c);
            cb(d_tok, "npu_hc_down_launch", il);
            ggml_build_forward_expand(gf, d_tok);
            ggml_tensor * inj_mm = mm(w_inject, xn);
            cb(inj_mm, "hc_inject_mm", il);
            inject = ggml_scale(ctx0, inj_mm, 1.0f / (float) HC);
            cb(inject, "hc_inject", il);
            ggml_build_forward_expand(gf, inject);
            ggml_tensor * wa[3] = {w_down, xn, d_tok};
            lo_raw = ggml_custom_4d(ctx0, GGML_TYPE_F32, w_down->ne[1], nt, 1, 1, wa, 3, npu_mm_wait_op, GGML_N_TASKS_MAX, &c);
            cb(lo_raw, "npu_hc_down_wait", il);
            ggml_build_forward_expand(gf, lo_raw);
        } else {
            lo_raw = mm(w_down, xn);
        }
        ggml_tensor * lo = nullptr;
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) &&
            lo_raw->type == GGML_TYPE_F32 && ggml_is_contiguous(lo_raw)) {
            const float inv_hc = 1.0f / (float) HC;
            uint32_t sb = 0;
            std::memcpy(&sb, &inv_hc, sizeof(float));
            ggml_tensor * sa[1] = {lo_raw};
            lo = ggml_custom_4d(ctx0, GGML_TYPE_F32, lo_raw->ne[0], lo_raw->ne[1], lo_raw->ne[2], lo_raw->ne[3],
                                sa, 1, fg_scale_silu_op, GGML_N_TASKS_MAX, (void *) (uintptr_t) sb);
            cb(lo, "hc_lo_silu", il);
        }
#endif
        if (!lo) {
            lo = ggml_scale(ctx0, lo_raw, 1.0f / (float) HC);
            lo = ggml_silu(ctx0, lo);
        }
        ggml_tensor * mixed = nullptr;
        if (!cols_exact && c.npu_hc_mix_fn && !c.npu_failed &&
            m.npu_tensors.count(w_up) &&
            lo->type == GGML_TYPE_F32 && ggml_is_contiguous(lo) &&
            xn->type == GGML_TYPE_F32 && ggml_is_contiguous(xn) &&
            w_up->ne[2] == 1 && w_up->ne[3] == 1 &&
            w_up->ne[1] == hc_dim && (m.shape.embedding % 32) == 0 &&
            npu_fits(nt, w_up->ne[0], w_up->ne[1])) {
            // Fused Hexagon HMX hc_up + L1-hot hc_pre_gated unpack (zero 16 MiB gate tensor in DRAM!).
            ggml_tensor * ha[3] = {w_up, lo, xn};
            mixed = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, nt, 1, 1,
                                   ha, 3, npu_hc_up_mix_op, GGML_N_TASKS_MAX, &c);
            cb(mixed, "hc_up_mixed", il);
        } else {
            ggml_tensor * gate = mm(w_up, lo);
            cb(gate, "hc_gate", il);
            if (il >= 0) {
                ggml_tensor * xn3 = ggml_reshape_3d(ctx0, xn, m.shape.embedding, HC, nt);
                ggml_tensor * gate3 = ggml_reshape_3d(ctx0, gate, m.shape.embedding, HC, nt);
#if defined(__ARM_NEON)
                if (m.shape.layers == qwen4_35b_shape.layers) {
                    ggml_tensor * ha[2] = {xn3, gate3};
                    mixed = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, nt, 1, 1, ha, 2, fg_hc_pre_gated_op, GGML_N_TASKS_MAX, nullptr);
                }
#endif
                if (!mixed) mixed = ggml_dsv4_hc_pre_gated(ctx0, xn3, gate3, 1.0f / (float) HC);
            } else {
#if defined(__ARM_NEON)
                if (m.shape.layers == qwen4_35b_shape.layers) {
                    ggml_tensor * xn3 = ggml_reshape_3d(ctx0, xn, m.shape.embedding, HC, nt);
                    ggml_tensor * gate3 = ggml_reshape_3d(ctx0, gate, m.shape.embedding, HC, nt);
                    ggml_tensor * ha[2] = {xn3, gate3};
                    mixed = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, nt, 1, 1, ha, 2, fg_hc_pre_gated_op, GGML_N_TASKS_MAX, nullptr);
                }
#endif
                if (!mixed) {
                    ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
                    gated = ggml_reshape_3d(ctx0, gated, m.shape.embedding, HC, nt);
                    mixed = ggml_view_2d(ctx0, gated, m.shape.embedding, nt, ggml_row_size(gated->type, m.shape.embedding) * HC, 0);
                    mixed = ggml_cont(ctx0, mixed);
                    for (int64_t s = 1; s < HC; ++s) {
                        ggml_tensor * v = ggml_view_2d(ctx0, gated, m.shape.embedding, nt, ggml_row_size(gated->type, m.shape.embedding) * HC,
                                                       ggml_row_size(gated->type, m.shape.embedding) * s);
                        mixed = ggml_add(ctx0, mixed, v);
                    }
                    mixed = ggml_scale(ctx0, mixed, 1.0f / (float) HC);
                }
            }
            cb(mixed, "hc_mixed", il);
        }
        if (w_inject && !inject) {
            inject = ggml_scale(ctx0, mm(w_inject, xn), 1.0f / (float) HC);
            cb(inject, "hc_inject", il);
        }
        maybe_tap_mixed(mixed);
        return {mixed, inject};
    }

    ggml_tensor * build_hc_combine(ggml_tensor * residual, ggml_tensor * block_out, ggml_tensor * inject, int il, bool is_ffn = false) {
        const int tap_slot = (is_ffn && c.dflash_taps.tap_mode == 0) ? c.dflash_taps.slot_for_layer(il) : -1;
        if (c.opts.fuse & FG_FUSE_HCPOST) {
            // S-c P2: sigmoid, scale 2 and hc_post in one node (bitwise = the nodes below; no FMA, as production)
            FuseBarrier * b = c.fuse_barrier();
            if (tap_slot >= 0) {
                b->tap_ctx = &c;
                b->tap_slot = tap_slot;
                b->tap_tok_off = 0;
            }
            if (ggml_tensor * f = fuse_build_hc_combine(ctx0, b, residual, block_out, inject)) {
                cb(f, "hc_combine", il);
                c.fuse_built[1]++;
                return f;
            }
            c.fuse_fallback[1]++;
        }
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && residual->type == GGML_TYPE_F32 &&
            block_out->type == GGML_TYPE_F32 && inject->type == GGML_TYPE_F32) {
            ggml_tensor * pa[3] = {residual, block_out, inject};
            void * tap_ud = (tap_slot >= 0) ? (void *) c.alloc_tap_ud(tap_slot, 0) : nullptr;
            ggml_tensor * cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, residual->ne[0], residual->ne[1], residual->ne[2], 1,
                                               pa, 3, fg_hc_post_op, GGML_N_TASKS_MAX, tap_ud);
            cb(cur, "hc_combine", il);
            return cur;
        }
#endif
        ggml_tensor * w = build_sigmoid(inject);
        w = ggml_scale(ctx0, w, 2.0f);
        ggml_tensor * cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        cb(cur, "hc_combine", il);
#if defined(__ARM_NEON)
        if (tap_slot >= 0) {
            ggml_tensor * ta[1] = {cur};
            ggml_tensor * tn = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, ta, 1, fg_dflash_tap_op,
                                              GGML_N_TASKS_MAX, c.alloc_tap_ud(tap_slot, 0));
            ggml_build_forward_expand(gf, tn);
        }
#endif
        return cur;
    }

    ggml_tensor * build_hc_combine_ffn(
        ggml_tensor * residual, ggml_tensor * moe_out, ggml_tensor * shexp_dn,
        ggml_tensor * sh_gate, ggml_tensor * inject, int il) {
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && !c.trace &&
            !(c.opts.fuse & FG_FUSE_HCPOST) &&
            residual->type == GGML_TYPE_F32 && moe_out->type == GGML_TYPE_F32 &&
            shexp_dn->type == GGML_TYPE_F32 && sh_gate->type == GGML_TYPE_F32 &&
            inject->type == GGML_TYPE_F32) {
            ggml_tensor * pa[5] = {residual, moe_out, shexp_dn, sh_gate, inject};
            ggml_tensor * cur = ggml_custom_4d(
                ctx0, GGML_TYPE_F32, residual->ne[0], residual->ne[1], residual->ne[2], 1,
                pa, 5, fg_hc_post_ffn_op, GGML_N_TASKS_MAX, nullptr);
            cb(cur, "hc_combine", il);
            return cur;
        }
#endif
        ggml_tensor * ffn_out = ggml_add(ctx0, moe_out, ggml_mul(ctx0, shexp_dn, sh_gate));
        cb(ffn_out, "ffn_out", il);
        return build_hc_combine(residual, ffn_out, inject, il);
    }

    static bool fg_direct_npu_act_enabled() {
        const char * e = std::getenv("OXE_DIRECT_NPU_ACT");
        return !e || e[0] != '0' || e[1] != '\0';
    }

    static bool fg_npu_shexp_chain_enabled() {
        const char * e = std::getenv("OXE_NPU_SHEXP_CHAIN");
        return !e || e[0] != '0' || e[1] != '\0';
    }

    bool try_build_hc_combine_norm_inject(
        ggml_tensor * residual, ggml_tensor * block_out, ggml_tensor * inject,
        ggml_tensor * next_w_norm, ggml_tensor * next_w_inject, int64_t nt, int il, int next_il,
        ggml_tensor *& out_res, ggml_tensor *& out_xn, ggml_tensor *& out_inj,
        bool enable_direct_act = false) {
#if defined(__ARM_NEON)
        const int64_t E = m.shape.embedding;
        const int64_t hc_dim = HC * E;
        if (fg_is_qwen4_fast(m) && !c.trace &&
            !(c.opts.fuse & FG_FUSE_HCPOST) &&
            next_w_norm && next_w_inject && !m.npu_tensors.count(next_w_inject) &&
            residual->type == GGML_TYPE_F32 && block_out->type == GGML_TYPE_F32 &&
            inject->type == GGML_TYPE_F32 &&
            fg_hc_norm_inject_supported(residual, next_w_norm, next_w_inject)) {
            const bool use_direct = enable_direct_act && c.npu_direct_act_fn && !c.npu_failed &&
                                    (E % 32) == 0 && fg_direct_npu_act_enabled();
            ggml_tensor * fa[5] = {residual, block_out, inject, next_w_norm, next_w_inject};
            ggml_tensor * fused = ggml_custom_4d(
                ctx0, GGML_TYPE_F32, (2 * hc_dim + HC) * nt, 1, 1, 1,
                fa, 5,
                use_direct ? fg_hc_post_norm_inject_direct_op : fg_hc_post_norm_inject_op,
                GGML_N_TASKS_MAX,
                use_direct ? (void *) &c : nullptr);
            cb(fused, "hc_post_norm_inject", il);
            const size_t res_bytes = (size_t) hc_dim * (size_t) nt * sizeof(float);
            out_res = ggml_view_3d(ctx0, fused, E, HC, nt,
                                   (size_t) E * sizeof(float), (size_t) hc_dim * sizeof(float), 0);
            cb(out_res, "hc_combine", il);
            out_xn = ggml_view_2d(ctx0, fused, hc_dim, nt, (size_t) hc_dim * sizeof(float), res_bytes);
            cb(out_xn, "hc_norm", next_il);
            out_inj = ggml_view_2d(ctx0, fused, HC, nt, (size_t) HC * sizeof(float), 2 * res_bytes);
            cb(out_inj, "hc_inject", next_il);
            return true;
        }
#else
        (void) residual; (void) block_out; (void) inject; (void) next_w_norm; (void) next_w_inject;
        (void) nt; (void) il; (void) next_il; (void) out_res; (void) out_xn; (void) out_inj;
        (void) enable_direct_act;
#endif
        return false;
    }

    bool try_build_hc_combine_ffn_norm_inject(
        ggml_tensor * residual, ggml_tensor * moe_out, ggml_tensor * shexp_dn,
        ggml_tensor * sh_gate, ggml_tensor * inject,
        ggml_tensor * next_w_norm, ggml_tensor * next_w_inject, int64_t nt, int il, int next_il,
        ggml_tensor *& out_res, ggml_tensor *& out_xn, ggml_tensor *& out_inj,
        bool enable_direct_act = false) {
#if defined(__ARM_NEON)
        const int64_t E = m.shape.embedding;
        const int64_t hc_dim = HC * E;
        if (fg_is_qwen4_fast(m) && !c.trace &&
            !(c.opts.fuse & FG_FUSE_HCPOST) &&
            next_w_norm && next_w_inject && !m.npu_tensors.count(next_w_inject) &&
            residual->type == GGML_TYPE_F32 && moe_out->type == GGML_TYPE_F32 &&
            shexp_dn->type == GGML_TYPE_F32 && sh_gate->type == GGML_TYPE_F32 &&
            inject->type == GGML_TYPE_F32 &&
            fg_hc_norm_inject_supported(residual, next_w_norm, next_w_inject)) {
            const bool use_direct = enable_direct_act && c.npu_direct_act_fn && !c.npu_failed &&
                                    (E % 32) == 0 && fg_direct_npu_act_enabled();
            ggml_tensor * fa[7] = {residual, moe_out, shexp_dn, sh_gate, inject, next_w_norm, next_w_inject};
            ggml_tensor * fused = ggml_custom_4d(
                ctx0, GGML_TYPE_F32, (2 * hc_dim + HC) * nt, 1, 1, 1,
                fa, 7,
                use_direct ? fg_hc_post_ffn_norm_inject_direct_op : fg_hc_post_ffn_norm_inject_op,
                GGML_N_TASKS_MAX,
                use_direct ? (void *) &c : nullptr);
            cb(fused, "hc_post_ffn_norm_inject", il);
            const size_t res_bytes = (size_t) hc_dim * (size_t) nt * sizeof(float);
            out_res = ggml_view_3d(ctx0, fused, E, HC, nt,
                                   (size_t) E * sizeof(float), (size_t) hc_dim * sizeof(float), 0);
            cb(out_res, "l_last", il);
            out_xn = ggml_view_2d(ctx0, fused, hc_dim, nt, (size_t) hc_dim * sizeof(float), res_bytes);
            cb(out_xn, "hc_norm", next_il);
            out_inj = ggml_view_2d(ctx0, fused, HC, nt, (size_t) HC * sizeof(float), 2 * res_bytes);
            cb(out_inj, "hc_inject", next_il);
            return true;
        }
#else
        (void) residual; (void) moe_out; (void) shexp_dn; (void) sh_gate; (void) inject;
        (void) next_w_norm; (void) next_w_inject; (void) nt; (void) il; (void) next_il;
        (void) out_res; (void) out_xn; (void) out_inj; (void) enable_direct_act;
#endif
        return false;
    }

    bool try_build_ssm_beta_alpha(
        const Layer & L, ggml_tensor * cur, int64_t nt, int il,
        ggml_tensor *& out_beta, ggml_tensor *& out_gate) {
#if defined(__ARM_NEON)
        const int64_t hv = m.shape.value_heads;
        if (fg_is_qwen4_fast(m) && !c.trace &&
            fg_ssm_beta_alpha_supported(L.ssm_beta, L.ssm_alpha, cur, L.ssm_dt, L.ssm_a) &&
            L.ssm_beta->ne[1] == hv) {
            ggml_tensor * sa[5] = {L.ssm_beta, L.ssm_alpha, cur, L.ssm_dt, L.ssm_a};
            ggml_tensor * comb = ggml_custom_4d(
                ctx0, GGML_TYPE_F32, 2 * hv * nt, 1, 1, 1,
                sa, 5, fg_ssm_beta_alpha_op, GGML_N_TASKS_MAX, nullptr);
            cb(comb, "ssm_beta_alpha", il);
            const size_t stride_tok = (size_t) hv * sizeof(float);
            const size_t stride_seq = stride_tok * (size_t) nt;
            out_beta = ggml_view_4d(ctx0, comb, 1, hv, nt, 1, sizeof(float), stride_tok, stride_seq, 0);
            cb(out_beta, "beta_sigmoid", il);
            out_gate = ggml_view_4d(ctx0, comb, 1, hv, nt, 1, sizeof(float), stride_tok, stride_seq, stride_seq);
            cb(out_gate, "gate", il);
            return true;
        }
#else
        (void) L; (void) cur; (void) nt; (void) il; (void) out_beta; (void) out_gate;
#endif
        return false;
    }

    // llm_graph_context::build_rs, one sequence: s_copy = [0], head 0, size 1
    ggml_tensor * build_rs(ggml_tensor * s, int32_t state_size) {
        ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);
        if (rs_z < 0 && c.opts.rs_view) {
            // one sequence, not fresh: s_copy = [0], so get_rows(states, s_copy) is a plain f32 copy of row 0. ggml
            // splits get_rows by rows, i.e. ONE thread copied each 3 MB GDN state (36 layers, ~9 ms/token); a view of
            // row 0 gives the same bits. Readers run before the state write-back (it depends on their output).
            return ggml_view_2d(ctx0, states, state_size, 1, states->nb[1], 0);
        }
        ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size * (rs_z >= 0), rs_z * states->nb[1] * (rs_z >= 0));
        ggml_build_forward_expand(gf, ggml_scale_inplace(ctx0, state_zero, 0));
        const int64_t n_rs = 1, n_seqs = 1;
        const int64_t i0 = n_rs - s_copy->ne[0];
        ggml_tensor * states_all = ggml_get_rows(ctx0, states, s_copy);
        ggml_tensor * output_states = ggml_view_2d(ctx0, states_all, state_size, n_seqs, states_all->nb[1], 0);
        ggml_build_forward_expand(gf, output_states);
        ggml_tensor * states_extra = ggml_view_2d(ctx0, states_all, state_size, n_rs - n_seqs, states_all->nb[1], (n_seqs - i0) * states_all->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, states_extra, ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (0 + n_seqs) * s->nb[1])));
        return output_states;
    }

    ggml_tensor * build_conv_state_at(ggml_tensor * conv_states_all, ggml_tensor * x, int64_t state_cols, int64_t channels, int il) {
        const int64_t n_seqs = 1;
        const int64_t row_total = conv_states_all->ne[0];
        GGML_ASSERT(state_cols * channels == row_total);
        auto it = rs_rows.find(conv_states_all);
        if (it == rs_rows.end()) it = rs_rows.emplace(conv_states_all, build_rs(conv_states_all, (int32_t) row_total)).first;
        ggml_tensor * rows = it->second;
        ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
        cb(state, "conv_state_at", il);
        ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
        if (vmode == 1) {
            // verify: no state write; fg_commit(m) copies the window [m, m + state_cols) of conv_input per channel
            ggml_set_output(conv_input);
            ggml_build_forward_expand(gf, conv_input);
            pend_conv.push_back({conv_states_all, conv_input, state_cols, channels});
            return conv_input;
        }
        const size_t row_size = ggml_row_size(conv_states_all->type, row_total);
        const uint32_t mem_size = 1, kv_head = 0;
        const int64_t n_slots = 1;
        for (int64_t slot = 0; slot < n_slots; ++slot) {
            const int64_t s_idx = std::max<int64_t>(0, conv_input->ne[0] - state_cols - slot);
            ggml_tensor * tail = ggml_view_3d(ctx0, conv_input, state_cols, channels, n_seqs, conv_input->nb[1], conv_input->nb[2],
                                              ggml_row_size(conv_input->type, s_idx));
            ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all, state_cols * channels, n_seqs, conv_states_all->nb[1],
                                             (slot * mem_size + kv_head) * row_size);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));
        }
        return conv_input;
    }

    ggml_tensor * build_ple(ggml_tensor * emb, ggml_tensor * hidden, int il) {
        const int64_t hc_dim = HC * m.shape.embedding;
        const Layer & L = m.layers[il];
        ggml_tensor * key = mm(L.ple_key, emb);
        cb(key, "ple_key_mm", il);
        ggml_tensor * value = mm(L.ple_value, emb);
        cb(value, "ple_value_mm", il);
        auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
            ggml_tensor * t = ggml_reshape_3d(ctx0, x, m.shape.embedding, HC, n_tokens);
            return build_norm(t, w, -1);
        };
        key = grouped_norm(key, L.ple_norm_key);
        ggml_tensor * query = grouped_norm(hidden, L.ple_norm_query);
        ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
        s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) m.shape.embedding));
        ggml_tensor * mag = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
        ggml_tensor * gate = build_sigmoid(ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
        cb(gate, "ple_gate", il);
        ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, m.shape.embedding, 1, n_tokens);
        v3 = ggml_repeat_4d(ctx0, v3, m.shape.embedding, HC, n_tokens, 1);
        ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
        cb(gated, "ple_gated_value", il);
        ggml_tensor * normalized = grouped_norm(ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens), L.ple_norm_conv);
        normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);
        const int64_t kern = PLE_KERN, dil = PLE_NGRAM, hist = (kern - 1) * dil;
        const int64_t n_seqs = 1, n_seq_tokens = n_tokens;
        ggml_tensor * padded = build_conv_state_at(c.p_l, ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs), hist, hc_dim, il);
        ggml_tensor *conv_out;
        if (fg_is_qwen4_fast(m)) {
            ggml_tensor * pa[2] = {padded, L.ple_conv1d};
            conv_out = ggml_custom_4d(ctx0, GGML_TYPE_F32, hc_dim, n_seq_tokens, 1, 1, pa, 2,
                                      fg_ple_conv_silu_op, GGML_N_TASKS_MAX, &c);
            cb(conv_out, "ple_conv_silu", il);
            conv_out = ggml_reshape_3d(ctx0, conv_out, m.shape.embedding, HC, n_tokens);
            cb(conv_out, "ple_conv_out", il);
            return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
        } else {
            conv_out = nullptr;
            for (int64_t k = 0; k < kern; ++k) {
                const int64_t start = hist - (kern - 1 - k) * dil;
                ggml_tensor * shifted = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs, padded->nb[1],
                                                                                          padded->nb[2], ggml_row_size(padded->type, start))));
                ggml_tensor * wk = ggml_cont(ctx0, ggml_view_2d(ctx0, L.ple_conv1d, 1, hc_dim, L.ple_conv1d->nb[1], k * L.ple_conv1d->nb[0]));
                wk = ggml_reshape_1d(ctx0, wk, hc_dim);
                if (wk->type != GGML_TYPE_F32) wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
                ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
                conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
            }
        }
        conv_out = ggml_silu(ctx0, conv_out);
        conv_out = ggml_reshape_3d(ctx0, ggml_cont(ctx0, conv_out), m.shape.embedding, HC, n_tokens);
        cb(conv_out, "ple_conv_out", il);
        return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
    }

    // Writes this layer's indexer key cache (`c.ik_tail[il]` + `c.pk_l[il]` in compact mode, or legacy `c.ik_l[il]`)
    // and newly-completed pool representatives; returns either the `qsa_pool_write` dependency token (when `use_pk`)
    // or the legacy `pooled_st` view `[IDX_D, n_cells]` for downstream scoring.
    ggml_tensor * build_qsa_kv_update(ggml_tensor * cur, int il, ggml_tensor * k_raw_pre = nullptr) {
        const Layer & L = m.layers[il];
        ggml_tensor * k_raw = k_raw_pre ? k_raw_pre : mm(L.index_k_proj, cur);
        cb(k_raw, "indexer_k_raw", il);
        if (fg_compact_idx(m) && c.ik_tail[il] && c.pk_l[il] &&
            k_raw->type == GGML_TYPE_F32 && c.ik_tail[il]->type == GGML_TYPE_F16 &&
            idx_k_idxs->type == GGML_TYPE_I64 && new_pool_flat->type == GGML_TYPE_I32 &&
            L.index_k_norm && L.index_k_norm->type == GGML_TYPE_F32) {
            ggml_tensor * qa[5] = {k_raw, c.ik_tail[il], idx_k_idxs, new_pool_flat, L.index_k_norm};
            void * bar_ud = (n_tokens > 5) ? (void *) c.fuse_barrier() : nullptr;
            ggml_tensor * pooled_new = ggml_custom_4d(ctx0, GGML_TYPE_F32, IDX_D, n_new_g, 1, 1, qa, 5,
                                                      fg_qsa_k_write_and_pool_op, GGML_N_TASKS_MAX, bar_ud);
            cb(pooled_new, "qsa_k_pool", il);
            int sections[4] = {11, 11, 10, 0};
            pooled_new = ggml_reshape_3d(ctx0, pooled_new, IDX_D, 1, n_new_g);
            pooled_new = ggml_rope_multi(ctx0, pooled_new, new_pool_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE,
                                         EXT_FACTOR, ATTN_FACTOR, BETA_FAST, BETA_SLOW);
            pooled_new = ggml_reshape_2d(ctx0, pooled_new, IDX_D, n_new_g);
            cb(pooled_new, "indexer_pool_k_new", il);
            ggml_tensor * pw_a[3] = {c.pk_l[il], pooled_new, new_pool_rep};
            ggml_tensor * pw = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, pw_a, 3, fg_qsa_pool_write_op, GGML_N_TASKS_MAX, nullptr);
            cb(pw, "qsa_pool_write", il);
            ggml_build_forward_expand(gf, pw);
            return pw;
        }
        ggml_tensor * kst = c.ik_l[il];
        const int64_t n_cells = kst->ne[1] * kst->ne[2];
        ggml_tensor * pooled_st = ggml_view_2d(ctx0, kst, IDX_D, n_cells, kst->nb[1], ggml_row_size(kst->type, IDX_D));
        ggml_tensor * pooled_new = nullptr;
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && k_raw->type == GGML_TYPE_F32 &&
            kst->type == GGML_TYPE_F16 && idx_k_idxs->type == GGML_TYPE_I64 &&
            new_pool_flat->type == GGML_TYPE_I32 && L.index_k_norm && L.index_k_norm->type == GGML_TYPE_F32) {
            ggml_tensor * qa[5] = {k_raw, kst, idx_k_idxs, new_pool_flat, L.index_k_norm};
            void * bar_ud = (n_tokens > 5) ? (void *) c.fuse_barrier() : nullptr;
            pooled_new = ggml_custom_4d(ctx0, GGML_TYPE_F32, IDX_D, n_new_g, 1, 1, qa, 5,
                                        fg_qsa_k_write_and_pool_op, GGML_N_TASKS_MAX, bar_ud);
            cb(pooled_new, "qsa_k_pool", il);
        }
#endif
        if (!pooled_new) {
            ggml_tensor * pzero = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, IDX_D, n_tokens), 0.0f);
            ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2 * IDX_D, 1, n_tokens);
            // cpy_k of the indexer cache: [2*IDX_D, 1 head, n_tokens] -> set_rows into [2*IDX_D, n_ctx]
            {
                ggml_tensor * kc = ggml_view_2d(ctx0, packed, 2 * IDX_D, n_tokens, packed->nb[2], 0);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.ik_l[il], kc, idx_k_idxs));
            }
            ggml_tensor * key_gate = ggml_view_2d(ctx0, kst, IDX_D, n_cells, kst->nb[1], 0);
            ggml_tensor * rows = ggml_get_rows(ctx0, key_gate, new_pool_flat);
            rows = ggml_reshape_3d(ctx0, rows, IDX_D, KPOOL, n_new_g);
            for (int64_t i = 0; i < KPOOL; ++i) {
                ggml_tensor * slice = ggml_view_2d(ctx0, rows, IDX_D, n_new_g, rows->nb[2], i * rows->nb[1]);
                pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
            }
            pooled_new = ggml_scale(ctx0, pooled_new, 1.0f / (float) KPOOL);
            pooled_new = build_norm(pooled_new, L.index_k_norm, il);
        }
        int sections[4] = {11, 11, 10, 0};
        pooled_new = ggml_reshape_3d(ctx0, pooled_new, IDX_D, 1, n_new_g);
        pooled_new = ggml_rope_multi(ctx0, pooled_new, new_pool_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE,
                                     EXT_FACTOR, ATTN_FACTOR, BETA_FAST, BETA_SLOW);
        pooled_new = ggml_reshape_2d(ctx0, pooled_new, IDX_D, n_new_g);
        cb(pooled_new, "indexer_pool_k_new", il);
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && c.pk_l[il] &&
            pooled_st->type == GGML_TYPE_F16 && pooled_new->type == GGML_TYPE_F32 && new_pool_rep->type == GGML_TYPE_I64) {
            ggml_tensor * pw_a[4] = {pooled_st, pooled_new, new_pool_rep, c.pk_l[il]};
            ggml_tensor * pw = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, pw_a, 4, fg_qsa_pool_write_op, GGML_N_TASKS_MAX, nullptr);
            cb(pw, "qsa_pool_write", il);
            ggml_build_forward_expand(gf, pw);
            return pw; // caller uses c.pk_l[il] + pw dependency token
        }
#endif
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, pooled_st, pooled_new, new_pool_rep));
        return pooled_st;
    }

    ggml_tensor * build_qsa_sel(ggml_tensor * cur, int il, ggml_tensor * k_raw_pre = nullptr, ggml_tensor * iq_3d_pre = nullptr) {
        const Layer & L = m.layers[il];
        ggml_tensor * kv_upd = build_qsa_kv_update(cur, il, k_raw_pre);
        const bool use_pk = (kv_upd->op == GGML_OP_CUSTOM && c.pk_l[il] != nullptr);
        ggml_tensor * pooled_st = use_pk ? c.pk_l[il] : kv_upd;
        int sections[4] = {11, 11, 10, 0};
        const int64_t n_top_pool = std::min<int64_t>(n_pool, IDX_TOP_K / KPOOL);
        GGML_ASSERT(KPOOL * n_top_pool + tail_idxs->ne[0] <= n_sel);

        ggml_tensor * q = iq_3d_pre;
        if (!q) {
            q = mm(L.index_q_proj, cur);
            cb(q, "indexer_q_mm", il);
            q = ggml_reshape_3d(ctx0, q, IDX_D, IDX_H, n_tokens);
        }
        q = build_norm(q, L.index_q_norm, il);
        q = ggml_rope_multi(ctx0, q, inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                            ATTN_FACTOR, BETA_FAST, BETA_SLOW);
        cb(q, "indexer_q", il);

        if (fg_is_qwen4_fast(m) && (!c.trace || !c.ik_l[il]) && pooled_st->type == GGML_TYPE_F16) {
            ggml_tensor * qa[7] = {pooled_st, q, pool_cells, pool_mask, pool_idxs, tail_idxs, use_pk ? kv_upd : nullptr};
            ggml_tensor * sel = ggml_custom_4d(ctx0, GGML_TYPE_I32, 1 + n_sel, n_tokens, 1, 1,
                                               qa, use_pk ? 7 : 6, fg_qsa_select_op, GGML_N_TASKS_MAX, c.qwen4_attn);
            cb(sel, "qsa_select", il);
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = (int32_t) n_kv;
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 2] = (int32_t) n_top_pool;
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 3] = use_pk ? 1 : 0;
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 4] = (int32_t) il;
            return sel;
        }

        ggml_tensor * pooled = ggml_get_rows(ctx0, pooled_st, pool_cells);
        pooled = ggml_reshape_3d(ctx0, pooled, IDX_D, 1, n_pool);
        cb(pooled, "indexer_k", il);
        ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, IDX_H, n_tokens), 1.0f / sqrtf((float) IDX_D));
        ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, pool_mask);
        cb(score, "indexer_score", il);
        ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool);
        cb(top_k, "indexer_top_k", il);
        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F16, n_kv), 0.0f);
        ggml_tensor * sel = ggml_top_k_mask(ctx0, keep, top_k, score, pool_idxs, tail_idxs);
        cb(sel, "indexer_sel", il);
        return sel;
    }

    ggml_tensor * build_attn_qsa(ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur, ggml_tensor * sel, float kq_scale, int il) {
        ggml_build_forward_expand(gf, q_cur);
        ggml_build_forward_expand(gf, v_cur);
        ggml_build_forward_expand(gf, k_cur);
        {
            ggml_tensor * kc = ggml_view_2d(ctx0, k_cur, HEAD_D * N_HEAD_KV, n_tokens, k_cur->nb[2], 0);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.k_l[il], kc, k_idxs));
            ggml_tensor * vc = ggml_view_2d(ctx0, v_cur, HEAD_D * N_HEAD_KV, n_tokens, v_cur->nb[2], 0);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.v_l[il], vc, v_idxs));
        }
        ggml_tensor * q = q_cur;
        ggml_tensor * kk = c.k_l[il];
        ggml_tensor * vv = c.v_l[il];
        const int64_t gqa = HEAD_D * N_HEAD_KV;
        ggml_tensor * k = ggml_view_4d(ctx0, kk, HEAD_D, N_HEAD_KV, n_kv, 1, ggml_row_size(kk->type, HEAD_D), ggml_row_size(kk->type, gqa),
                                       ggml_row_size(kk->type, gqa * c.n_ctx), 0);
        ggml_tensor * v = ggml_view_4d(ctx0, vv, HEAD_D, N_HEAD_KV, n_kv, 1, ggml_row_size(vv->type, HEAD_D), ggml_row_size(vv->type, gqa),
                                       ggml_row_size(vv->type, gqa * c.n_ctx), 0);
        const int64_t n_stream = k->ne[3];
        if (sel->type != GGML_TYPE_I32) {
            GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
            sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1] / n_stream, 1, n_stream);
            cb(sel, "kq_mask_qsa", il);
        }
        // build_attn_mha, flash-attention branch
        q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2] / n_stream, n_stream, q->nb[1], q->nb[2], q->nb[2] * (q->ne[2] / n_stream), 0);
        q = ggml_permute(ctx0, q, 0, 2, 1, 3);
        k = ggml_permute(ctx0, k, 0, 2, 1, 3);
        v = ggml_permute(ctx0, v, 0, 2, 1, 3);
        ggml_tensor * cur;
        if (fg_is_qwen4_fast(m)) {
            ggml_tensor *inputs[] = {q, k, v, sel};
            cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, HEAD_D, m.shape.heads, n_tokens, 1, inputs, 4,
                                 qwen4_attention, GGML_N_TASKS_MAX, c.qwen4_attn);
            cb(cur, "qwen4_attn", il);
        } else if (c.opts.fixed_attn) {
            const int64_t nb = (n_kv + FG_ATTN_BLOCK - 1) / FG_ATTN_BLOCK;
            ggml_tensor * pa[4] = {q, k, v, sel};
            if (c.opts.fixed_attn == 1 && fg_pf_attn_fused_ok(q, k, v, sel)) {
                // PREFILL W4-I (pf_attn.cpp, --attn-tile 2): part + merge as ONE node, no [2 + D, blocks, heads, rows] tensor
                // (6.5 GB at 8,192 rows); same bits as the two nodes
                cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, HEAD_D, m.shape.heads, n_tokens, 1, pa, 4, fg_pf_attn_fused_op, GGML_N_TASKS_MAX, nullptr);
                ((float *) cur->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 1] = kq_scale;
                ((float *) cur->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 2] = 1.0f;
                cb(cur, "kqv_fused", il);
            } else {
            ggml_tensor * part = ggml_custom_4d(ctx0, GGML_TYPE_F32, 2 + HEAD_D, nb, m.shape.heads, n_tokens, pa, 4, attn_part_op, GGML_N_TASKS_MAX, nullptr);
            ((float *) part->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 1] = kq_scale;
            ((float *) part->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 2] = (float) c.opts.fixed_attn;
            cb(part, "kqv_part", il);
            ggml_tensor * ma[1] = {part};
            cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, HEAD_D, m.shape.heads, n_tokens, 1, ma, 1, attn_merge_op, GGML_N_TASKS_MAX, nullptr);
            }
        } else {
            cur = ggml_flash_attn_ext(ctx0, q, k, v, sel, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_add_sinks(cur, nullptr);
            ggml_flash_attn_ext_set_n_kv_max(cur, (int32_t) n_sel);
            ggml_prec_set_acc(cur, GGML_PREC_F32);
        }
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
        ggml_build_forward_expand(gf, cur);
        cb(cur, "kqv_out", il);
        return cur;
    }

    // KV- and indexer-cache-only attention update for MTP catch-up (`want == 0`):
    // skips Q projection, indexer query/scoring/top-k, attention, gating, and Wo.
    void build_layer_attn_kv_only(ggml_tensor * cur, int il) {
        const Layer & L = m.layers[il];
        int sections[4] = {11, 11, 10, 0};
        build_qsa_kv_update(cur, il);
        ggml_tensor * Kcur = mm(L.wk, cur);
        Kcur = ggml_reshape_3d(ctx0, Kcur, HEAD_D, N_HEAD_KV, n_tokens);
        Kcur = build_norm(Kcur, L.attn_k_norm, il);
        Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                               ATTN_FACTOR, BETA_FAST, BETA_SLOW);
        ggml_tensor * kc = ggml_view_2d(ctx0, Kcur, HEAD_D * N_HEAD_KV, n_tokens, Kcur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.k_l[il], kc, k_idxs));
        ggml_tensor * Vcur = mm(L.wv, cur);
        Vcur = ggml_reshape_3d(ctx0, Vcur, HEAD_D, N_HEAD_KV, n_tokens);
        ggml_tensor * vc = ggml_view_2d(ctx0, Vcur, HEAD_D * N_HEAD_KV, n_tokens, Vcur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.v_l[il], vc, v_idxs));
    }

    // Fused MTP catch-up + draft (`want == 1 && n > 1`): updates K/V/indexer cells for all `n_tokens`
    // positions, then crops to the last row (`n_tokens - 1`) BEFORE Wq, indexer Q, QSA top-k,
    // attention, gating, and Wo — returning `[embd, 1]` directly (up to 6x less attn compute).
    ggml_tensor * build_layer_attn_q_last_only(ggml_tensor * cur, int il) {
        const Layer & L = m.layers[il];
        int sections[4] = {11, 11, 10, 0};
        // 1. Update indexer KV + pooled keys and attention K/V cache for all `n_tokens` positions.
        ggml_tensor * kv_upd = build_qsa_kv_update(cur, il);
        const bool use_pk = (kv_upd->op == GGML_OP_CUSTOM && c.pk_l[il] != nullptr);
        ggml_tensor * pooled_st = use_pk ? c.pk_l[il] : kv_upd;
        ggml_tensor * Kcur = mm(L.wk, cur);
        Kcur = ggml_reshape_3d(ctx0, Kcur, HEAD_D, N_HEAD_KV, n_tokens);
        Kcur = build_norm(Kcur, L.attn_k_norm, il);
        Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                               ATTN_FACTOR, BETA_FAST, BETA_SLOW);
        ggml_tensor * kc = ggml_view_2d(ctx0, Kcur, HEAD_D * N_HEAD_KV, n_tokens, Kcur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.k_l[il], kc, k_idxs));
        ggml_tensor * Vcur = mm(L.wv, cur);
        Vcur = ggml_reshape_3d(ctx0, Vcur, HEAD_D, N_HEAD_KV, n_tokens);
        ggml_tensor * vc = ggml_view_2d(ctx0, Vcur, HEAD_D * N_HEAD_KV, n_tokens, Vcur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.v_l[il], vc, v_idxs));

        // 2. Crop to the last row (`n_tokens - 1`) for 1-token QSA scoring, Wq, attention, and Wo.
        ggml_tensor * cur1 = ggml_view_2d(ctx0, cur, cur->ne[0], 1, cur->nb[1], (size_t) (n_tokens - 1) * cur->nb[1]);
        ggml_tensor * pos1 = inp_pos_last;
        const int64_t n_top_pool = std::min<int64_t>(n_pool, IDX_TOP_K / KPOOL);
        ggml_tensor * iq = mm(L.index_q_proj, cur1);
        iq = ggml_reshape_3d(ctx0, iq, IDX_D, IDX_H, 1);
        iq = build_norm(iq, L.index_q_norm, il);
        iq = ggml_rope_multi(ctx0, iq, pos1, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                             ATTN_FACTOR, BETA_FAST, BETA_SLOW);
        ggml_tensor * sel = nullptr;
        if (fg_is_qwen4_fast(m) && (!c.trace || !c.ik_l[il]) && pooled_st->type == GGML_TYPE_F16) {
            ggml_tensor * qa[7] = {pooled_st, iq, pool_cells, pool_mask, pool_idxs, tail_idxs, use_pk ? kv_upd : nullptr};
            sel = ggml_custom_4d(ctx0, GGML_TYPE_I32, 1 + n_sel, 1, 1, 1, qa, use_pk ? 7 : 6, fg_qsa_select_op,
                                 GGML_N_TASKS_MAX, c.qwen4_attn);
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = (int32_t) n_kv;
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 2] = (int32_t) n_top_pool;
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 3] = use_pk ? 1 : 0;
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 4] = (int32_t) il;
        } else {
            ggml_tensor * pooled = ggml_get_rows(ctx0, pooled_st, pool_cells);
            pooled = ggml_reshape_3d(ctx0, pooled, IDX_D, 1, n_pool);
            ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, IDX_H, 1), 1.0f / sqrtf((float) IDX_D));
            ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, pooled, weights, pool_mask);
            ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool);
            ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F16, n_kv), 0.0f);
            sel = ggml_top_k_mask(ctx0, keep, top_k, score, pool_idxs, tail_idxs);
        }

        ggml_tensor * Qcur_full = mm(L.wq, cur1);
        ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, HEAD_D, m.shape.heads, 1,
                                          ggml_element_size(Qcur_full) * HEAD_D * 2,
                                          ggml_element_size(Qcur_full) * HEAD_D * 2 * m.shape.heads, 0);
        Qcur = build_norm(Qcur, L.attn_q_norm, il);
        Qcur = ggml_rope_multi(ctx0, Qcur, pos1, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                               ATTN_FACTOR, BETA_FAST, BETA_SLOW);
        ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, HEAD_D, m.shape.heads, 1,
                                          ggml_element_size(Qcur_full) * HEAD_D * 2,
                                          ggml_element_size(Qcur_full) * HEAD_D * 2 * m.shape.heads,
                                          ggml_element_size(Qcur_full) * HEAD_D);
#if !defined(__ARM_NEON)
        gate = ggml_cont_2d(ctx0, gate, HEAD_D * m.shape.heads, 1);
#else
        if (m.shape.layers != qwen4_35b_shape.layers || c.trace) {
            gate = ggml_cont_2d(ctx0, gate, HEAD_D * m.shape.heads, 1);
        }
#endif
        ggml_tensor * kk = c.k_l[il];
        ggml_tensor * vv = c.v_l[il];
        const int64_t gqa = HEAD_D * N_HEAD_KV;
        ggml_tensor * k = ggml_view_4d(ctx0, kk, HEAD_D, N_HEAD_KV, n_kv, 1, ggml_row_size(kk->type, HEAD_D), ggml_row_size(kk->type, gqa),
                                       ggml_row_size(kk->type, gqa * c.n_ctx), 0);
        ggml_tensor * v = ggml_view_4d(ctx0, vv, HEAD_D, N_HEAD_KV, n_kv, 1, ggml_row_size(vv->type, HEAD_D), ggml_row_size(vv->type, gqa),
                                       ggml_row_size(vv->type, gqa * c.n_ctx), 0);
        if (sel->type != GGML_TYPE_I32) {
            sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1], 1, 1);
        }
        ggml_tensor * q = ggml_permute(ctx0, ggml_view_4d(ctx0, Qcur, Qcur->ne[0], Qcur->ne[1], 1, 1, Qcur->nb[1], Qcur->nb[2], Qcur->nb[2], 0), 0, 2, 1, 3);
        k = ggml_permute(ctx0, k, 0, 2, 1, 3);
        v = ggml_permute(ctx0, v, 0, 2, 1, 3);
        ggml_tensor * attn_out;
        const float kq_scale = 1.0f / sqrtf(float(HEAD_D));
        if (m.shape.layers == qwen4_35b_shape.layers) {
            ggml_tensor * inputs[] = {q, k, v, sel};
            attn_out = ggml_custom_4d(ctx0, GGML_TYPE_F32, HEAD_D, m.shape.heads, 1, 1, inputs, 4,
                                      qwen4_attention, GGML_N_TASKS_MAX, c.qwen4_attn);
        } else {
            attn_out = ggml_flash_attn_ext(ctx0, q, k, v, sel, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_add_sinks(attn_out, nullptr);
            ggml_flash_attn_ext_set_n_kv_max(attn_out, (int32_t) n_sel);
            ggml_prec_set_acc(attn_out, GGML_PREC_F32);
        }
        attn_out = ggml_reshape_2d(ctx0, attn_out, attn_out->ne[0] * attn_out->ne[1], 1);
        if (gate->ne[0] == HEAD_D && gate->ne[1] == m.shape.heads && gate->ne[2] == 1) {
            ggml_tensor * cur3 = ggml_reshape_3d(ctx0, attn_out, HEAD_D, m.shape.heads, 1);
            attn_out = ggml_reshape_2d(ctx0, build_mul_sigmoid(cur3, gate), HEAD_D * m.shape.heads, 1);
        } else {
            attn_out = build_mul_sigmoid(attn_out, gate);
        }
        return mm(L.wo, attn_out);
    }

    ggml_tensor * build_layer_attn(ggml_tensor * cur, int il) {
        const Layer & L = m.layers[il];
        // S-c P7 (fuse bit 32): Q/K/V projections, q/k norms and the gate split in one node; rope, KV writes, the
        // indexer and the fixed-chunk attention stay; POST = sigmoid(gate) * attention, wo (bitwise, model-free tested)
        ggml_tensor * fpre = nullptr;
        if (c.opts.fuse & FG_FUSE_ATTN) {
            FuseBarrier * bp = c.fuse_barrier();
#if defined(__ARM_NEON)
            if (m.shape.layers == qwen4_35b_shape.layers && !c.trace) bp->param = 1;
#endif
            fpre = fuse_build_attn_pre(ctx0, bp, cur, L.wq, L.wk, L.wv, L.attn_q_norm, L.attn_k_norm, cols_exact);
        }
        ggml_tensor * sel = nullptr;
        ggml_tensor * Qcur;
        ggml_tensor * Kcur;
        ggml_tensor * Vcur;
        ggml_tensor * gate;
        int sections[4] = {11, 11, 10, 0};
        if ((c.opts.fuse & FG_FUSE_ATTN) && !fpre) c.fuse_fallback[5]++;
        if (fpre) {
            sel = build_qsa_sel(cur, il);
            c.fuse_built[5]++;
            cb(fpre, "attn_pre_fused", il);
            Qcur = fuse_attn_pre_q(ctx0, fpre, n_tokens, m.shape.heads);
            Kcur = fuse_attn_pre_k(ctx0, fpre, n_tokens, m.shape.heads);
            Vcur = fuse_attn_pre_v(ctx0, fpre, n_tokens, m.shape.heads);
            gate = fuse_attn_pre_gate(ctx0, fpre, n_tokens, m.shape.heads);
            Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                                   ATTN_FACTOR, BETA_FAST, BETA_SLOW);
            Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                                   ATTN_FACTOR, BETA_FAST, BETA_SLOW);
        } else if (!cols_exact && c.npu_mm_fn && !c.npu_failed && m.npu_tensors.count(L.wq) &&
                   cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) &&
                   npu_fits(n_tokens, L.wq->ne[0], L.wq->ne[1])) {
            ggml_tensor * k_raw_pre = nullptr, * v_raw_pre = nullptr, * iq_3d_pre = nullptr, * ik_2d_pre = nullptr;
            if (can_npu_attn_kv_idx(L, cur)) {
                NpuKvIdxOp kvi_op = launch_attn_kv_idx_full(L, cur, il);
                QsaKvIdxOut kvi = wait_attn_kv_idx_full(kvi_op, n_tokens, il);
                k_raw_pre = kvi.k_cur_3d;
                v_raw_pre = kvi.v_cur_3d;
                iq_3d_pre = kvi.iq_3d;
                ik_2d_pre = kvi.ik_2d;
            }
            // Overlap Hexagon HMX `wq` with CPU `build_qsa_sel` + `wk` (norm + RoPE) + `wv`.
            ggml_tensor * la[2] = {L.wq, cur};
            ggml_tensor * wq_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 2, npu_mm_launch_op, GGML_N_TASKS_MAX, &c);
            cb(wq_tok, "npu_wq_launch", il);
            ggml_build_forward_expand(gf, wq_tok);

            sel = build_qsa_sel(cur, il, ik_2d_pre, iq_3d_pre);
            ggml_build_forward_expand(gf, sel);
            if (k_raw_pre) {
                Kcur = k_raw_pre;
            } else {
                Kcur = mm(L.wk, cur);
                cb(Kcur, "Kcur", il);
                Kcur = ggml_reshape_3d(ctx0, Kcur, HEAD_D, N_HEAD_KV, n_tokens);
            }
            Kcur = build_norm(Kcur, L.attn_k_norm, il);
            cb(Kcur, "Kcur_normed", il);
            Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                                   ATTN_FACTOR, BETA_FAST, BETA_SLOW);
            ggml_build_forward_expand(gf, Kcur);
            if (v_raw_pre) {
                Vcur = v_raw_pre;
            } else {
                Vcur = mm(L.wv, cur);
                cb(Vcur, "Vcur", il);
                Vcur = ggml_reshape_3d(ctx0, Vcur, HEAD_D, N_HEAD_KV, n_tokens);
            }
            ggml_build_forward_expand(gf, Vcur);

            ggml_tensor * wa[3] = {L.wq, cur, wq_tok};
            ggml_tensor * Qcur_full = ggml_custom_4d(ctx0, GGML_TYPE_F32, L.wq->ne[1], n_tokens, 1, 1, wa, 3, npu_mm_wait_op, GGML_N_TASKS_MAX, &c);
            cb(Qcur_full, "Qcur_full", il);
            ggml_build_forward_expand(gf, Qcur_full);
            Qcur = ggml_view_3d(ctx0, Qcur_full, HEAD_D, m.shape.heads, n_tokens, ggml_element_size(Qcur_full) * HEAD_D * 2,
                                ggml_element_size(Qcur_full) * HEAD_D * 2 * m.shape.heads, 0);
            cb(Qcur, "Qcur_reshaped", il);
            Qcur = build_norm(Qcur, L.attn_q_norm, il);
            cb(Qcur, "Qcur_normed", il);
            gate = ggml_view_3d(ctx0, Qcur_full, HEAD_D, m.shape.heads, n_tokens, ggml_element_size(Qcur_full) * HEAD_D * 2,
                                ggml_element_size(Qcur_full) * HEAD_D * 2 * m.shape.heads, ggml_element_size(Qcur_full) * HEAD_D);
#if !defined(__ARM_NEON)
            gate = ggml_cont_2d(ctx0, gate, HEAD_D * m.shape.heads, n_tokens);
#else
            if (!fg_is_qwen4_fast(m) || c.trace) {
                gate = ggml_cont_2d(ctx0, gate, HEAD_D * m.shape.heads, n_tokens);
            }
#endif
            cb(gate, "gate_reshaped", il);
            Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                                   ATTN_FACTOR, BETA_FAST, BETA_SLOW);
        } else {
            sel = build_qsa_sel(cur, il);
            ggml_tensor * Qcur_full = mm(L.wq, cur);
            cb(Qcur_full, "Qcur_full", il);
            Qcur = ggml_view_3d(ctx0, Qcur_full, HEAD_D, m.shape.heads, n_tokens, ggml_element_size(Qcur_full) * HEAD_D * 2,
                                ggml_element_size(Qcur_full) * HEAD_D * 2 * m.shape.heads, 0);
            cb(Qcur, "Qcur_reshaped", il);
            Qcur = build_norm(Qcur, L.attn_q_norm, il);
            cb(Qcur, "Qcur_normed", il);
            Kcur = mm(L.wk, cur);
            cb(Kcur, "Kcur", il);
            Vcur = mm(L.wv, cur);
            cb(Vcur, "Vcur", il);
            Kcur = ggml_reshape_3d(ctx0, Kcur, HEAD_D, N_HEAD_KV, n_tokens);
            Kcur = build_norm(Kcur, L.attn_k_norm, il);
            cb(Kcur, "Kcur_normed", il);
            gate = ggml_view_3d(ctx0, Qcur_full, HEAD_D, m.shape.heads, n_tokens, ggml_element_size(Qcur_full) * HEAD_D * 2,
                                ggml_element_size(Qcur_full) * HEAD_D * 2 * m.shape.heads, ggml_element_size(Qcur_full) * HEAD_D);
#if !defined(__ARM_NEON)
            gate = ggml_cont_2d(ctx0, gate, HEAD_D * m.shape.heads, n_tokens);
#else
            if (!fg_is_qwen4_fast(m) || c.trace) {
                gate = ggml_cont_2d(ctx0, gate, HEAD_D * m.shape.heads, n_tokens);
            }
#endif
            cb(gate, "gate_reshaped", il);
            Vcur = ggml_reshape_3d(ctx0, Vcur, HEAD_D, N_HEAD_KV, n_tokens);
            Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                                   ATTN_FACTOR, BETA_FAST, BETA_SLOW);
            Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                                   ATTN_FACTOR, BETA_FAST, BETA_SLOW);
        }
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        const float kq_scale = 1.0f / sqrtf(float(HEAD_D));
        cur = build_attn_qsa(Qcur, Kcur, Vcur, sel, kq_scale, il);
        cb(cur, "attn_pregate", il);
        if (fpre) {
            FuseBarrier * bo = c.fuse_barrier();
#if defined(__ARM_NEON)
            if (m.shape.layers == qwen4_35b_shape.layers && !c.trace) bo->param = 1;
#endif
            if (ggml_tensor * o = fuse_build_attn_post(ctx0, bo, cur, gate, L.wo, cols_exact)) {
                cb(o, "attn_output", il);
                return o;
            }
        }
        if (gate->ne[0] == HEAD_D && gate->ne[1] == m.shape.heads && gate->ne[2] == n_tokens) {
            ggml_tensor * cur3 = ggml_reshape_3d(ctx0, cur, HEAD_D, m.shape.heads, n_tokens);
            ggml_tensor * g_out = build_mul_sigmoid(cur3, gate);
            cb(g_out, "attn_mul_sig", il);
            cur = ggml_reshape_2d(ctx0, g_out, HEAD_D * m.shape.heads, n_tokens);
        } else {
            cur = build_mul_sigmoid(cur, gate);
        }
        cb(cur, "attn_gated", il);
        cur = mm(L.wo, cur);
        cb(cur, "attn_output", il);
        return cur;
    }

    ggml_tensor * build_layer_attn_linear(ggml_tensor * cur, int il) {
        const Layer & L = m.layers[il];
        const int64_t n_seqs = 1, n_seq_tokens = n_tokens;
        const int64_t head_k_dim = SSM_D, num_k_heads = SSM_KH, num_v_heads = m.shape.value_heads, head_v_dim = SSM_D;
        if ((c.opts.fuse & FG_FUSE_GDN) && c.opts.rs_view && rs_z < 0) {
            // S-c P3 + P4 (bitwise = the nodes below, model-free tested): P3 = projections, gates, conv (+ the conv
            // state write in decode, or saved conv_input view in verify), silu, q/k norms; fast GDN op; P4 = gated norm,
            // ssm_out (+ ssm state write in decode, skipped in verify where fg_commit writes the accepted snapshot).
            ggml_tensor * crow = ggml_view_2d(ctx0, c.r_l[il], m.shape.conv_state(), 1, c.r_l[il]->nb[1], 0);
            if (fuse_gdn_pre_supported(cur, crow, L.wqkv, L.wqkv_gate, L.ssm_beta, L.ssm_alpha, L.ssm_conv1d, L.ssm_dt, L.ssm_a, cols_exact)) {
                const bool is_verify = (vmode == 1);
                FuseBarrier * b3 = c.fuse_barrier();
#if defined(__ARM_NEON)
                if (m.shape.layers == qwen4_35b_shape.layers && !c.trace) b3->param = 1;
#endif
                if (is_verify) {
                    b3->tree_active = &c.tree.active;
                    b3->tree_conv_tap = c.tree.conv_tap;
                }
                ggml_tensor * f = fuse_build_gdn_pre(ctx0, b3, cur, crow, L.wqkv, L.wqkv_gate, L.ssm_beta,
                                                     L.ssm_alpha, L.ssm_conv1d, L.ssm_dt, L.ssm_a, is_verify, cols_exact);
                if (f) {
                    cb(f, "gdn_pre_fused", il);
                    const int64_t nt = n_tokens;
                    if (is_verify) {
                        ggml_set_output(f);
                        ggml_tensor * cin_v = fuse_gdn_pre_cin(ctx0, f, nt, num_v_heads);
                        ggml_build_forward_expand(gf, cin_v);
                        pend_conv.push_back({c.r_l[il], cin_v, SSM_CONV - 1, m.shape.conv_channels()});
                    }
                    ggml_tensor * zf = fuse_gdn_pre_z(ctx0, f, nt, num_v_heads);
                    ggml_tensor * srow = ggml_view_2d(ctx0, c.s_l[il], m.shape.ssm_state(), 1, c.s_l[il]->nb[1], 0);
                    ggml_tensor * state = ggml_reshape_4d(ctx0, srow, head_v_dim, head_v_dim, num_v_heads, n_seqs);
                    ggml_tensor * q_p = fuse_gdn_pre_q(ctx0, f, nt, num_v_heads);
                    ggml_tensor * k_p = fuse_gdn_pre_k(ctx0, f, nt, num_v_heads);
                    ggml_tensor * v_p = fuse_gdn_pre_v(ctx0, f, nt, num_v_heads);
                    ggml_tensor * g_p = fuse_gdn_pre_gate(ctx0, f, nt, num_v_heads);
                    ggml_tensor * b_p = fuse_gdn_pre_beta(ctx0, f, nt, num_v_heads);
                    const int64_t k_snaps = is_verify ? nt : 1;
                    ggml_tensor * result = nullptr;
                    bool use_two_bank = false;
#if defined(__ARM_NEON)
                    if (head_v_dim == 128 && n_seqs == 1 && (!is_verify || nt <= fg_ctx::MAX_VERIFY_T)) {
                        if (is_verify) c.ensure_s_alt();
                        if (!is_verify || c.s_alt_ptr[il] != nullptr) {
                            use_two_bank = true;
                            ggml_tensor * ga[6] = {q_p, k_p, v_p, g_p, b_p, state};
                            const int64_t total_out = head_v_dim * num_v_heads * nt * n_seqs;
                            fg_ctx::GdnOpUd * ud_p = is_verify ? &c.gdn_ud_v[il] : &c.gdn_ud[il];
                            *ud_p = {&c, il, (uint8_t) (is_verify ? 1 : 0), 0};
                            result = ggml_custom_4d(ctx0, GGML_TYPE_F32, total_out, 1, 1, 1, ga, 6, fg_gdn_x4_op,
                                                    GGML_N_TASKS_MAX, (void *) ud_p);
                            cb(result, "gdn_x4", il);
                        }
                    }
                    if (!result && head_v_dim == 128 && (k_snaps == 1 || k_snaps == nt)) {
                        ggml_tensor * ga[6] = {q_p, k_p, v_p, g_p, b_p, state};
                        const int64_t total_out = head_v_dim * num_v_heads * (nt + head_v_dim * k_snaps) * n_seqs;
                        result = ggml_custom_4d(ctx0, GGML_TYPE_F32, total_out, 1, 1, 1, ga, 6, fg_gdn_x4_op,
                                                GGML_N_TASKS_MAX, (void *) (uintptr_t) k_snaps);
                        cb(result, "gdn_x4", il);
                    }
#endif
                    if (!result) {
                        result = ggml_gated_delta_net(ctx0, q_p, k_p, v_p, g_p, b_p, state, k_snaps);
                    }
                    if (is_verify) {
                        if (use_two_bank) {
                            pend_gdn_two_bank.push_back(il);
                        } else {
                            ggml_set_output(result);
                            pend_gdn.push_back({c.s_l[il], result});
                        }
                    }
                    ggml_tensor * att = fuse_gdn_attn_view(ctx0, result, nt, num_v_heads);
                    ggml_tensor * ns  = (is_verify || use_two_bank) ? nullptr : fuse_gdn_state_view(ctx0, result, nt, num_v_heads);
                    ggml_tensor * tgt = (is_verify || use_two_bank) ? nullptr : fuse_gdn_state_target(ctx0, c.s_l[il], num_v_heads);
                    if (fuse_gdn_post_supported(att, ns, zf, L.ssm_norm, L.ssm_out, tgt, cols_exact)) {
                        FuseBarrier * b4 = c.fuse_barrier();
#if defined(__ARM_NEON)
                        if (m.shape.layers == qwen4_35b_shape.layers && !c.trace) b4->param = 1;
#endif
                        if (ggml_tensor * lin = fuse_build_gdn_post(ctx0, b4, att, ns, zf, L.ssm_norm, L.ssm_out, tgt, cols_exact)) {
                            cb(lin, "linear_attn_out", il);
                            c.fuse_built[2]++;
                            return lin;
                        }
                    }
                    // P4 refused: the original tail on P3's views (same nodes as below)
                    c.fuse_fallback[2]++;
                    if (!is_verify) {
                        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ns, ggml_view_2d(ctx0, c.s_l[il], m.shape.ssm_state(), n_seqs, c.s_l[il]->nb[1], 0)));
                    }
                    ggml_tensor * z_2d = ggml_view_4d(ctx0, zf, head_v_dim, num_v_heads, n_seq_tokens, n_seqs, ggml_row_size(zf->type, head_v_dim),
                                                      zf->nb[1], zf->nb[1] * n_seq_tokens, 0);
                    ggml_tensor * normalized = build_norm(att, L.ssm_norm, il);
                    ggml_tensor * attn_out_norm = ggml_mul(ctx0, normalized, ggml_sigmoid(ctx0, z_2d));
                    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
                    ggml_tensor * lin = mm(L.ssm_out, final_output);
                    cb(lin, "linear_attn_out", il);
                    return lin;
                }
            }
        }
        ggml_tensor * qkv_mixed = nullptr;
        ggml_tensor * z = nullptr;
        ggml_tensor * beta = nullptr;
        ggml_tensor * gate = nullptr;
        if (!cols_exact && c.npu_mm_fn && !c.npu_failed && m.npu_fused_qkv_gate.count(L.wqkv) &&
            cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) &&
            npu_fits(n_seq_tokens, L.wqkv->ne[0], L.wqkv->ne[1] + L.wqkv_gate->ne[1])) {
            // Overlap Hexagon HMX fused `qkv_gate` with CPU `ssm_beta` + `ssm_alpha` + `sigmoid/softplus/gate`.
            ggml_tensor * la[3] = {L.wqkv, L.wqkv_gate, cur};
            ggml_tensor * qg_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 3, npu_qkv_gate_launch_op, GGML_N_TASKS_MAX, &c);
            cb(qg_tok, "npu_qkv_launch", il);
            ggml_build_forward_expand(gf, qg_tok);

            if (try_build_ssm_beta_alpha(L, cur, n_seq_tokens, il, beta, gate)) {
                ggml_build_forward_expand(gf, beta);
                ggml_build_forward_expand(gf, gate);
            } else {
                beta = mm(L.ssm_beta, cur);
                cb(beta, "beta_mm", il);
                beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
                ggml_tensor * alpha = mm(L.ssm_alpha, cur);
                cb(alpha, "alpha_mm", il);
                alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
                cb(beta, "beta", il);
                cb(alpha, "alpha", il);
                beta = build_sigmoid(beta);
                cb(beta, "beta_sigmoid", il);
                ggml_build_forward_expand(gf, beta);
                if (fg_is_qwen4_fast(m) && alpha->type == GGML_TYPE_F32 &&
                    L.ssm_dt->type == GGML_TYPE_F32 && L.ssm_a->type == GGML_TYPE_F32) {
                    ggml_tensor * ag[3] = {alpha, L.ssm_dt, L.ssm_a};
                    gate = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, num_v_heads, n_seq_tokens, n_seqs, ag, 3,
                                          fg_gdn_alpha_gate_op, GGML_N_TASKS_MAX, nullptr);
                    cb(gate, "gate", il);
                } else {
                    ggml_tensor * alpha_biased = ggml_add(ctx0, alpha, L.ssm_dt);
                    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
                    cb(alpha_softplus, "a_softplus", il);
                    gate = ggml_mul(ctx0, alpha_softplus, L.ssm_a);
                    cb(gate, "gate", il);
                    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);
                }
                ggml_build_forward_expand(gf, gate);
            }

            ggml_tensor * wa[4] = {L.wqkv, L.wqkv_gate, cur, qg_tok};
            const int64_t o_tot = L.wqkv->ne[1] + L.wqkv_gate->ne[1];
            ggml_tensor * comb = ggml_custom_4d(ctx0, GGML_TYPE_F32, o_tot, n_seq_tokens, n_seqs, 1, wa, 4, npu_qkv_gate_wait_op, GGML_N_TASKS_MAX, &c);
            cb(comb, "npu_qkv_gate", il);
            ggml_build_forward_expand(gf, comb);
            qkv_mixed = ggml_view_3d(ctx0, comb, L.wqkv->ne[1], n_seq_tokens, n_seqs, comb->nb[1], comb->nb[1] * n_seq_tokens, 0);
            z = ggml_view_2d(ctx0, comb, L.wqkv_gate->ne[1], n_seq_tokens * n_seqs, comb->nb[1], ggml_row_size(GGML_TYPE_F32, L.wqkv->ne[1]));
        } else {
            qkv_mixed = mm(L.wqkv, cur);
            qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
            cb(qkv_mixed, "linear_attn_qkv_mixed", il);
            z = mm(L.wqkv_gate, cur);
            cb(z, "z", il);
            if (!try_build_ssm_beta_alpha(L, cur, n_seq_tokens, il, beta, gate)) {
                beta = mm(L.ssm_beta, cur);
                beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
                ggml_tensor * alpha = mm(L.ssm_alpha, cur);
                alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
                cb(beta, "beta", il);
                cb(alpha, "alpha", il);
                beta = build_sigmoid(beta);
                cb(beta, "beta_sigmoid", il);
                if (fg_is_qwen4_fast(m) && alpha->type == GGML_TYPE_F32 &&
                    L.ssm_dt->type == GGML_TYPE_F32 && L.ssm_a->type == GGML_TYPE_F32) {
                    ggml_tensor * ag[3] = {alpha, L.ssm_dt, L.ssm_a};
                    gate = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, num_v_heads, n_seq_tokens, n_seqs, ag, 3,
                                          fg_gdn_alpha_gate_op, GGML_N_TASKS_MAX, nullptr);
                    cb(gate, "gate", il);
                } else {
                    ggml_tensor * alpha_biased = ggml_add(ctx0, alpha, L.ssm_dt);
                    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
                    cb(alpha_softplus, "a_softplus", il);
                    gate = ggml_mul(ctx0, alpha_softplus, L.ssm_a);
                    cb(gate, "gate", il);
                    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);
                }
            }
        }
        ggml_tensor * conv_states_all = c.r_l[il];
        ggml_tensor * ssm_states_all = c.s_l[il];
        ggml_tensor * conv_kernel = L.ssm_conv1d;
        const int64_t conv_kernel_size = conv_kernel->ne[0];
        const int64_t conv_channels = m.shape.conv_channels();
        ggml_tensor * state = build_rs(ssm_states_all, (int32_t) m.shape.ssm_state());
        state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
        cb(state, "state_predelta", il);
        ggml_tensor * conv_qkv_mix = nullptr;
        bool fused_conv_l2 = false;
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && vmode != 1 && conv_kernel_size == 4 &&
            c.opts.rs_view && qkv_mixed->type == GGML_TYPE_F32 && conv_kernel->type == GGML_TYPE_F32) {
            ggml_tensor * ca[3] = {qkv_mixed, conv_states_all, conv_kernel};
            if (!c.trace &&
                head_k_dim <= 256 && (head_k_dim & 7) == 0 && (conv_channels % head_k_dim) == 0) {
                conv_qkv_mix = ggml_custom_4d(ctx0, GGML_TYPE_F32, conv_channels, n_seq_tokens, n_seqs, 1,
                                              ca, 3, fg_ssm_conv_silu_l2_op, GGML_N_TASKS_MAX,
                                              (void *) (uintptr_t) (rs_z >= 0 ? 1u : 0u));
                ((int32_t *) conv_qkv_mix->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] =
                    (int32_t) (2 * head_k_dim * num_k_heads);
                ((int32_t *) conv_qkv_mix->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 2] =
                    (int32_t) head_k_dim;
                cb(conv_qkv_mix, "conv_silu_l2_fused", il);
                fused_conv_l2 = true;
            } else {
                conv_qkv_mix = ggml_custom_4d(ctx0, GGML_TYPE_F32, conv_channels, n_seq_tokens, n_seqs, 1,
                                              ca, 3, fg_ssm_conv_silu_op, GGML_N_TASKS_MAX,
                                              (void *) (uintptr_t) (rs_z >= 0 ? 1u : 0u));
                cb(conv_qkv_mix, "conv_silu_fused", il);
            }
        }
#endif
        if (!conv_qkv_mix) {
            ggml_tensor * conv_input = build_conv_state_at(conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il);
            ggml_tensor * conv_output_proper = nullptr;
            if (vmode == 1 && conv_kernel_size == SSM_CONV && n_seqs == 1 &&
                conv_input->type == GGML_TYPE_F32 && conv_kernel->type == GGML_TYPE_F32) {
                ggml_tensor * ca[2] = {conv_input, conv_kernel};
                conv_output_proper = ggml_custom_4d(ctx0, GGML_TYPE_F32, conv_channels, n_seq_tokens, n_seqs, 1,
                                                    ca, 2, fg_ssm_conv_tree_op, GGML_N_TASKS_MAX, &c);
            } else {
                conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
            }
            cb(conv_output_proper, "conv_output_raw", il);
#if defined(__ARM_NEON)
            if (fg_is_qwen4_fast(m) && conv_output_proper->type == GGML_TYPE_F32 && ggml_is_contiguous(conv_output_proper)) {
                const float one = 1.0f;
                uint32_t sb = 0;
                std::memcpy(&sb, &one, sizeof(float));
                ggml_tensor * sa[1] = {conv_output_proper};
                conv_qkv_mix = ggml_custom_4d(ctx0, GGML_TYPE_F32, conv_output_proper->ne[0], conv_output_proper->ne[1],
                                              conv_output_proper->ne[2], conv_output_proper->ne[3],
                                              sa, 1, fg_scale_silu_op, GGML_N_TASKS_MAX, (void *) (uintptr_t) sb);
            } else
#endif
            {
                conv_qkv_mix = ggml_silu(ctx0, conv_output_proper);
            }
            cb(conv_qkv_mix, "conv_output_silu", il);
        }
        int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);
        ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                                            ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);
        ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                                            ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                                            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));
        ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                                            ggml_row_size(conv_qkv_mix->type, head_v_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                                            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));
        cb(q_conv, "q_conv", il);
        cb(k_conv, "k_conv", il);
        cb(v_conv, "v_conv", il);
        // build_gdn_l2_norm
        auto l2 = [&](ggml_tensor * x) {
#if defined(__ARM_NEON)
            if (fg_is_qwen4_fast(m) && x->type == GGML_TYPE_F32) {
                ggml_tensor * a[1] = {x};
                return ggml_custom_4d(ctx0, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                                      a, 1, fg_l2_norm_op, GGML_N_TASKS_MAX, nullptr);
            }
#endif
            const float n = x->ne[0];
            return ggml_scale(ctx0, ggml_rms_norm(ctx0, x, EPS / n), 1.0f / sqrtf(n));
        };
        if (!fused_conv_l2) {
            q_conv = l2(q_conv);
            k_conv = l2(k_conv);
        }
        cb(q_conv, "q_conv_predelta", il);
        cb(k_conv, "k_conv_predelta", il);
        cb(v_conv, "v_conv_predelta", il);
        // build_recurrent_attn (n_rs_seq 0) -> build_delta_net -> fused
        // 2-bank zero-copy GDN on AArch64 NEON: updates bank in-place (no 60 MiB scratch + cpy on decode/prefill)
        // and writes final verify state once to alt bank + saves tiny (q,k,v,g,b) (eliminates 600 MiB dcs[4..7] snaps).
        const int64_t k_snaps = vmode == 1 ? n_seq_tokens : 1;
        ggml_tensor * result = nullptr;
        bool use_two_bank = false;
#if defined(__ARM_NEON)
        if (head_v_dim == 128 && n_seqs == 1 && (vmode != 1 || n_seq_tokens <= fg_ctx::MAX_VERIFY_T)) {
            if (vmode == 1) c.ensure_s_alt();
            if (vmode != 1 || c.s_alt_ptr[il] != nullptr) {
                use_two_bank = true;
                ggml_tensor * ga[6] = {q_conv, k_conv, v_conv, gate, beta, state};
                const int64_t total_out = head_v_dim * num_v_heads * n_seq_tokens * n_seqs;
                fg_ctx::GdnOpUd * ud_p = (vmode == 1) ? &c.gdn_ud_v[il] : &c.gdn_ud[il];
                *ud_p = {&c, il, (uint8_t) (vmode == 1 ? 1 : 0), 0};
                result = ggml_custom_4d(ctx0, GGML_TYPE_F32, total_out, 1, 1, 1, ga, 6, fg_gdn_x4_op,
                                        GGML_N_TASKS_MAX, (void *) ud_p);
                cb(result, "gdn_x4", il);
            }
        }
        if (!result && head_v_dim == 128 && (k_snaps == 1 || k_snaps == n_seq_tokens)) {
            ggml_tensor * ga[6] = {q_conv, k_conv, v_conv, gate, beta, state};
            const int64_t total_out = head_v_dim * num_v_heads * (n_seq_tokens + head_v_dim * k_snaps) * n_seqs;
            result = ggml_custom_4d(ctx0, GGML_TYPE_F32, total_out, 1, 1, 1, ga, 6, fg_gdn_x4_op,
                                    GGML_N_TASKS_MAX, (void *) (uintptr_t) k_snaps);
            cb(result, "gdn_x4", il);
        }
#endif
        if (!result) {
            result = ggml_gated_delta_net(ctx0, q_conv, k_conv, v_conv, gate, beta, state, k_snaps);
        }
        if (vmode == 1) {
            if (use_two_bank) {
                pend_gdn_two_bank.push_back(il);
            } else {
                ggml_set_output(result);
                pend_gdn.push_back({ssm_states_all, result});
            }
        }
        const int64_t S_v = SSM_D, H_v = m.shape.value_heads;
        ggml_tensor * output = ggml_view_4d(ctx0, result, S_v, H_v, n_seq_tokens, n_seqs, ggml_row_size(result->type, S_v),
                                            ggml_row_size(result->type, S_v * H_v), ggml_row_size(result->type, S_v * H_v * n_seq_tokens), 0);
        cb(output, "attn_output", il);
        if (!use_two_bank) {
            ggml_tensor * new_state = ggml_view_4d(ctx0, result, S_v, S_v, H_v, n_seqs, ggml_row_size(result->type, S_v),
                                                   ggml_row_size(result->type, S_v * S_v), ggml_row_size(result->type, S_v * S_v * H_v),
                                                   ggml_row_size(result->type, S_v * H_v * n_seq_tokens * n_seqs));
            cb(new_state, "new_state", il);
            if (vmode != 1) ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, ggml_view_2d(ctx0, ssm_states_all, m.shape.ssm_state(), n_seqs, ssm_states_all->nb[1], 0)));
        }
        ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs, ggml_row_size(z->type, head_v_dim), z->nb[1],
                                          z->nb[1] * n_seq_tokens, 0);
        // build_norm_gated: sigmoid output gate
        ggml_tensor * attn_out_norm = nullptr;
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && output->type == GGML_TYPE_F32 &&
            L.ssm_norm && L.ssm_norm->type == GGML_TYPE_F32 && z_2d->type == GGML_TYPE_F32) {
            ggml_tensor * na[3] = {output, L.ssm_norm, z_2d};
            attn_out_norm = ggml_custom_4d(ctx0, GGML_TYPE_F32, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                                           na, 3, fg_norm_gated_op, GGML_N_TASKS_MAX, nullptr);
            cb(attn_out_norm, "norm_gated", il);
        }
#endif
        if (!attn_out_norm) {
            ggml_tensor * normalized = build_norm(output, L.ssm_norm, il);
            ggml_tensor * gated = ggml_sigmoid(ctx0, z_2d);
            attn_out_norm = ggml_mul(ctx0, normalized, gated);
        }
        ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
        cb(final_output, "final_output", il);
        cur = mm(L.ssm_out, final_output);
        cb(cur, "linear_attn_out", il);
        return cur;
    }

    ggml_tensor * build_moe_ffn(ggml_tensor * cur, int il) {
        const Layer & L = m.layers[il];
        ggml_tensor * cur_in = cur;
        fused_ffn_out = nullptr;
        ggml_tensor * fr = (c.opts.fuse & FG_FUSE_ROUTER) ? fuse_build_router(ctx0, c.fuse_barrier(), cur, L.ffn_gate_inp, m.shape.active, cols_exact) : nullptr;
        ggml_tensor * selected_experts;
        ggml_tensor * weights;
        if ((c.opts.fuse & FG_FUSE_ROUTER) && !fr) c.fuse_fallback[3]++;
        if (fr) {
            // S-c P5: logits, softmax, top-k, weights and their normalisation in one node (bitwise = the nodes below)
            c.fuse_built[3]++;
            cb(fr, "router_fused", il);
            selected_experts = fuse_router_selected(ctx0, fr, n_tokens, m.shape.active);
            weights = fuse_router_weights(ctx0, fr, n_tokens, m.shape.active);
            ggml_build_forward_expand(gf, weights);
        } else {
        ggml_tensor * logits = mm(L.ffn_gate_inp, cur);
        cb(logits, "ffn_moe_logits", il);
        ggml_tensor * probs = ggml_soft_max(ctx0, logits);
        cb(probs, "ffn_moe_probs", il);
        selected_experts = ggml_argsort_top_k(ctx0, probs, m.shape.active);
        cb(selected_experts->src[0], "ffn_moe_argsort", il);
        cb(selected_experts, "ffn_moe_topk", il);
        probs = ggml_reshape_3d(ctx0, probs, 1, m.shape.experts, n_tokens);
        weights = ggml_get_rows(ctx0, probs, selected_experts);
        cb(weights, "ffn_moe_weights", il);
        weights = ggml_reshape_2d(ctx0, weights, m.shape.active, n_tokens);
        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights);
        cb(weights_sum, "ffn_moe_weights_sum", il);
        weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);
        weights = ggml_div(ctx0, weights, weights_sum);
        cb(weights, "ffn_moe_weights_norm", il);
        weights = ggml_reshape_3d(ctx0, weights, 1, m.shape.active, n_tokens);
        ggml_build_forward_expand(gf, weights);
        }
        cur = ggml_reshape_3d(ctx0, cur, m.shape.embedding, 1, n_tokens);
        ggml_tensor * experts = nullptr;
        if (c.expert_fn && ((c.opts.batch_min_tokens > 0 && n_tokens >= c.opts.batch_min_tokens) || n_tokens > c.per_tok_cap)) {
            // (F38: also any ubatch wider than the per-token op's cap, e.g. 2-16 token chunks on small pools)
            // engine path, large ubatch (prefill) or unified decode/verify batch: one node streams distinct experts
            c.calls[il] = {&c, il};
            if (c.opts.shexp_first && n_tokens <= FG_GRAPH_SLOTS) {
                // Overlap dense resident shared expert with NVMe reads for missing routed experts:
                // FETCH submits io_uring reads (~2 us) -> shexp runs on all cores (~0.5-1.5 ms) -> BATCH computes.
                ggml_tensor * fa[2] = {cur, selected_experts};
                ggml_tensor * fetch = ggml_custom_4d(ctx0, GGML_TYPE_I32, 1, 1, 1, 1, fa, 2,
                                                     expert_trampoline<FG_EXP_FETCH>, 1, &c.calls[il]);
                cb(fetch, "ffn_moe_fetch", il);
                ggml_build_forward_expand(gf, fetch);
                shexp_pre = build_shexp(cur_in, il);
                ggml_build_forward_expand(gf, shexp_pre);
                ggml_tensor * ba[3] = {cur, selected_experts, fetch};
                experts = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, m.shape.active, n_tokens, 1, ba, 3,
                                         expert_trampoline<FG_EXP_BATCH>, GGML_N_TASKS_MAX, &c.calls[il]);
            } else {
                ggml_tensor * ba[2] = {cur, selected_experts};
                experts = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, m.shape.active, n_tokens, 1, ba, 2,
                                         expert_trampoline<FG_EXP_BATCH>, GGML_N_TASKS_MAX, &c.calls[il]);
            }
            cb(experts, "ffn_moe_down", il);
        } else if (c.expert_fn) {
            // engine path: the experts come from the streaming cache; swiglu stays production's op
            c.calls[il] = {&c, il};
            ggml_tensor * fa[2] = {cur, selected_experts};
            ggml_tensor * fetch = ggml_custom_4d(ctx0, GGML_TYPE_I32, 1, 1, 1, 1, fa, 2, expert_trampoline<FG_EXP_FETCH>, 1, &c.calls[il]);
            cb(fetch, "ffn_moe_fetch", il);
            if (c.opts.shexp_first && !(c.opts.fuse & FG_FUSE_COMB)) {
                // the shared expert (dense, resident) runs while the misses are read
                ggml_build_forward_expand(gf, fetch);
                shexp_pre = build_shexp(cur_in, il);
                ggml_build_forward_expand(gf, shexp_pre);
            }
            ggml_tensor * ga[3] = {cur, selected_experts, fetch};
            ggml_tensor * up = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.expert_width, m.shape.active, n_tokens, 1, ga, 3, expert_trampoline<FG_EXP_UP>,
                                              GGML_N_TASKS_MAX, &c.calls[il]);
            cb(up, "ffn_moe_up", il);
            ggml_tensor * g = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.expert_width, m.shape.active, n_tokens, 1, ga, 3, expert_trampoline<FG_EXP_GATE>,
                                             GGML_N_TASKS_MAX, &c.calls[il]);
            cb(g, "ffn_moe_gate", il);
            ggml_tensor * act = ggml_swiglu_split(ctx0, g, up);
            cb(act, "ffn_moe_swiglu", il);
            ggml_tensor * da[3] = {act, selected_experts, fetch};
            experts = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, m.shape.active, n_tokens, 1, da, 3, expert_trampoline<FG_EXP_DOWN>,
                                     GGML_N_TASKS_MAX, &c.calls[il]);
            cb(experts, "ffn_moe_down", il);
        } else if (g_repack_ops.gemv_q4k &&
                   fg_is_repacked(L.ffn_gate_exps) && fg_is_repacked(L.ffn_up_exps) && fg_is_repacked(L.ffn_down_exps) &&
                   repack_type_ok(L.ffn_gate_exps->type) && repack_type_ok(L.ffn_up_exps->type) && repack_type_ok(L.ffn_down_exps->type) &&
                   cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur)) {
            ggml_tensor * a[5] = {L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps, cur, selected_experts};
            experts = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, m.shape.active, n_tokens, 1, a, 5, repack_moe_op, GGML_N_TASKS_MAX, nullptr);
            cb(experts, "ffn_moe_down", il);
        } else {
            ggml_tensor * up = ggml_mul_mat_id(ctx0, L.ffn_up_exps, cur, selected_experts);
            cb(up, "ffn_moe_up", il);
            ggml_tensor * g = ggml_mul_mat_id(ctx0, L.ffn_gate_exps, cur, selected_experts);
            cb(g, "ffn_moe_gate", il);
            ggml_tensor * act = ggml_swiglu_split(ctx0, g, up);
            cb(act, "ffn_moe_swiglu", il);
            experts = ggml_mul_mat_id(ctx0, L.ffn_down_exps, act, selected_experts);
            cb(experts, "ffn_moe_down", il);
        }
        if (!shexp_pre && (c.opts.fuse & FG_FUSE_COMB)) {
            // S-c P6: shared expert + the weighted sum of the routed experts + the final add in one node
            // (bitwise = the nodes below and build_shexp + build_layer_ffn's add); build_layer_ffn returns it as ffn_out
            ggml_tensor * fc = fuse_build_shexp_combine(ctx0, c.fuse_barrier(), cur_in, experts, weights, L.ffn_gate_shexp,
                                                        L.ffn_up_shexp, L.ffn_down_shexp, L.ffn_gate_inp_shexp, cols_exact);
            if (!fc) c.fuse_fallback[4]++;
            if (fc) {
                c.fuse_built[4]++;
                cb(fc, "shexp_combine_fused", il);
                fused_ffn_out = fuse_shexp_combine_out(ctx0, fc, n_tokens, m.shape.embedding);
                return fused_ffn_out;
            }
        }
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && experts->type == GGML_TYPE_F32 &&
            weights->type == GGML_TYPE_F32 && m.shape.active <= N_USED) {
            if (shexp_pre && shexp_pre->type == GGML_TYPE_F32) {
                ggml_tensor * ma[3] = {experts, weights, shexp_pre};
                ggml_tensor * ffn_out = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, n_tokens, 1, 1,
                                                       ma, 3, fg_moe_combine_op, GGML_N_TASKS_MAX, nullptr);
                cb(ffn_out, "ffn_moe_out", il);
                fused_ffn_out = ffn_out;
                return fused_ffn_out;
            }
            ggml_tensor * ma[2] = {experts, weights};
            ggml_tensor * moe_out = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, n_tokens, 1, 1,
                                                   ma, 2, fg_moe_combine_op, GGML_N_TASKS_MAX, nullptr);
            cb(moe_out, "ffn_moe_out", il);
            return moe_out;
        }
#endif
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
        ggml_build_forward_expand(gf, experts);
        ggml_tensor * cur_experts[N_USED]; // largest supported top-k
        for (int64_t i = 0; i < m.shape.active; ++i) {
            cur_experts[i] = ggml_view_2d(ctx0, experts, m.shape.embedding, n_tokens, experts->nb[2], i * experts->nb[1]);
            ggml_build_forward_expand(gf, cur_experts[i]);
        }
        ggml_tensor * moe_out = cur_experts[0];
        for (int64_t i = 1; i < m.shape.active; ++i) {
            moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);
            ggml_build_forward_expand(gf, moe_out);
        }
        cb(moe_out, "ffn_moe_out", il);
        return moe_out;
    }

    ggml_tensor * build_layer_ffn(
        ggml_tensor * cur, int il,
        ggml_tensor * hc_res = nullptr, ggml_tensor * hc_inj = nullptr, bool * did_hc = nullptr) {
        if (did_hc) *did_hc = false;
        const Layer & L = m.layers[il];
        shexp_pre = nullptr;
        // Overlap Hexagon HMX fused [ffn_gate_shexp || ffn_up_shexp] with CPU routed MoE across all 40 layers
        // during prefill (when P6 shexp_combine is inactive).
        const bool npu_shexp = !cols_exact && c.npu_mm_fn && !c.npu_failed &&
                               m.npu_fused_shexp.count(L.ffn_gate_shexp) &&
                               cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) &&
                               npu_fits(n_tokens, L.ffn_gate_shexp->ne[0],
                                        L.ffn_gate_shexp->ne[1] + L.ffn_up_shexp->ne[1]);
        ggml_tensor * shexp_tok = nullptr;
        if (npu_shexp) {
            ggml_tensor * la[3] = {L.ffn_gate_shexp, L.ffn_up_shexp, cur};
            shexp_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 3, npu_shexp_gate_up_launch_op, GGML_N_TASKS_MAX, &c);
            cb(shexp_tok, "npu_shexp_launch", il);
            ggml_build_forward_expand(gf, shexp_tok);
        }
        ggml_tensor * moe_out = build_moe_ffn(cur, il);
        if (fused_ffn_out) {
            cb(fused_ffn_out, "ffn_out", il);
            return fused_ffn_out;
        }
        cb(moe_out, "ffn_moe_out", il);
        ggml_tensor * ffn_shexp = nullptr;
        ggml_tensor * shared_gate = nullptr;
        if (npu_shexp) {
            ggml_build_forward_expand(gf, moe_out);
            const int64_t o1 = L.ffn_gate_shexp->ne[1];
            const int64_t o2 = L.ffn_up_shexp->ne[1];
            ggml_tensor * wa[4] = {L.ffn_gate_shexp, L.ffn_up_shexp, cur, shexp_tok};
            ggml_tensor * comb = ggml_custom_4d(ctx0, GGML_TYPE_F32, o1 + o2, n_tokens, 1, 1, wa, 4, npu_shexp_gate_up_wait_op, GGML_N_TASKS_MAX, &c);
            cb(comb, "npu_shexp_gate_up", il);
            ggml_build_forward_expand(gf, comb);
            ggml_tensor * g = ggml_swiglu(ctx0, comb);
            cb(g, "ffn_swiglu", il);
            if (m.npu_tensors.count(L.ffn_down_shexp) && g->type == GGML_TYPE_F32 && ggml_is_contiguous(g) &&
                npu_fits(n_tokens, L.ffn_down_shexp->ne[0], L.ffn_down_shexp->ne[1])) {
                // Overlap Hexagon HMX ffn_down_shexp [512 -> 2048] with CPU shared_gate + sigmoid.
                ggml_tensor * la[2] = {L.ffn_down_shexp, g};
                ggml_tensor * dn_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 2, npu_mm_launch_op, GGML_N_TASKS_MAX, &c);
                cb(dn_tok, "npu_shexp_dn_launch", il);
                ggml_build_forward_expand(gf, dn_tok);
                shared_gate = mm(L.ffn_gate_inp_shexp, cur);
                cb(shared_gate, "shared_expert_gate", il);
                shared_gate = build_sigmoid(shared_gate);
                cb(shared_gate, "shared_expert_gate_sigmoid", il);
                ggml_build_forward_expand(gf, shared_gate);
                ggml_tensor * dwa[3] = {L.ffn_down_shexp, g, dn_tok};
                ffn_shexp = ggml_custom_4d(ctx0, GGML_TYPE_F32, L.ffn_down_shexp->ne[1], n_tokens, 1, 1, dwa, 3, npu_mm_wait_op, GGML_N_TASKS_MAX, &c);
                cb(ffn_shexp, "ffn_shexp", il);
                ggml_build_forward_expand(gf, ffn_shexp);
            } else {
                ffn_shexp = mm(L.ffn_down_shexp, g);
                cb(ffn_shexp, "ffn_shexp", il);
                shared_gate = mm(L.ffn_gate_inp_shexp, cur);
                cb(shared_gate, "shared_expert_gate", il);
                shared_gate = build_sigmoid(shared_gate);
                cb(shared_gate, "shared_expert_gate_sigmoid", il);
            }
            if (hc_res && hc_inj && did_hc) {
                *did_hc = true;
                return build_hc_combine_ffn(hc_res, moe_out, ffn_shexp, shared_gate, hc_inj, il);
            }
            ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
            cb(ffn_shexp, "ffn_shexp_gated", il);
        } else if (!shexp_pre && hc_res && hc_inj && did_hc && fg_is_qwen4_fast(m) &&
                   !c.trace && !(c.opts.fuse & FG_FUSE_HCPOST)) {
            ggml_tensor * tmp = mm(L.ffn_up_shexp, cur);
            cb(tmp, "ffn_up", il);
            ggml_tensor * g = mm(L.ffn_gate_shexp, cur);
            cb(g, "ffn_gate", il);
            g = ggml_swiglu_split(ctx0, g, tmp);
            cb(g, "ffn_swiglu", il);
            ffn_shexp = mm(L.ffn_down_shexp, g);
            cb(ffn_shexp, "ffn_shexp", il);
            shared_gate = mm(L.ffn_gate_inp_shexp, cur);
            cb(shared_gate, "shared_expert_gate", il);
            shared_gate = build_sigmoid(shared_gate);
            cb(shared_gate, "shared_expert_gate_sigmoid", il);
            *did_hc = true;
            return build_hc_combine_ffn(hc_res, moe_out, ffn_shexp, shared_gate, hc_inj, il);
        } else {
            ffn_shexp = shexp_pre ? shexp_pre : build_shexp(cur, il);
        }
        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
        return cur;
    }

    ggml_tensor * build_shexp(ggml_tensor * cur, int il) {
        const Layer & L = m.layers[il];
        // shared expert: build_ffn(SILU, PAR)
        ggml_tensor * tmp = mm(L.ffn_up_shexp, cur);
        cb(tmp, "ffn_up", il);
        ggml_tensor * g = mm(L.ffn_gate_shexp, cur);
        cb(g, "ffn_gate", il);
        g = ggml_swiglu_split(ctx0, g, tmp);
        cb(g, "ffn_swiglu", il);
        ggml_tensor * ffn_shexp = mm(L.ffn_down_shexp, g);
        cb(ffn_shexp, "ffn_shexp", il);
        ggml_tensor * shared_gate = mm(L.ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);
        shared_gate = build_sigmoid(shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);
        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);
        return ffn_shexp;
    }

    ggml_tensor * build_tok_embd(ggml_tensor * toks) {
        if (m.tok_cache && m.tok_embd && toks->type == GGML_TYPE_I32 &&
            toks->ne[1] == 1 && toks->ne[2] == 1 && toks->ne[3] == 1) {
            ggml_tensor * a[2] = {m.tok_embd, toks};
            return ggml_custom_4d(ctx0, GGML_TYPE_F32, m.tok_embd->ne[0], toks->ne[0], 1, 1,
                                  a, 2, fg_tok_embd_op, GGML_N_TASKS_MAX, &m);
        }
        return ggml_get_rows(ctx0, m.tok_embd, toks);
    }

    // ---- Two-microbatch CPU<->HMX pipelining helpers (DeepSeek-style DualPipe overlap) ----

    struct MicroSlice {
        int64_t nt;
        bool is_second;
        int64_t tok_off;
        ggml_tensor * inp_pos;
        ggml_tensor * k_idxs;
        ggml_tensor * v_idxs;
        ggml_tensor * idx_k_idxs;
        ggml_tensor * pool_mask;
        ggml_tensor * tail_idxs;
        ggml_tensor * new_pool_idxs;
        ggml_tensor * new_pool_flat;
        ggml_tensor * new_pool_rep;
        ggml_tensor * new_pool_pos;
        uint32_t n_new_g;
    };

    struct NpuAsyncOp {
        bool launched = false;
        bool is_hc_mix = false;
        ggml_tensor * w = nullptr;
        ggml_tensor * w2 = nullptr;
        ggml_tensor * x = nullptr;
        ggml_tensor * tok = nullptr;
        ggml_tensor * sync_out = nullptr;
    };

    bool can_npu_dense(ggml_tensor * w, ggml_tensor * x) const {
        if (cols_exact || !c.npu_mm_fn || c.npu_failed || !m.npu_tensors.count(w) ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || w->ne[2] != 1 || w->ne[3] != 1) {
            return false;
        }
        const int64_t K = w->ne[0], R = w->ne[1];
        const int64_t T = ggml_nelements(x) / K;
        return npu_fits(T, K, R);
    }

    NpuAsyncOp launch_mm_full(ggml_tensor * w, ggml_tensor * x, const char * name, int il) {
        if (can_npu_dense(w, x)) {
            ggml_tensor * la[2] = {w, x};
            ggml_tensor * tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 2,
                                               npu_mm_launch_op, GGML_N_TASKS_MAX, &c);
            ((int32_t *) tok->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 1; // full_hmx = true
            cb(tok, name, il);
            ggml_build_forward_expand(gf, tok);
            return {true, false, w, nullptr, x, tok, nullptr};
        }
        ggml_tensor * y = mm(w, x);
        cb(y, name, il);
        return {false, false, w, nullptr, x, nullptr, y};
    }

    ggml_tensor * wait_mm_full(const NpuAsyncOp & op, const char * name, int il) {
        if (op.launched) {
            ggml_tensor * wa[3] = {op.w, op.x, op.tok};
            ggml_tensor * y = ggml_custom_4d(ctx0, GGML_TYPE_F32, op.w->ne[1], op.x->ne[1], op.x->ne[2], op.x->ne[3],
                                             wa, 3, npu_mm_wait_op, GGML_N_TASKS_MAX, &c);
            cb(y, name, il);
            ggml_build_forward_expand(gf, y);
            return y;
        }
        return op.sync_out;
    }

    NpuAsyncOp launch_hc_up_full(ggml_tensor * w_up, ggml_tensor * lo, const char * name, int il) {
        const int64_t hc_dim = HC * m.shape.embedding;
        if (c.npu_hc_mix_fn && can_npu_dense(w_up, lo) &&
            w_up->ne[1] == hc_dim && (m.shape.embedding % 32) == 0) {
            ggml_tensor * la[2] = {w_up, lo};
            ggml_tensor * tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 2,
                                               npu_hc_up_mix_launch_op, GGML_N_TASKS_MAX, &c);
            cb(tok, name, il);
            ggml_build_forward_expand(gf, tok);
            return {true, true, w_up, nullptr, lo, tok, nullptr};
        }
        return launch_mm_full(w_up, lo, name, il);
    }

    ggml_tensor * wait_hc_up_full(const NpuAsyncOp & op, ggml_tensor * xn, const char * name, int il) {
        const int64_t nt = xn->ne[1];
        if (op.launched && op.is_hc_mix) {
            ggml_tensor * wa[4] = {op.w, op.x, xn, op.tok};
            ggml_tensor * mixed = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, nt, 1, 1,
                                                 wa, 4, npu_hc_up_mix_wait_op, GGML_N_TASKS_MAX, &c);
            cb(mixed, name, il);
            ggml_build_forward_expand(gf, mixed);
            return mixed;
        }
        ggml_tensor * gate = wait_mm_full(op, "hc_gate", il);
        ggml_tensor * xn3 = ggml_reshape_3d(ctx0, xn, m.shape.embedding, HC, nt);
        ggml_tensor * gate3 = ggml_reshape_3d(ctx0, gate, m.shape.embedding, HC, nt);
        ggml_tensor * mixed = nullptr;
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m)) {
            ggml_tensor * ha[2] = {xn3, gate3};
            mixed = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, nt, 1, 1,
                                   ha, 2, fg_hc_pre_gated_op, GGML_N_TASKS_MAX, nullptr);
        }
#endif
        if (!mixed) mixed = ggml_dsv4_hc_pre_gated(ctx0, xn3, gate3, 1.0f / (float) HC);
        cb(mixed, name, il);
        return mixed;
    }

    bool can_npu_hc_chain_weights(ggml_tensor * w_down, ggml_tensor * w_up, int64_t nt) const {
        const int64_t hc_dim = HC * m.shape.embedding;
        if (cols_exact || !c.npu_hc_chain_fn || c.npu_failed ||
            !w_down || !w_up ||
            !m.npu_tensors.count(w_down) || !m.npu_tensors.count(w_up) ||
            w_down->ne[2] != 1 || w_down->ne[3] != 1 ||
            w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
            w_down->ne[0] != hc_dim || w_up->ne[0] != w_down->ne[1] || w_up->ne[1] != hc_dim ||
            w_down->ne[1] <= 0 || w_down->ne[1] > 512 || (w_down->ne[1] % 32) != 0 ||
            (m.shape.embedding % 32) != 0) {
            return false;
        }
        return npu_fits(nt, hc_dim, hc_dim);
    }

    bool can_npu_hc_chain(ggml_tensor * w_down, ggml_tensor * w_up, ggml_tensor * xn) const {
        if (!xn || xn->type != GGML_TYPE_F32 || !ggml_is_contiguous(xn)) {
            return false;
        }
        return can_npu_hc_chain_weights(w_down, w_up, xn->ne[1]);
    }

    NpuAsyncOp launch_hc_chain_full(ggml_tensor * w_down, ggml_tensor * w_up, ggml_tensor * xn,
                                    const char * name, int il) {
        ggml_tensor * la[3] = {w_down, w_up, xn};
        ggml_tensor * tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 3,
                                           npu_hc_chain_mix_launch_op, GGML_N_TASKS_MAX, &c);
        cb(tok, name, il);
        ggml_build_forward_expand(gf, tok);
        return {true, true, w_down, w_up, xn, tok, nullptr};
    }

    ggml_tensor * wait_hc_chain_full(const NpuAsyncOp & op, ggml_tensor * xn, const char * name, int il) {
        const int64_t nt = xn->ne[1];
        ggml_tensor * wa[4] = {op.w, op.w2, xn, op.tok};
        ggml_tensor * mixed = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, nt, 1, 1,
                                             wa, 4, npu_hc_chain_mix_wait_op, GGML_N_TASKS_MAX, &c);
        cb(mixed, name, il);
        ggml_build_forward_expand(gf, mixed);
        return mixed;
    }

    struct PendingFfnPost {
        bool active = false;
        ggml_tensor * res = nullptr;
        ggml_tensor * moe_out = nullptr;
        ggml_tensor * shexp_dn = nullptr;
        ggml_tensor * sh_gate = nullptr;
        ggml_tensor * inject = nullptr;
        int il = -1;
    };

    struct PreHcNorm {
        bool active = false;
        ggml_tensor * xn = nullptr;
        ggml_tensor * inject = nullptr;
    };

    struct NpuKvIdxOp {
        bool launched = false;
        ggml_tensor * w1 = nullptr;
        ggml_tensor * w2 = nullptr;
        ggml_tensor * w3 = nullptr;
        ggml_tensor * w4 = nullptr;
        ggml_tensor * x = nullptr;
        ggml_tensor * tok = nullptr;
    };

    struct QsaKvIdxOut {
        ggml_tensor * k_cur_3d;
        ggml_tensor * v_cur_3d;
        ggml_tensor * iq_3d;
        ggml_tensor * ik_2d;
    };

    bool can_npu_attn_kv_idx(const Layer & L, ggml_tensor * cur) const {
        if (cols_exact || !c.npu_mm_fn || c.npu_failed ||
            !L.wk || !L.wv || !L.index_q_proj || !L.index_k_proj ||
            !m.npu_fused_kv_idx.count(L.wk) ||
            cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur)) {
            return false;
        }
        const int64_t K = L.wk->ne[0];
        const int64_t O = L.wk->ne[1] + L.wv->ne[1] + L.index_q_proj->ne[1] + L.index_k_proj->ne[1];
        const int64_t nt = ggml_nelements(cur) / K;
        return npu_fits(nt, K, O);
    }

    NpuKvIdxOp launch_attn_kv_idx_full(const Layer & L, ggml_tensor * cur, int il) {
        if (can_npu_attn_kv_idx(L, cur)) {
            ggml_tensor * la[5] = {L.wk, L.wv, L.index_q_proj, L.index_k_proj, cur};
            ggml_tensor * tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 5,
                                               npu_attn_kv_idx_launch_op, GGML_N_TASKS_MAX, &c);
            ((int32_t *) tok->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 1;
            cb(tok, "npu_kv_idx_launch", il);
            ggml_build_forward_expand(gf, tok);
            return {true, L.wk, L.wv, L.index_q_proj, L.index_k_proj, cur, tok};
        }
        return {false, L.wk, L.wv, L.index_q_proj, L.index_k_proj, cur, nullptr};
    }

    QsaKvIdxOut wait_attn_kv_idx_full(const NpuKvIdxOp & op, int64_t nt, int il) {
        GGML_ASSERT(op.launched);
        const int64_t o1 = op.w1->ne[1], o2 = op.w2->ne[1], o3 = op.w3->ne[1], o4 = op.w4->ne[1];
        const int64_t o_tot = o1 + o2 + o3 + o4;
        ggml_tensor * wa[6] = {op.w1, op.w2, op.w3, op.w4, op.x, op.tok};
        ggml_tensor * comb = ggml_custom_4d(ctx0, GGML_TYPE_F32, o_tot, nt, 1, 1,
                                            wa, 6, npu_attn_kv_idx_wait_op, GGML_N_TASKS_MAX, &c);
        cb(comb, "npu_kv_idx", il);
        ggml_build_forward_expand(gf, comb);
        const size_t nb1 = comb->nb[1];
        ggml_tensor * k_cur_3d = ggml_view_3d(ctx0, comb, HEAD_D, N_HEAD_KV, nt,
                                              ggml_row_size(GGML_TYPE_F32, HEAD_D), nb1, 0);
        ggml_tensor * v_cur_3d = ggml_view_3d(ctx0, comb, HEAD_D, N_HEAD_KV, nt,
                                              ggml_row_size(GGML_TYPE_F32, HEAD_D), nb1,
                                              ggml_row_size(GGML_TYPE_F32, o1));
        ggml_tensor * iq_3d = ggml_view_3d(ctx0, comb, IDX_D, IDX_H, nt,
                                           ggml_row_size(GGML_TYPE_F32, IDX_D), nb1,
                                           ggml_row_size(GGML_TYPE_F32, o1 + o2));
        ggml_tensor * ik_2d = ggml_view_2d(ctx0, comb, IDX_D, nt, nb1,
                                           ggml_row_size(GGML_TYPE_F32, o1 + o2 + o3));
        return {k_cur_3d, v_cur_3d, iq_3d, ik_2d};
    }

    NpuAsyncOp launch_qkv_gate_full(const Layer & L, ggml_tensor * cur, int il) {
        const int64_t K = L.wqkv->ne[0], O = L.wqkv->ne[1] + L.wqkv_gate->ne[1];
        const int64_t nt = cur->ne[1];
        if (!cols_exact && c.npu_mm_fn && !c.npu_failed && m.npu_fused_qkv_gate.count(L.wqkv) &&
            cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) && npu_fits(nt, K, O)) {
            ggml_tensor * la[3] = {L.wqkv, L.wqkv_gate, cur};
            ggml_tensor * tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 3,
                                               npu_qkv_gate_launch_op, GGML_N_TASKS_MAX, &c);
            ((int32_t *) tok->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = 1; // full_hmx = true
            cb(tok, "npu_qkv_launch", il);
            ggml_build_forward_expand(gf, tok);
            return {true, false, L.wqkv, L.wqkv_gate, cur, tok, nullptr};
        }
        return {false, false, L.wqkv, L.wqkv_gate, cur, nullptr, nullptr};
    }

    std::pair<ggml_tensor *, ggml_tensor *> wait_qkv_gate_full(const NpuAsyncOp & op, int64_t nt, int il) {
        if (op.launched) {
            ggml_tensor * wa[4] = {op.w, op.w2, op.x, op.tok};
            const int64_t o_tot = op.w->ne[1] + op.w2->ne[1];
            ggml_tensor * comb = ggml_custom_4d(ctx0, GGML_TYPE_F32, o_tot, nt, 1, 1,
                                                wa, 4, npu_qkv_gate_wait_op, GGML_N_TASKS_MAX, &c);
            cb(comb, "npu_qkv_gate", il);
            ggml_build_forward_expand(gf, comb);
            ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, comb, op.w->ne[1], nt, 1, comb->nb[1], comb->nb[1] * nt, 0);
            ggml_tensor * z = ggml_view_2d(ctx0, comb, op.w2->ne[1], nt, comb->nb[1],
                                           ggml_row_size(GGML_TYPE_F32, op.w->ne[1]));
            return {qkv_mixed, z};
        }
        ggml_tensor * qkv_mixed = mm(op.w, op.x);
        qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], nt, 1);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);
        ggml_tensor * z = mm(op.w2, op.x);
        cb(z, "z", il);
        return {qkv_mixed, z};
    }

    struct NpuShexpChainOp {
        bool launched = false;
        ggml_tensor * w_gate = nullptr;
        ggml_tensor * w_up = nullptr;
        ggml_tensor * w_down = nullptr;
        ggml_tensor * x = nullptr;
        ggml_tensor * tok = nullptr;
    };

    bool can_npu_shexp_chain(const Layer & L, ggml_tensor * cur) const {
        if (cols_exact || !fg_npu_shexp_chain_enabled() || !c.npu_shexp_chain_fn || c.npu_failed ||
            !L.ffn_gate_shexp || !L.ffn_up_shexp || !L.ffn_down_shexp ||
            !m.npu_fused_shexp.count(L.ffn_gate_shexp) || !m.npu_tensors.count(L.ffn_down_shexp) ||
            !cur || cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur)) {
            return false;
        }
        const int64_t K = L.ffn_gate_shexp->ne[0];
        const int64_t M = L.ffn_gate_shexp->ne[1];
        const int64_t O = L.ffn_down_shexp->ne[1];
        if (L.ffn_up_shexp->ne[0] != K || L.ffn_up_shexp->ne[1] != M ||
            L.ffn_down_shexp->ne[0] != M ||
            M <= 0 || M > 512 || (M % 32) != 0 || (K % 32) != 0 || (O % 32) != 0) {
            return false;
        }
        return npu_fits(cur->ne[1], K, O);
    }

    NpuShexpChainOp launch_shexp_chain_full(const Layer & L, ggml_tensor * cur, int il) {
        if (can_npu_shexp_chain(L, cur)) {
            ggml_tensor * la[4] = {L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp, cur};
            ggml_tensor * tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 4,
                                               npu_shexp_chain_launch_op, GGML_N_TASKS_MAX, &c);
            cb(tok, "npu_shexp_chain_launch", il);
            ggml_build_forward_expand(gf, tok);
            return {true, L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp, cur, tok};
        }
        return {false, L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp, cur, nullptr};
    }

    ggml_tensor * wait_shexp_chain_full(const NpuShexpChainOp & op, int64_t nt, int il) {
        GGML_ASSERT(op.launched);
        const int64_t O = op.w_down->ne[1];
        ggml_tensor * wa[5] = {op.w_gate, op.w_up, op.w_down, op.x, op.tok};
        ggml_tensor * out = ggml_custom_4d(ctx0, GGML_TYPE_F32, O, nt, 1, 1, wa, 5,
                                           npu_shexp_chain_wait_op, GGML_N_TASKS_MAX, &c);
        cb(out, "ffn_shexp", il);
        ggml_build_forward_expand(gf, out);
        return out;
    }

    struct VkQsaAsyncOp {
        bool launched = false;
        ggml_tensor * q = nullptr;
        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        ggml_tensor * sel = nullptr;
        ggml_tensor * tok = nullptr;
    };

    bool can_vk_qsa_async(const MicroSlice & s, int il, ggml_tensor * sel) const {
        if (!fg_vk_qsa_async_enabled() || !fg_is_qwen4_fast(m) || c.trace || cols_exact ||
            s.nt < 8 || !sel || sel->type != GGML_TYPE_I32) {
            return false;
        }
        ggml_tensor * kk = c.k_l[il];
        ggml_tensor * vv = c.v_l[il];
        if (!kk || !vv || kk->type != GGML_TYPE_Q8_0 ||
            (vv->type != GGML_TYPE_Q8_0 && vv->type != GGML_TYPE_Q4_0)) {
            return false;
        }
        return m.shape.heads >= N_HEAD_KV && (m.shape.heads % N_HEAD_KV) == 0;
    }

    VkQsaAsyncOp launch_vk_qsa_slice(ggml_tensor * q_cur, ggml_tensor * sel, const MicroSlice & s, int il) {
        ggml_tensor * kk = c.k_l[il];
        ggml_tensor * vv = c.v_l[il];
        const int64_t gqa = HEAD_D * N_HEAD_KV;
        ggml_tensor * k = ggml_view_4d(ctx0, kk, HEAD_D, N_HEAD_KV, n_kv, 1, ggml_row_size(kk->type, HEAD_D), ggml_row_size(kk->type, gqa),
                                       ggml_row_size(kk->type, gqa * c.n_ctx), 0);
        ggml_tensor * v = ggml_view_4d(ctx0, vv, HEAD_D, N_HEAD_KV, n_kv, 1, ggml_row_size(vv->type, HEAD_D), ggml_row_size(vv->type, gqa),
                                       ggml_row_size(vv->type, gqa * c.n_ctx), 0);
        const int64_t n_stream = k->ne[3];
        ggml_tensor * q = ggml_view_4d(ctx0, q_cur, q_cur->ne[0], q_cur->ne[1], q_cur->ne[2] / n_stream, n_stream,
                                       q_cur->nb[1], q_cur->nb[2], q_cur->nb[2] * (q_cur->ne[2] / n_stream), 0);
        q = ggml_permute(ctx0, q, 0, 2, 1, 3);
        k = ggml_permute(ctx0, k, 0, 2, 1, 3);
        v = ggml_permute(ctx0, v, 0, 2, 1, 3);
        ggml_tensor * la[4] = {q, k, v, sel};
        ggml_tensor * tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 4,
                                           fg_vk_qsa_launch_op, GGML_N_TASKS_MAX, c.qwen4_attn);
        cb(tok, "vk_qsa_launch", il);
        ggml_build_forward_expand(gf, tok);
        return {true, q, k, v, sel, tok};
    }

    ggml_tensor * wait_vk_qsa_slice(const VkQsaAsyncOp & op, const MicroSlice & s, int il) {
        GGML_ASSERT(op.launched);
        ggml_tensor * wa[5] = {op.q, op.k, op.v, op.sel, op.tok};
        ggml_tensor * cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, HEAD_D, m.shape.heads, s.nt, 1, wa, 5,
                                           fg_vk_qsa_wait_op, GGML_N_TASKS_MAX, c.qwen4_attn);
        cb(cur, "vk_qsa_wait", il);
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
        cb(cur, "kqv_out", il);
        ggml_build_forward_expand(gf, cur);
        return cur;
    }

    NpuAsyncOp launch_shexp_gu_full(const Layer & L, ggml_tensor * cur, int il) {
        const int64_t K = L.ffn_gate_shexp->ne[0];
        const int64_t O = L.ffn_gate_shexp->ne[1] + L.ffn_up_shexp->ne[1];
        const int64_t nt = cur->ne[1];
        if (!cols_exact && c.npu_mm_fn && !c.npu_failed && m.npu_fused_shexp.count(L.ffn_gate_shexp) &&
            cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) && npu_fits(nt, K, O)) {
            ggml_tensor * la[3] = {L.ffn_gate_shexp, L.ffn_up_shexp, cur};
            ggml_tensor * tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 3,
                                               npu_shexp_gate_up_launch_op, GGML_N_TASKS_MAX, &c);
            cb(tok, "npu_shexp_launch", il);
            ggml_build_forward_expand(gf, tok);
            return {true, false, L.ffn_gate_shexp, L.ffn_up_shexp, cur, tok, nullptr};
        }
        return {false, false, L.ffn_gate_shexp, L.ffn_up_shexp, cur, nullptr, nullptr};
    }

    ggml_tensor * wait_shexp_gu_full(const NpuAsyncOp & op, int64_t nt, int il) {
        if (op.launched) {
            const int64_t o_tot = op.w->ne[1] + op.w2->ne[1];
            ggml_tensor * wa[4] = {op.w, op.w2, op.x, op.tok};
            ggml_tensor * comb = ggml_custom_4d(ctx0, GGML_TYPE_F32, o_tot, nt, 1, 1,
                                                wa, 4, npu_shexp_gate_up_wait_op, GGML_N_TASKS_MAX, &c);
            cb(comb, "npu_shexp_gate_up", il);
            ggml_build_forward_expand(gf, comb);
            ggml_tensor * g = ggml_swiglu(ctx0, comb);
            cb(g, "ffn_swiglu", il);
            return g;
        }
        ggml_tensor * tmp = mm(op.w2, op.x);
        cb(tmp, "ffn_up", il);
        ggml_tensor * g = mm(op.w, op.x);
        cb(g, "ffn_gate", il);
        g = ggml_swiglu_split(ctx0, g, tmp);
        cb(g, "ffn_swiglu", il);
        return g;
    }

    ggml_tensor * build_scale_silu(ggml_tensor * lo_raw, int il) {
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) &&
            lo_raw->type == GGML_TYPE_F32 && ggml_is_contiguous(lo_raw)) {
            const float inv_hc = 1.0f / (float) HC;
            uint32_t sb = 0;
            std::memcpy(&sb, &inv_hc, sizeof(float));
            ggml_tensor * sa[1] = {lo_raw};
            ggml_tensor * lo = ggml_custom_4d(ctx0, GGML_TYPE_F32, lo_raw->ne[0], lo_raw->ne[1], lo_raw->ne[2], lo_raw->ne[3],
                                              sa, 1, fg_scale_silu_op, GGML_N_TASKS_MAX, (void *) (uintptr_t) sb);
            cb(lo, "hc_lo_silu", il);
            return lo;
        }
#endif
        ggml_tensor * lo = ggml_scale(ctx0, lo_raw, 1.0f / (float) HC);
        return ggml_silu(ctx0, lo);
    }

    std::pair<ggml_tensor *, ggml_tensor *> build_router_slice(ggml_tensor * cur, int64_t nt, int il) {
        const Layer & L = m.layers[il];
        ggml_tensor * fr = (c.opts.fuse & FG_FUSE_ROUTER)
            ? fuse_build_router(ctx0, c.fuse_barrier(), cur, L.ffn_gate_inp, m.shape.active, cols_exact)
            : nullptr;
        if ((c.opts.fuse & FG_FUSE_ROUTER) && !fr) c.fuse_fallback[3]++;
        if (fr) {
            c.fuse_built[3]++;
            cb(fr, "router_fused", il);
            ggml_tensor * sel = fuse_router_selected(ctx0, fr, nt, m.shape.active);
            ggml_tensor * w = fuse_router_weights(ctx0, fr, nt, m.shape.active);
            ggml_build_forward_expand(gf, w);
            return {sel, w};
        }
        ggml_tensor * logits = mm(L.ffn_gate_inp, cur);
        cb(logits, "ffn_moe_logits", il);
        ggml_tensor * probs = ggml_soft_max(ctx0, logits);
        cb(probs, "ffn_moe_probs", il);
        ggml_tensor * sel = ggml_argsort_top_k(ctx0, probs, m.shape.active);
        cb(sel->src[0], "ffn_moe_argsort", il);
        cb(sel, "ffn_moe_topk", il);
        probs = ggml_reshape_3d(ctx0, probs, 1, m.shape.experts, nt);
        ggml_tensor * w = ggml_get_rows(ctx0, probs, sel);
        cb(w, "ffn_moe_weights", il);
        w = ggml_reshape_2d(ctx0, w, m.shape.active, nt);
        ggml_tensor * wsum = ggml_sum_rows(ctx0, w);
        wsum = ggml_clamp(ctx0, wsum, 6.103515625e-5f, INFINITY);
        w = ggml_div(ctx0, w, wsum);
        w = ggml_reshape_3d(ctx0, w, 1, m.shape.active, nt);
        ggml_build_forward_expand(gf, w);
        return {sel, w};
    }

    ggml_tensor * build_moe_combine_slice(
        ggml_tensor * experts, ggml_tensor * weights, int64_t nt, int il, ggml_tensor * dep_tok = nullptr) {
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && experts->type == GGML_TYPE_F32 &&
            weights->type == GGML_TYPE_F32 && m.shape.active <= N_USED) {
            ggml_tensor * ma[3] = {experts, weights, dep_tok};
            ggml_tensor * moe_out = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, nt, 1, 1,
                                                   ma, dep_tok ? 3 : 2, fg_moe_combine_op, GGML_N_TASKS_MAX, nullptr);
            cb(moe_out, "ffn_moe_out", il);
            return moe_out;
        }
#endif
        if (dep_tok) ggml_build_forward_expand(gf, dep_tok);
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
        ggml_build_forward_expand(gf, experts);
        ggml_tensor * cur_experts[N_USED];
        for (int64_t i = 0; i < m.shape.active; ++i) {
            cur_experts[i] = ggml_view_2d(ctx0, experts, m.shape.embedding, nt, experts->nb[2], i * experts->nb[1]);
            ggml_build_forward_expand(gf, cur_experts[i]);
        }
        ggml_tensor * moe_out = cur_experts[0];
        for (int64_t i = 1; i < m.shape.active; ++i) {
            moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);
            ggml_build_forward_expand(gf, moe_out);
        }
        cb(moe_out, "ffn_moe_out", il);
        return moe_out;
    }

    ggml_tensor * build_moe_sync_slice(ggml_tensor * cur3, ggml_tensor * selected_experts, int64_t nt, int il) {
        const Layer & L = m.layers[il];
        ggml_tensor * experts = nullptr;
        if (c.expert_fn && ((c.opts.batch_min_tokens > 0 && nt >= c.opts.batch_min_tokens) || nt > c.per_tok_cap)) {
            c.calls[il] = {&c, il};
            ggml_tensor * ba[2] = {cur3, selected_experts};
            experts = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, m.shape.active, nt, 1, ba, 2,
                                     expert_trampoline<FG_EXP_BATCH>, GGML_N_TASKS_MAX, &c.calls[il]);
            cb(experts, "ffn_moe_down", il);
        } else if (c.expert_fn) {
            c.calls[il] = {&c, il};
            ggml_tensor * fa[2] = {cur3, selected_experts};
            ggml_tensor * fetch = ggml_custom_4d(ctx0, GGML_TYPE_I32, 1, 1, 1, 1, fa, 2,
                                                 expert_trampoline<FG_EXP_FETCH>, 1, &c.calls[il]);
            cb(fetch, "ffn_moe_fetch", il);
            ggml_tensor * ga[3] = {cur3, selected_experts, fetch};
            ggml_tensor * up = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.expert_width, m.shape.active, nt, 1, ga, 3,
                                              expert_trampoline<FG_EXP_UP>, GGML_N_TASKS_MAX, &c.calls[il]);
            ggml_tensor * g = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.expert_width, m.shape.active, nt, 1, ga, 3,
                                             expert_trampoline<FG_EXP_GATE>, GGML_N_TASKS_MAX, &c.calls[il]);
            ggml_tensor * act = ggml_swiglu_split(ctx0, g, up);
            ggml_tensor * da[3] = {act, selected_experts, fetch};
            experts = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, m.shape.active, nt, 1, da, 3,
                                     expert_trampoline<FG_EXP_DOWN>, GGML_N_TASKS_MAX, &c.calls[il]);
            cb(experts, "ffn_moe_down", il);
        } else if (g_repack_ops.gemv_q4k &&
                   fg_is_repacked(L.ffn_gate_exps) && fg_is_repacked(L.ffn_up_exps) && fg_is_repacked(L.ffn_down_exps) &&
                   repack_type_ok(L.ffn_gate_exps->type) && repack_type_ok(L.ffn_up_exps->type) && repack_type_ok(L.ffn_down_exps->type) &&
                   cur3->type == GGML_TYPE_F32 && ggml_is_contiguous(cur3)) {
            ggml_tensor * a[5] = {L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps, cur3, selected_experts};
            experts = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, m.shape.active, nt, 1, a, 5,
                                     repack_moe_op, GGML_N_TASKS_MAX, nullptr);
            cb(experts, "ffn_moe_down", il);
        } else {
            ggml_tensor * up = ggml_mul_mat_id(ctx0, L.ffn_up_exps, cur3, selected_experts);
            ggml_tensor * g = ggml_mul_mat_id(ctx0, L.ffn_gate_exps, cur3, selected_experts);
            ggml_tensor * act = ggml_swiglu_split(ctx0, g, up);
            experts = ggml_mul_mat_id(ctx0, L.ffn_down_exps, act, selected_experts);
            cb(experts, "ffn_moe_down", il);
        }
        return experts;
    }

    ggml_tensor * build_qsa_kv_update_slice(ggml_tensor * cur, const MicroSlice & s, int il, ggml_tensor * k_raw_pre = nullptr) {
        const Layer & L = m.layers[il];
        ggml_tensor * k_raw = k_raw_pre ? k_raw_pre : mm(L.index_k_proj, cur);
        cb(k_raw, "indexer_k_raw", il);
        if (fg_compact_idx(m) && c.ik_tail[il] && c.pk_l[il] &&
            k_raw->type == GGML_TYPE_F32 && c.ik_tail[il]->type == GGML_TYPE_F16 &&
            s.idx_k_idxs->type == GGML_TYPE_I64 && s.new_pool_flat->type == GGML_TYPE_I32 &&
            L.index_k_norm && L.index_k_norm->type == GGML_TYPE_F32) {
            ggml_tensor * qa[5] = {k_raw, c.ik_tail[il], s.idx_k_idxs, s.new_pool_flat, L.index_k_norm};
            void * bar_ud = (s.nt > 5) ? (void *) c.fuse_barrier() : nullptr;
            ggml_tensor * pooled_new = ggml_custom_4d(ctx0, GGML_TYPE_F32, IDX_D, s.n_new_g, 1, 1, qa, 5,
                                                      fg_qsa_k_write_and_pool_op, GGML_N_TASKS_MAX, bar_ud);
            cb(pooled_new, "qsa_k_pool", il);
            int sections[4] = {11, 11, 10, 0};
            pooled_new = ggml_reshape_3d(ctx0, pooled_new, IDX_D, 1, s.n_new_g);
            pooled_new = ggml_rope_multi(ctx0, pooled_new, s.new_pool_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE,
                                         EXT_FACTOR, ATTN_FACTOR, BETA_FAST, BETA_SLOW);
            pooled_new = ggml_reshape_2d(ctx0, pooled_new, IDX_D, s.n_new_g);
            cb(pooled_new, "indexer_pool_k_new", il);
            ggml_tensor * pw_a[3] = {c.pk_l[il], pooled_new, s.new_pool_rep};
            ggml_tensor * pw = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, pw_a, 3, fg_qsa_pool_write_op, GGML_N_TASKS_MAX, nullptr);
            cb(pw, "qsa_pool_write", il);
            ggml_build_forward_expand(gf, pw);
            return pw;
        }
        ggml_tensor * kst = c.ik_l[il];
        const int64_t n_cells = kst->ne[1] * kst->ne[2];
        ggml_tensor * pooled_st = ggml_view_2d(ctx0, kst, IDX_D, n_cells, kst->nb[1], ggml_row_size(kst->type, IDX_D));
        ggml_tensor * pooled_new = nullptr;
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && k_raw->type == GGML_TYPE_F32 &&
            kst->type == GGML_TYPE_F16 && s.idx_k_idxs->type == GGML_TYPE_I64 &&
            s.new_pool_flat->type == GGML_TYPE_I32 && L.index_k_norm && L.index_k_norm->type == GGML_TYPE_F32) {
            ggml_tensor * qa[5] = {k_raw, kst, s.idx_k_idxs, s.new_pool_flat, L.index_k_norm};
            void * bar_ud = (s.nt > 5) ? (void *) c.fuse_barrier() : nullptr;
            pooled_new = ggml_custom_4d(ctx0, GGML_TYPE_F32, IDX_D, s.n_new_g, 1, 1, qa, 5,
                                        fg_qsa_k_write_and_pool_op, GGML_N_TASKS_MAX, bar_ud);
            cb(pooled_new, "qsa_k_pool", il);
        }
#endif
        if (!pooled_new) {
            ggml_tensor * pzero = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, IDX_D, s.nt), 0.0f);
            ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2 * IDX_D, 1, s.nt);
            {
                ggml_tensor * kc = ggml_view_2d(ctx0, packed, 2 * IDX_D, s.nt, packed->nb[2], 0);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.ik_l[il], kc, s.idx_k_idxs));
            }
            ggml_tensor * key_gate = ggml_view_2d(ctx0, kst, IDX_D, n_cells, kst->nb[1], 0);
            ggml_tensor * rows = ggml_get_rows(ctx0, key_gate, s.new_pool_flat);
            rows = ggml_reshape_3d(ctx0, rows, IDX_D, KPOOL, s.n_new_g);
            for (int64_t i = 0; i < KPOOL; ++i) {
                ggml_tensor * slice = ggml_view_2d(ctx0, rows, IDX_D, s.n_new_g, rows->nb[2], i * rows->nb[1]);
                pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
            }
            pooled_new = ggml_scale(ctx0, pooled_new, 1.0f / (float) KPOOL);
            pooled_new = build_norm(pooled_new, L.index_k_norm, il);
        }
        int sections[4] = {11, 11, 10, 0};
        pooled_new = ggml_reshape_3d(ctx0, pooled_new, IDX_D, 1, s.n_new_g);
        pooled_new = ggml_rope_multi(ctx0, pooled_new, s.new_pool_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE,
                                     EXT_FACTOR, ATTN_FACTOR, BETA_FAST, BETA_SLOW);
        pooled_new = ggml_reshape_2d(ctx0, pooled_new, IDX_D, s.n_new_g);
        cb(pooled_new, "indexer_pool_k_new", il);
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && c.pk_l[il] &&
            pooled_st->type == GGML_TYPE_F16 && pooled_new->type == GGML_TYPE_F32 && s.new_pool_rep->type == GGML_TYPE_I64) {
            ggml_tensor * pw_a[4] = {pooled_st, pooled_new, s.new_pool_rep, c.pk_l[il]};
            ggml_tensor * pw = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, pw_a, 4, fg_qsa_pool_write_op, GGML_N_TASKS_MAX, nullptr);
            cb(pw, "qsa_pool_write", il);
            ggml_build_forward_expand(gf, pw);
            return pw;
        }
#endif
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, pooled_st, pooled_new, s.new_pool_rep));
        return pooled_st;
    }

    ggml_tensor * build_qsa_sel_slice(
        ggml_tensor * cur, const MicroSlice & s, int il,
        ggml_tensor * k_raw_pre = nullptr, ggml_tensor * iq_3d_pre = nullptr) {
        const Layer & L = m.layers[il];
        ggml_tensor * kv_upd = build_qsa_kv_update_slice(cur, s, il, k_raw_pre);
        const bool use_pk = (kv_upd->op == GGML_OP_CUSTOM && c.pk_l[il] != nullptr);
        ggml_tensor * pooled_st = use_pk ? c.pk_l[il] : kv_upd;
        int sections[4] = {11, 11, 10, 0};
        const int64_t n_top_pool = std::min<int64_t>(n_pool, IDX_TOP_K / KPOOL);
        GGML_ASSERT(KPOOL * n_top_pool + s.tail_idxs->ne[0] <= n_sel);

        ggml_tensor * q = iq_3d_pre;
        if (!q) {
            q = mm(L.index_q_proj, cur);
            cb(q, "indexer_q_mm", il);
            q = ggml_reshape_3d(ctx0, q, IDX_D, IDX_H, s.nt);
        }
        q = build_norm(q, L.index_q_norm, il);
        q = ggml_rope_multi(ctx0, q, s.inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context, FREQ_BASE, FREQ_SCALE, EXT_FACTOR,
                            ATTN_FACTOR, BETA_FAST, BETA_SLOW);
        cb(q, "indexer_q", il);

        if (fg_is_qwen4_fast(m) && (!c.trace || !c.ik_l[il]) && pooled_st->type == GGML_TYPE_F16) {
            ggml_tensor * qa[7] = {pooled_st, q, pool_cells, s.pool_mask, pool_idxs, s.tail_idxs, use_pk ? kv_upd : nullptr};
            ggml_tensor * sel = ggml_custom_4d(ctx0, GGML_TYPE_I32, 1 + n_sel, s.nt, 1, 1,
                                               qa, use_pk ? 7 : 6, fg_qsa_select_op, GGML_N_TASKS_MAX, c.qwen4_attn);
            cb(sel, "qsa_select", il);
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = (int32_t) n_kv;
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 2] = (int32_t) n_top_pool;
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 3] = use_pk ? 1 : 0;
            ((int32_t *) sel->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 4] = (int32_t) il;
            return sel;
        }
        ggml_tensor * pooled = ggml_get_rows(ctx0, pooled_st, pool_cells);
        pooled = ggml_reshape_3d(ctx0, pooled, IDX_D, 1, n_pool);
        ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, IDX_H, s.nt), 1.0f / sqrtf((float) IDX_D));
        ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, s.pool_mask);
        ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool);
        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F16, n_kv), 0.0f);
        ggml_tensor * sel = ggml_top_k_mask(ctx0, keep, top_k, score, pool_idxs, s.tail_idxs);
        cb(sel, "indexer_sel", il);
        return sel;
    }

    ggml_tensor * build_attn_qsa_slice(ggml_tensor * q_cur, ggml_tensor * sel, const MicroSlice & s, int il) {
        ggml_tensor * kk = c.k_l[il];
        ggml_tensor * vv = c.v_l[il];
        const int64_t gqa = HEAD_D * N_HEAD_KV;
        ggml_tensor * k = ggml_view_4d(ctx0, kk, HEAD_D, N_HEAD_KV, n_kv, 1, ggml_row_size(kk->type, HEAD_D), ggml_row_size(kk->type, gqa),
                                       ggml_row_size(kk->type, gqa * c.n_ctx), 0);
        ggml_tensor * v = ggml_view_4d(ctx0, vv, HEAD_D, N_HEAD_KV, n_kv, 1, ggml_row_size(vv->type, HEAD_D), ggml_row_size(vv->type, gqa),
                                       ggml_row_size(vv->type, gqa * c.n_ctx), 0);
        const int64_t n_stream = k->ne[3];
        if (sel->type != GGML_TYPE_I32) {
            sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1] / n_stream, 1, n_stream);
        }
        ggml_tensor * q = ggml_view_4d(ctx0, q_cur, q_cur->ne[0], q_cur->ne[1], q_cur->ne[2] / n_stream, n_stream,
                                       q_cur->nb[1], q_cur->nb[2], q_cur->nb[2] * (q_cur->ne[2] / n_stream), 0);
        q = ggml_permute(ctx0, q, 0, 2, 1, 3);
        k = ggml_permute(ctx0, k, 0, 2, 1, 3);
        v = ggml_permute(ctx0, v, 0, 2, 1, 3);
        const float kq_scale = 1.0f / sqrtf((float) HEAD_D);
        ggml_tensor * cur;
        if (fg_is_qwen4_fast(m)) {
            ggml_tensor * inputs[] = {q, k, v, sel};
            cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, HEAD_D, m.shape.heads, s.nt, 1, inputs, 4,
                                 qwen4_attention, GGML_N_TASKS_MAX, c.qwen4_attn);
            cb(cur, "qwen4_attn", il);
        } else if (c.opts.fixed_attn) {
            const int64_t nb = (n_kv + FG_ATTN_BLOCK - 1) / FG_ATTN_BLOCK;
            ggml_tensor * pa[4] = {q, k, v, sel};
            if (c.opts.fixed_attn == 1 && fg_pf_attn_fused_ok(q, k, v, sel)) {
                cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, HEAD_D, m.shape.heads, s.nt, 1, pa, 4,
                                     fg_pf_attn_fused_op, GGML_N_TASKS_MAX, nullptr);
                ((float *) cur->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 1] = kq_scale;
                ((float *) cur->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 2] = 1.0f;
            } else {
                ggml_tensor * part = ggml_custom_4d(ctx0, GGML_TYPE_F32, 2 + HEAD_D, nb, m.shape.heads, s.nt, pa, 4,
                                                    attn_part_op, GGML_N_TASKS_MAX, nullptr);
                ((float *) part->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 1] = kq_scale;
                ((float *) part->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 2] = (float) c.opts.fixed_attn;
                ggml_tensor * ma[1] = {part};
                cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, HEAD_D, m.shape.heads, s.nt, 1, ma, 1,
                                     attn_merge_op, GGML_N_TASKS_MAX, nullptr);
            }
        } else {
            cur = ggml_flash_attn_ext(ctx0, q, k, v, sel, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_add_sinks(cur, nullptr);
            ggml_flash_attn_ext_set_n_kv_max(cur, (int32_t) n_sel);
            ggml_prec_set_acc(cur, GGML_PREC_F32);
        }
        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
        cb(cur, "kqv_out", il);
        return cur;
    }

    // Pure-CPU GDN core for one microbatch slice (conv_silu + l2_norm + gdn_x4 + norm_gated -> final_output).
    // Handles s.is_second cleanly so microbatch B reads the in-place state written by microbatch A even when fresh.
    ggml_tensor * build_gdn_cpu_slice(
        ggml_tensor * qkv_mixed, ggml_tensor * z, ggml_tensor * beta, ggml_tensor * gate,
        const MicroSlice & s, int il) {
        const Layer & L = m.layers[il];
        const int64_t n_seqs = 1, n_seq_tokens = s.nt;
        const int64_t head_k_dim = SSM_D, num_k_heads = SSM_KH, num_v_heads = m.shape.value_heads, head_v_dim = SSM_D;
        ggml_tensor * conv_states_all = c.r_l[il];
        ggml_tensor * ssm_states_all = c.s_l[il];
        ggml_tensor * conv_kernel = L.ssm_conv1d;
        const int64_t conv_kernel_size = conv_kernel->ne[0];
        const int64_t conv_channels = m.shape.conv_channels();
        ggml_tensor * state = nullptr;
        if (s.is_second) {
            ggml_tensor * states = ggml_reshape_2d(ctx0, ssm_states_all, (int32_t) m.shape.ssm_state(), ssm_states_all->ne[1]);
            state = ggml_view_2d(ctx0, states, (int32_t) m.shape.ssm_state(), 1, states->nb[1], 0);
        } else {
            state = build_rs(ssm_states_all, (int32_t) m.shape.ssm_state());
        }
        state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
        cb(state, "state_predelta", il);
        ggml_tensor * conv_qkv_mix = nullptr;
        bool fused_conv_l2 = false;
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && vmode != 1 && conv_kernel_size == 4 &&
            c.opts.rs_view && qkv_mixed->type == GGML_TYPE_F32 && conv_kernel->type == GGML_TYPE_F32) {
            ggml_tensor * ca[3] = {qkv_mixed, conv_states_all, conv_kernel};
            const uintptr_t is_fresh_flag = (!s.is_second && rs_z >= 0) ? 1u : 0u;
            if (!c.trace &&
                head_k_dim <= 256 && (head_k_dim & 7) == 0 && (conv_channels % head_k_dim) == 0) {
                conv_qkv_mix = ggml_custom_4d(ctx0, GGML_TYPE_F32, conv_channels, n_seq_tokens, n_seqs, 1,
                                              ca, 3, fg_ssm_conv_silu_l2_op, GGML_N_TASKS_MAX, (void *) is_fresh_flag);
                ((int32_t *) conv_qkv_mix->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] =
                    (int32_t) (2 * head_k_dim * num_k_heads);
                ((int32_t *) conv_qkv_mix->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 2] =
                    (int32_t) head_k_dim;
                cb(conv_qkv_mix, "conv_silu_l2_fused", il);
                fused_conv_l2 = true;
            } else {
                conv_qkv_mix = ggml_custom_4d(ctx0, GGML_TYPE_F32, conv_channels, n_seq_tokens, n_seqs, 1,
                                              ca, 3, fg_ssm_conv_silu_op, GGML_N_TASKS_MAX, (void *) is_fresh_flag);
                cb(conv_qkv_mix, "conv_silu_fused", il);
            }
        }
#endif
        if (!conv_qkv_mix) {
            ggml_tensor * conv_input = nullptr;
            if (s.is_second) {
                const int64_t state_cols = conv_kernel_size - 1;
                const int64_t row_total = conv_states_all->ne[0];
                ggml_tensor * rows = ggml_view_2d(ctx0, conv_states_all, row_total, 1, conv_states_all->nb[1], 0);
                ggml_tensor * cstate = ggml_reshape_3d(ctx0, rows, state_cols, conv_channels, n_seqs);
                conv_input = ggml_concat(ctx0, cstate, ggml_transpose(ctx0, qkv_mixed), 0);
                const int64_t s_idx = std::max<int64_t>(0, conv_input->ne[0] - state_cols);
                ggml_tensor * tail = ggml_view_3d(ctx0, conv_input, state_cols, conv_channels, n_seqs,
                                                  conv_input->nb[1], conv_input->nb[2],
                                                  ggml_row_size(conv_input->type, s_idx));
                ggml_tensor * dst_c = ggml_view_2d(ctx0, conv_states_all, row_total, n_seqs, conv_states_all->nb[1], 0);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst_c));
            } else {
                conv_input = build_conv_state_at(conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il);
            }
            ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
            conv_qkv_mix = ggml_silu(ctx0, conv_output_proper);
            cb(conv_qkv_mix, "conv_output_silu", il);
        }
        int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);
        ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                                            ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);
        ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                                            ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                                            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));
        ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                                            ggml_row_size(conv_qkv_mix->type, head_v_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                                            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));
        auto l2 = [&](ggml_tensor * x) {
#if defined(__ARM_NEON)
            if (fg_is_qwen4_fast(m) && x->type == GGML_TYPE_F32) {
                ggml_tensor * a[1] = {x};
                return ggml_custom_4d(ctx0, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                                      a, 1, fg_l2_norm_op, GGML_N_TASKS_MAX, nullptr);
            }
#endif
            const float n = (float) x->ne[0];
            return ggml_scale(ctx0, ggml_rms_norm(ctx0, x, EPS / n), 1.0f / sqrtf(n));
        };
        if (!fused_conv_l2) {
            q_conv = l2(q_conv);
            k_conv = l2(k_conv);
        }
        ggml_tensor * result = nullptr;
        bool use_two_bank = false;
#if defined(__ARM_NEON)
        if (head_v_dim == 128 && n_seqs == 1) {
            use_two_bank = true;
            ggml_tensor * ga[6] = {q_conv, k_conv, v_conv, gate, beta, state};
            const int64_t total_out = head_v_dim * num_v_heads * n_seq_tokens * n_seqs;
            fg_ctx::GdnOpUd * ud_p = s.is_second ? &c.gdn_ud_b[il] : &c.gdn_ud[il];
            *ud_p = {&c, il, 0, (uint8_t) (s.is_second ? 1 : 0)};
            result = ggml_custom_4d(ctx0, GGML_TYPE_F32, total_out, 1, 1, 1, ga, 6, fg_gdn_x4_op,
                                    GGML_N_TASKS_MAX, (void *) ud_p);
            cb(result, "gdn_x4", il);
        }
#endif
        if (!result) {
            result = ggml_gated_delta_net(ctx0, q_conv, k_conv, v_conv, gate, beta, state, 1);
        }
        const int64_t S_v = SSM_D, H_v = m.shape.value_heads;
        ggml_tensor * output = ggml_view_4d(ctx0, result, S_v, H_v, n_seq_tokens, n_seqs, ggml_row_size(result->type, S_v),
                                            ggml_row_size(result->type, S_v * H_v), ggml_row_size(result->type, S_v * H_v * n_seq_tokens), 0);
        if (!use_two_bank) {
            ggml_tensor * new_state = ggml_view_4d(ctx0, result, S_v, S_v, H_v, n_seqs, ggml_row_size(result->type, S_v),
                                                   ggml_row_size(result->type, S_v * S_v), ggml_row_size(result->type, S_v * S_v * H_v),
                                                   ggml_row_size(result->type, S_v * H_v * n_seq_tokens * n_seqs));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, ggml_view_2d(ctx0, ssm_states_all, m.shape.ssm_state(), n_seqs, ssm_states_all->nb[1], 0)));
        }
        ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs, ggml_row_size(z->type, head_v_dim), z->nb[1],
                                          z->nb[1] * n_seq_tokens, 0);
        ggml_tensor * attn_out_norm = nullptr;
#if defined(__ARM_NEON)
        if (fg_is_qwen4_fast(m) && output->type == GGML_TYPE_F32 &&
            L.ssm_norm && L.ssm_norm->type == GGML_TYPE_F32 && z_2d->type == GGML_TYPE_F32) {
            ggml_tensor * na[3] = {output, L.ssm_norm, z_2d};
            attn_out_norm = ggml_custom_4d(ctx0, GGML_TYPE_F32, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                                           na, 3, fg_norm_gated_op, GGML_N_TASKS_MAX, nullptr);
            cb(attn_out_norm, "norm_gated", il);
        }
#endif
        if (!attn_out_norm) {
            ggml_tensor * normalized = build_norm(output, L.ssm_norm, il);
            ggml_tensor * gated = ggml_sigmoid(ctx0, z_2d);
            attn_out_norm = ggml_mul(ctx0, normalized, gated);
        }
        ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
        cb(final_output, "final_output", il);
        return final_output;
    }

    // Single-slice Attention (used for Prologue Layer 2 A, and Layer last B when vmode == 0).
    // When `out_cur_opt != nullptr`, skips final `hc_combine` and returns raw (cur, inject) for last-token crop.
    ggml_tensor * build_single_slice_attn(
        ggml_tensor * res, const MicroSlice & s, int il,
        ggml_tensor ** out_cur_opt = nullptr, ggml_tensor ** out_inj_opt = nullptr,
        PreHcNorm * next_hc_out = nullptr, ggml_tensor * next_w_norm = nullptr,
        ggml_tensor * next_w_inject = nullptr, int next_il = -1) {
        const Layer & L = m.layers[il];
        const int64_t hc_dim = HC * m.shape.embedding;
        ggml_tensor * xn = nullptr;
        ggml_tensor * inject = nullptr;
        ggml_tensor * attn_in = nullptr;
        const bool fused_inj = try_build_hc_norm_inject(
            res, L.hc_attn_norm, L.hc_attn_inject, s.nt, il, "hc_norm", "hc_inject", xn, inject);
        if (!fused_inj) {
            xn = ggml_reshape_2d(ctx0, build_norm(res, L.hc_attn_norm, -1), hc_dim, s.nt);
            cb(xn, "hc_norm", il);
        }
        if (can_npu_hc_chain(L.hc_attn_down, L.hc_attn_up, xn)) {
            if (!fused_inj) {
                NpuAsyncOp ch_op = launch_hc_chain_full(L.hc_attn_down, L.hc_attn_up, xn, "npu_hc_chain_launch", il);
                inject = ggml_scale(ctx0, mm(L.hc_attn_inject, xn), 1.0f / (float) HC);
                cb(inject, "hc_inject", il);
                ggml_build_forward_expand(gf, inject);
                attn_in = wait_hc_chain_full(ch_op, xn, "hc_chain_mixed", il);
            } else {
                ggml_tensor * ca[3] = {L.hc_attn_down, L.hc_attn_up, xn};
                attn_in = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, s.nt, 1, 1,
                                         ca, 3, npu_hc_chain_mix_op, GGML_N_TASKS_MAX, &c);
                cb(attn_in, "hc_chain_mixed", il);
                ggml_build_forward_expand(gf, attn_in);
            }
        } else {
            ggml_tensor * lo_raw = nullptr;
            if (fused_inj) {
                lo_raw = mm(L.hc_attn_down, xn);
            } else {
                NpuAsyncOp dn_op = launch_mm_full(L.hc_attn_down, xn, "npu_hc_down_launch", il);
                inject = ggml_scale(ctx0, mm(L.hc_attn_inject, xn), 1.0f / (float) HC);
                cb(inject, "hc_inject", il);
                ggml_build_forward_expand(gf, inject);
                lo_raw = wait_mm_full(dn_op, "npu_hc_down_wait", il);
            }
            ggml_tensor * lo = build_scale_silu(lo_raw, il);
            NpuAsyncOp up_op = launch_hc_up_full(L.hc_attn_up, lo, "npu_hc_up_launch", il);
            attn_in = wait_hc_up_full(up_op, xn, "hc_up_mixed", il);
            ggml_build_forward_expand(gf, attn_in);
        }

        ggml_tensor * attn_out = nullptr;
        if (is_recr(il)) {
            const int64_t num_v_heads = m.shape.value_heads;
            NpuAsyncOp qg_op = launch_qkv_gate_full(L, attn_in, il);
            ggml_tensor * beta = nullptr, * gate = nullptr;
            if (try_build_ssm_beta_alpha(L, attn_in, s.nt, il, beta, gate)) {
                ggml_build_forward_expand(gf, beta);
                ggml_build_forward_expand(gf, gate);
            } else {
                beta = build_sigmoid(ggml_reshape_4d(ctx0, mm(L.ssm_beta, attn_in), 1, num_v_heads, s.nt, 1));
                ggml_build_forward_expand(gf, beta);
                ggml_tensor * alpha = ggml_reshape_3d(ctx0, mm(L.ssm_alpha, attn_in), num_v_heads, s.nt, 1);
                if (fg_is_qwen4_fast(m) && alpha->type == GGML_TYPE_F32 &&
                    L.ssm_dt->type == GGML_TYPE_F32 && L.ssm_a->type == GGML_TYPE_F32) {
                    ggml_tensor * ag[3] = {alpha, L.ssm_dt, L.ssm_a};
                    gate = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, num_v_heads, s.nt, 1, ag, 3,
                                          fg_gdn_alpha_gate_op, GGML_N_TASKS_MAX, nullptr);
                } else {
                    gate = ggml_reshape_4d(ctx0, ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, alpha, L.ssm_dt)), L.ssm_a),
                                           1, num_v_heads, s.nt, 1);
                }
                ggml_build_forward_expand(gf, gate);
            }
            auto [qkv_mixed, z] = wait_qkv_gate_full(qg_op, s.nt, il);
            ggml_tensor * final_out = build_gdn_cpu_slice(qkv_mixed, z, beta, gate, s, il);
            attn_out = mm(L.ssm_out, final_out);
            cb(attn_out, "linear_attn_out", il);
        } else {
            int sections[4] = {11, 11, 10, 0};
            ggml_tensor * k_raw_pre = nullptr, * v_raw_pre = nullptr, * iq_3d_pre = nullptr, * ik_2d_pre = nullptr;
            if (can_npu_attn_kv_idx(L, attn_in)) {
                NpuKvIdxOp kvi_op = launch_attn_kv_idx_full(L, attn_in, il);
                QsaKvIdxOut kvi = wait_attn_kv_idx_full(kvi_op, s.nt, il);
                k_raw_pre = kvi.k_cur_3d;
                v_raw_pre = kvi.v_cur_3d;
                iq_3d_pre = kvi.iq_3d;
                ik_2d_pre = kvi.ik_2d;
            }
            NpuAsyncOp wq_op = launch_mm_full(L.wq, attn_in, "npu_wq_launch", il);
            ggml_tensor * sel = build_qsa_sel_slice(attn_in, s, il, ik_2d_pre, iq_3d_pre);
            ggml_build_forward_expand(gf, sel);
            ggml_tensor * Kcur = k_raw_pre ? k_raw_pre : ggml_reshape_3d(ctx0, mm(L.wk, attn_in), HEAD_D, N_HEAD_KV, s.nt);
            Kcur = build_norm(Kcur, L.attn_k_norm, il);
            Kcur = ggml_rope_multi(ctx0, Kcur, s.inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context,
                                   FREQ_BASE, FREQ_SCALE, EXT_FACTOR, ATTN_FACTOR, BETA_FAST, BETA_SLOW);
            ggml_tensor * kc = ggml_view_2d(ctx0, Kcur, HEAD_D * N_HEAD_KV, s.nt, Kcur->nb[2], 0);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.k_l[il], kc, s.k_idxs));
            ggml_tensor * Vcur = v_raw_pre ? v_raw_pre : ggml_reshape_3d(ctx0, mm(L.wv, attn_in), HEAD_D, N_HEAD_KV, s.nt);
            ggml_tensor * vc = ggml_view_2d(ctx0, Vcur, HEAD_D * N_HEAD_KV, s.nt, Vcur->nb[2], 0);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.v_l[il], vc, s.v_idxs));
            ggml_tensor * Qfull = wait_mm_full(wq_op, "Qcur_full", il);
            ggml_tensor * Qcur = ggml_view_3d(ctx0, Qfull, HEAD_D, m.shape.heads, s.nt,
                                              ggml_element_size(Qfull) * HEAD_D * 2,
                                              ggml_element_size(Qfull) * HEAD_D * 2 * m.shape.heads, 0);
            Qcur = build_norm(Qcur, L.attn_q_norm, il);
            Qcur = ggml_rope_multi(ctx0, Qcur, s.inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context,
                                   FREQ_BASE, FREQ_SCALE, EXT_FACTOR, ATTN_FACTOR, BETA_FAST, BETA_SLOW);
            ggml_tensor * gate = ggml_view_3d(ctx0, Qfull, HEAD_D, m.shape.heads, s.nt,
                                              ggml_element_size(Qfull) * HEAD_D * 2,
                                              ggml_element_size(Qfull) * HEAD_D * 2 * m.shape.heads,
                                              ggml_element_size(Qfull) * HEAD_D);
#if !defined(__ARM_NEON)
            gate = ggml_cont_2d(ctx0, gate, HEAD_D * m.shape.heads, s.nt);
#else
            if (!fg_is_qwen4_fast(m) || c.trace) gate = ggml_cont_2d(ctx0, gate, HEAD_D * m.shape.heads, s.nt);
#endif
            ggml_tensor * kqv = build_attn_qsa_slice(Qcur, sel, s, il);
            ggml_tensor * gated = nullptr;
            if (gate->ne[0] == HEAD_D && gate->ne[1] == m.shape.heads && gate->ne[2] == s.nt) {
                gated = ggml_reshape_2d(ctx0, build_mul_sigmoid(ggml_reshape_3d(ctx0, kqv, HEAD_D, m.shape.heads, s.nt), gate),
                                        HEAD_D * m.shape.heads, s.nt);
            } else {
                gated = build_mul_sigmoid(kqv, gate);
            }
            attn_out = mm(L.wo, gated);
            cb(attn_out, "attn_output", il);
        }
        if (out_cur_opt && out_inj_opt) {
            *out_cur_opt = attn_out;
            *out_inj_opt = inject;
            ggml_build_forward_expand(gf, attn_out);
            return res;
        }
        ggml_tensor * out = nullptr;
        const bool next_direct_ok = next_hc_out && next_il >= 0 && next_il < m.shape.layers &&
                                    can_npu_hc_chain_weights(m.layers[next_il].hc_ffn_down, m.layers[next_il].hc_ffn_up, s.nt) &&
                                    can_npu_hc_chain_weights(m.layers[next_il].hc_attn_down, m.layers[next_il].hc_attn_up, n_b);
        if (next_hc_out && next_w_norm && next_w_inject &&
            try_build_hc_combine_norm_inject(res, attn_out, inject, next_w_norm, next_w_inject,
                                             s.nt, il, next_il, out, next_hc_out->xn, next_hc_out->inject,
                                             next_direct_ok)) {
            next_hc_out->active = true;
            ggml_build_forward_expand(gf, out);
            ggml_build_forward_expand(gf, next_hc_out->xn);
            ggml_build_forward_expand(gf, next_hc_out->inject);
            return out;
        }
        if (next_hc_out) next_hc_out->active = false;
        out = build_hc_combine(res, attn_out, inject, il);
        ggml_build_forward_expand(gf, out);
        return out;
    }

    // Single-slice FFN (used for Epilogue Layer last B when vmode == 2).
    ggml_tensor * build_single_slice_ffn(ggml_tensor * res, const MicroSlice & s, int il, PreHcNorm * pre_hc = nullptr) {
        const Layer & L = m.layers[il];
        const int64_t hc_dim = HC * m.shape.embedding;
        ggml_tensor * xn = nullptr;
        ggml_tensor * inject = nullptr;
        ggml_tensor * ffn_in = nullptr;
        bool fused_inj = false;
        if (pre_hc && pre_hc->active) {
            xn = pre_hc->xn;
            inject = pre_hc->inject;
            pre_hc->active = false;
            fused_inj = true;
        } else {
            fused_inj = try_build_hc_norm_inject(
                res, L.hc_ffn_norm, L.hc_ffn_inject, s.nt, il, "hc_norm", "hc_inject", xn, inject);
            if (!fused_inj) {
                xn = ggml_reshape_2d(ctx0, build_norm(res, L.hc_ffn_norm, -1), hc_dim, s.nt);
            }
        }
        if (can_npu_hc_chain(L.hc_ffn_down, L.hc_ffn_up, xn)) {
            if (!fused_inj) {
                NpuAsyncOp ch_op = launch_hc_chain_full(L.hc_ffn_down, L.hc_ffn_up, xn, "npu_hc_chain_launch", il);
                inject = ggml_scale(ctx0, mm(L.hc_ffn_inject, xn), 1.0f / (float) HC);
                ggml_build_forward_expand(gf, inject);
                ffn_in = wait_hc_chain_full(ch_op, xn, "hc_chain_mixed", il);
            } else {
                ggml_tensor * ca[3] = {L.hc_ffn_down, L.hc_ffn_up, xn};
                ffn_in = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, s.nt, 1, 1,
                                        ca, 3, npu_hc_chain_mix_op, GGML_N_TASKS_MAX, &c);
                cb(ffn_in, "hc_chain_mixed", il);
                ggml_build_forward_expand(gf, ffn_in);
            }
        } else {
            ggml_tensor * lo_raw = nullptr;
            if (fused_inj) {
                lo_raw = mm(L.hc_ffn_down, xn);
            } else {
                NpuAsyncOp dn_op = launch_mm_full(L.hc_ffn_down, xn, "npu_hc_down_launch", il);
                inject = ggml_scale(ctx0, mm(L.hc_ffn_inject, xn), 1.0f / (float) HC);
                ggml_build_forward_expand(gf, inject);
                lo_raw = wait_mm_full(dn_op, "npu_hc_down_wait", il);
            }
            ggml_tensor * lo = build_scale_silu(lo_raw, il);
            NpuAsyncOp up_op = launch_hc_up_full(L.hc_ffn_up, lo, "npu_hc_up_launch", il);
            ffn_in = wait_hc_up_full(up_op, xn, "hc_up_mixed", il);
        }
        NpuAsyncOp sh_op = launch_shexp_gu_full(L, ffn_in, il);
        auto [sel, weights] = build_router_slice(ffn_in, s.nt, il);
        ggml_tensor * cur3 = ggml_reshape_3d(ctx0, ffn_in, m.shape.embedding, 1, s.nt);
        ggml_tensor * experts = build_moe_sync_slice(cur3, sel, s.nt, il);
        ggml_tensor * moe_out = build_moe_combine_slice(experts, weights, s.nt, il);
        ggml_build_forward_expand(gf, moe_out);
        ggml_tensor * shexp_act = wait_shexp_gu_full(sh_op, s.nt, il);
        NpuAsyncOp sdn_op = launch_mm_full(L.ffn_down_shexp, shexp_act, "npu_shexp_dn_launch", il);
        ggml_tensor * sh_gate = build_sigmoid(mm(L.ffn_gate_inp_shexp, ffn_in));
        ggml_build_forward_expand(gf, sh_gate);
        ggml_tensor * shexp_dn = wait_mm_full(sdn_op, "ffn_shexp", il);
        ggml_tensor * out = build_hc_combine_ffn(res, moe_out, shexp_dn, sh_gate, inject, il);
        ggml_build_forward_expand(gf, out);
        return out;
    }

    // Core DeepSeek-style DualPipe staggered half-step:
    //   M_ffn  runs FFN       of layer `il_ffn`  on `s_ffn`  (res_ffn)
    //   M_attn runs Attention of layer `il_attn` on `s_attn` (res_attn)
    // Every HMX dense + MoE op of one microbatch overlaps with pure-CPU ops of the OTHER microbatch!
    void build_dual_halfstep(
        ggml_tensor *& res_ffn, int il_ffn, const MicroSlice & s_ffn,
        ggml_tensor *& res_attn, int il_attn, const MicroSlice & s_attn,
        PreHcNorm * pre_hc_ffn = nullptr,
        PendingFfnPost * pend_ffn_attn = nullptr,
        PreHcNorm * next_attn_hc_out = nullptr,
        ggml_tensor * next_attn_w_norm = nullptr,
        ggml_tensor * next_attn_w_inject = nullptr,
        int next_attn_il = -1,
        PendingFfnPost * defer_ffn_post_out = nullptr) {
        const Layer & Lf = m.layers[il_ffn];
        const Layer & La = m.layers[il_attn];
        const int64_t hc_dim = HC * m.shape.embedding;

        // ---- Phase 1a: Interleaved HC-mix (FFN & Attn) + Router(FFN) ----
        ggml_tensor * xn_ffn = nullptr;
        ggml_tensor * inj_ffn = nullptr;
        bool fused_ffn_inj = false;
        if (pre_hc_ffn && pre_hc_ffn->active) {
            xn_ffn = pre_hc_ffn->xn;
            inj_ffn = pre_hc_ffn->inject;
            pre_hc_ffn->active = false;
            fused_ffn_inj = true;
        } else {
            fused_ffn_inj = try_build_hc_norm_inject(
                res_ffn, Lf.hc_ffn_norm, Lf.hc_ffn_inject, s_ffn.nt, il_ffn, "hc_norm_ffn", "hc_inject_ffn", xn_ffn, inj_ffn);
            if (!fused_ffn_inj) {
                xn_ffn = ggml_reshape_2d(ctx0, build_norm(res_ffn, Lf.hc_ffn_norm, -1), hc_dim, s_ffn.nt);
                cb(xn_ffn, "hc_norm_ffn", il_ffn);
            }
        }

        ggml_tensor * inj_attn = nullptr;
        ggml_tensor * ffn_in = nullptr, * attn_in = nullptr;
        ggml_tensor * sel_ffn = nullptr, * w_ffn = nullptr;

        auto prepare_attn_norm_inject = [&](ggml_tensor *& xn_attn, bool & fused_attn_inj, bool allow_direct) {
            if (pend_ffn_attn && pend_ffn_attn->active) {
                if (try_build_hc_combine_ffn_norm_inject(
                        pend_ffn_attn->res, pend_ffn_attn->moe_out, pend_ffn_attn->shexp_dn,
                        pend_ffn_attn->sh_gate, pend_ffn_attn->inject,
                        La.hc_attn_norm, La.hc_attn_inject, s_attn.nt, pend_ffn_attn->il, il_attn,
                        res_attn, xn_attn, inj_attn, allow_direct)) {
                    fused_attn_inj = true;
                    ggml_build_forward_expand(gf, res_attn);
                    ggml_build_forward_expand(gf, xn_attn);
                    ggml_build_forward_expand(gf, inj_attn);
                } else {
                    res_attn = build_hc_combine_ffn(
                        pend_ffn_attn->res, pend_ffn_attn->moe_out, pend_ffn_attn->shexp_dn,
                        pend_ffn_attn->sh_gate, pend_ffn_attn->inject, pend_ffn_attn->il);
                    cb(res_attn, "l_last", pend_ffn_attn->il);
                    ggml_build_forward_expand(gf, res_attn);
                    fused_attn_inj = try_build_hc_norm_inject(
                        res_attn, La.hc_attn_norm, La.hc_attn_inject, s_attn.nt, il_attn,
                        "hc_norm_attn", "hc_inject_attn", xn_attn, inj_attn);
                    if (!fused_attn_inj) {
                        xn_attn = ggml_reshape_2d(ctx0, build_norm(res_attn, La.hc_attn_norm, -1), hc_dim, s_attn.nt);
                        cb(xn_attn, "hc_norm_attn", il_attn);
                    }
                }
                pend_ffn_attn->active = false;
            } else {
                fused_attn_inj = try_build_hc_norm_inject(
                    res_attn, La.hc_attn_norm, La.hc_attn_inject, s_attn.nt, il_attn,
                    "hc_norm_attn", "hc_inject_attn", xn_attn, inj_attn);
                if (!fused_attn_inj) {
                    xn_attn = ggml_reshape_2d(ctx0, build_norm(res_attn, La.hc_attn_norm, -1), hc_dim, s_attn.nt);
                    cb(xn_attn, "hc_norm_attn", il_attn);
                }
            }
        };

        if (can_npu_hc_chain(Lf.hc_ffn_down, Lf.hc_ffn_up, xn_ffn) &&
            can_npu_hc_chain_weights(La.hc_attn_down, La.hc_attn_up, s_attn.nt)) {
            // HMX #1: hc_ffn_chain(M_ffn) || CPU: [hc_ffn_inject] + fused (prev_ffn_post + hc_attn_norm_inject)(M_attn)
            // When Direct-to-NpuAct is active, prepare_attn_norm_inject writes FP16 HMX tiles directly
            // into act[next_buf] (while HMX #1 reads act[cur_buf]), skipping pack_slice on HMX #2!
            NpuAsyncOp hch_ffn_op = launch_hc_chain_full(Lf.hc_ffn_down, Lf.hc_ffn_up, xn_ffn, "npu_hc_ffn_chain_launch", il_ffn);
            if (!fused_ffn_inj) {
                inj_ffn = ggml_scale(ctx0, mm(Lf.hc_ffn_inject, xn_ffn), 1.0f / (float) HC);
                ggml_build_forward_expand(gf, inj_ffn);
            }
            ggml_tensor * xn_attn = nullptr;
            bool fused_attn_inj = false;
            prepare_attn_norm_inject(xn_attn, fused_attn_inj, /*allow_direct=*/true);
            ggml_build_forward_expand(gf, xn_attn);
            if (!fused_attn_inj) {
                inj_attn = ggml_scale(ctx0, mm(La.hc_attn_inject, xn_attn), 1.0f / (float) HC);
                ggml_build_forward_expand(gf, inj_attn);
            }
            ffn_in = wait_hc_chain_full(hch_ffn_op, xn_ffn, "hc_ffn_mixed", il_ffn);

            // HMX #2: hc_attn_chain(M_attn) || CPU: router(M_ffn)
            NpuAsyncOp hch_attn_op = launch_hc_chain_full(La.hc_attn_down, La.hc_attn_up, xn_attn, "npu_hc_attn_chain_launch", il_attn);
            auto [s_r, w_r] = build_router_slice(ffn_in, s_ffn.nt, il_ffn);
            sel_ffn = s_r;
            w_ffn = w_r;
            ggml_build_forward_expand(gf, sel_ffn);
            ggml_build_forward_expand(gf, w_ffn);
            attn_in = wait_hc_chain_full(hch_attn_op, xn_attn, "hc_attn_mixed", il_attn);
        } else {
            // Legacy 2-op HC path (backward-compatible with pre-HC_CHAIN skels):
            NpuAsyncOp hdn_ffn_op = launch_mm_full(Lf.hc_ffn_down, xn_ffn, "npu_hc_ffn_dn_launch", il_ffn);
            if (!fused_ffn_inj) {
                inj_ffn = ggml_scale(ctx0, mm(Lf.hc_ffn_inject, xn_ffn), 1.0f / (float) HC);
                ggml_build_forward_expand(gf, inj_ffn);
            }
            ggml_tensor * xn_attn = nullptr;
            bool fused_attn_inj = false;
            prepare_attn_norm_inject(xn_attn, fused_attn_inj, /*allow_direct=*/false);
            ggml_build_forward_expand(gf, xn_attn);
            ggml_tensor * lo_ffn_raw = wait_mm_full(hdn_ffn_op, "npu_hc_ffn_dn_wait", il_ffn);

            NpuAsyncOp hdn_attn_op = launch_mm_full(La.hc_attn_down, xn_attn, "npu_hc_attn_dn_launch", il_attn);
            ggml_tensor * lo_ffn = build_scale_silu(lo_ffn_raw, il_ffn);
            ggml_build_forward_expand(gf, lo_ffn);
            if (!fused_attn_inj) {
                inj_attn = ggml_scale(ctx0, mm(La.hc_attn_inject, xn_attn), 1.0f / (float) HC);
                ggml_build_forward_expand(gf, inj_attn);
            }
            ggml_tensor * lo_attn_raw = wait_mm_full(hdn_attn_op, "npu_hc_attn_dn_wait", il_attn);

            NpuAsyncOp hup_ffn_op = launch_hc_up_full(Lf.hc_ffn_up, lo_ffn, "npu_hc_ffn_up_launch", il_ffn);
            ggml_tensor * lo_attn = build_scale_silu(lo_attn_raw, il_attn);
            ggml_build_forward_expand(gf, lo_attn);
            ffn_in = wait_hc_up_full(hup_ffn_op, xn_ffn, "hc_ffn_mixed", il_ffn);

            NpuAsyncOp hup_attn_op = launch_hc_up_full(La.hc_attn_up, lo_attn, "npu_hc_attn_up_launch", il_attn);
            auto [s_r, w_r] = build_router_slice(ffn_in, s_ffn.nt, il_ffn);
            sel_ffn = s_r;
            w_ffn = w_r;
            ggml_build_forward_expand(gf, sel_ffn);
            ggml_build_forward_expand(gf, w_ffn);
            attn_in = wait_hc_up_full(hup_attn_op, xn_attn, "hc_attn_mixed", il_attn);
        }
        if (c.dflash_taps.tap_mode == 1) {
            const int tap_slot_attn = c.dflash_taps.slot_for_layer(il_attn);
            if (tap_slot_attn >= 0) {
                ggml_tensor * ta[1] = {attn_in};
                ggml_tensor * tn = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, ta, 1, fg_dflash_tap_vec_op,
                                                  GGML_N_TASKS_MAX, c.alloc_tap_ud(tap_slot_attn, s_attn.tok_off));
                ggml_build_forward_expand(gf, tn);
            }
        }

        // ---- Phase 1b: Schedule Inversion — HMX qkv_gate / (kv_idx + wq) || CPU beta_alpha + sh_gate + MoE PREP_STEAL ----
        ggml_tensor * cur3_ffn = ggml_reshape_3d(ctx0, ffn_in, m.shape.embedding, 1, s_ffn.nt);
        const bool use_async_moe = c.expert_fn && c.expert_async &&
                                   ((c.opts.batch_min_tokens > 0 && s_ffn.nt >= c.opts.batch_min_tokens) ||
                                    s_ffn.nt > c.per_tok_cap);
        const bool sched_inv = use_async_moe && fg_prefill_sched_inv_enabled();
        ggml_tensor * experts = nullptr;
        auto emit_prep_steal = [&]() {
            c.calls[il_ffn] = {&c, il_ffn};
            ggml_tensor * pa[2] = {cur3_ffn, sel_ffn};
            experts = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, m.shape.active, s_ffn.nt, 1,
                                     pa, 2, expert_trampoline<FG_EXP_BATCH_PREP_STEAL>, GGML_N_TASKS_MAX, &c.calls[il_ffn]);
            cb(experts, "ffn_moe_prep_steal", il_ffn);
            ggml_build_forward_expand(gf, experts);
        };

        ggml_tensor * sh_gate_ffn = nullptr;
        ggml_tensor * gdn_qkv = nullptr, * gdn_z = nullptr, * gdn_beta = nullptr, * gdn_gate = nullptr;
        ggml_tensor * qsa_sel = nullptr, * qsa_Qfull = nullptr;
        if (is_recr(il_attn)) {
            const int64_t num_v_heads = m.shape.value_heads;
            NpuAsyncOp qg_op = launch_qkv_gate_full(La, attn_in, il_attn);
            if (try_build_ssm_beta_alpha(La, attn_in, s_attn.nt, il_attn, gdn_beta, gdn_gate)) {
                ggml_build_forward_expand(gf, gdn_beta);
                ggml_build_forward_expand(gf, gdn_gate);
            } else {
                gdn_beta = build_sigmoid(ggml_reshape_4d(ctx0, mm(La.ssm_beta, attn_in), 1, num_v_heads, s_attn.nt, 1));
                ggml_build_forward_expand(gf, gdn_beta);
                ggml_tensor * alpha = ggml_reshape_3d(ctx0, mm(La.ssm_alpha, attn_in), num_v_heads, s_attn.nt, 1);
                if (fg_is_qwen4_fast(m) && alpha->type == GGML_TYPE_F32 &&
                    La.ssm_dt->type == GGML_TYPE_F32 && La.ssm_a->type == GGML_TYPE_F32) {
                    ggml_tensor * ag[3] = {alpha, La.ssm_dt, La.ssm_a};
                    gdn_gate = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, num_v_heads, s_attn.nt, 1, ag, 3,
                                              fg_gdn_alpha_gate_op, GGML_N_TASKS_MAX, nullptr);
                } else {
                    gdn_gate = ggml_reshape_4d(ctx0, ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, alpha, La.ssm_dt)), La.ssm_a),
                                               1, num_v_heads, s_attn.nt, 1);
                }
                ggml_build_forward_expand(gf, gdn_gate);
            }
            sh_gate_ffn = build_sigmoid(mm(Lf.ffn_gate_inp_shexp, ffn_in));
            ggml_build_forward_expand(gf, sh_gate_ffn);
            if (sched_inv) emit_prep_steal();
            auto [qm, zv] = wait_qkv_gate_full(qg_op, s_attn.nt, il_attn);
            gdn_qkv = qm;
            gdn_z = zv;
        } else {
            int sections[4] = {11, 11, 10, 0};
            if (can_npu_attn_kv_idx(La, attn_in)) {
                // HMX: fused attn_kv_index_qk [2048 -> 1664] || CPU: sh_gate(M_ffn) + MoE PREP_STEAL
                NpuKvIdxOp kvi_op = launch_attn_kv_idx_full(La, attn_in, il_attn);
                sh_gate_ffn = build_sigmoid(mm(Lf.ffn_gate_inp_shexp, ffn_in));
                ggml_build_forward_expand(gf, sh_gate_ffn);
                if (sched_inv) emit_prep_steal();
                QsaKvIdxOut kvi = wait_attn_kv_idx_full(kvi_op, s_attn.nt, il_attn);

                // HMX: wq [2048 -> 8192] || CPU: qsa_sel (pool+RoPE+top-k) + K norm/RoPE/KV-write + V write
                NpuAsyncOp wq_op = launch_mm_full(La.wq, attn_in, "npu_wq_launch", il_attn);
                qsa_sel = build_qsa_sel_slice(attn_in, s_attn, il_attn, kvi.ik_2d, kvi.iq_3d);
                ggml_build_forward_expand(gf, qsa_sel);
                ggml_tensor * Kcur = build_norm(kvi.k_cur_3d, La.attn_k_norm, il_attn);
                Kcur = ggml_rope_multi(ctx0, Kcur, s_attn.inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context,
                                       FREQ_BASE, FREQ_SCALE, EXT_FACTOR, ATTN_FACTOR, BETA_FAST, BETA_SLOW);
                ggml_tensor * kc = ggml_view_2d(ctx0, Kcur, HEAD_D * N_HEAD_KV, s_attn.nt, Kcur->nb[2], 0);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.k_l[il_attn], kc, s_attn.k_idxs));
                ggml_tensor * vc = ggml_view_2d(ctx0, kvi.v_cur_3d, HEAD_D * N_HEAD_KV, s_attn.nt, kvi.v_cur_3d->nb[2], 0);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.v_l[il_attn], vc, s_attn.v_idxs));
                qsa_Qfull = wait_mm_full(wq_op, "Qcur_full", il_attn);
            } else {
                NpuAsyncOp wq_op = launch_mm_full(La.wq, attn_in, "npu_wq_launch", il_attn);
                qsa_sel = build_qsa_sel_slice(attn_in, s_attn, il_attn);
                ggml_build_forward_expand(gf, qsa_sel);
                ggml_tensor * Kcur = ggml_reshape_3d(ctx0, mm(La.wk, attn_in), HEAD_D, N_HEAD_KV, s_attn.nt);
                Kcur = build_norm(Kcur, La.attn_k_norm, il_attn);
                Kcur = ggml_rope_multi(ctx0, Kcur, s_attn.inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context,
                                       FREQ_BASE, FREQ_SCALE, EXT_FACTOR, ATTN_FACTOR, BETA_FAST, BETA_SLOW);
                ggml_tensor * kc = ggml_view_2d(ctx0, Kcur, HEAD_D * N_HEAD_KV, s_attn.nt, Kcur->nb[2], 0);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.k_l[il_attn], kc, s_attn.k_idxs));
                ggml_tensor * Vcur = ggml_reshape_3d(ctx0, mm(La.wv, attn_in), HEAD_D, N_HEAD_KV, s_attn.nt);
                ggml_tensor * vc = ggml_view_2d(ctx0, Vcur, HEAD_D * N_HEAD_KV, s_attn.nt, Vcur->nb[2], 0);
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, c.v_l[il_attn], vc, s_attn.v_idxs));
                sh_gate_ffn = build_sigmoid(mm(Lf.ffn_gate_inp_shexp, ffn_in));
                ggml_build_forward_expand(gf, sh_gate_ffn);
                if (sched_inv) emit_prep_steal();
                qsa_Qfull = wait_mm_full(wq_op, "Qcur_full", il_attn);
            }
        }

        // ---- Phase 2: MASSIVE OVERLAP — HMX shexp_chain/shexp_gate_up + OXN_OP_MOE_FFN(M_ffn) || CPU GDN / Adreno QSA(M_attn) ----
        NpuShexpChainOp shexp_chain_op = launch_shexp_chain_full(Lf, ffn_in, il_ffn);
        NpuAsyncOp shexp_gu_op = shexp_chain_op.launched ? NpuAsyncOp{} : launch_shexp_gu_full(Lf, ffn_in, il_ffn);
        ggml_tensor * moe_tok = nullptr;
        if (sched_inv) {
            ggml_tensor * la[3] = {cur3_ffn, sel_ffn, experts};
            moe_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 3,
                                     expert_trampoline<FG_EXP_BATCH_LAUNCH>, GGML_N_TASKS_MAX, &c.calls[il_ffn]);
            cb(moe_tok, "ffn_moe_launch", il_ffn);
            ggml_build_forward_expand(gf, moe_tok);
        } else if (use_async_moe) {
            c.calls[il_ffn] = {&c, il_ffn};
            ggml_tensor * la[2] = {cur3_ffn, sel_ffn};
            moe_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 2,
                                     expert_trampoline<FG_EXP_BATCH_LAUNCH>, GGML_N_TASKS_MAX, &c.calls[il_ffn]);
            cb(moe_tok, "ffn_moe_launch", il_ffn);
            ggml_build_forward_expand(gf, moe_tok);
        }

        ggml_tensor * shexp_dn = nullptr;
        ggml_tensor * shexp_gu_comb = nullptr;
        ggml_tensor * shexp_act = nullptr;
        ggml_tensor * hmx_tok = nullptr;
        ggml_tensor * tail_tok = nullptr;
        ggml_tensor * moe_out = nullptr;
        bool moe_pulled_up = false;

        auto finish_shexp_and_hmx_moe = [&]() {
            if (shexp_chain_op.launched) {
                shexp_dn = wait_shexp_chain_full(shexp_chain_op, s_ffn.nt, il_ffn);
            } else if (shexp_gu_op.launched) {
                const int64_t o_tot = shexp_gu_op.w->ne[1] + shexp_gu_op.w2->ne[1];
                ggml_tensor * wa[4] = {shexp_gu_op.w, shexp_gu_op.w2, shexp_gu_op.x, shexp_gu_op.tok};
                shexp_gu_comb = ggml_custom_4d(ctx0, GGML_TYPE_F32, o_tot, s_ffn.nt, 1, 1, wa, 4,
                                               npu_shexp_gate_up_wait_op, GGML_N_TASKS_MAX, &c);
                cb(shexp_gu_comb, "npu_shexp_gate_up", il_ffn);
                ggml_build_forward_expand(gf, shexp_gu_comb);
            }
            if (sched_inv) {
                ggml_tensor * ha[4] = {cur3_ffn, sel_ffn, moe_tok, experts};
                hmx_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, ha, 4,
                                         expert_inplace_trampoline<FG_EXP_BATCH_HMX_COLLECT>, GGML_N_TASKS_MAX, &c.calls[il_ffn]);
                cb(hmx_tok, "ffn_moe_hmx_collect", il_ffn);
                ggml_build_forward_expand(gf, hmx_tok);
            } else if (use_async_moe) {
                ggml_tensor * wa[3] = {cur3_ffn, sel_ffn, moe_tok};
                experts = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.embedding, m.shape.active, s_ffn.nt, 1, wa, 3,
                                         expert_trampoline<FG_EXP_BATCH_WAIT>, GGML_N_TASKS_MAX, &c.calls[il_ffn]);
                cb(experts, "ffn_moe_down", il_ffn);
                ggml_build_forward_expand(gf, experts);
            } else {
                experts = build_moe_sync_slice(cur3_ffn, sel_ffn, s_ffn.nt, il_ffn);
                ggml_build_forward_expand(gf, experts);
            }
        };

        // Attention body of M_attn runs while HMX computes shexp + MoE of M_ffn.
        // On QSA layers with async Adreno Vulkan QSA registered, emit FG_VK_QSA_LAUNCH right after
        // Qcur norm+RoPE, pull FG_EXP_BATCH_HMX_COLLECT + FG_EXP_BATCH_TAIL + moe_combine UP into
        // Phase 2 (so Adreno QSA + Hexagon HMX MoE + Oryon CPU MoE tail execute concurrently!),
        // and emit FG_VK_QSA_WAIT right before mul_sigmoid + wo.
        ggml_tensor * attn_proj_in = nullptr;
        if (is_recr(il_attn)) {
            attn_proj_in = build_gdn_cpu_slice(gdn_qkv, gdn_z, gdn_beta, gdn_gate, s_attn, il_attn);
            ggml_build_forward_expand(gf, attn_proj_in);
            finish_shexp_and_hmx_moe();
        } else {
            int sections[4] = {11, 11, 10, 0};
            ggml_tensor * Qcur = ggml_view_3d(ctx0, qsa_Qfull, HEAD_D, m.shape.heads, s_attn.nt,
                                              ggml_element_size(qsa_Qfull) * HEAD_D * 2,
                                              ggml_element_size(qsa_Qfull) * HEAD_D * 2 * m.shape.heads, 0);
            Qcur = build_norm(Qcur, La.attn_q_norm, il_attn);
            Qcur = ggml_rope_multi(ctx0, Qcur, s_attn.inp_pos, nullptr, N_ROT, sections, ROPE_TYPE, m.shape.trained_context,
                                   FREQ_BASE, FREQ_SCALE, EXT_FACTOR, ATTN_FACTOR, BETA_FAST, BETA_SLOW);
            ggml_tensor * gate = ggml_view_3d(ctx0, qsa_Qfull, HEAD_D, m.shape.heads, s_attn.nt,
                                              ggml_element_size(qsa_Qfull) * HEAD_D * 2,
                                              ggml_element_size(qsa_Qfull) * HEAD_D * 2 * m.shape.heads,
                                              ggml_element_size(qsa_Qfull) * HEAD_D);
#if !defined(__ARM_NEON)
            gate = ggml_cont_2d(ctx0, gate, HEAD_D * m.shape.heads, s_attn.nt);
#else
            if (!fg_is_qwen4_fast(m) || c.trace) gate = ggml_cont_2d(ctx0, gate, HEAD_D * m.shape.heads, s_attn.nt);
#endif
            ggml_tensor * kqv = nullptr;
            if (can_vk_qsa_async(s_attn, il_attn, qsa_sel)) {
                VkQsaAsyncOp vk_op = launch_vk_qsa_slice(Qcur, qsa_sel, s_attn, il_attn);
                finish_shexp_and_hmx_moe();
                if (sched_inv) {
                    ggml_tensor * ta[4] = {cur3_ffn, sel_ffn, hmx_tok, experts};
                    tail_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, ta, 4,
                                              expert_inplace_trampoline<FG_EXP_BATCH_TAIL>, GGML_N_TASKS_MAX, &c.calls[il_ffn]);
                    cb(tail_tok, "ffn_moe_tail", il_ffn);
                    ggml_build_forward_expand(gf, tail_tok);
                }
                moe_out = build_moe_combine_slice(experts, w_ffn, s_ffn.nt, il_ffn, tail_tok);
                ggml_build_forward_expand(gf, moe_out);
                moe_pulled_up = true;
                kqv = wait_vk_qsa_slice(vk_op, s_attn, il_attn);
            } else {
                kqv = build_attn_qsa_slice(Qcur, qsa_sel, s_attn, il_attn);
            }
            if (gate->ne[0] == HEAD_D && gate->ne[1] == m.shape.heads && gate->ne[2] == s_attn.nt) {
                attn_proj_in = ggml_reshape_2d(ctx0, build_mul_sigmoid(ggml_reshape_3d(ctx0, kqv, HEAD_D, m.shape.heads, s_attn.nt), gate),
                                               HEAD_D * m.shape.heads, s_attn.nt);
            } else {
                attn_proj_in = build_mul_sigmoid(kqv, gate);
            }
            ggml_build_forward_expand(gf, attn_proj_in);
            if (!moe_pulled_up) {
                finish_shexp_and_hmx_moe();
            }
        }

        // ---- Phase 3: HMX ssm_out/wo(M_attn) || CPU [MoE TAIL] + moe_combine + [legacy swiglu](M_ffn) ----
        ggml_tensor * w_out = is_recr(il_attn) ? La.ssm_out : La.wo;
        NpuAsyncOp aout_op = launch_mm_full(w_out, attn_proj_in, is_recr(il_attn) ? "npu_ssm_out_launch" : "npu_wo_launch", il_attn);
        if (!moe_pulled_up) {
            if (sched_inv) {
                ggml_tensor * ta[4] = {cur3_ffn, sel_ffn, hmx_tok, experts};
                tail_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, ta, 4,
                                          expert_inplace_trampoline<FG_EXP_BATCH_TAIL>, GGML_N_TASKS_MAX, &c.calls[il_ffn]);
                cb(tail_tok, "ffn_moe_tail", il_ffn);
                ggml_build_forward_expand(gf, tail_tok);
            }
            moe_out = build_moe_combine_slice(experts, w_ffn, s_ffn.nt, il_ffn, tail_tok);
            ggml_build_forward_expand(gf, moe_out);
        }
        if (!shexp_dn) {
            if (shexp_gu_comb) {
                shexp_act = ggml_swiglu(ctx0, shexp_gu_comb);
                cb(shexp_act, "ffn_swiglu", il_ffn);
                ggml_build_forward_expand(gf, shexp_act);
            } else {
                shexp_act = wait_shexp_gu_full(shexp_gu_op, s_ffn.nt, il_ffn);
                ggml_build_forward_expand(gf, shexp_act);
            }
        }
        ggml_tensor * attn_out = wait_mm_full(aout_op, is_recr(il_attn) ? "linear_attn_out" : "attn_output", il_attn);

        // Next half-step's FFN HC chain eligibility for Direct-to-NpuAct on M_attn's hc_post_norm_inject:
        const bool next_direct_ok =
            next_attn_hc_out && next_attn_il >= 0 && next_attn_il < m.shape.layers &&
            can_npu_hc_chain_weights(m.layers[next_attn_il].hc_ffn_down, m.layers[next_attn_il].hc_ffn_up, s_attn.nt) &&
            (next_attn_il == m.shape.layers - 1 ||
             (can_npu_hc_chain_weights(m.layers[next_attn_il].hc_attn_down, m.layers[next_attn_il].hc_attn_up, s_ffn.nt) &&
              (next_attn_il + 1 >= m.shape.layers ||
               can_npu_hc_chain_weights(m.layers[next_attn_il + 1].hc_attn_down, m.layers[next_attn_il + 1].hc_attn_up, s_ffn.nt))));

        if (!shexp_dn) {
            // Legacy 2-op shexp: HMX ffn_down_shexp(M_ffn) || CPU fused hc_post + next_hc_norm_inject(M_attn)
            NpuAsyncOp sdn_op = launch_mm_full(Lf.ffn_down_shexp, shexp_act, "npu_shexp_dn_launch", il_ffn);
            if (next_attn_hc_out && next_attn_w_norm && next_attn_w_inject &&
                try_build_hc_combine_norm_inject(
                    res_attn, attn_out, inj_attn, next_attn_w_norm, next_attn_w_inject,
                    s_attn.nt, il_attn, next_attn_il, res_attn, next_attn_hc_out->xn, next_attn_hc_out->inject,
                    next_direct_ok)) {
                next_attn_hc_out->active = true;
                ggml_build_forward_expand(gf, res_attn);
                ggml_build_forward_expand(gf, next_attn_hc_out->xn);
                ggml_build_forward_expand(gf, next_attn_hc_out->inject);
            } else {
                if (next_attn_hc_out) next_attn_hc_out->active = false;
                res_attn = build_hc_combine(res_attn, attn_out, inj_attn, il_attn);
                ggml_build_forward_expand(gf, res_attn);
            }
            shexp_dn = wait_mm_full(sdn_op, "ffn_shexp", il_ffn);
        } else {
            // OXN_HC_F_SWIGLU already produced shexp_dn in Phase 2: run fused hc_post + next_hc_norm_inject directly!
            if (next_attn_hc_out && next_attn_w_norm && next_attn_w_inject &&
                try_build_hc_combine_norm_inject(
                    res_attn, attn_out, inj_attn, next_attn_w_norm, next_attn_w_inject,
                    s_attn.nt, il_attn, next_attn_il, res_attn, next_attn_hc_out->xn, next_attn_hc_out->inject,
                    next_direct_ok)) {
                next_attn_hc_out->active = true;
                ggml_build_forward_expand(gf, res_attn);
                ggml_build_forward_expand(gf, next_attn_hc_out->xn);
                ggml_build_forward_expand(gf, next_attn_hc_out->inject);
            } else {
                if (next_attn_hc_out) next_attn_hc_out->active = false;
                res_attn = build_hc_combine(res_attn, attn_out, inj_attn, il_attn);
                ggml_build_forward_expand(gf, res_attn);
            }
        }

        if (defer_ffn_post_out != nullptr) {
            *defer_ffn_post_out = {true, res_ffn, moe_out, shexp_dn, sh_gate_ffn, inj_ffn, il_ffn};
        } else {
            res_ffn = build_hc_combine_ffn(res_ffn, moe_out, shexp_dn, sh_gate_ffn, inj_ffn, il_ffn);
            cb(res_ffn, "l_last", il_ffn);
            ggml_build_forward_expand(gf, res_ffn);
        }
    }

    ggml_tensor * build() {
        // inputs (created in the order llama creates them; inputs carry no arithmetic)
        // PLE input (build_inp_ple)
        ple_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, PLE_HEADS * n_tokens);
        ggml_set_input(ple_rows);
        ggml_tensor * ple_emb = nullptr;
        const bool ple_async = m.ple_fn && m.per_layer_tok_embd &&
            (m.per_layer_tok_embd->type == GGML_TYPE_F32 ||
             ggml_get_type_traits(m.per_layer_tok_embd->type)->to_float != nullptr);
        if (ple_async) {
            ggml_tensor * la[2] = {m.per_layer_tok_embd, ple_rows};
            ggml_tensor * ple_tok = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, la, 2,
                                                   fg_ple_launch_ctx_op, GGML_N_TASKS_MAX, &c);
            cb(ple_tok, "ple_launch", -1);
            ggml_build_forward_expand(gf, ple_tok);
            ggml_tensor * ga[3] = {m.per_layer_tok_embd, ple_rows, ple_tok};
            ple_emb = ggml_custom_4d(ctx0, GGML_TYPE_F32, m.shape.ple_width, PLE_HEADS * n_tokens, 1, 1, ga, 3,
                                     fg_ple_gather_op, GGML_N_TASKS_MAX, &m);
            cb(ple_emb, "ple_gather", -1);
            ple_emb = ggml_reshape_2d(ctx0, ple_emb, m.shape.ple_width * PLE_HEADS, n_tokens);
            cb(ple_emb, "ple_embd", -1);
            // Intentionally NOT expanded before Layer 0: build_ple at il == PLE_LAYER (layer 1)
            // pulls ple_gather into the graph AFTER Layer 0 completes, overlapping NVMe I/O with Layer 0.
        } else {
            ple_emb = ggml_get_rows(ctx0, m.per_layer_tok_embd, ple_rows);
            ple_emb = ggml_reshape_2d(ctx0, ple_emb, m.shape.ple_width * PLE_HEADS, n_tokens);
            cb(ple_emb, "ple_embd", -1);
            ggml_build_forward_expand(gf, ple_emb);
        }
        // token embeddings (build_inp_embd; the token path)
        inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_name(inp_tokens, "inp_tokens");
        ggml_set_input(inp_tokens);
        ggml_tensor * inpL = build_tok_embd(inp_tokens);
        ggml_build_forward_order(gf, inpL);
        cb(inpL, "model.input_embed", -1);
        ggml_build_forward_expand(gf, inpL);
        // k-pool inputs
        idx_k_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
        ggml_set_input(idx_k_idxs);
        pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
        pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KPOOL, n_pool);
        pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
        tail_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KPOOL - 1, n_tokens);
        for (ggml_tensor * t : {pool_cells, pool_idxs, pool_mask, tail_idxs}) {
            ggml_set_input(t);
            if (n_tokens <= FG_GRAPH_SLOTS && t != tail_idxs) {
                // Keep pool_cells/pool_idxs/pool_mask unaliased across cached graph reuses for O(1) incremental updates.
                ggml_set_output(t);
            }
            ggml_build_forward_expand(gf, t);
        }
        new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KPOOL, n_new_g);
        ggml_set_input(new_pool_idxs);
        new_pool_flat = ggml_reshape_1d(ctx0, new_pool_idxs, KPOOL * n_new_g);
        new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_new_g);
        ggml_set_input(new_pool_rep);
        new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4 * n_new_g);
        ggml_set_input(new_pool_pos);
        inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens * 4);
        ggml_set_input(inp_pos);
        inp_out_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
        ggml_set_input(inp_out_ids);
        k_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
        ggml_set_input(k_idxs);
        v_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
        ggml_set_input(v_idxs);
        s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_input(s_copy);

        if (dual_mb) {
            inp_pos_a = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_a * 4);
            inp_pos_b = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_b * 4);
            new_pool_idxs_a = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KPOOL, n_new_g_a);
            new_pool_flat_a = ggml_reshape_1d(ctx0, new_pool_idxs_a, KPOOL * n_new_g_a);
            new_pool_rep_a  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_new_g_a);
            new_pool_pos_a  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4 * n_new_g_a);
            new_pool_idxs_b = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KPOOL, n_new_g_b);
            new_pool_flat_b = ggml_reshape_1d(ctx0, new_pool_idxs_b, KPOOL * n_new_g_b);
            new_pool_rep_b  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_new_g_b);
            new_pool_pos_b  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4 * n_new_g_b);
            for (ggml_tensor * t : {inp_pos_a, inp_pos_b, new_pool_idxs_a, new_pool_rep_a, new_pool_pos_a,
                                    new_pool_idxs_b, new_pool_rep_b, new_pool_pos_b}) {
                ggml_set_input(t);
                ggml_build_forward_expand(gf, t);
            }
        }

        ggml_tensor * res_hc = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inpL, m.shape.embedding, 1, n_tokens), m.shape.embedding, HC, n_tokens, 1);
        cb(res_hc, "hc_init", -1);
        ggml_build_forward_expand(gf, res_hc);

        const int full_end = dual_mb ? (PLE_LAYER + 1) : (int) m.shape.layers;
        for (int il = 0; il < full_end; ++il) {
            const Layer & L = m.layers[il];
            if (il == PLE_LAYER) res_hc = build_ple(ple_emb, res_hc, il);
            hc_mix attn_mix = build_hc_mix(res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, il, /*is_attn=*/true);
            ggml_tensor * cur = attn_mix.cur;
            ggml_build_forward_expand(gf, cur);
            cur = is_recr(il) ? build_layer_attn_linear(cur, il) : build_layer_attn(cur, il);
            if (il == m.shape.layers - 1 && vmode == 2) {
                // Only force per-column kernels on small batches (<= 16) for bitwise MTP selftests;
                // large prefill chunks (e.g. 256-512) keep full Hexagon HMX + repack_gemm on layer 39!
                if (n_tokens <= 16) cols_exact = true;
            } else if (il == m.shape.layers - 1 && n_tokens != n_outputs) {
                cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);
                res_hc = ggml_reshape_2d(ctx0, res_hc, m.shape.embedding * HC, res_hc->ne[2]);
                res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
                res_hc = ggml_reshape_3d(ctx0, res_hc, m.shape.embedding, HC, res_hc->ne[1]);
                n_tokens = n_outputs; // everything below is per output row
            }
            res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);
            hc_mix ffn_mix = build_hc_mix(res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, il);
            cur = ffn_mix.cur;
            const bool tap_ffn_post = (c.dflash_taps.tap_mode == 0 && c.dflash_taps.slot_for_layer(il) >= 0);
            bool did_hc_ffn = false;
            cur = tap_ffn_post
                ? build_layer_ffn(cur, il)
                : build_layer_ffn(cur, il, res_hc, ffn_mix.inject, &did_hc_ffn);
            if (did_hc_ffn) {
                res_hc = cur;
            } else {
                cb(cur, "ffn_out", il);
                res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il, /*is_ffn=*/true);
            }
            cb(res_hc, "l_last", il);
        }

        if (dual_mb) {
            const int l_start = PLE_LAYER + 1;
            const int l_last = (int) m.shape.layers - 1;
            MicroSlice sA{
                n_a, false, 0, inp_pos_a,
                ggml_view_1d(ctx0, k_idxs, n_a, 0),
                ggml_view_1d(ctx0, v_idxs, n_a, 0),
                ggml_view_1d(ctx0, idx_k_idxs, n_a, 0),
                ggml_view_2d(ctx0, pool_mask, n_pool, n_a, pool_mask->nb[1], 0),
                ggml_view_2d(ctx0, tail_idxs, KPOOL - 1, n_a, tail_idxs->nb[1], 0),
                new_pool_idxs_a, new_pool_flat_a, new_pool_rep_a, new_pool_pos_a, n_new_g_a,
            };
            MicroSlice sB{
                n_b, true, n_a, inp_pos_b,
                ggml_view_1d(ctx0, k_idxs, n_b, (size_t) n_a * sizeof(int64_t)),
                ggml_view_1d(ctx0, v_idxs, n_b, (size_t) n_a * sizeof(int64_t)),
                ggml_view_1d(ctx0, idx_k_idxs, n_b, (size_t) n_a * sizeof(int64_t)),
                ggml_view_2d(ctx0, pool_mask, n_pool, n_b, pool_mask->nb[1], (size_t) n_a * pool_mask->nb[1]),
                ggml_view_2d(ctx0, tail_idxs, KPOOL - 1, n_b, tail_idxs->nb[1], (size_t) n_a * tail_idxs->nb[1]),
                new_pool_idxs_b, new_pool_flat_b, new_pool_rep_b, new_pool_pos_b, n_new_g_b,
            };
            ggml_tensor * res_A = ggml_view_3d(ctx0, res_hc, m.shape.embedding, HC, n_a, res_hc->nb[1], res_hc->nb[2], 0);
            ggml_tensor * res_B = ggml_view_3d(ctx0, res_hc, m.shape.embedding, HC, n_b, res_hc->nb[1], res_hc->nb[2], (size_t) n_a * res_hc->nb[2]);

            PreHcNorm pre_hc_A{}, pre_hc_B{};
            PendingFfnPost pend_ffn_A{}, pend_ffn_B{};

            // Prologue: A enters Layer `l_start` Attention (fused with Layer `l_start` FFN hc_norm_inject)
            res_A = build_single_slice_attn(
                res_A, sA, l_start, nullptr, nullptr,
                &pre_hc_A, m.layers[l_start].hc_ffn_norm, m.layers[l_start].hc_ffn_inject, l_start);

            // Steady-state staggered DualPipe loop across Layers l_start .. l_last - 1
            for (int il = l_start; il < l_last; ++il) {
                const int tap_slot = (c.dflash_taps.tap_mode == 0) ? c.dflash_taps.slot_for_layer(il) : -1;
                // Half-step 1: A runs Layer[il].FFN  <--->  B runs Layer[il].Attn
                build_dual_halfstep(
                    res_A, il, sA, res_B, il, sB,
                    &pre_hc_A, &pend_ffn_B,
                    &pre_hc_B, m.layers[il].hc_ffn_norm, m.layers[il].hc_ffn_inject, il,
                    (tap_slot >= 0) ? nullptr : &pend_ffn_A);
#if defined(__ARM_NEON)
                if (tap_slot >= 0) {
                    ggml_tensor * ta[1] = {res_A};
                    ggml_tensor * tn = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, ta, 1, fg_dflash_tap_op,
                                                      GGML_N_TASKS_MAX, c.alloc_tap_ud(tap_slot, 0));
                    ggml_build_forward_expand(gf, tn);
                }
#endif
                // Half-step 2: B runs Layer[il].FFN  <--->  A runs Layer[il + 1].Attn
                const bool need_next_A_ffn = (il + 1 < l_last) || (vmode == 2);
                const bool defer_B_post = (tap_slot < 0) && ((il + 1 < l_last) || (vmode == 2));
                build_dual_halfstep(
                    res_B, il, sB, res_A, il + 1, sA,
                    &pre_hc_B, &pend_ffn_A,
                    need_next_A_ffn ? &pre_hc_A : nullptr,
                    need_next_A_ffn ? m.layers[il + 1].hc_ffn_norm : nullptr,
                    need_next_A_ffn ? m.layers[il + 1].hc_ffn_inject : nullptr,
                    il + 1,
                    defer_B_post ? &pend_ffn_B : nullptr);
#if defined(__ARM_NEON)
                if (tap_slot >= 0) {
                    ggml_tensor * tb[1] = {res_B};
                    ggml_tensor * tn = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, tb, 1, fg_dflash_tap_op,
                                                      GGML_N_TASKS_MAX, c.alloc_tap_ud(tap_slot, n_a));
                    ggml_build_forward_expand(gf, tn);
                }
#endif
            }

            // Final layer `l_last`
            if (vmode == 2) {
                // All rows required for `h_all`: pair A's final FFN with B's final Attn, then B's final FFN.
                build_dual_halfstep(
                    res_A, l_last, sA, res_B, l_last, sB,
                    &pre_hc_A, &pend_ffn_B,
                    &pre_hc_B, m.layers[l_last].hc_ffn_norm, m.layers[l_last].hc_ffn_inject, l_last,
                    nullptr);
                res_B = build_single_slice_ffn(res_B, sB, l_last, &pre_hc_B);
                res_hc = ggml_concat(ctx0, res_A, res_B, 2);
                cb(res_hc, "l_last", l_last);
            } else {
                // vmode == 0: only the last token (`n_b - 1` of B) needs Layer `l_last` FFN!
                ggml_tensor * cur_B = nullptr;
                ggml_tensor * inj_B = nullptr;
                build_single_slice_attn(res_B, sB, l_last, &cur_B, &inj_B);
                ggml_tensor * cur_last = ggml_cont(ctx0, ggml_view_2d(ctx0, cur_B, cur_B->ne[0], 1, cur_B->nb[1], (size_t) (n_b - 1) * cur_B->nb[1]));
                ggml_tensor * inj_last = ggml_cont(ctx0, ggml_view_2d(ctx0, inj_B, inj_B->ne[0], 1, inj_B->nb[1], (size_t) (n_b - 1) * inj_B->nb[1]));
                ggml_tensor * res_last = ggml_cont(ctx0, ggml_view_3d(ctx0, res_B, m.shape.embedding, HC, 1, res_B->nb[1], res_B->nb[2], (size_t) (n_b - 1) * res_B->nb[2]));
                n_tokens = n_outputs; // 1
                const Layer & L = m.layers[l_last];
                res_hc = build_hc_combine(res_last, cur_last, inj_last, l_last);
                hc_mix ffn_mix = build_hc_mix(res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, l_last);
                ggml_tensor * cur = build_layer_ffn(ffn_mix.cur, l_last);
                cb(cur, "ffn_out", l_last);
                res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, l_last);
                cb(res_hc, "l_last", l_last);
            }
        }

        ggml_tensor * h = ggml_reshape_2d(ctx0, res_hc, m.shape.embedding * HC, res_hc->ne[2]);
        cb(h, "h_nextn", -1);
        ggml_build_forward_expand(gf, h);
        if (vmode) {
            // res_hc is the last hc_combine's own tensor: flag it so its rows survive the graph
            GGML_ASSERT(res_hc->view_src == nullptr);
            ggml_set_output(res_hc);
            h_src = res_hc;
        }
        if (skip_output) {
            return h;
        }
        if (vmode == 2) {
            res_hc = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, h, inp_out_ids), m.shape.embedding, HC, n_outputs);
            n_tokens = n_outputs;
        }
        hc_mix head_mix = build_hc_mix(res_hc, m.hc_head_norm, m.hc_head_down, m.hc_head_up, nullptr, -1);
        ggml_tensor * cur = head_mix.cur;
        cb(cur, "result_norm", -1);
        cur = mm(m.output, cur);
        cb(cur, "result_output", -1);
        ggml_build_forward_expand(gf, cur);
        return cur;
    }
};

uint32_t kpool_pad(uint32_t n_pool) { return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u)); }

void write_dump(const std::string & path, const ggml_tensor * t) {
    const size_t es = ggml_type_size(t->type);
    std::vector<char> out((size_t) ggml_nelements(t) * es);
    char * o = out.data();
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                const char * row = (const char *) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0, o += es) std::memcpy(o, row + i0 * t->nb[0], es);
            }
    std::FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    const int32_t ty = (int32_t) t->type;
    std::fwrite("FGD1", 1, 4, f);
    std::fwrite(&ty, 4, 1, f);
    std::fwrite(t->ne, 8, 4, f);
    std::fwrite(out.data(), 1, out.size(), f);
    std::fclose(f);
}

bool name_match(const char * name, const std::vector<std::string> & pats) {
    for (const auto & p : pats) {
        if (p.size() > 1 && p.front() == '*') {
            const size_t n = std::strlen(name), k = p.size() - 1;
            if (n >= k && std::strcmp(name + n - k, p.c_str() + 1) == 0) return true;
        } else if (!p.empty() && p.back() == '*') {
            if (std::strncmp(name, p.c_str(), p.size() - 1) == 0) return true;
        } else if (p == name) {
            return true;
        }
    }
    return false;
}

} // namespace

static void fg_mtp_model_free(fg_model * m); // flash_mtp.inc
static ggml_tensor * fg_mtp_find_tensor(const fg_model * m, const char * name); // flash_mtp.inc
static void fg_mtp_ctx_free(fg_ctx * c);
static size_t fg_mtp_release_prefill_scratch(fg_ctx * c); // flash_mtp.inc
// PREFILL FP-1: the part op, for the model-free off-vs-on check in pf_attn.cpp
ggml_custom_op_t fg_attn_part_op_ptr() { return attn_part_op; }
ggml_custom_op_t fg_attn_merge_op_ptr() { return attn_merge_op; }


extern "C" {

fg_model * fg_model_new(const fg_tensor_ref * refs, int n, const fg_region * regions, int n_regions, const fg_ple_params * ple) {
    auto * m = new fg_model();
    if (ple->qwen4_35b) m->shape = qwen4_35b_shape;
    ggml_init_params ip = {(size_t) (n + 8) * ggml_tensor_overhead(), nullptr, true};
    m->ctx = ggml_init(ip);
    for (int i = 0; i < n_regions; ++i) {
        m->bufs.push_back(ggml_backend_cpu_buffer_from_ptr(regions[i].base, regions[i].size));
    }
    for (int i = 0; i < n; ++i) {
        const fg_tensor_ref & r = refs[i];
        int nd = 4;
        while (nd > 1 && r.ne[nd - 1] == 1) --nd;
        ggml_tensor * t = ggml_new_tensor(m->ctx, (ggml_type) r.type, nd, r.ne);
        ggml_set_name(t, r.name);
        t->data = r.data;
        if (r.region >= 0) t->buffer = m->bufs[r.region];
        m->by_name[r.name] = t;
    }
    auto get = [&](const std::string & name, bool required = true) -> ggml_tensor * {
        auto it = m->by_name.find(name);
        if (it == m->by_name.end()) {
            if (required) {
                std::fprintf(stderr, "flash_graph: missing tensor %s\n", name.c_str());
                std::abort();
            }
            return nullptr;
        }
        return it->second;
    };
    // [n_embd*hc] gammas load as [n_embd, hc] (TENSOR_ALLOW_RESHAPE)
    auto norm2 = [&](const std::string & name) {
        ggml_tensor * t = get(name);
        GGML_ASSERT(ggml_nelements(t) == m->shape.embedding * HC);
        t->ne[0] = m->shape.embedding;
        t->ne[1] = HC;
        t->nb[1] = t->nb[0] * m->shape.embedding;
        t->nb[2] = t->nb[3] = t->nb[1] * HC;
        return t;
    };
    m->tok_embd = get("token_embd.weight");
    m->output = get("output.weight");
    m->hc_head_norm = norm2("output_hc_norm.weight");
    m->hc_head_down = get("output_hc_down.weight");
    m->hc_head_up = get("output_hc_up.weight");
    m->per_layer_tok_embd = get("per_layer_token_embd.weight");
    for (int il = 0; il < m->shape.layers; ++il) {
        Layer & L = m->layers[il];
        auto n = [&](const char * s) { return "blk." + std::to_string(il) + "." + s; };
        L.hc_attn_norm = norm2(n("hc_attn_norm.weight"));
        L.hc_attn_down = get(n("hc_attn_down.weight"));
        L.hc_attn_up = get(n("hc_attn_up.weight"));
        L.hc_attn_inject = get(n("hc_attn_inject.weight"));
        L.hc_ffn_norm = norm2(n("hc_ffn_norm.weight"));
        L.hc_ffn_down = get(n("hc_ffn_down.weight"));
        L.hc_ffn_up = get(n("hc_ffn_up.weight"));
        L.hc_ffn_inject = get(n("hc_ffn_inject.weight"));
        if (is_recr(il)) {
            L.wqkv = get(n("attn_qkv.weight"));
            L.wqkv_gate = get(n("attn_gate.weight"));
            L.ssm_conv1d = get(n("ssm_conv1d.weight"));
            L.ssm_dt = get(n("ssm_dt.bias"));
            L.ssm_a = get(n("ssm_a"));
            L.ssm_beta = get(n("ssm_beta.weight"));
            L.ssm_alpha = get(n("ssm_alpha.weight"));
            L.ssm_norm = get(n("ssm_norm.weight"));
            L.ssm_out = get(n("ssm_out.weight"));
        } else {
            L.wq = get(n("attn_q.weight"));
            L.wk = get(n("attn_k.weight"));
            L.wv = get(n("attn_v.weight"));
            L.wo = get(n("attn_output.weight"));
            L.attn_q_norm = get(n("attn_q_norm.weight"));
            L.attn_k_norm = get(n("attn_k_norm.weight"));
            L.index_q_proj = get(n("indexer.q_proj.weight"));
            L.index_k_proj = get(n("indexer.k_proj.weight"));
            L.index_q_norm = get(n("indexer.q_norm.weight"));
            L.index_k_norm = get(n("indexer.k_norm.weight"));
        }
        if (il == PLE_LAYER) {
            L.ple_key = get(n("ple_key.weight"));
            L.ple_value = get(n("ple_value.weight"));
            L.ple_norm_key = norm2(n("ple_norm_key.weight"));
            L.ple_norm_query = norm2(n("ple_norm_query.weight"));
            L.ple_norm_conv = norm2(n("ple_norm_conv.weight"));
            L.ple_conv1d = get(n("ple_conv1d.weight"));
        }
        L.ffn_gate_inp = get(n("ffn_gate_inp.weight"));
        L.ffn_up_exps = get(n("ffn_up_exps.weight"), false);
        L.ffn_gate_exps = get(n("ffn_gate_exps.weight"), false);
        L.ffn_down_exps = get(n("ffn_down_exps.weight"), false);
        L.ffn_gate_inp_shexp = get(n("ffn_gate_inp_shexp.weight"));
        L.ffn_gate_shexp = get(n("ffn_gate_shexp.weight"));
        L.ffn_up_shexp = get(n("ffn_up_shexp.weight"));
        L.ffn_down_shexp = get(n("ffn_down_shexp.weight"));
    }
    for (int i = 0; i < PLE_NGRAM; ++i) m->ple_mult[i] = ple->mult[i];
    for (int i = 0; i < PLE_HEADS; ++i) {
        m->ple_off[i] = ple->head_offsets[i];
        m->ple_voc[i] = ple->head_vocab[i];
    }
    m->ple_eos = ple->eos;
    return m;
}

void fg_model_free(fg_model * m) {
    if (!m) return;
    delete m->tok_cache;
    m->tok_cache = nullptr;
    fg_mtp_model_free(m);
    for (auto b : m->bufs) ggml_backend_buffer_free(b);
    ggml_free(m->ctx);
    delete m;
}

int fg_model_init_tok_cache(fg_model * m, int fd, uint64_t file_off, int32_t n_prefix) {
    if (!m || !m->tok_embd || m->tok_embd->ne[0] <= 0 || m->tok_embd->ne[1] <= 0) return -1;
    const ggml_tensor * te = m->tok_embd;
    const ggml_type ty = te->type;
    const int64_t embd = te->ne[0];
    const int64_t n_vocab = te->ne[1];
    const size_t rb = ggml_row_size(ty, embd);
    if (rb == 0 || te->nb[1] != rb) return -2;
    const auto * tr = ggml_get_type_traits(ty);
    if (!tr || (!tr->to_float && ty != GGML_TYPE_F32)) return -3;

    auto * tc = new fg_tok_cache();
    tc->ty = ty;
    tc->embd = embd;
    tc->n_vocab = n_vocab;
    tc->row_bytes = rb;
    tc->file_off = file_off;
    tc->n_prefix = (int32_t) std::min<int64_t>(std::max<int32_t>(0, n_prefix), n_vocab);
#if defined(__linux__)
    if (fd >= 0) {
        tc->fd = dup(fd);
        if (tc->fd < 0) {
            delete tc;
            return -4;
        }
    }
#else
    (void) fd;
#endif
    const size_t pref_bytes = (size_t) tc->n_prefix * rb;
    tc->prefix_raw.resize(pref_bytes);
    if (pref_bytes > 0) {
        if (tc->fd >= 0) {
            if (!fg_pread_exact(tc->fd, tc->prefix_raw.data(), pref_bytes, file_off)) {
                delete tc;
                return -5;
            }
#if defined(__linux__)
            posix_fadvise(tc->fd, (off_t) file_off, (off_t) pref_bytes, POSIX_FADV_DONTNEED);
#endif
        } else {
            std::memcpy(tc->prefix_raw.data(), te->data, pref_bytes);
        }
    }
    tc->dyn_tag.assign(fg_tok_cache::N_DYN, -1);
    tc->dyn_raw.resize((size_t) fg_tok_cache::N_DYN * rb);
    delete m->tok_cache;
    m->tok_cache = tc;
    // `token_embd.weight` is now shadowed by `fg_tok_cache` (`pread` + prefix/dyn RAM cache);
    // drop file page cache (caller also calls madvise(MADV_DONTNEED) on its real file-backed mmap).
#if defined(__linux__)
    if (tc->fd >= 0) {
        const size_t tbytes = ggml_nbytes(te);
        if (tbytes > 0) {
            posix_fadvise(tc->fd, (off_t) file_off, (off_t) tbytes, POSIX_FADV_DONTNEED);
        }
    }
#endif
    return 0;
}

int fg_model_embed_token(fg_model * m, int32_t tok, float * out) {
    if (!m || !m->tok_embd || !out) return -1;
    const ggml_tensor * te = m->tok_embd;
    const int64_t embd = te->ne[0];
    const int64_t n_vocab = te->ne[1];
    if (tok < 0 || tok >= n_vocab) return -2;
    const ggml_type ty = te->type;
    const auto * tr = ggml_get_type_traits(ty);
    const ggml_to_float_t to_float = tr ? tr->to_float : nullptr;
    auto deq = [&](const uint8_t * src) {
        if (to_float) to_float(src, out, embd);
        else std::memcpy(out, src, (size_t) embd * sizeof(float));
    };
    if (fg_tok_cache * tc = m->tok_cache) {
        const size_t rb = tc->row_bytes;
        if (tok < tc->n_prefix) {
            deq(tc->prefix_raw.data() + (size_t) tok * rb);
            return 0;
        }
        const int32_t slot = tok & fg_tok_cache::DYN_MASK;
        uint8_t * slot_ptr = tc->dyn_raw.data() + (size_t) slot * rb;
        if (tc->dyn_tag[slot] != tok) {
            if (tc->fd >= 0 && fg_pread_exact(tc->fd, slot_ptr, rb, tc->file_off + (uint64_t) tok * (uint64_t) rb)) {
                tc->dyn_tag[slot] = tok;
            } else {
                std::memcpy(slot_ptr, (const uint8_t *) te->data + (size_t) tok * rb, rb);
                tc->dyn_tag[slot] = tok;
            }
        }
        deq(slot_ptr);
        return 0;
    }
    const size_t rb = te->nb[1];
    deq((const uint8_t *) te->data + (size_t) tok * rb);
    return 0;
}

static void fg_madvise_dontneed(void * ptr, size_t len) {
    if (!ptr || len == 0) return;
#if defined(__linux__)
    const long ps_l = sysconf(_SC_PAGESIZE);
    const size_t ps = ps_l > 0 ? (size_t) ps_l : 4096u;
    const uintptr_t p0 = (uintptr_t) ptr;
    const uintptr_t p1 = p0 + len;
    const uintptr_t a0 = (p0 + ps - 1) & ~(ps - 1);
    const uintptr_t a1 = p1 & ~(ps - 1);
    if (a0 > p0) std::memset(ptr, 0, std::min(len, (size_t) (a0 - p0)));
    if (a1 > a0) madvise((void *) a0, (size_t) (a1 - a0), MADV_DONTNEED);
    if (p1 > a1 && a1 >= a0) std::memset((void *) a1, 0, (size_t) (p1 - a1));
#else
    std::memset(ptr, 0, len);
#endif
}

fg_ctx * fg_ctx_new(fg_model * m, uint32_t n_ctx) {
    return fg_ctx_new_kv(m, n_ctx, 0);
}

fg_ctx * fg_ctx_new_kv(fg_model * m, uint32_t n_ctx, int kv_v_q4) {
    auto * c = new fg_ctx();
    c->m = m;
    c->n_ctx = n_ctx;
    c->kv_v_q4 = (kv_v_q4 != 0) && (m->shape.layers == qwen4_35b_shape.layers);
    const bool compact_idx = fg_compact_idx(*m);
    ggml_init_params ip = {(size_t) 5 * m->shape.layers * ggml_tensor_overhead() + 64 * ggml_tensor_overhead(), nullptr, true};
    c->sctx = ggml_init(ip);
    // Allocate all recurrent tensors first and all KV/indexer tensors second so KV/indexer pages
    // occupy a contiguous tail of c->sbuf that can be lazily zeroed via MADV_DONTNEED.
    for (int il = 0; il < m->shape.layers; ++il) {
        if (is_recr(il)) {
            c->r_l[il] = ggml_new_tensor_2d(c->sctx, GGML_TYPE_F32, m->shape.conv_state(), 1);
            c->s_l[il] = ggml_new_tensor_2d(c->sctx, GGML_TYPE_F32, m->shape.ssm_state(), 1);
            ggml_format_name(c->r_l[il], "cache_r_l%d", il);
            ggml_format_name(c->s_l[il], "cache_s_l%d", il);
        } else if (compact_idx) {
            // Tiny 8 KiB ring buffer of raw indexer keys (saved with recurrent state so
            // mid-pool snapshot/restore, compact save/load, and tree verify/rewind are 100% lossless).
            c->ik_tail[il] = ggml_new_tensor_2d(c->sctx, GGML_TYPE_F16, IDX_D, IK_RING);
            ggml_format_name(c->ik_tail[il], "cache_idx_tail_l%d", il);
        }
    }
    c->p_l = ggml_new_tensor_2d(c->sctx, GGML_TYPE_F32, PLE_HIST * HC * m->shape.embedding, 1);
    ggml_set_name(c->p_l, "cache_p_l1");
    ggml_tensor * first_kv = nullptr;
    for (int il = 0; il < m->shape.layers; ++il) {
        if (!is_recr(il)) {
            const ggml_type k_type = fg_is_qwen4_fast(*m) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
            const ggml_type v_type = c->kv_v_q4 ? GGML_TYPE_Q4_0 : k_type;
            c->k_l[il] = ggml_new_tensor_2d(c->sctx, k_type, HEAD_D * N_HEAD_KV, n_ctx);
            c->v_l[il] = ggml_new_tensor_2d(c->sctx, v_type, HEAD_D * N_HEAD_KV, n_ctx);
            ggml_format_name(c->k_l[il], "cache_k_l%d", il);
            ggml_format_name(c->v_l[il], "cache_v_l%d", il);
            if (compact_idx) {
                const int64_t n_pk = (int64_t) (n_ctx / KPOOL) + 1;
                c->pk_l[il] = ggml_new_tensor_2d(c->sctx, GGML_TYPE_F16, IDX_D, n_pk);
                ggml_format_name(c->pk_l[il], "cache_idx_pk_l%d", il);
            } else {
                c->ik_l[il] = ggml_new_tensor_2d(c->sctx, GGML_TYPE_F16, 2 * IDX_D, n_ctx);
                ggml_format_name(c->ik_l[il], "cache_idx_k_l%d", il);
            }
            if (!first_kv) first_kv = c->k_l[il];
        }
    }
    c->backend = ggml_backend_cpu_init();
    c->sbuf = ggml_backend_alloc_ctx_tensors(c->sctx, c->backend);
    // Legacy non-fast path: separate contiguous pooled-key mirror outside c->sbuf
    // so fg_ctx_state_bytes / compact_walk binary layout stays 100% unchanged for Flash.
    if (!compact_idx) {
        const int64_t n_pk = (int64_t) (n_ctx / KPOOL) + 1;
        ggml_init_params pip = {(size_t) (m->shape.layers + 8) * ggml_tensor_overhead(), nullptr, true};
        c->pk_sctx = ggml_init(pip);
        for (int il = 0; il < m->shape.layers; ++il) {
            if (!is_recr(il)) {
                c->pk_l[il] = ggml_new_tensor_2d(c->pk_sctx, GGML_TYPE_F16, IDX_D, n_pk);
                ggml_format_name(c->pk_l[il], "cache_idx_pk_l%d", il);
            }
        }
        c->pk_sbuf = ggml_backend_alloc_ctx_tensors(c->pk_sctx, c->backend);
    }
    char * base = (char *) ggml_backend_buffer_get_base(c->sbuf);
    const size_t total = ggml_backend_buffer_get_size(c->sbuf);
    c->kv_sbuf_off = first_kv ? (size_t) ((char *) first_kv->data - base) : total;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    {
        const size_t ps = (size_t) sysconf(_SC_PAGESIZE);
        if (c->kv_sbuf_off > 0) {
            const uintptr_t s = ((uintptr_t) base + ps - 1) & ~(uintptr_t) (ps - 1);
            const uintptr_t e = ((uintptr_t) base + c->kv_sbuf_off) & ~(uintptr_t) (ps - 1);
            if (e > s) madvise((void *) s, e - s, MADV_HUGEPAGE);
        }
        // Enable 2 MiB THP on the QSA KV & indexer tail for long contexts (n_ctx >= 16384):
        // fg_madvise_dontneed right below keeps untouched pages RSS=0 while touched pages fault 2 MiB THPs.
        if (n_ctx >= 16384 && total > c->kv_sbuf_off) {
            const uintptr_t s = ((uintptr_t) (base + c->kv_sbuf_off) + ps - 1) & ~(uintptr_t) (ps - 1);
            const uintptr_t e = ((uintptr_t) (base + total)) & ~(uintptr_t) (ps - 1);
            if (e > s) madvise((void *) s, e - s, MADV_HUGEPAGE);
            if (c->pk_sbuf) {
                char * pb = (char *) ggml_backend_buffer_get_base(c->pk_sbuf);
                const size_t pt = ggml_backend_buffer_get_size(c->pk_sbuf);
                const uintptr_t ps0 = ((uintptr_t) pb + ps - 1) & ~(uintptr_t) (ps - 1);
                const uintptr_t pe0 = ((uintptr_t) (pb + pt)) & ~(uintptr_t) (ps - 1);
                if (pe0 > ps0) madvise((void *) ps0, pe0 - ps0, MADV_HUGEPAGE);
            }
        }
    }
#endif
    std::memset(base, 0, c->kv_sbuf_off);
    fg_madvise_dontneed(base + c->kv_sbuf_off, total - c->kv_sbuf_off);
    if (c->pk_sbuf) {
        fg_madvise_dontneed(ggml_backend_buffer_get_base(c->pk_sbuf), ggml_backend_buffer_get_size(c->pk_sbuf));
    }
    c->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    c->qwen4_attn = new Qwen4AttnShared();
    c->qwen4_attn->ctx = c;
    return c;
}

void fg_ctx_free(fg_ctx * c) {
    if (!c) return;
    delete c->qwen4_attn;
    c->qwen4_attn = nullptr;
    fg_mtp_ctx_free(c);
    for (auto & d : c->dcs) {
        d.reset();
        if (d.galloc) ggml_gallocr_free(d.galloc);
        d.galloc = nullptr;
    }
    c->prefill_ex.reset();
    if (c->verify_galloc) {
        ggml_gallocr_free(c->verify_galloc);
        c->verify_galloc = nullptr;
    }
    c->verify_galloc_owner = nullptr;
    if (c->ex_tp) ggml_threadpool_free(c->ex_tp);
    ggml_gallocr_free(c->galloc);
    if (c->s_alt_mem) {
        std::free(c->s_alt_mem);
        c->s_alt_mem = nullptr;
    }
    if (c->pk_sbuf) ggml_backend_buffer_free(c->pk_sbuf);
    if (c->pk_sctx) ggml_free(c->pk_sctx);
    ggml_backend_buffer_free(c->sbuf);
    ggml_free(c->sctx);
    ggml_backend_free(c->backend);
    delete c;
}

void fg_ctx_clear(fg_ctx * c) {
    char * base = (char *) ggml_backend_buffer_get_base(c->sbuf);
    const size_t total = ggml_backend_buffer_get_size(c->sbuf);
    std::memset(base, 0, c->kv_sbuf_off);
    fg_madvise_dontneed(base + c->kv_sbuf_off, total - c->kv_sbuf_off);
    if (c->pk_sbuf) {
        fg_madvise_dontneed(ggml_backend_buffer_get_base(c->pk_sbuf), ggml_backend_buffer_get_size(c->pk_sbuf));
    }
    c->toks.clear();
    c->fresh = true;
    c->gdn_bank = 0;
    c->rs_dirty = false;
    c->pend.active = false; // W4-K (FLASH-MTP): a cleared context has no verify left to commit
    c->pend.rewind_ok = false;
    c->pend.two_bank = false;
    c->pend.committed = 0;
}

size_t fg_ctx_release_prefill_scratch(fg_ctx * c) {
    if (!c) return 0;
    size_t freed = 0;
    if (c->galloc) {
        const size_t sz = ggml_gallocr_get_buffer_size(c->galloc, 0);
        if (sz > 0) {
            freed += sz;
            ggml_gallocr_free(c->galloc);
            c->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
        }
    }
    if (!c->prefill_ex.ex_work.empty()) {
        freed += c->prefill_ex.ex_work.capacity();
        c->prefill_ex.reset();
    }
    freed += fg_mtp_release_prefill_scratch(c);
    freed += c->dflash_taps.shrink_after_prefill();
    return freed;
}

static bool fg_abort_cb(void * d) { return *(const volatile unsigned char *) d != 0; }

// serving cancel: ggml checks *flag between graph nodes (a routed-expert node can run for a while in prefill, so the
// latency is up to one node, ~1 layer). nullptr = off.
void fg_ctx_set_abort(fg_ctx * c, const volatile unsigned char * flag) {
    c->abort_flag = flag;
    ggml_backend_cpu_set_abort_callback(c->backend, flag ? fg_abort_cb : nullptr, (void *) flag);
}

// model-free: ggml's CPU backend stops a multi-node graph when the flag is set, and runs it fully when it is not
int fg_selftest_abort(void) {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_init_params ip = {64u << 20, nullptr, false};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1 << 16);
    for (int i = 0; i < (1 << 16); ++i) ((float *) x->data)[i] = 1.0f;
    ggml_tensor * y = x;
    for (int i = 0; i < 64; ++i) y = ggml_scale(ctx, y, 1.0f);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    volatile unsigned char flag = 0;
    ggml_backend_cpu_set_abort_callback(be, fg_abort_cb, (void *) &flag);
    const ggml_status s0 = ggml_backend_graph_compute(be, gf);
    flag = 1;
    const ggml_status s1 = ggml_backend_graph_compute(be, gf);
    ggml_free(ctx);
    ggml_backend_free(be);
    std::fprintf(stderr, "fg_selftest_abort: flag 0 -> %d, flag 1 -> %d\n", (int) s0, (int) s1);
    return s0 == GGML_STATUS_SUCCESS && s1 == GGML_STATUS_ABORTED ? 0 : 1;
}

void fg_ctx_set_options(fg_ctx * c, const fg_options * o) {
    c->opts = *o;
}
void fg_ctx_profile_reset(fg_ctx * c) { c->prof.clear(); }
void fg_ctx_timing(fg_ctx * c, double * out5, int reset) {
    for (int i = 0; i < 5; ++i) out5[i] = c->tim[i];
    if (reset) std::fill(c->tim, c->tim + 5, 0.0);
}
size_t fg_ctx_profile_text(const fg_ctx * c, char * buf, size_t cap) {
    std::vector<std::pair<std::string, std::pair<uint64_t, double>>> v(c->prof.begin(), c->prof.end());
    std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second.second > b.second.second; });
    std::string out;
    char line[256];
    for (const auto & e : v) {
        std::snprintf(line, sizeof line, "%s\t%llu\t%.3f\n", e.first.c_str(), (unsigned long long) e.second.first, e.second.second);
        out += line;
    }
    if (buf && cap) {
        std::memcpy(buf, out.c_str(), std::min(cap, out.size() + 1));
        buf[cap - 1] = 0;
    }
    return out.size() + 1;
}
void fg_vec_swiglu(int n, float * y, const float * g, const float * u) { ggml_vec_swiglu_f32(n, y, g, u); }

void fg_ctx_set_expert_fn(fg_ctx * c, fg_expert_fn fn, void * ud) {
    c->expert_fn = fn;
    c->expert_ud = ud;
    if (!fn) c->expert_async = false;
}

void fg_ctx_set_expert_async(fg_ctx * c, int on) {
    if (c) c->expert_async = (on != 0);
}

void fg_ctx_set_dual_microbatch(fg_ctx * c, int on) {
    if (c) c->dual_microbatch = (on != 0);
}

size_t fg_ctx_state_bytes(const fg_ctx * c) { return ggml_backend_buffer_get_size(c->sbuf); }

int fg_ctx_copy_state(fg_ctx * dst, const fg_ctx * src) {
    if (dst->m != src->m || dst->n_ctx != src->n_ctx) return -1;
    const size_t n = ggml_backend_buffer_get_size(src->sbuf);
    if (ggml_backend_buffer_get_size(dst->sbuf) != n) return -2;
    const uint32_t pos = (uint32_t) src->toks.size();
    // Copy recurrent state in full, and only active [0..pos) rows of each KV/indexer tensor so
    // untouched tail pages stay lazily unmapped via MADV_DONTNEED.
    std::memcpy(ggml_backend_buffer_get_base(dst->sbuf), ggml_backend_buffer_get_base(src->sbuf), src->kv_sbuf_off);
    if (src->gdn_bank != 0 && src->s_alt_mem) {
        const size_t layer_bytes = (size_t) src->m->shape.ssm_state() * sizeof(float);
        for (int il = 0; il < src->m->shape.layers; ++il) {
            if (dst->s_l[il] && src->s_alt_ptr[il]) {
                std::memcpy(dst->s_l[il]->data, src->s_alt_ptr[il], layer_bytes);
            }
        }
    }
    dst->gdn_bank = 0;
    for (int il = 0; il < src->m->shape.layers; ++il) {
        ggml_tensor * dt[3] = {dst->k_l[il], dst->v_l[il], dst->ik_l[il]};
        ggml_tensor * st[3] = {src->k_l[il], src->v_l[il], src->ik_l[il]};
        for (int k = 0; k < 3; ++k) {
            if (!dt[k] || !st[k]) continue;
            const size_t active = (size_t) pos * st[k]->nb[1];
            const size_t full = ggml_nbytes(st[k]);
            if (active > 0) std::memcpy(dt[k]->data, st[k]->data, active);
            if (full > active) fg_madvise_dontneed((char *) dt[k]->data + active, full - active);
        }
        if (dst->pk_l[il] && src->pk_l[il]) {
            const size_t np = (size_t) (pos / KPOOL);
            const size_t active = np * src->pk_l[il]->nb[1];
            const size_t full = ggml_nbytes(src->pk_l[il]);
            if (active > 0) std::memcpy(dst->pk_l[il]->data, src->pk_l[il]->data, active);
            if (full > active) fg_madvise_dontneed((char *) dst->pk_l[il]->data + active, full - active);
        }
    }
    dst->toks = src->toks;
    dst->fresh = src->fresh;
    return 0;
}

uint32_t fg_ctx_pos(const fg_ctx * c) { return (uint32_t) c->toks.size(); }
void * fg_ctx_state_data(fg_ctx * c) {
    c->normalize_gdn_bank0();
    return ggml_backend_buffer_get_base(c->sbuf);
}
void fg_ctx_get_tokens(const fg_ctx * c, int32_t * out) { std::copy(c->toks.begin(), c->toks.end(), out); }
void fg_ctx_set_tokens(fg_ctx * c, const int32_t * toks, uint32_t n) {
    c->toks.assign(toks, toks + n);
    c->fresh = n == 0;
    c->gdn_bank = 0;
}

// the recurrent part of the state: GDN conv + ssm states and the PLE conv history (KV and the
// indexer cache stay in place: cells are positions, later writes only touch cells >= pos)
static std::vector<std::pair<void *, size_t>> recurrent_slices(const fg_ctx * c) {
    std::vector<std::pair<void *, size_t>> v;
    for (int il = 0; il < N_LAYER; ++il) {
        if (c->r_l[il]) v.push_back({c->r_l[il]->data, ggml_nbytes(c->r_l[il])});
        if (c->s_l[il]) v.push_back({c->gdn_bank_ptr(il, c->gdn_bank), ggml_nbytes(c->s_l[il])});
        if (c->ik_tail[il]) v.push_back({c->ik_tail[il]->data, ggml_nbytes(c->ik_tail[il])});
    }
    v.push_back({c->p_l->data, ggml_nbytes(c->p_l)});
    return v;
}
size_t fg_ctx_recurrent_bytes(const fg_ctx * c) {
    size_t n = 0;
    for (const auto & e : recurrent_slices(c)) n += e.second;
    return n;
}
void fg_ctx_save_recurrent(const fg_ctx * c, void * buf) {
    const auto v = recurrent_slices(c);
    std::vector<size_t> offs(v.size());
    size_t off = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        offs[i] = off;
        off += v[i].second;
    }
    const int nv = (int) v.size();
#pragma omp parallel for schedule(static) num_threads(nv < 6 ? (nv > 0 ? nv : 1) : 6)
    for (int i = 0; i < nv; ++i) std::memcpy((char *) buf + offs[i], v[i].first, v[i].second);
}
int fg_ctx_restore_recurrent(fg_ctx * c, const void * buf, uint32_t pos) {
    if (pos > c->toks.size()) return -1;
    c->gdn_bank = 0;
    const char * p = (const char *) buf;
    for (const auto & e : recurrent_slices(c)) { std::memcpy(e.first, p, e.second); p += e.second; }
    c->toks.resize(pos);
    c->fresh = pos == 0;
    c->rs_dirty = false;
    c->pend.active = false;
    c->pend.rewind_ok = false;
    c->pend.two_bank = false;
    c->pend.committed = 0;
    return 0;
}


// Self-test (no model): fixed-chunk attention vs production flash attention on random tensors.
// Returns 0 if (a) the fixed-chunk result is bitwise the same at 1/3/8 threads, (b) a row computed in a
// batch of 4 rows equals the same row computed alone (verify == decode), (c) |fixed - production| is
// below 2e-3 relative to the output scale. Prints the numbers to stderr.
int fg_selftest_attn(int n_kv, int n_rows) {
    const int64_t DK = HEAD_D, NH = N_HEAD, NKV = N_HEAD_KV;
    // K + V (f16) + mask + the graphs' outputs/partials of ~9 runs; 64 MB covered n_kv <= 2304, the ctx-32768 fixture
    // needs ~180 MB
    const size_t kv_bytes = (size_t) n_kv * DK * NKV * 2;
    std::vector<uint8_t> meta(64u * 1024 * 1024 + 9 * kv_bytes + (size_t) n_kv * n_rows * 2 +
                              16 * (size_t) (2 + DK) * ((n_kv + 255) / 256) * NH * n_rows * 4);
    ggml_init_params ip = {meta.size(), meta.data(), false};
    ggml_context * ctx = ggml_init(ip);
    uint64_t x = 0x9e3779b97f4a7c15ull;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (float) ((x >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; };
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DK, n_rows, NH);        // already "permuted" layout
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, DK, n_kv, NKV);
    ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, DK, n_kv, NKV);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_rows);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = rnd() * 3.0f;
    for (int64_t i = 0; i < ggml_nelements(k); ++i) ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(rnd());
    for (int64_t i = 0; i < ggml_nelements(v); ++i) ((ggml_fp16_t *) v->data)[i] = ggml_fp32_to_fp16(rnd());
    const int64_t valid = n_kv - 37; // causal: row r sees cells <= valid - (n_rows - 1 - r); a few holes
    for (int64_t r = 0; r < mask->ne[1]; ++r)
        for (int64_t c2 = 0; c2 < n_kv; ++c2) {
            const bool ok = r < n_rows && c2 <= valid - (n_rows - 1 - r) && (c2 % 97) != 5;
            ((ggml_fp16_t *) mask->data)[r * n_kv + c2] = ggml_fp32_to_fp16(ok ? 0.0f : -INFINITY);
        }
    const float scale = 1.0f / sqrtf((float) DK);
    auto run = [&](bool fixed, int nth, int r0, int nr, float mode = 1.0f) {
        ggml_tensor * qv = ggml_view_3d(ctx, q, DK, nr, NH, q->nb[1], q->nb[2], r0 * q->nb[1]);
        ggml_tensor * mv = ggml_view_2d(ctx, mask, n_kv, nr, mask->nb[1], r0 * mask->nb[1]);
        ggml_tensor * out;
        if (mode == 4.0f) {
            ggml_tensor *inputs[] = {qv, k, v, mv};
            out = ggml_custom_4d(ctx, GGML_TYPE_F32, DK, NH, nr, 1, inputs, 4, qwen4_attention, GGML_N_TASKS_MAX, nullptr);
        } else if (fixed) {
            const int64_t nb = (n_kv + FG_ATTN_BLOCK - 1) / FG_ATTN_BLOCK;
            ggml_tensor * pa[4] = {qv, k, v, mv};
            ggml_tensor * part = ggml_custom_4d(ctx, GGML_TYPE_F32, 2 + DK, nb, NH, nr, pa, 4, attn_part_op, GGML_N_TASKS_MAX, nullptr);
            ((float *) part->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 1] = scale;
            ((float *) part->op_params)[GGML_MAX_OP_PARAMS / sizeof(float) - 2] = mode;
            ggml_tensor * ma[1] = {part};
            out = ggml_custom_4d(ctx, GGML_TYPE_F32, DK, NH, nr, 1, ma, 1, attn_merge_op, GGML_N_TASKS_MAX, nullptr);
        } else {
            out = ggml_flash_attn_ext(ctx, qv, k, v, mv, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_add_sinks(out, nullptr);
            ggml_prec_set_acc(out, GGML_PREC_F32);
        }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        return std::vector<float>((float *) out->data, (float *) out->data + ggml_nelements(out));
    };
    const auto f1 = run(true, 1, 0, n_rows), f3 = run(true, 3, 0, n_rows), f8 = run(true, 8, 0, n_rows);
    const auto p4 = run(false, 4, 0, n_rows);
    const auto qwen4 = run(false, 4, 0, n_rows, 4.0f);
    double err_qwen4 = 0.;
    const auto x8 = run(true, 8, 0, n_rows, 2.0f); // precise reference mode
    // two-pass mode: thread and batch (tiled vs untiled) invariance as for mode 1
    const auto t1 = run(true, 1, 0, n_rows, 3.0f), t8 = run(true, 8, 0, n_rows, 3.0f), tl = run(true, 4, n_rows - 1, 1, 3.0f);
    const bool two_ok = std::memcmp(t1.data(), t8.data(), t1.size() * 4) == 0 &&
                        std::memcmp(tl.data(), t1.data() + (size_t) (n_rows - 1) * DK * NH, tl.size() * 4) == 0;
    bool thr_same = std::memcmp(f1.data(), f3.data(), f1.size() * 4) == 0 && std::memcmp(f1.data(), f8.data(), f1.size() * 4) == 0;
    // last row alone vs in the batch
    const auto last = run(true, 4, n_rows - 1, 1);
    bool row_same = std::memcmp(last.data(), f1.data() + (size_t) (n_rows - 1) * DK * NH, last.size() * 4) == 0;
    double maxd = 0, maxv = 0;
    for (size_t i = 0; i < f1.size(); ++i) {
        maxd = std::max(maxd, (double) std::fabs(f1[i] - p4[i]));
        maxv = std::max(maxv, (double) std::fabs(p4[i]));
    }
    // f64 reference (Q rounded to f16 as both kernels do): which side carries the difference
    double err_fixed = 0, err_prod = 0, err_precise = 0;
    {
        std::vector<double> sc(n_kv), o(DK);
        for (int64_t r = 0; r < n_rows; ++r)
            for (int64_t h = 0; h < NH; ++h) {
                const int64_t hk = h / (NH / NKV);
                const float * pq = (const float *) q->data + h * DK * n_rows + r * DK;
                double M = -INFINITY;
                for (int64_t c2 = 0; c2 < n_kv; ++c2) {
                    if (ggml_fp16_to_fp32(((ggml_fp16_t *) mask->data)[r * n_kv + c2]) == -INFINITY) { sc[c2] = -INFINITY; continue; }
                    const ggml_fp16_t * kr = (const ggml_fp16_t *) k->data + hk * DK * n_kv + c2 * DK;
                    double d = 0;
                    for (int64_t i = 0; i < DK; ++i) d += (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16(pq[i])) * ggml_fp16_to_fp32(kr[i]);
                    sc[c2] = d * scale;
                    M = std::max(M, sc[c2]);
                }
                double S = 0;
                std::fill(o.begin(), o.end(), 0.0);
                for (int64_t c2 = 0; c2 < n_kv; ++c2) {
                    if (sc[c2] == -INFINITY) continue;
                    const double w = std::exp(sc[c2] - M);
                    S += w;
                    const ggml_fp16_t * vr = (const ggml_fp16_t *) v->data + hk * DK * n_kv + c2 * DK;
                    for (int64_t i = 0; i < DK; ++i) o[i] += w * ggml_fp16_to_fp32(vr[i]);
                }
                const size_t base = (size_t) r * DK * NH + (size_t) h * DK;
                for (int64_t i = 0; i < DK; ++i) {
                    err_fixed = std::max(err_fixed, std::fabs(f1[base + i] - o[i] / S));
                    err_prod = std::max(err_prod, std::fabs(p4[base + i] - o[i] / S));
                    // the precise mode uses f32 Q (not f16): compare it with an f32-Q reference below
                    (void) 0;
                }
            }
    }
    {
        std::vector<double> sc(n_kv), o(DK);
        for (int64_t r = 0; r < n_rows; ++r)
            for (int64_t h = 0; h < NH; ++h) {
                const int64_t hk = h / (NH / NKV);
                const float * pq = (const float *) q->data + h * DK * n_rows + r * DK;
                double M = -INFINITY, S = 0;
                for (int64_t c2 = 0; c2 < n_kv; ++c2) {
                    if (ggml_fp16_to_fp32(((ggml_fp16_t *) mask->data)[r * n_kv + c2]) == -INFINITY) { sc[c2] = -INFINITY; continue; }
                    const ggml_fp16_t * kr = (const ggml_fp16_t *) k->data + hk * DK * n_kv + c2 * DK;
                    double d = 0;
                    for (int64_t i = 0; i < DK; ++i) d += (double) pq[i] * ggml_fp16_to_fp32(kr[i]);
                    sc[c2] = d * scale;
                    M = std::max(M, sc[c2]);
                }
                std::fill(o.begin(), o.end(), 0.0);
                for (int64_t c2 = 0; c2 < n_kv; ++c2) {
                    if (sc[c2] == -INFINITY) continue;
                    const double w = std::exp(sc[c2] - M);
                    S += w;
                    const ggml_fp16_t * vr = (const ggml_fp16_t *) v->data + hk * DK * n_kv + c2 * DK;
                    for (int64_t i = 0; i < DK; ++i) o[i] += w * ggml_fp16_to_fp32(vr[i]);
                }
                const size_t base = (size_t) r * DK * NH + (size_t) h * DK;
                for (int64_t i = 0; i < DK; ++i) {
                    err_precise = std::max(err_precise, std::fabs(x8[base + i] - o[i] / S));
                    err_qwen4 = std::max(err_qwen4, std::fabs(qwen4[base + i] - o[i] / S));
                }
            }
    }
    std::fprintf(stderr, "fg_selftest_attn precise mode vs f64 (f32 Q): %.3e\n", err_precise);
    std::fprintf(stderr, "fg_selftest_attn n_kv %d rows %d: threads 1/3/8 bitwise %d, row alone == in batch %d, max|fixed-prod| %.3e (max|out| %.3e); vs f64: fixed %.3e, prod %.3e\n",
                 n_kv, n_rows, (int) thr_same, (int) row_same, maxd, maxv, err_fixed, err_prod);
    std::fprintf(stderr, "fg_selftest_attn twopass mode: threads + row alone == in batch %d\n", (int) two_ok);

    // Q8_0 KV cache test: ggml_set_rows(F32 -> Q8_0) + qwen4_attention for both GQA=8 (Qwen4-35B-A3B fast path)
    // and GQA=12 (general path), checking thread/batch/block-split bitwise invariance and accuracy vs f64 ref.
    bool q8_ok = true;
    {
        const int64_t gqa_w = DK * NKV;
        ggml_tensor * k_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gqa_w, n_kv);
        ggml_tensor * v_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gqa_w, n_kv);
        ggml_tensor * idxs  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
        ggml_tensor * k_q8c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, gqa_w, n_kv);
        ggml_tensor * v_q8c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, gqa_w, n_kv);
        for (int64_t p = 0; p < n_kv; ++p) {
            ((int64_t *) idxs->data)[p] = p;
            for (int64_t hk = 0; hk < NKV; ++hk) {
                for (int64_t i = 0; i < DK; ++i) {
                    ((float *) k_f32->data)[p * gqa_w + hk * DK + i] = ggml_fp16_to_fp32(((ggml_fp16_t *) k->data)[hk * DK * n_kv + p * DK + i]);
                    ((float *) v_f32->data)[p * gqa_w + hk * DK + i] = ggml_fp16_to_fp32(((ggml_fp16_t *) v->data)[hk * DK * n_kv + p * DK + i]);
                }
            }
        }
        {
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_q8c, k_f32, idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_q8c, v_f32, idxs));
            ggml_graph_compute_with_ctx(ctx, gf, 4);
        }
        ggml_tensor * k_q8 = ggml_permute(ctx, ggml_view_4d(ctx, k_q8c, DK, NKV, n_kv, 1,
                                           ggml_row_size(GGML_TYPE_Q8_0, DK), ggml_row_size(GGML_TYPE_Q8_0, gqa_w),
                                           ggml_row_size(GGML_TYPE_Q8_0, gqa_w * n_kv), 0), 0, 2, 1, 3);
        ggml_tensor * v_q8 = ggml_permute(ctx, ggml_view_4d(ctx, v_q8c, DK, NKV, n_kv, 1,
                                           ggml_row_size(GGML_TYPE_Q8_0, DK), ggml_row_size(GGML_TYPE_Q8_0, gqa_w),
                                           ggml_row_size(GGML_TYPE_Q8_0, gqa_w * n_kv), 0), 0, 2, 1, 3);
        Qwen4AttnShared shared_q8;
        for (int64_t nh_test : {(int64_t) 16, NH}) {
            auto run_q8 = [&](int nth, int r0, int nr, void * ud) {
                ggml_tensor * qv = ggml_view_3d(ctx, q, DK, nr, nh_test, q->nb[1], q->nb[2], r0 * q->nb[1]);
                ggml_tensor * mv = ggml_view_2d(ctx, mask, n_kv, nr, mask->nb[1], r0 * mask->nb[1]);
                ggml_tensor * inputs[] = {qv, k_q8, v_q8, mv};
                ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, DK, nh_test, nr, 1, inputs, 4, qwen4_attention, GGML_N_TASKS_MAX, ud);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_graph_compute_with_ctx(ctx, gf, nth);
                return std::vector<float>((float *) out->data, (float *) out->data + ggml_nelements(out));
            };
            const auto q8_t1 = run_q8(1, 0, n_rows, nullptr);
            const auto q8_t3 = run_q8(3, 0, n_rows, nullptr);
            const auto q8_t8 = run_q8(8, 0, n_rows, nullptr);
            const auto q8_last = run_q8(4, n_rows - 1, 1, nullptr);
            const auto q8_split = run_q8(8, n_rows - 1, 1, &shared_q8);
            const size_t last_off = (size_t) (n_rows - 1) * (size_t) DK * (size_t) nh_test;
            const bool inv_ok = std::memcmp(q8_t1.data(), q8_t3.data(), q8_t1.size() * 4) == 0 &&
                                std::memcmp(q8_t1.data(), q8_t8.data(), q8_t1.size() * 4) == 0 &&
                                std::memcmp(q8_last.data(), q8_t1.data() + last_off, q8_last.size() * 4) == 0 &&
                                std::memcmp(q8_split.data(), q8_t1.data() + last_off, q8_split.size() * 4) == 0;
            // Compare against both dequantized-Q8_0 f64 ref (kernel precision) and unquantized f16->f32 f64 ref (quant error)
            double err_q8_kernel = 0.0, err_q8_quant = 0.0;
            std::vector<double> sc_d(n_kv), sc_q(n_kv), o_d(DK), o_q(DK);
            float kf_d[HEAD_D], vf_d[HEAD_D];
            for (int64_t r = 0; r < n_rows; ++r) {
                for (int64_t h = 0; h < nh_test; ++h) {
                    const int64_t hk = h / (nh_test / NKV);
                    const float * pq = (const float *) q->data + h * DK * n_rows + r * DK;
                    double Md = -INFINITY, Mq = -INFINITY;
                    for (int64_t c2 = 0; c2 < n_kv; ++c2) {
                        if (ggml_fp16_to_fp32(((ggml_fp16_t *) mask->data)[r * n_kv + c2]) == -INFINITY) {
                            sc_d[c2] = sc_q[c2] = -INFINITY;
                            continue;
                        }
                        const uint8_t * kr_q8 = (const uint8_t *) k_q8->data + (size_t) hk * k_q8->nb[2] + (size_t) c2 * k_q8->nb[1];
                        qwen4_dequant_q80_row(kr_q8, kf_d, DK);
                        const ggml_fp16_t * kr_f16 = (const ggml_fp16_t *) k->data + hk * DK * n_kv + c2 * DK;
                        double dd = 0.0, dq = 0.0;
                        for (int64_t i = 0; i < DK; ++i) {
                            dd += (double) pq[i] * (double) kf_d[i];
                            dq += (double) pq[i] * (double) ggml_fp16_to_fp32(kr_f16[i]);
                        }
                        sc_d[c2] = dd * scale;
                        sc_q[c2] = dq * scale;
                        Md = std::max(Md, sc_d[c2]);
                        Mq = std::max(Mq, sc_q[c2]);
                    }
                    double Sd = 0.0, Sq = 0.0;
                    std::fill(o_d.begin(), o_d.end(), 0.0);
                    std::fill(o_q.begin(), o_q.end(), 0.0);
                    for (int64_t c2 = 0; c2 < n_kv; ++c2) {
                        if (sc_d[c2] == -INFINITY) continue;
                        const double wd = std::exp(sc_d[c2] - Md);
                        const double wq = std::exp(sc_q[c2] - Mq);
                        Sd += wd;
                        Sq += wq;
                        const uint8_t * vr_q8 = (const uint8_t *) v_q8->data + (size_t) hk * v_q8->nb[2] + (size_t) c2 * v_q8->nb[1];
                        qwen4_dequant_q80_row(vr_q8, vf_d, DK);
                        const ggml_fp16_t * vr_f16 = (const ggml_fp16_t *) v->data + hk * DK * n_kv + c2 * DK;
                        for (int64_t i = 0; i < DK; ++i) {
                            o_d[i] += wd * (double) vf_d[i];
                            o_q[i] += wq * (double) ggml_fp16_to_fp32(vr_f16[i]);
                        }
                    }
                    const size_t base = (size_t) r * DK * nh_test + (size_t) h * DK;
                    for (int64_t i = 0; i < DK; ++i) {
                        err_q8_kernel = std::max(err_q8_kernel, std::fabs(q8_t1[base + i] - o_d[i] / Sd));
                        err_q8_quant = std::max(err_q8_quant, std::fabs(q8_t1[base + i] - o_q[i] / Sq));
                    }
                }
            }
            std::fprintf(stderr, "fg_selftest_attn q8_0 nh=%lld: inv %d, vs deq-f64 %.3e, vs f16-f64 %.3e\n",
                         (long long) nh_test, (int) inv_ok, err_q8_kernel, err_q8_quant);
            const double max_kern = (nh_test == 16) ? 5e-4 : 1e-5;
            if (!inv_ok || err_q8_kernel > max_kern || err_q8_quant > 5e-3) q8_ok = false;
            // Also test compact I32 selector (exercises 4-token query-tiled qwen4_attn_block_gqa_qt4) bitwise vs f16-mask path.
            if (nh_test == 16 && n_rows >= 4) {
                ggml_tensor * csel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1 + n_kv, n_rows);
                for (int64_t r = 0; r < n_rows; ++r) {
                    int32_t * dst_r = (int32_t *) ((char *) csel->data + (size_t) r * csel->nb[1]);
                    int32_t na = 0;
                    for (int64_t c2 = 0; c2 < n_kv; ++c2) {
                        if (ggml_fp16_to_fp32(((ggml_fp16_t *) mask->data)[r * n_kv + c2]) != -INFINITY) {
                            dst_r[1 + na++] = (int32_t) c2;
                        }
                    }
                    dst_r[0] = na;
                }
                auto run_csel = [&](int nth) {
                    ggml_tensor * qv = ggml_view_3d(ctx, q, DK, n_rows, nh_test, q->nb[1], q->nb[2], 0);
                    ggml_tensor * inputs[] = {qv, k_q8, v_q8, csel};
                    ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, DK, nh_test, n_rows, 1, inputs, 4, qwen4_attention, GGML_N_TASKS_MAX, nullptr);
                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, out);
                    ggml_graph_compute_with_ctx(ctx, gf, nth);
                    return std::vector<float>((float *) out->data, (float *) out->data + ggml_nelements(out));
                };
                const auto cs1 = run_csel(1), cs8 = run_csel(8);
                const bool qt4_ok = std::memcmp(cs1.data(), q8_t1.data(), q8_t1.size() * 4) == 0 &&
                                    std::memcmp(cs8.data(), q8_t1.data(), q8_t1.size() * 4) == 0;
                std::fprintf(stderr, "fg_selftest_attn q8_0 qt4 compact-sel bitwise: %d\n", (int) qt4_ok);
                if (!qt4_ok) q8_ok = false;

                // Mixed Q8_0 K + Q4_0 V cache selftest (opt-in --oxe-kv-quant q4_0):
                // checks thread/block-split/qt4 bitwise invariance + kernel accuracy vs dequantized Q4_0 f64 ref.
                ggml_tensor * v_q4c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, gqa_w, n_kv);
                {
                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_q4c, v_f32, idxs));
                    ggml_graph_compute_with_ctx(ctx, gf, 4);
                }
                ggml_tensor * v_q4 = ggml_permute(ctx, ggml_view_4d(ctx, v_q4c, DK, NKV, n_kv, 1,
                                                   ggml_row_size(GGML_TYPE_Q4_0, DK), ggml_row_size(GGML_TYPE_Q4_0, gqa_w),
                                                   ggml_row_size(GGML_TYPE_Q4_0, gqa_w * n_kv), 0), 0, 2, 1, 3);
                auto run_q4 = [&](int nth, int r0, int nr, ggml_tensor * m_in, void * ud) {
                    ggml_tensor * qv = ggml_view_3d(ctx, q, DK, nr, nh_test, q->nb[1], q->nb[2], r0 * q->nb[1]);
                    ggml_tensor * mv = ggml_view_2d(ctx, m_in, m_in->ne[0], nr, m_in->nb[1], r0 * m_in->nb[1]);
                    ggml_tensor * inputs[] = {qv, k_q8, v_q4, mv};
                    ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, DK, nh_test, nr, 1, inputs, 4, qwen4_attention, GGML_N_TASKS_MAX, ud);
                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, out);
                    ggml_graph_compute_with_ctx(ctx, gf, nth);
                    return std::vector<float>((float *) out->data, (float *) out->data + ggml_nelements(out));
                };
                const auto q4_t1 = run_q4(1, 0, n_rows, mask, nullptr);
                const auto q4_t8 = run_q4(8, 0, n_rows, mask, nullptr);
                const auto q4_sp = run_q4(8, n_rows - 1, 1, mask, &shared_q8);
                const auto q4_cs = run_q4(8, 0, n_rows, csel, nullptr);
                const bool q4_inv = std::memcmp(q4_t1.data(), q4_t8.data(), q4_t1.size() * 4) == 0 &&
                                    std::memcmp(q4_sp.data(), q4_t1.data() + last_off, q4_sp.size() * 4) == 0 &&
                                    std::memcmp(q4_cs.data(), q4_t1.data(), q4_t1.size() * 4) == 0;
                double err_q4_kern = 0.0;
                for (int64_t r = 0; r < n_rows; ++r) {
                    for (int64_t h = 0; h < nh_test; ++h) {
                        const int64_t hk = h / (nh_test / NKV);
                        const float * pq = (const float *) q->data + h * DK * n_rows + r * DK;
                        double Md = -INFINITY;
                        for (int64_t c2 = 0; c2 < n_kv; ++c2) {
                            if (ggml_fp16_to_fp32(((ggml_fp16_t *) mask->data)[r * n_kv + c2]) == -INFINITY) {
                                sc_d[c2] = -INFINITY;
                                continue;
                            }
                            const uint8_t * kr_q8 = (const uint8_t *) k_q8->data + (size_t) hk * k_q8->nb[2] + (size_t) c2 * k_q8->nb[1];
                            qwen4_dequant_q80_row(kr_q8, kf_d, DK);
                            double dd = 0.0;
                            for (int64_t i = 0; i < DK; ++i) dd += (double) pq[i] * (double) kf_d[i];
                            sc_d[c2] = dd * scale;
                            if (sc_d[c2] > Md) Md = sc_d[c2];
                        }
                        double Sd = 0.0;
                        std::fill(o_d.begin(), o_d.end(), 0.0);
                        for (int64_t c2 = 0; c2 < n_kv; ++c2) {
                            if (sc_d[c2] == -INFINITY) continue;
                            const double wd = std::exp(sc_d[c2] - Md);
                            Sd += wd;
                            const uint8_t * vr_q4 = (const uint8_t *) v_q4->data + (size_t) hk * v_q4->nb[2] + (size_t) c2 * v_q4->nb[1];
                            qwen4_dequant_q40_row(vr_q4, vf_d, DK);
                            for (int64_t i = 0; i < DK; ++i) o_d[i] += wd * (double) vf_d[i];
                        }
                        for (int64_t i = 0; i < DK; ++i) {
                            const double ref = Sd > 0.0 ? o_d[i] / Sd : 0.0;
                            const double got = q4_t1[(r * nh_test + h) * DK + i];
                            err_q4_kern = std::max(err_q4_kern, std::abs(got - ref));
                        }
                    }
                }
                std::fprintf(stderr, "fg_selftest_attn q8_0+q4_0v nh=16: inv+qt4 %d, vs deq-f64 %.3e\n", (int) q4_inv, err_q4_kern);
                if (!q4_inv || err_q4_kern > 5e-4) q8_ok = false;
            }
        }
    }

    // Model-free parity test for fg_qsa_select_op vs ggml_get_rows + ggml_lightning_indexer + ggml_top_k + ggml_top_k_mask
    bool qsa_ok = true;
    {
        for (int64_t n_kv_t : {(int64_t) 128, (int64_t) 4096}) {
            const int64_t n_pool_t = n_kv_t / KPOOL;
            const int64_t n_top_t = std::min<int64_t>(n_pool_t, IDX_TOP_K / KPOOL);
            const int64_t n_sel_t = KPOOL * n_top_t + (KPOOL - 1);
            for (int64_t nt_t : {(int64_t) 1, (int64_t) 3, (int64_t) 6}) {
                const size_t qmem = 64u << 20;
                std::vector<uint8_t> qbuf(qmem);
                ggml_context * qc = ggml_init({qmem, qbuf.data(), false});
                ggml_tensor * ik_full = ggml_new_tensor_2d(qc, GGML_TYPE_F16, 2 * IDX_D, n_kv_t);
                ggml_tensor * pooled_st = ggml_view_2d(qc, ik_full, IDX_D, n_kv_t, ik_full->nb[1], ggml_row_size(GGML_TYPE_F16, IDX_D));
                ggml_tensor * iq = ggml_new_tensor_3d(qc, GGML_TYPE_F32, IDX_D, IDX_H, nt_t);
                ggml_tensor * pcells = ggml_new_tensor_1d(qc, GGML_TYPE_I32, n_pool_t);
                ggml_tensor * pmask = ggml_new_tensor_2d(qc, GGML_TYPE_F16, n_pool_t, nt_t);
                ggml_tensor * pidxs = ggml_new_tensor_2d(qc, GGML_TYPE_I32, KPOOL, n_pool_t);
                ggml_tensor * tidxs = ggml_new_tensor_2d(qc, GGML_TYPE_I32, KPOOL - 1, nt_t);
                uint32_t qs = 0x13572468u ^ (uint32_t) (n_kv_t * 31 + nt_t);
                auto qrf = [&] { qs = qs * 1664525u + 1013904223u; return (float) ((int32_t) qs >> 16) / 16384.0f; };
                for (int64_t c2 = 0; c2 < n_kv_t; ++c2) {
                    auto * dst_k = (ggml_fp16_t *) ((char *) ik_full->data + (size_t) c2 * ik_full->nb[1]) + IDX_D;
                    for (int64_t i = 0; i < IDX_D; ++i) dst_k[i] = ggml_fp32_to_fp16(qrf());
                }
                for (int64_t i = 0; i < ggml_nelements(iq); ++i) ((float *) iq->data)[i] = qrf();
                for (int64_t ip = 0; ip < n_pool_t; ++ip) {
                    ((int32_t *) pcells->data)[ip] = (int32_t) (ip * KPOOL + KPOOL - 1);
                    for (int k2 = 0; k2 < KPOOL; ++k2) ((int32_t *) pidxs->data)[ip * KPOOL + k2] = (int32_t) (ip * KPOOL + k2);
                }
                const ggml_fp16_t h0 = ggml_fp32_to_fp16(0.0f), hinf = ggml_fp32_to_fp16(-INFINITY);
                for (int64_t t = 0; t < nt_t; ++t) {
                    const int64_t rank = n_kv_t - nt_t + t;
                    const int64_t nv = (rank + 1) / KPOOL;
                    auto * row = (ggml_fp16_t *) pmask->data + t * n_pool_t;
                    for (int64_t ip = 0; ip < n_pool_t; ++ip) row[ip] = ip < nv ? h0 : hinf;
                    const int64_t ntail = (rank + 1) % KPOOL;
                    for (int k2 = 0; k2 < KPOOL - 1; ++k2)
                        ((int32_t *) tidxs->data)[t * (KPOOL - 1) + k2] = k2 < ntail ? (int32_t) (rank - k2) : (int32_t) n_kv_t;
                }
                // Reference ggml path
                ggml_tensor * ref_pooled = ggml_reshape_3d(qc, ggml_get_rows(qc, pooled_st, pcells), IDX_D, 1, n_pool_t);
                ggml_tensor * ref_w = ggml_fill(qc, ggml_new_tensor_2d(qc, GGML_TYPE_F32, IDX_H, nt_t), 1.0f / sqrtf((float) IDX_D));
                ggml_tensor * ref_score = ggml_lightning_indexer(qc, iq, ref_pooled, ref_w, pmask);
                ggml_tensor * ref_topk = ggml_top_k(qc, ref_score, n_top_t);
                ggml_tensor * ref_keep = ggml_fill(qc, ggml_new_tensor_1d(qc, GGML_TYPE_F16, n_kv_t), 0.0f);
                ggml_tensor * ref_sel = ggml_top_k_mask(qc, ref_keep, ref_topk, ref_score, pidxs, tidxs);
                ggml_cgraph * gf_ref = ggml_new_graph(qc);
                ggml_build_forward_expand(gf_ref, ref_sel);
                ggml_graph_compute_with_ctx(qc, gf_ref, 4);

                // Fused fg_qsa_select_op at nth = 1 and nth = 8
                Qwen4AttnShared qsh;
                auto run_sel = [&](int nth_t) {
                    ggml_tensor * qa[6] = {pooled_st, iq, pcells, pmask, pidxs, tidxs};
                    ggml_tensor * out = ggml_custom_4d(qc, GGML_TYPE_I32, 1 + n_sel_t, nt_t, 1, 1,
                                                       qa, 6, fg_qsa_select_op, GGML_N_TASKS_MAX, &qsh);
                    ((int32_t *) out->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = (int32_t) n_kv_t;
                    ((int32_t *) out->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 2] = (int32_t) n_top_t;
                    ggml_cgraph * gf2 = ggml_new_graph(qc);
                    ggml_build_forward_expand(gf2, out);
                    ggml_graph_compute_with_ctx(qc, gf2, nth_t);
                    return std::vector<int32_t>((int32_t *) out->data, (int32_t *) out->data + ggml_nelements(out));
                };
                const auto got1 = run_sel(1);
                const auto got8 = run_sel(8);
                if (got1 != got8) {
                    std::fprintf(stderr, "fg_selftest_attn qsa nth=1 vs nth=8 mismatch (n_kv=%lld nt=%lld)\n",
                                 (long long) n_kv_t, (long long) nt_t);
                    qsa_ok = false;
                }
                for (int64_t t = 0; t < nt_t; ++t) {
                    std::vector<int32_t> ref_pos;
                    std::vector<float> ref_bias;
                    const auto * allowed = (const ggml_fp16_t *) ((const char *) ref_sel->data + (size_t) t * ref_sel->nb[1]);
                    qwen4_scan_active_mask(allowed, n_kv_t, ref_pos, ref_bias);
                    const int32_t * row = got8.data() + (size_t) t * (size_t) (1 + n_sel_t);
                    const int64_t na = row[0];
                    if (na != (int64_t) ref_pos.size() ||
                        (na > 0 && std::memcmp(row + 1, ref_pos.data(), (size_t) na * sizeof(int32_t)) != 0)) {
                        std::fprintf(stderr, "fg_selftest_attn qsa ref mismatch (n_kv=%lld nt=%lld t=%lld: got %lld vs ref %zu)\n",
                                     (long long) n_kv_t, (long long) nt_t, (long long) t, (long long) na, ref_pos.size());
                        qsa_ok = false;
                    }
                }
                ggml_free(qc);
            }
        }
        std::fprintf(stderr, "fg_selftest_attn qsa_select: ok %d\n", (int) qsa_ok);
    }

    ggml_free(ctx);
    return thr_same && row_same && two_ok && q8_ok && qsa_ok && maxd <= 2e-3 * std::max(1.0, maxv) && err_precise <= 1e-5 && err_qwen4 <= 1e-5 ? 0 : 1;
}


// compact state for persistence: KV / indexer rows of the cells < pos (cells are positions) + the
// recurrent tensors whole. Token history is the caller's (fg_ctx_get_tokens / fg_ctx_set_tokens).
static void compact_walk(fg_ctx * c, uint32_t pos, const std::function<void(char *, size_t)> & f) {
    const size_t n_pool = (size_t) (pos / KPOOL);
    for (int il = 0; il < N_LAYER; ++il) {
        if (c->k_l[il]) f((char *) c->k_l[il]->data, (size_t) pos * c->k_l[il]->nb[1]);
        if (c->v_l[il]) f((char *) c->v_l[il]->data, (size_t) pos * c->v_l[il]->nb[1]);
        if (c->ik_l[il]) {
            f((char *) c->ik_l[il]->data, (size_t) pos * c->ik_l[il]->nb[1]);
        } else if (c->pk_l[il]) {
            f((char *) c->pk_l[il]->data, n_pool * c->pk_l[il]->nb[1]);
        }
    }
    for (const auto & e : recurrent_slices(c)) f((char *) e.first, e.second);
}
size_t fg_ctx_compact_bytes(fg_ctx * c, uint32_t pos) {
    size_t n = 0;
    compact_walk(c, pos, [&](char *, size_t b) { n += b; });
    return n;
}
void fg_ctx_save_compact(fg_ctx * c, void * buf) {
    char * p = (char *) buf;
    compact_walk(c, (uint32_t) c->toks.size(), [&](char * d, size_t b) { std::memcpy(p, d, b); p += b; });
}
// FP-2 (v0.1.3): the bytes of fg_ctx_save_compact region by region through `cb` (no buffer of the whole state);
// stops at the first non-zero return of `cb` and returns it.
int fg_ctx_save_compact_cb(fg_ctx * c, int (*cb)(void * user, const char * data, size_t n), void * user) {
    int rc = 0;
    compact_walk(c, (uint32_t) c->toks.size(), [&](char * d, size_t b) {
        if (rc == 0) rc = cb(user, d, b);
    });
    return rc;
}
int fg_ctx_load_compact(fg_ctx * c, const void * buf, uint32_t pos) {
    if (pos > c->n_ctx) return -1;
    c->gdn_bank = 0;
    const char * p = (const char *) buf;
    compact_walk(c, pos, [&](char * d, size_t b) { std::memcpy(d, p, b); p += b; });
    const uint32_t n_pool = pos / KPOOL;
    const size_t off_pool = ggml_row_size(GGML_TYPE_F16, IDX_D);
    for (int il = 0; il < c->m->shape.layers; ++il) {
        if (!c->pk_l[il] || !c->ik_l[il]) continue;
        const char * ik_base = (const char *) c->ik_l[il]->data;
        const size_t ik_nb1 = c->ik_l[il]->nb[1];
        char * pk_base = (char *) c->pk_l[il]->data;
        const size_t pk_nb1 = c->pk_l[il]->nb[1];
        for (uint32_t ip = 0; ip < n_pool; ++ip) {
            const size_t rep = (size_t) ip * KPOOL + (KPOOL - 1);
            std::memcpy(pk_base + (size_t) ip * pk_nb1, ik_base + rep * ik_nb1 + off_pool, pk_nb1);
        }
    }
    return 0;
}

int32_t fg_vec_dot_type(int32_t type) { return (int32_t) ggml_get_type_traits_cpu((ggml_type) type)->vec_dot_type; }
size_t fg_row_size(int32_t type, int64_t n) { return ggml_row_size((ggml_type) type, n); }
void fg_from_float(int32_t vdt, const float * x, void * y, int64_t n) { ggml_get_type_traits_cpu((ggml_type) vdt)->from_float(x, y, n); }
void fg_vec_dot(int32_t type, int n, float * s, const void * x, const void * y) {
    ggml_get_type_traits_cpu((ggml_type) type)->vec_dot(n, s, 0, x, 0, y, 0, 1);
}


// ---- S-b executor (fg_options.executor): the cached one-token graph run by production ggml's own op functions in one
// OpenMP region, with a barrier only where needed. Every thread runs every scheduled node in graph order with ggml's
// (ith, nth) partition, so each op computes exactly what it computes under ggml_graph_compute: same bits. A barrier
// goes before node j iff j reads a byte range written since the last barrier, writes a range read or written since
// then, or j touches shared state (the work buffer / the threadpool's chunk counter) after another such node did.
// Fusion follows ggml_cpu_try_fuse_ops (RMS_NORM + MUL) exactly. Unknown ops => the graph falls back to ggml.
static bool ex_supported(ggml_op op) {
    switch (op) {
#define FG_CASE(name) case GGML_OP_##name:
        FG_CASE(DUP) FG_CASE(ADD) FG_CASE(ADD1) FG_CASE(SUB) FG_CASE(MUL) FG_CASE(DIV) FG_CASE(SQR) FG_CASE(SQRT) FG_CASE(LOG)
        FG_CASE(SUM) FG_CASE(SUM_ROWS) FG_CASE(MEAN) FG_CASE(ARGMAX) FG_CASE(REPEAT) FG_CASE(CONCAT) FG_CASE(NORM)
        FG_CASE(RMS_NORM) FG_CASE(L2_NORM) FG_CASE(MUL_MAT) FG_CASE(SCALE) FG_CASE(SET) FG_CASE(CPY) FG_CASE(CONT)
        FG_CASE(GET_ROWS) FG_CASE(SET_ROWS) FG_CASE(SOFT_MAX) FG_CASE(ROPE) FG_CASE(CLAMP) FG_CASE(ARGSORT) FG_CASE(TOP_K)
        FG_CASE(FILL) FG_CASE(FLASH_ATTN_EXT) FG_CASE(SSM_CONV) FG_CASE(UNARY) FG_CASE(GLU) FG_CASE(GATED_DELTA_NET)
        FG_CASE(LIGHTNING_INDEXER) FG_CASE(DSV4_HC_COMB) FG_CASE(DSV4_HC_PRE) FG_CASE(DSV4_HC_POST) FG_CASE(TOP_K_MASK)
        FG_CASE(IM2COL) FG_CASE(CUSTOM)
#undef FG_CASE
            return true;
        default:
            return false;
    }
}

static void ex_forward(ggml_compute_params * p, ggml_tensor * t) {
    if (ggml_cpu_extra_compute_forward(p, t)) return;
    switch (t->op) {
#define FG_CALL(NAME, name) case GGML_OP_##NAME: ggml_compute_forward_##name(p, t); break;
        FG_CALL(DUP, dup) FG_CALL(ADD, add) FG_CALL(ADD1, add1) FG_CALL(SUB, sub) FG_CALL(MUL, mul) FG_CALL(DIV, div)
        FG_CALL(SQR, sqr) FG_CALL(SQRT, sqrt) FG_CALL(LOG, log) FG_CALL(SUM, sum) FG_CALL(SUM_ROWS, sum_rows) FG_CALL(MEAN, mean)
        FG_CALL(ARGMAX, argmax) FG_CALL(REPEAT, repeat) FG_CALL(CONCAT, concat) FG_CALL(NORM, norm) FG_CALL(RMS_NORM, rms_norm)
        FG_CALL(L2_NORM, l2_norm) FG_CALL(MUL_MAT, mul_mat) FG_CALL(SCALE, scale) FG_CALL(SET, set) FG_CALL(CPY, cpy)
        FG_CALL(CONT, cont) FG_CALL(GET_ROWS, get_rows) FG_CALL(SET_ROWS, set_rows) FG_CALL(SOFT_MAX, soft_max)
        FG_CALL(ROPE, rope) FG_CALL(CLAMP, clamp) FG_CALL(ARGSORT, argsort) FG_CALL(TOP_K, top_k) FG_CALL(FILL, fill)
        FG_CALL(FLASH_ATTN_EXT, flash_attn_ext) FG_CALL(SSM_CONV, ssm_conv) FG_CALL(UNARY, unary) FG_CALL(GLU, glu)
        FG_CALL(GATED_DELTA_NET, gated_delta_net) FG_CALL(LIGHTNING_INDEXER, lightning_indexer)
        FG_CALL(DSV4_HC_COMB, dsv4_hc_comb) FG_CALL(DSV4_HC_PRE, dsv4_hc_pre) FG_CALL(DSV4_HC_POST, dsv4_hc_post)
        FG_CALL(TOP_K_MASK, top_k_mask) FG_CALL(IM2COL, im2col) FG_CALL(CUSTOM, custom)
#undef FG_CALL
        default: GGML_ABORT("fg executor: unsupported op %s", ggml_op_desc(t));
    }
}

// ops that never touch the shared work buffer or the threadpool (checked against ops.cpp at eae95db: no wdata /
// threadpool / ggml_barrier use in these paths); everything else is "shared" and serialised against each other
static bool ex_pure(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_ADD: case GGML_OP_ADD1: return !ggml_is_quantized(t->src[0]->type);
        case GGML_OP_DUP: case GGML_OP_CPY: case GGML_OP_CONT: return !ggml_is_quantized(t->type);
        case GGML_OP_SUB: case GGML_OP_MUL: case GGML_OP_DIV: case GGML_OP_SQR: case GGML_OP_SQRT: case GGML_OP_LOG:
        case GGML_OP_SUM_ROWS: case GGML_OP_REPEAT: case GGML_OP_CONCAT: case GGML_OP_NORM: case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM: case GGML_OP_SCALE: case GGML_OP_GET_ROWS: case GGML_OP_CLAMP: case GGML_OP_ARGSORT:
        case GGML_OP_FILL: case GGML_OP_SSM_CONV: case GGML_OP_UNARY: case GGML_OP_GLU: case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE: case GGML_OP_DSV4_HC_POST: case GGML_OP_TOP_K_MASK:
        case GGML_OP_SET_ROWS: case GGML_OP_IM2COL: case GGML_OP_ROPE:
            return true;
        case GGML_OP_CUSTOM: {
            // Only stateless pure custom ops with no internal cross-thread barrier or hidden state mutation.
            // All NPU async ops, expert batch/fetch ops, PLE async ops, in-place recurrent/indexer writers,
            // qwen4_attention/qsa_select (shared scratch), and fuse_* (FuseBarrier) stay shared (serialized).
            ggml_custom_op_t fun = nullptr;
            std::memcpy(&fun, t->op_params, sizeof(fun));
            return fun == repack_mm_op || fun == repack_pack_op ||
                   fun == bf16_mm_op || fun == bf16_pack_op ||
                   fun == mm_cols_op || fun == repack_moe_op ||
                   fun == fg_gdn_alpha_gate_op || fun == fg_tok_embd_op ||
                   fun == fg_ple_conv_silu_op || fun == fg_ssm_conv_tree_op ||
                   fun == attn_part_op ||
                   fun == attn_merge_op || fun == fg_pf_attn_fused_op ||
                   fun == expert_trampoline<FG_EXP_UP> ||
                   fun == expert_trampoline<FG_EXP_GATE> ||
                   fun == expert_trampoline<FG_EXP_DOWN>
#if defined(__ARM_NEON)
                || fun == fg_rms_norm_mul_op || fun == fg_hc_norm_inject_op ||
                   fun == fg_hc_post_op || fun == fg_hc_post_ffn_op ||
                   fun == fg_hc_post_norm_inject_op || fun == fg_hc_post_ffn_norm_inject_op ||
                   fun == fg_hc_pre_gated_op || fun == fg_l2_norm_op ||
                   fun == fg_scale_silu_op || fun == fg_sigmoid_op ||
                   fun == fg_mul_sigmoid_op || fun == fg_norm_gated_op ||
                   fun == fg_moe_combine_op || fun == fg_ssm_beta_alpha_op
#endif
                   ;
        }
        default:
            return false;
    }
}

static bool ex_is_noop(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

#if defined(__linux__)
struct OxeClusterStride {
    bool enabled = false;
    int n_allowed = 0;
    cpu_set_t orig_mask{};
    std::vector<int> cpus;
};

static const OxeClusterStride & oxe_cluster_stride() {
    static const OxeClusterStride info = []() {
        OxeClusterStride out;
        const char * env = std::getenv("OXE_CLUSTER_STRIDE");
        if (env) {
            std::string v(env);
            for (char & ch : v) ch = (char) std::tolower((unsigned char) ch);
            if (v == "0" || v == "false" || v == "off" || v == "no") return out;
        }
        CPU_ZERO(&out.orig_mask);
        if (sched_getaffinity(0, sizeof(out.orig_mask), &out.orig_mask) != 0) return out;
        std::vector<int> allowed;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &out.orig_mask)) allowed.push_back(cpu);
        }
        out.n_allowed = (int) allowed.size();
        if (out.n_allowed < 2) return out;
        std::map<int, std::vector<int>> clusters;
        for (int cpu : allowed) {
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index2/shared_cpu_list", cpu);
            FILE * f = std::fopen(path, "r");
            if (!f) return out;
            char buf[256] = {};
            const size_t nread = std::fread(buf, 1, sizeof(buf) - 1, f);
            std::fclose(f);
            if (nread == 0) return out;
            int min_cpu = -1;
            const char * p = buf;
            while (*p) {
                while (*p && !std::isdigit((unsigned char) *p)) ++p;
                if (!*p) break;
                int a = 0;
                while (std::isdigit((unsigned char) *p)) { a = a * 10 + (*p - '0'); ++p; }
                if (min_cpu < 0 || a < min_cpu) min_cpu = a;
                if (*p == '-') {
                    ++p;
                    int b = 0;
                    while (std::isdigit((unsigned char) *p)) { b = b * 10 + (*p - '0'); ++p; }
                    if (b < min_cpu) min_cpu = b;
                }
            }
            if (min_cpu < 0) return out;
            clusters[min_cpu].push_back(cpu);
        }
        if (clusters.size() < 2) return out;
        size_t max_len = 0;
        for (const auto & kv : clusters) max_len = std::max(max_len, kv.second.size());
        out.cpus.reserve(allowed.size());
        for (size_t round = 0; round < max_len; ++round) {
            for (const auto & kv : clusters) {
                if (round < kv.second.size()) out.cpus.push_back(kv.second[round]);
            }
        }
        out.enabled = (out.cpus.size() == allowed.size());
        return out;
    }();
    return info;
}
#endif

static void ex_build(fg_ctx * c, ggml_cgraph * gf, int nth) {
    auto & d = *c->cur_dc;
    d.ex_built = true;
    d.ex_ok = false;
    d.ex_node.clear();
    d.ex_fused.clear();
    d.ex_barrier.clear();
    const int nn = ggml_graph_n_nodes(gf);
    // use counts as ggml_visit_parents counts them: one per src slot of every node
    std::unordered_map<const ggml_tensor *, int> uses;
    for (int i = 0; i < nn; ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        for (int k = 0; k < GGML_MAX_SRC; ++k)
            if (t->src[k]) uses[t->src[k]]++;
    }
    static const bool no_fusion = [] { const char * e = getenv("GGML_CPU_DISABLE_FUSION"); return e && atoi(e) == 1; }();
    struct R { uintptr_t a, b; };
    std::vector<R> rd, wr;
    bool shared_since = false, first = true;
    auto overlap = [](const std::vector<R> & v, uintptr_t a, uintptr_t b) {
        for (const R & r : v)
            if (a < r.b && r.a < b) return true;
        return false;
    };
    auto rng = [](const ggml_tensor * t) { const uintptr_t a = (uintptr_t) t->data; return R{a, a + ggml_nbytes(t)}; };
    int barriers = 0;
    for (int i = 0; i < nn; ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (ex_is_noop(t->op) || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(t)) continue;
        if (!ex_supported(t->op)) return; // fall back to ggml for this graph
        int fused = -1;
        if (!no_fusion && t->op == GGML_OP_RMS_NORM && i + 1 < nn) {
            ggml_tensor * m = ggml_graph_node(gf, i + 1);
            auto it = uses.find(t);
            const bool one_use = it != uses.end() && it->second == 1 && !t->view_src && !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
            if (m->op == GGML_OP_MUL && (m->flags & GGML_TENSOR_FLAG_COMPUTE) && one_use && (m->src[0] == t || m->src[1] == t) &&
                ggml_are_same_shape(m, t)) {
                const ggml_tensor * w = m->src[0] == t ? m->src[1] : m->src[0];
                if (t->src[0]->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && w->ne[0] == t->ne[0] &&
                    w->nb[0] == sizeof(float))
                    fused = i + 1;
            }
        }
        std::vector<R> r_in, w_out;
        for (int k = 0; k < GGML_MAX_SRC; ++k)
            if (t->src[k] && t->src[k]->data) r_in.push_back(rng(t->src[k]));
        w_out.push_back(rng(t));
        if (t->op == GGML_OP_CUSTOM) {
            ggml_custom_op_t fun = nullptr;
            std::memcpy(&fun, t->op_params, sizeof(fun));
            if (fun == expert_inplace_trampoline<FG_EXP_BATCH_HMX_COLLECT> ||
                fun == expert_inplace_trampoline<FG_EXP_BATCH_TAIL>) {
                if (t->src[3] && t->src[3]->data) w_out.push_back(rng(t->src[3]));
            } else if (fun == fg_qsa_k_write_and_pool_op) {
                if (t->src[1] && t->src[1]->data) w_out.push_back(rng(t->src[1]));
            } else if (fun == fg_qsa_pool_write_op) {
                if (t->src[0] && t->src[0]->data) w_out.push_back(rng(t->src[0]));
                if (t->src[3] && t->src[3]->data) w_out.push_back(rng(t->src[3]));
            }
#if defined(__ARM_NEON)
            else if (fun == fg_ssm_conv_silu_op || fun == fg_ssm_conv_silu_l2_op) {
                if (t->src[1] && t->src[1]->data) w_out.push_back(rng(t->src[1]));
            } else if (fun == fg_gdn_x4_op) {
                if (t->src[5] && t->src[5]->data) w_out.push_back(rng(t->src[5]));
            }
#endif
        }
        bool shared = !ex_pure(t);
        if (fused >= 0) {
            ggml_tensor * m = ggml_graph_node(gf, fused);
            for (int k = 0; k < GGML_MAX_SRC; ++k)
                if (m->src[k] && m->src[k] != t && m->src[k]->data) r_in.push_back(rng(m->src[k]));
            w_out.push_back(rng(m));
        }
        bool need = first; // the inputs were written by the host before the region: no barrier needed, but keep node 0 simple
        need = false;
        for (const R & r : r_in) need |= overlap(wr, r.a, r.b);
        for (const R & r : w_out) need |= overlap(wr, r.a, r.b) || overlap(rd, r.a, r.b);
        need |= shared && shared_since;
        if (need) {
            rd.clear();
            wr.clear();
            shared_since = false;
            ++barriers;
        }
        first = false;
        rd.insert(rd.end(), r_in.begin(), r_in.end());
        wr.insert(wr.end(), w_out.begin(), w_out.end());
        shared_since |= shared;
        d.ex_node.push_back(i);
        d.ex_fused.push_back(fused);
        d.ex_barrier.push_back(need);
        if (fused >= 0) ++i;
    }
    // work buffer and the threadpool whose n_graph (= nth) ggml_barrier and mul_mat's chunk counter read
    if (!c->ex_tp || c->ex_tp_nth != nth) {
        if (c->ex_tp) ggml_threadpool_free(c->ex_tp);
        ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
#if defined(__linux__)
        cpu_set_t saved_ex_tp_mask{};
        CPU_ZERO(&saved_ex_tp_mask);
        const bool have_ex_tp_mask = (sched_getaffinity(0, sizeof(saved_ex_tp_mask), &saved_ex_tp_mask) == 0);
        const auto & stride = oxe_cluster_stride();
        if (stride.enabled && nth > 0 && nth < stride.n_allowed && (int) stride.cpus.size() >= nth) {
            for (int i = 0; i < nth; ++i) {
                const int cpu = stride.cpus[i];
                if (cpu >= 0 && cpu < GGML_MAX_N_THREADS) tpp.cpumask[cpu] = true;
            }
        }
#endif
        c->ex_tp = ggml_threadpool_new(&tpp);
        c->ex_tp_nth = nth;
        // one small compute sets tp->n_graph = nth (ggml_graph_compute does it under OpenMP). It must be a node ggml
        // plans with n_tasks = n_threads (ADD), else the plan runs 1 thread, n_graph becomes 1 and ggml_barrier turns
        // into a no-op inside ggml's ops (selftest: mul_mat read its quantised src1 before it was written)
        std::vector<uint8_t> cm(64 * 1024);
        ggml_init_params cp = {cm.size(), cm.data(), false};
        ggml_context * cc = ggml_init(cp);
        ggml_tensor * x = ggml_new_tensor_1d(cc, GGML_TYPE_F32, 4096);
        std::memset(x->data, 0, ggml_nbytes(x));
        ggml_cgraph * g1 = ggml_new_graph_custom(cc, 1, false);
        ggml_graph_add_node(g1, ggml_add(cc, x, x));
        ggml_cplan cpl = ggml_graph_plan(g1, nth, c->ex_tp);
        GGML_ASSERT(cpl.n_threads == nth && "executor threadpool init must run nth threads");
        std::vector<uint8_t> w(cpl.work_size + 64);
        cpl.work_data = w.data();
        ggml_graph_compute(g1, &cpl);
        ggml_free(cc);
#if defined(__linux__)
        // ggml_graph_compute pins thread 0 to tpp.cpumask; restore caller affinity immediately so
        // subsequent full-machine pools (prefill / sched::Pool) never inherit a restricted mask!
        if (have_ex_tp_mask) {
            sched_setaffinity(0, sizeof(saved_ex_tp_mask), &saved_ex_tp_mask);
        }
#endif
    }
    ggml_cplan cplan = ggml_graph_plan(gf, nth, c->ex_tp);
    if (d.ex_work.size() < cplan.work_size + 64) {
        d.ex_work.resize(cplan.work_size + 64, 0);
    }
    d.ex_nth = nth;
    d.ex_barriers = barriers;
    d.ex_ok = true;
    c->ex_stats[0] += 1;
    c->ex_stats[1] = (double) d.ex_node.size();
    c->ex_stats[2] = barriers;
}

static std::string node_kind(const ggml_tensor * t) {
    std::string kind = t->name;
    const size_t dash = kind.rfind('-');
    if (dash != std::string::npos && dash + 1 < kind.size() && std::isdigit((unsigned char) kind[dash + 1])) kind.resize(dash);
    if (kind.empty() || kind.rfind("node_", 0) == 0 || kind.find("(view)") != std::string::npos ||
        kind.find("(reshaped)") != std::string::npos || kind.find("(permuted)") != std::string::npos ||
        kind.find("(copy") != std::string::npos)
        kind = std::string("op:") + ggml_op_desc(t);
    return kind;
}

static bool fg_ex_pool_enabled() {
    static const bool on = []() {
        const char * e = std::getenv("OXE_EX_POOL");
        if (!e || !*e) return true;
        std::string v(e);
        for (char & ch : v) ch = (char) std::tolower((unsigned char) ch);
        return !(v == "0" || v == "false" || v == "off" || v == "no");
    }();
    return on;
}

void fg_ctx_set_ex_pool_fn(fg_ctx * c, fg_ex_pool_run_fn fn, void * pool_ud) {
    if (!c) return;
    c->ex_pool_fn = fn;
    c->ex_pool_ud = pool_ud;
}

struct ExRunJob {
    fg_ctx * c;
    fg_ctx::DecCache * d;
    ggml_cgraph * gf;
    int n;
    void * wdata;
    size_t wsize;
    bool tr;
    std::atomic<bool> aborted{false};
    uint64_t * work;
    uint64_t * waitv;
};

// Intercepts GOMP_barrier inside liboxf_flash_graph.a (via `ld -r --wrap=GOMP_barrier` in build.rs)
// so that ggml ops calling ggml_barrier / GOMP_barrier (e.g. mul_mat) synchronize on our pinned
// sched::Pool's ~200 ns spin barrier when running inside ex_run_worker, and delegate unchanged to
// libgomp's GOMP_barrier when running under OpenMP.
extern "C" void __real_GOMP_barrier(void);
static thread_local fg_ex_barrier_fn g_tl_ex_barrier = nullptr;
static thread_local void * g_tl_ex_bctx = nullptr;

extern "C" void __wrap_GOMP_barrier(void) {
    if (g_tl_ex_barrier) {
        g_tl_ex_barrier(g_tl_ex_bctx);
        return;
    }
    __real_GOMP_barrier();
}

static void ex_run_worker(int ith, int nth, fg_ex_barrier_fn barrier, void * bctx, void * ud) {
    struct ExBarrierScope {
        fg_ex_barrier_fn prev_fn;
        void * prev_ctx;
        ExBarrierScope(fg_ex_barrier_fn fn, void * ctx) : prev_fn(g_tl_ex_barrier), prev_ctx(g_tl_ex_bctx) {
            g_tl_ex_barrier = fn;
            g_tl_ex_bctx = ctx;
        }
        ~ExBarrierScope() {
            g_tl_ex_barrier = prev_fn;
            g_tl_ex_bctx = prev_ctx;
        }
    } bar_scope(barrier, bctx);
    auto * job = static_cast<ExRunJob *>(ud);
    auto & d = *job->d;
    fg_ctx * c = job->c;
    ggml_cgraph * gf = job->gf;
    const int n = job->n;
    const bool tr = job->tr;
    ggml_compute_params p = {ith, nth, job->wsize, job->wdata, c->ex_tp, false};
    for (int k = 0; k < n; ++k) {
        if (d.ex_barrier[k]) {
            if (ith == 0 && c->abort_flag && *c->abort_flag) {
                job->aborted.store(true, std::memory_order_relaxed);
            }
            if (tr) {
                const auto b0 = std::chrono::steady_clock::now();
                barrier(bctx);
                job->waitv[(size_t) ith * n + k] += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - b0).count();
            } else {
                barrier(bctx);
            }
            if (job->aborted.load(std::memory_order_relaxed)) break;
        }
        ggml_tensor * t = ggml_graph_node(gf, d.ex_node[k]);
        const auto w0 = tr ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (d.ex_fused[k] >= 0) ggml_compute_forward_rms_norm_mul_fused(&p, t, ggml_graph_node(gf, d.ex_fused[k]));
        else ex_forward(&p, t);
        if (tr) job->work[(size_t) ith * n + k] += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - w0).count();
    }
}

static bool ex_run(fg_ctx * c, ggml_cgraph * gf) {
    auto & d = *c->cur_dc;
    const int nth = d.ex_nth;
    const int n = (int) d.ex_node.size();
    void * wdata = d.ex_work.data();
    const size_t wsize = d.ex_work.size() - 64;
    const bool tr = c->trace != 0;
    // FD-1: per (thread, scheduled node) work and graph-barrier wait in ns; a timestamp pair per node and thread
    thread_local std::vector<uint64_t> work, waitv;
    if (tr) {
        work.assign((size_t) nth * n, 0);
        waitv.assign((size_t) nth * n, 0);
    }
    const auto r0 = std::chrono::steady_clock::now();
    ExRunJob job{c, &d, gf, n, wdata, wsize, tr, {}, tr ? work.data() : nullptr, tr ? waitv.data() : nullptr};
    bool ran_pool = false;
    if (c->ex_pool_fn && fg_ex_pool_enabled()) {
        ran_pool = (c->ex_pool_fn(nth, ex_run_worker, &job, c->ex_pool_ud) == 0);
    }
    if (!ran_pool) {
#if defined(__linux__)
        // Spread sub-socket decode threads (e.g. 8 decode threads on 12-core X Elite ->
        // [0,4,8,1,5,9,2,6]) round-robin across all L2 clusters (36 MiB L2 + all memory fabric ports).
        // Never restrict full-machine prefill (`nth >= n_allowed`), and always restore caller thread 0's
        // affinity on exit so future thread spawns inherit the full process affinity mask.
        static std::atomic<bool> ex_any_worker_pinned{false};
        const auto & ex_stride = oxe_cluster_stride();
        const bool do_stride_pin =
            ex_stride.enabled && nth > 0 && nth < ex_stride.n_allowed && (int) ex_stride.cpus.size() >= nth;
        const bool do_unpin_workers = !do_stride_pin && ex_any_worker_pinned.load(std::memory_order_relaxed);
        cpu_set_t saved_t0_mask{};
        bool have_t0_mask = false;
        if (do_stride_pin) {
            CPU_ZERO(&saved_t0_mask);
            have_t0_mask = (sched_getaffinity(0, sizeof(saved_t0_mask), &saved_t0_mask) == 0);
        }
#endif
#pragma omp parallel num_threads(nth)
        {
            const int ith = omp_get_thread_num();
#if defined(__linux__)
            thread_local int tl_pinned_cpu = -1;
            if (do_stride_pin) {
                const int target_cpu = ex_stride.cpus[ith];
                if (ith == 0 || tl_pinned_cpu != target_cpu) {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    CPU_SET(target_cpu, &set);
                    if (sched_setaffinity(0, sizeof(set), &set) == 0 && ith > 0) {
                        tl_pinned_cpu = target_cpu;
                        ex_any_worker_pinned.store(true, std::memory_order_relaxed);
                    }
                }
            } else if (do_unpin_workers && ith > 0 && tl_pinned_cpu >= 0) {
                sched_setaffinity(0, sizeof(ex_stride.orig_mask), &ex_stride.orig_mask);
                tl_pinned_cpu = -1;
            }
#endif
            ggml_compute_params p = {ith, nth, wsize, wdata, c->ex_tp, false};
            for (int k = 0; k < n; ++k) {
                if (d.ex_barrier[k]) {
                    if (ith == 0 && c->abort_flag && *c->abort_flag) {
                        job.aborted.store(true, std::memory_order_relaxed);
                    }
                    if (tr) {
                        const auto b0 = std::chrono::steady_clock::now();
#pragma omp barrier
                        waitv[(size_t) ith * n + k] += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - b0).count();
                    } else {
#pragma omp barrier
                    }
                    if (job.aborted.load(std::memory_order_relaxed)) break;
                }
                ggml_tensor * t = ggml_graph_node(gf, d.ex_node[k]);
                const auto w0 = tr ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (d.ex_fused[k] >= 0) ggml_compute_forward_rms_norm_mul_fused(&p, t, ggml_graph_node(gf, d.ex_fused[k]));
                else ex_forward(&p, t);
                if (tr) work[(size_t) ith * n + k] += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - w0).count();
            }
        }
#if defined(__linux__)
        if (do_stride_pin && have_t0_mask) {
            sched_setaffinity(0, sizeof(saved_t0_mask), &saved_t0_mask);
        }
#endif
    }
    if (tr) {
        c->tr_region_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
        for (int k = 0; k < n; ++k) {
            double wk = 0, wt = 0;
            for (int i = 0; i < nth; ++i) {
                wk += work[(size_t) i * n + k];
                wt += waitv[(size_t) i * n + k];
            }
            auto & e = c->tr_kinds[node_kind(ggml_graph_node(gf, d.ex_node[k]))];
            e[0] += 1;
            e[1] += wk / nth / 1e6; // mean over threads, ms
            e[2] += wt / nth / 1e6;
        }
        c->tr_tokens += 1;
    }
    return !job.aborted.load(std::memory_order_relaxed);
}


// model-free check of the S-b executor: a decode-shaped synthetic graph (quantised matvecs, RMS_NORM+MUL fusion,
// independent branches, softmax / argsort / get_rows / cpy / concat / unary / glu) computed by ggml_graph_compute and by
// the executor, compared bitwise; 0 = pass. Also reports nodes / barriers of the schedule.
int fg_selftest_exec_with_pool(int nth, fg_ex_pool_run_fn pool_fn, void * pool_ud) {
    const size_t mem = 256u << 20;
    std::vector<uint8_t> buf(mem);
    ggml_init_params ip = {mem, buf.data(), false};
    ggml_context * ctx = ggml_init(ip);
    uint64_t x = 0x2545F4914F6CDD1Dull;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (float) ((x >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; };
    auto f32 = [&](int64_t a, int64_t b) { ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); for (int64_t i = 0; i < a * b; ++i) ((float *) t->data)[i] = rnd(); return t; };
    auto qmat = [&](ggml_type ty, int64_t k, int64_t n) {
        std::vector<float> w(k * n);
        for (auto & v : w) v = rnd() * 0.05f;
        ggml_tensor * t = ggml_new_tensor_2d(ctx, ty, k, n);
        ggml_quantize_chunk(ty, w.data(), t->data, 0, n, k, nullptr);
        return t;
    };
    const int64_t E = 2560;
    ggml_tensor * inp = f32(E, 1), * nw = f32(E, 1);
    ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, inp, 1e-6f), nw);        // fused pair
    ggml_tensor * a = ggml_mul_mat(ctx, qmat(GGML_TYPE_Q8_0, E, 640), xn);
    ggml_tensor * b = ggml_mul_mat(ctx, qmat(GGML_TYPE_Q6_K, E, 640), xn);       // independent of a
    ggml_tensor * g = ggml_swiglu_split(ctx, a, b);
    ggml_tensor * d = ggml_mul_mat(ctx, qmat(GGML_TYPE_Q8_0, 640, E), g);
    ggml_tensor * r = ggml_add(ctx, inp, ggml_scale(ctx, d, 0.5f));
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ((int32_t *) pos->data)[0] = 42;
    ggml_tensor * r_rope_in = ggml_reshape_3d(ctx, r, 128, 20, 1);
    ggml_tensor * r_rope = ggml_rope_ext(ctx, r_rope_in, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * r_flat = ggml_reshape_2d(ctx, r_rope, E, 1);
    ggml_tensor * logits = ggml_mul_mat(ctx, qmat(GGML_TYPE_Q8_0, E, 512), ggml_mul(ctx, ggml_rms_norm(ctx, r_flat, 1e-6f), nw));
    ggml_tensor * probs = ggml_soft_max(ctx, logits);
    ggml_tensor * top = ggml_argsort_top_k(ctx, probs, 10);
    ggml_tensor * rows = ggml_get_rows(ctx, ggml_reshape_2d(ctx, f32(E, 512), E, 512), top);
    ggml_tensor * s1 = ggml_sigmoid(ctx, ggml_sum_rows(ctx, rows));
    ggml_tensor * c1 = ggml_concat(ctx, ggml_silu(ctx, r_flat), ggml_cont(ctx, ggml_view_2d(ctx, rows, E, 1, rows->nb[1], 0)), 1);
    ggml_tensor * out = ggml_add(ctx, ggml_sum_rows(ctx, c1), ggml_sum_rows(ctx, ggml_reshape_2d(ctx, s1, 10, 1)));
    ggml_tensor * keep = ggml_cpy(ctx, r_flat, f32(E, 1));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_build_forward_expand(gf, keep);
    ggml_graph_compute_with_ctx(ctx, gf, nth);
    // every node's bytes after the reference compute, to name the first node the executor gets wrong
    std::vector<std::vector<uint8_t>> ref_nodes(ggml_graph_n_nodes(gf));
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (t->data) ref_nodes[i].assign((uint8_t *) t->data, (uint8_t *) t->data + ggml_nbytes(t));
    }
    std::vector<float> ref_out((float *) out->data, (float *) out->data + ggml_nelements(out));
    std::vector<float> ref_keep((float *) keep->data, (float *) keep->data + ggml_nelements(keep));
    std::vector<float> ref_logits((float *) logits->data, (float *) logits->data + ggml_nelements(logits));
    fg_ctx tmp;
    tmp.ex_pool_fn = pool_fn;
    tmp.ex_pool_ud = pool_ud;
    ex_build(&tmp, gf, nth);
    bool same = tmp.dcs[0].ex_ok;
    if (same) {
        for (int rep = 0; rep < 3; ++rep) {
            ex_run(&tmp, gf);
            same &= std::memcmp(ref_out.data(), out->data, ref_out.size() * 4) == 0 &&
                    std::memcmp(ref_keep.data(), keep->data, ref_keep.size() * 4) == 0 &&
                    std::memcmp(ref_logits.data(), logits->data, ref_logits.size() * 4) == 0;
        }
    }
    if (!same) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * t = ggml_graph_node(gf, i);
            if (t->data && !ref_nodes[i].empty() && std::memcmp(ref_nodes[i].data(), t->data, ref_nodes[i].size()) != 0) {
                int k = -1;
                for (size_t j = 0; j < tmp.dcs[0].ex_node.size(); ++j) if (tmp.dcs[0].ex_node[j] == i || tmp.dcs[0].ex_fused[j] == i) k = (int) j;
                std::fprintf(stderr, "fg_selftest_exec: first differing node %d %s (%s), sched idx %d barrier %d\n", i, t->name,
                             ggml_op_desc(t), k, k >= 0 ? (int) tmp.dcs[0].ex_barrier[k] : -1);
                break;
            }
        }
    }
    std::fprintf(stderr, "fg_selftest_exec nth %d (pool=%d): schedule ok %d, %zu nodes, %d barriers, bitwise == ggml_graph_compute %d\n", nth,
                 pool_fn != nullptr ? 1 : 0, (int) tmp.dcs[0].ex_ok, tmp.dcs[0].ex_node.size(), tmp.dcs[0].ex_barriers, (int) same);
    if (tmp.ex_tp) ggml_threadpool_free(tmp.ex_tp);
    tmp.ex_tp = nullptr;
    ggml_free(ctx);
    return same ? 0 : 1;
}

int fg_selftest_exec(int nth) {
    return fg_selftest_exec_with_pool(nth, nullptr, nullptr);
}

// FD-1: tracing on/off (forces nothing else: the caller runs with fg_options.executor = 1); text = per kind
// "kind\tcalls\twork_ms\twait_ms" summed over the traced decodes (divide by tokens), then "#" lines with totals
void fg_ctx_set_trace(fg_ctx * c, int on) {
    c->trace = on;
    fuse_trace_on().store(on != 0);
    if (on) {
        c->tr_kinds.clear();
        c->tr_tokens = c->tr_region_ms = 0;
        fuse_spin_ns().store(0);
        fuse_waits().store(0);
    }
}
size_t fg_ctx_trace_text(const fg_ctx * c, char * buf, size_t cap) {
    std::string out;
    char line[512];
    for (const auto & kv : c->tr_kinds) {
        std::snprintf(line, sizeof line, "%s\t%.0f\t%.4f\t%.4f\n", kv.first.c_str(), kv.second[0], kv.second[1], kv.second[2]);
        out += line;
    }
    std::snprintf(line, sizeof line, "#tokens\t%.0f\n#region_ms\t%.4f\n#fuse_spin_ms_all_threads\t%.4f\n#fuse_waits_all_threads\t%llu\n",
                  c->tr_tokens, c->tr_region_ms, fuse_spin_ns().load() / 1e6, (unsigned long long) fuse_waits().load());
    out += line;
    static const char * names[6] = {"hc_mix", "hc_combine", "gdn", "router", "shexp_combine", "attn"};
    for (int i = 0; i < 6; ++i) {
        std::snprintf(line, sizeof line, "#fused\t%s\t%llu\t%llu\n", names[i], (unsigned long long) c->fuse_built[i],
                      (unsigned long long) c->fuse_fallback[i]);
        out += line;
    }
    if (buf && cap) {
        std::memcpy(buf, out.c_str(), std::min(cap, out.size() + 1));
        buf[cap - 1] = 0;
    }
    return out.size() + 1;
}

void fg_ctx_exec_stats(const fg_ctx * c, double * out3) {
    for (int i = 0; i < 3; ++i) out3[i] = c->ex_stats[i];
}


// Model-free dense matvec bandwidth bench at Flash's real shapes/types (036 post-mortem: where do the ~52 ms of dense
// matvecs go vs the 42 ms bandwidth floor?). One GDN-layer and one attention-layer matrix set (types from the GGUF
// header), replicated `copies` times so the working set exceeds the caches. Measures, per pass over all matrices:
//  A  ggml one-token mul_mat graph (one node per matrix, ggml_graph_compute with nth threads: the engine's path)
//  B  one static row partition over all matrices, no barriers between matrices (the upper bound for fused phases)
//  C  raw read bandwidth of the same weight bytes (nth threads, 64-bit loads summed)
// Prints GB/s and the implied ms for the real 3.93 GB of dense weights per token.
void fg_bench_dense(int nth, int copies, int reps) {
    struct M { ggml_type t; int64_t k, n; };
    const M gdn[] = {{GGML_TYPE_Q6_K, 2560, 6144}, {GGML_TYPE_Q6_K, 2560, 10240}, {GGML_TYPE_Q6_K, 6144, 2560},
                     {GGML_TYPE_Q8_0, 640, 2560}, {GGML_TYPE_F32, 2560, 512}, {GGML_TYPE_Q6_K, 2560, 640}, {GGML_TYPE_Q6_K, 2560, 640},
                     {GGML_TYPE_Q8_0, 10240, 320}, {GGML_TYPE_Q8_0, 320, 10240}, {GGML_TYPE_Q8_0, 10240, 320}, {GGML_TYPE_Q8_0, 320, 10240},
                     {GGML_TYPE_F32, 2560, 48}, {GGML_TYPE_F32, 2560, 48}};
    const M att[] = {{GGML_TYPE_Q6_K, 2560, 12288}, {GGML_TYPE_Q6_K, 2560, 512}, {GGML_TYPE_Q6_K, 2560, 512}, {GGML_TYPE_Q6_K, 6144, 2560},
                     {GGML_TYPE_Q8_0, 640, 2560}, {GGML_TYPE_F32, 2560, 512}, {GGML_TYPE_Q6_K, 2560, 640}, {GGML_TYPE_Q6_K, 2560, 640},
                     {GGML_TYPE_Q8_0, 10240, 320}, {GGML_TYPE_Q8_0, 320, 10240}, {GGML_TYPE_Q8_0, 10240, 320}, {GGML_TYPE_Q8_0, 320, 10240}};
    std::vector<M> all;
    for (int c = 0; c < copies; ++c) {
        for (int r = 0; r < 3; ++r) for (const M & m : gdn) all.push_back(m);  // 3 GDN : 1 attention, as the model
        for (const M & m : att) all.push_back(m);
    }
    size_t wbytes = 0, maxk = 0;
    for (const M & m : all) { wbytes += ggml_row_size(m.t, m.k) * m.n; maxk = std::max<size_t>(maxk, m.k); }
    const size_t mem = wbytes + all.size() * (maxk * 4 + 4 * 16384 + 4096) + (64u << 20);
    std::vector<uint8_t> buf(mem);
    ggml_init_params ip = {mem, buf.data(), false};
    ggml_context * ctx = ggml_init(ip);
    uint64_t x = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (float) ((x >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; };
    std::vector<float> tmp;
    std::vector<ggml_tensor *> W, X, Y;
    std::map<int64_t, ggml_tensor *> xin;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    for (const M & m : all) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, m.t, m.k, m.n);
        tmp.resize((size_t) m.k * m.n);
        // only a few distinct rows of random data (quantising 1 GB is slow): fill, then repeat the first 64 rows
        const int64_t base = std::min<int64_t>(m.n, 64);
        for (int64_t i = 0; i < m.k * base; ++i) tmp[i] = rnd() * 0.05f;
        if (m.t == GGML_TYPE_F32) {
            for (int64_t r = 0; r < m.n; ++r) std::memcpy((float *) w->data + r * m.k, tmp.data() + (r % base) * m.k, m.k * 4);
        } else {
            ggml_quantize_chunk(m.t, tmp.data(), w->data, 0, base, m.k, nullptr);
            const size_t rb = ggml_row_size(m.t, m.k);
            for (int64_t r = base; r < m.n; ++r) std::memcpy((char *) w->data + r * rb, (char *) w->data + (r % base) * rb, rb);
        }
        if (!xin.count(m.k)) {
            ggml_tensor * xv = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m.k);
            for (int64_t i = 0; i < m.k; ++i) ((float *) xv->data)[i] = rnd();
            xin[m.k] = xv;
        }
        ggml_tensor * y = ggml_mul_mat(ctx, w, xin[m.k]);
        ggml_build_forward_expand(gf, y);
        W.push_back(w);
        Y.push_back(y);
    }
    const double gb = wbytes / 1e9;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    // A: ggml graph
    ggml_graph_compute_with_ctx(ctx, gf, nth); // warm
    double tA = 1e30;
    for (int r = 0; r < reps; ++r) {
        const auto a = now();
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        tA = std::min(tA, ms(a, now()));
    }
    // B: static rows over all matrices, one parallel region, no barriers between matrices
    std::vector<std::vector<uint8_t>> xq(all.size());
    for (size_t i = 0; i < all.size(); ++i) {
        const auto * tr = ggml_get_type_traits_cpu(all[i].t);
        const ggml_type vt = tr->vec_dot_type;
        xq[i].resize(ggml_row_size(vt, all[i].k));
        if (vt == GGML_TYPE_F32) std::memcpy(xq[i].data(), xin[all[i].k]->data, all[i].k * 4);
        else ggml_get_type_traits_cpu(vt)->from_float((float *) xin[all[i].k]->data, xq[i].data(), all[i].k);
    }
    std::vector<int64_t> rowoff(all.size() + 1, 0);
    for (size_t i = 0; i < all.size(); ++i) rowoff[i + 1] = rowoff[i] + all[i].n;
    const int64_t R = rowoff.back();
    std::vector<float> out(R);
    auto runB = [&]() {
#pragma omp parallel num_threads(nth)
        {
            const int ith = omp_get_thread_num();
            const int64_t r0 = R * ith / nth, r1 = R * (ith + 1) / nth;
            size_t mi = std::upper_bound(rowoff.begin(), rowoff.end(), r0) - rowoff.begin() - 1;
            for (int64_t r = r0; r < r1; ++r) {
                while (r >= rowoff[mi + 1]) ++mi;
                const ggml_tensor * w = W[mi];
                const auto * tr = ggml_get_type_traits_cpu(w->type);
                tr->vec_dot((int) all[mi].k, &out[r], 0, (const char *) w->data + (r - rowoff[mi]) * w->nb[1], 0, xq[mi].data(), 0, 1);
            }
        }
    };
    runB();
    double tB = 1e30;
    for (int r = 0; r < reps; ++r) { const auto a = now(); runB(); tB = std::min(tB, ms(a, now())); }
    // C: raw read bandwidth over the same bytes
    std::vector<std::pair<const uint64_t *, size_t>> spans;
    for (ggml_tensor * w : W) spans.push_back({(const uint64_t *) w->data, ggml_nbytes(w) / 8});
    size_t total_w = 0;
    for (auto & sp : spans) total_w += sp.second;
    volatile uint64_t sink = 0;
    auto runC = [&]() {
        uint64_t acc_all = 0;
#pragma omp parallel num_threads(nth) reduction(+ : acc_all)
        {
            const int ith = omp_get_thread_num();
            const size_t w0 = total_w * ith / nth, w1 = total_w * (ith + 1) / nth;
            size_t pos = 0;
            uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            for (auto & sp : spans) {
                const size_t a = std::max(w0, pos), b = std::min(w1, pos + sp.second);
                for (size_t i = a; i + 3 < b; i += 4) {
                    acc0 += sp.first[i - pos]; acc1 += sp.first[i - pos + 1]; acc2 += sp.first[i - pos + 2]; acc3 += sp.first[i - pos + 3];
                }
                pos += sp.second;
            }
            acc_all += acc0 + acc1 + acc2 + acc3;
        }
        sink = acc_all;
    };
    runC();
    double tC = 1e30;
    for (int r = 0; r < reps; ++r) { const auto a = now(); runC(); tC = std::min(tC, ms(a, now())); }
    const double per_tok = 3.93; // GB of dense weights per token (GGUF header: 36 GDN + 12 attention layers + output)
    std::fprintf(stderr, "fg_bench_dense nth %d: %zu matrices, %.3f GB/pass | A ggml graph %.2f ms = %.1f GB/s (-> %.1f ms/token) | "
                 "B static rows %.2f ms = %.1f GB/s (-> %.1f ms) | C raw read %.2f ms = %.1f GB/s (-> %.1f ms)\n",
                 nth, all.size(), gb, tA, gb / tA * 1e3, per_tok / (gb / tA * 1e3) * 1e3, tB, gb / tB * 1e3, per_tok / (gb / tB * 1e3) * 1e3,
                 tC, gb / tC * 1e3, per_tok / (gb / tC * 1e3) * 1e3);
    (void) sink;
    ggml_free(ctx);
}

// ext (T2): vmode 1 = verify (logits_all n x N_VOCAB, h_all n x N_EMBD*HC, recurrent state left to fg_commit),
// vmode 2 = prefill with h of every row (logits = last row). nullptr = the plain path, untouched.
// tree_parent: optional [n] parent indices (parent[0] = -1, 0 <= parent[i] < i) for speculative tree verification.
struct fg_ext { int vmode; float * logits_all; float * h_all; int32_t * argmax_out; const int32_t * tree_parent; };

static int fg_decode_impl(fg_ctx * c, const int32_t * tokens, int n_tokens, int n_threads, float * logits, const fg_dump * dump, const fg_ext * ext) {
    fg_model & m = *c->m;
    const uint32_t p0 = (uint32_t) c->toks.size();
    if (n_tokens <= 0 || p0 + n_tokens > c->n_ctx) return -1;
    if (c->rs_dirty) return -7;                          // an aborted decode was not rolled back
    if (c->abort_flag && *c->abort_flag) return -6;      // cancelled before it started: nothing touched
    if (c->pend.active) return -4; // a verify must be committed first
    c->pend.rewind_ok = false;
    c->pend.committed = 0;
    const int vmode = ext ? ext->vmode : 0;
    const bool is_tree = (vmode == 1 && ext && ext->tree_parent != nullptr);
    if (vmode == 1 && (c->fresh || n_tokens > 16)) return -5;
    if (is_tree) {
        if (n_tokens > FG_GRAPH_SLOTS || ext->tree_parent[0] != -1) return -5;
        for (int i = 1; i < n_tokens; ++i) {
            if (ext->tree_parent[i] < 0 || ext->tree_parent[i] >= i) return -5;
        }
    }
    // Always clear ephemeral tree execution flags on every exit path.
    struct TreeGuard {
        fg_ctx * c;
        ~TreeGuard() {
            c->tree.active = false;
            if (c->qwen4_attn) c->qwen4_attn->tree_active = false;
        }
    } tree_guard{c};
    if (is_tree) {
        c->tree.active = true;
        c->tree.n = n_tokens;
        int has_child[FG_GRAPH_SLOTS] = {};
        for (int i = 0; i < n_tokens; ++i) {
            const int32_t par = ext->tree_parent[i];
            c->tree.parent[i] = par;
            c->tree.depth[i] = (par < 0) ? 0 : (c->tree.depth[par] + 1);
            if (par >= 0) has_child[par] = 1;
            // GDN conv1d taps: [anc(i, 3), anc(i, 2), anc(i, 1), i] mapped into [0..GDN_NS-1, GDN_NS..GDN_NS+n-1].
            int32_t cur = i;
            int neg = 0;
            for (int k = SSM_CONV - 1; k >= 0; --k) {
                if (cur >= 0) {
                    c->tree.conv_tap[i][k] = (int32_t) (SSM_CONV - 1) + cur;
                    cur = c->tree.parent[cur];
                } else {
                    ++neg;
                    c->tree.conv_tap[i][k] = (int32_t) (SSM_CONV - 1) - neg;
                }
            }
            // PLE dilated conv1d taps: [anc(i, 9), anc(i, 6), anc(i, 3), i] mapped into [0..PLE_HIST-1, PLE_HIST..PLE_HIST+n-1].
            for (int k = 0; k < PLE_KERN; ++k) {
                const int steps = (PLE_KERN - 1 - k) * (int) PLE_NGRAM;
                int32_t node = i;
                int past_root = 0;
                for (int s = 0; s < steps; ++s) {
                    if (node >= 0) node = c->tree.parent[node];
                    else ++past_root;
                }
                if (node >= 0) {
                    c->tree.ple_tap[i][k] = (int32_t) PLE_HIST + node;
                } else {
                    // node just crossed -1 at one step; remaining steps go further into p_l history.
                    c->tree.ple_tap[i][k] = (int32_t) PLE_HIST - 1 - past_root;
                }
            }
        }
        int nslots = 0;
        for (int i = 0; i < n_tokens; ++i) {
            c->tree.branch_slot[i] = has_child[i] ? (nslots++) : -1;
        }
        c->tree.n_branch_slots = nslots;
        int32_t prim = 0;
        for (;;) {
            int32_t next_c = -1;
            for (int i = prim + 1; i < n_tokens; ++i) {
                if (c->tree.parent[i] == prim) {
                    next_c = i;
                    break;
                }
            }
            if (next_c < 0) break;
            prim = next_c;
        }
        c->tree.primary_leaf = prim;
    } else {
        c->tree.active = false;
        c->tree.primary_leaf = -1;
    }
    for (int i = 0; i < n_tokens; ++i) c->toks.push_back(tokens[i]);
    const uint32_t n_cells = p0 + n_tokens;

    // Pre-compute PLE n-gram row IDs and launch async O_DIRECT io_uring reads BEFORE graph build,
    // ggml_gallocr_alloc_graph, and k-pool input prep so NVMe I/O overlaps both setup AND Layer 0.
    struct PleGuard {
        fg_ctx * c;
        ~PleGuard() { c->ple_prelaunched = false; }
    } ple_guard{c};
    const size_t n_ple_rows = (size_t) PLE_HEADS * (size_t) n_tokens;
    int32_t ple_stack[PLE_HEADS * FG_GRAPH_SLOTS];
    std::vector<int32_t> ple_heap;
    int32_t * ple_pre_rows = ple_stack;
    if (n_tokens > FG_GRAPH_SLOTS) {
        ple_heap.resize(n_ple_rows);
        ple_pre_rows = ple_heap.data();
    }
    fg_compute_ple_rows(m, *c, tokens, n_tokens, p0, is_tree, ple_pre_rows);
    if (!c->opts.profile && m.ple_fn && m.per_layer_tok_embd &&
        (m.per_layer_tok_embd->type == GGML_TYPE_F32 ||
         ggml_get_type_traits(m.per_layer_tok_embd->type)->to_float != nullptr)) {
        const int rc_ple = m.ple_fn(FG_PLE_LAUNCH, ple_pre_rows, (int64_t) n_ple_rows, nullptr, 0, n_threads, m.ple_ud);
        c->ple_prelaunched = (rc_ple == 0);
    }

    // sizes the graph depends on (llama_kv_cache::get_n_kv, kpool_build_state)
    const uint32_t n_kv = std::min<uint32_t>(c->n_ctx, std::max<uint32_t>(256u, GGML_PAD(n_cells, 256u)));
    const uint32_t n_pool_real = is_tree ? (p0 / KPOOL) : (n_cells / KPOOL);
    const uint32_t n_pool = kpool_pad(is_tree ? (n_cells / KPOOL) : n_pool_real);
    // pools this ubatch touches that are complete (in order mode: the pool of each token's rank)
    std::vector<uint32_t> new_pools;
    if (!is_tree) {
        for (uint32_t p = p0; p < n_cells; ++p) {
            const uint32_t k = p / KPOOL;
            if (k < n_pool_real && (new_pools.empty() || new_pools.back() != k)) new_pools.push_back(k);
        }
    }
    const uint32_t n_new = (uint32_t) new_pools.size();
    const uint32_t n_pool_max = c->n_ctx / KPOOL;
    const uint32_t bound = (uint32_t) n_tokens / KPOOL + 1;
    const uint32_t n_new_g = std::max({n_new, 1u, std::min({bound, n_pool - 1, n_pool_max})});
    const int64_t n_top_pool = std::min<int64_t>(n_pool, IDX_TOP_K / KPOOL);
    const uint32_t n_sel = (uint32_t) (KPOOL * n_top_pool + KPOOL - 1 + (vmode == 1 ? FG_GRAPH_SLOTS : 0));

    // Two-microbatch CPU<->HMX pipelining: split prefill ubatch [0..n_a) + [n_a..nt) across Layers 2..layers-1
    // (Layers 0..1 stay full-batch so async PLE launch/gather + PLE dilated conv1d are 100% exact!).
    const int64_t n_a_cand = ((int64_t) n_tokens / 2) & ~31LL;
    const int64_t n_b_cand = (int64_t) n_tokens - n_a_cand;
    const bool use_dual_mb = c->dual_microbatch && vmode != 1 && !(dump && dump->dir) &&
                             c->npu_mm_fn != nullptr && !c->npu_failed &&
                             m.shape.layers > PLE_LAYER + 2 && n_tokens >= 128 &&
                             n_a_cand >= c->npu_min_tokens && n_b_cand >= c->npu_min_tokens;
    std::vector<uint32_t> new_pools_a, new_pools_b;
    uint32_t n_new_g_a = 1u, n_new_g_b = 1u;
    if (use_dual_mb) {
        const uint32_t p_mid = p0 + (uint32_t) n_a_cand;
        const uint32_t n_pool_real_a = p_mid / KPOOL;
        for (uint32_t p = p0; p < p_mid; ++p) {
            const uint32_t k = p / KPOOL;
            if (k < n_pool_real_a && (new_pools_a.empty() || new_pools_a.back() != k)) new_pools_a.push_back(k);
        }
        for (uint32_t p = p_mid; p < n_cells; ++p) {
            const uint32_t k = p / KPOOL;
            if (k < n_pool_real && (new_pools_b.empty() || new_pools_b.back() != k)) new_pools_b.push_back(k);
        }
        n_new_g_a = std::max<uint32_t>((uint32_t) new_pools_a.size(), 1u);
        n_new_g_b = std::max<uint32_t>((uint32_t) new_pools_b.size(), 1u);
    }

    // graph reuse: a ubatch of 1..FG_GRAPH_SLOTS tokens with the same shape as the last one of its width reuses that
    // slot's graph and allocation (build() depends only on these shapes and the options, never on token values or
    // positions; the inputs below are rewritten every call). Each slot has its own gallocr, so no other graph
    // (prefill, another width) invalidates it.
    const bool cacheable = c->reuse_graph && n_tokens >= 1 && n_tokens <= FG_GRAPH_SLOTS && !(dump && dump->dir) &&
                           !c->opts.profile && !c->fresh && (vmode == 0 || (vmode == 1 && g_mtp_verify_cache));
    // T2: a verify graph differs from the plain graph of its width (all-row outputs, provisional recurrent state),
    // so it has its own slot; build() of a verify graph depends on the same shapes and options (reviewed: the
    // pend_gdn / pend_conv tensors and the output flags are fixed at build time, inp_out_ids is rewritten per call)
    fg_ctx::DecCache * dslot = cacheable ? &c->dcs[n_tokens - 1 + (vmode == 1 ? FG_GRAPH_SLOTS : 0)] : nullptr;
    // F38: the per-token op's cap (the pools may change size: governor); part of the graph identity
    c->per_tok_cap = 1 << 30;
    if (c->expert_fn) {
        float capf = 0.0f;
        fg_expert_call q{};
        q.kind = FG_EXP_CAP;
        q.nth = 1;
        q.dst = &capf;
        c->expert_fn(&q, c->expert_ud);
        if (capf >= 1.0f) c->per_tok_cap = (int) capf;
    }
    const bool skip_output = (vmode != 1) && (logits == nullptr) && !(dump && dump->dir);
    const uint64_t key[6] = {n_kv, n_pool, n_new_g, (uint64_t) n_sel | (uint64_t) std::min(c->per_tok_cap, 0xffff) << 32,
                             (uint64_t) (uintptr_t) c->expert_fn ^ ((uint64_t) (uintptr_t) m.ple_fn << 1),
                             (uint64_t) c->opts.fixed_attn | (uint64_t) c->opts.shexp_first << 8 | (uint64_t) c->opts.batch_min_tokens << 16 |
                             (uint64_t) (c->dflash_taps.active ? (1 + c->dflash_taps.tap_mode) : 0) << 37 |
                             (uint64_t) (skip_output ? 1 : 0) << 39 | (uint64_t) c->opts.rs_view << 40 | (uint64_t) c->opts.fuse << 48};
    const bool use_plain_galloc = (dslot == &c->dcs[0]);
    // All verify slots (dcs[1..]) share ONE `c->verify_galloc`. Because `ggml_gallocr_alloc_graph`
    // skips tensors whose `tensor->data` is already non-null, a cached verify slot whose shared
    // buffer was taken/reallocated by another width holds dangling `tensor->data` pointers and
    // MUST rebuild fresh unallocated tensors rather than calling `ggml_gallocr_alloc_graph` on it.
    const bool galloc_valid = !dslot || use_plain_galloc || (c->verify_galloc_owner == dslot);
    const bool reuse = cacheable && dslot->valid && galloc_valid && std::memcmp(key, dslot->key, sizeof key) == 0;
    if (dslot) c->cur_dc = dslot;
    c->dflash_taps.prepare(n_tokens, m.shape.embedding);
    const auto tt0 = std::chrono::steady_clock::now();
    auto lap = [&](int k, std::chrono::steady_clock::time_point & t) {
        const auto n = std::chrono::steady_clock::now();
        c->tim[k] += std::chrono::duration<double, std::milli>(n - t).count();
        t = n;
    };
    auto tt = tt0;
    const size_t graph_size = 16384;
    std::vector<uint8_t> meta;
    ggml_context * ctx0;
    ggml_cgraph * gf;
    G * gp;
    ggml_tensor * out;
    if (reuse) {
        ctx0 = dslot->ctx0;
        gf = dslot->gf;
        gp = (G *) dslot->g;
        out = dslot->out;
    } else {
        if (dslot) {
            // Single-owner DecCache::meta reclamation: all non-plain-T=1 slots share ONE `verify_galloc`,
            // so switching owners invalidates old_owner's tensor->data anyway. Resetting old_owner BEFORE
            // allocating `meta` guarantees at most ONE verify slot holds ~11.5 MiB meta at any time
            // (0 MiB extra meta RAM when widening FG_GRAPH_SLOTS 8 -> 16, and -80 MiB vs keeping 8 slots!).
            if (!use_plain_galloc && c->verify_galloc_owner && c->verify_galloc_owner != dslot) {
                c->verify_galloc_owner->reset();
                c->verify_galloc_owner = nullptr;
            }
            dslot->reset(); // this width's previous graph is replaced
            if (c->verify_galloc_owner == dslot) c->verify_galloc_owner = nullptr;
            c->cur_bars = &dslot->bars;
        } else {
            c->fuse_bars.clear(); // the previous uncached graph's fused nodes are gone with it
            c->tap_uds.clear();
            c->cur_bars = &c->fuse_bars;
        }
        meta.resize(ggml_tensor_overhead() * graph_size * 2 + ggml_graph_overhead_custom(graph_size, false));
        ggml_init_params ip = {meta.size(), meta.data(), true};
        ctx0 = ggml_init(ip);
        gf = ggml_new_graph_custom(ctx0, graph_size, false);
        std::fill(c->fuse_built, c->fuse_built + 6, 0);
        std::fill(c->fuse_fallback, c->fuse_fallback + 6, 0);
        gp = new G{m, *c, ctx0, gf, n_tokens, vmode == 1 ? n_tokens : 1, n_kv, n_pool, n_new_g, n_sel};
        gp->rs_z = c->fresh ? 0 : -1;
        gp->vmode = vmode;
        gp->cols_exact = vmode == 1;
        gp->skip_output = skip_output;
        gp->dual_mb = use_dual_mb;
        gp->n_a = n_a_cand;
        gp->n_b = n_b_cand;
        gp->n_new_g_a = n_new_g_a;
        gp->n_new_g_b = n_new_g_b;
        c->bind_active_lanes = (vmode == 1);
        out = gp->build();
        c->bind_active_lanes = false;
    }
    G & g = *gp;
    // on every exit: keep a cacheable graph for the next call, free anything else
    auto finish = [&]() {
        if (reuse) return;
        if (cacheable) {
            dslot->meta.swap(meta);
            dslot->ctx0 = ctx0;
            dslot->gf = gf;
            dslot->out = out;
            dslot->g = gp;
            dslot->del = [](void * p) { delete (G *) p; };
            std::memcpy(dslot->key, key, sizeof key);
            dslot->valid = true;
        } else {
            delete gp;
            ggml_free(ctx0);
        }
    };
    std::vector<std::string> pats;
    if (dump && dump->dir) {
        for (int i = 0; i < dump->n_names; ++i) pats.push_back(dump->names[i]);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * t = ggml_graph_node(gf, i);
            if (t->op != GGML_OP_RMS_NORM && name_match(t->name, pats)) ggml_set_output(t);
        }
    }
    ggml_set_output(out);
    lap(0, tt);
    // Collapse redundant dcs arenas: dcs[0] (plain T=1) keeps its own gallocr; all verify widths
    // T=1..16 (and any cached plain T=2..16) share ONE `verify_galloc` with single-owner meta reclamation.
    ggml_gallocr_t ga = c->galloc;
    bool need_alloc = !reuse;
    if (dslot) {
        if (use_plain_galloc) {
            if (!dslot->galloc) dslot->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
            ga = dslot->galloc;
        } else {
            if (!c->verify_galloc) c->verify_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
            ga = c->verify_galloc;
            if (c->verify_galloc_owner != dslot) need_alloc = true;
        }
    }
    if (need_alloc) {
        if (!ggml_gallocr_alloc_graph(ga, gf)) {
            if (!reuse) {
                delete gp;
                ggml_free(ctx0);
            } else {
                dslot->reset();
                if (!use_plain_galloc && c->verify_galloc_owner == dslot) c->verify_galloc_owner = nullptr;
            }
            return -2;
        }
        if (dslot) {
            dslot->ex_built = false;
            dslot->pool_init = false;
            if (!use_plain_galloc) {
                if (c->verify_galloc_owner && c->verify_galloc_owner != dslot) {
                    c->verify_galloc_owner->reset();
                }
                c->verify_galloc_owner = dslot;
            }
        }
    }
    lap(1, tt);

    // ---- inputs ----
    {
        std::memcpy(g.inp_tokens->data, tokens, sizeof(int32_t) * n_tokens);
        if (g.inp_pos && g.inp_pos->data) {
            int32_t * pos = (int32_t *) g.inp_pos->data;
            for (int i = 0; i < n_tokens; ++i) {
                const int32_t pp = is_tree ? (int32_t) (p0 + (uint32_t) c->tree.depth[i]) : (int32_t) (p0 + i);
                pos[i] = pos[n_tokens + i] = pos[2 * n_tokens + i] = pp;
                pos[3 * n_tokens + i] = 0;
            }
        }
        if (use_dual_mb) {
            int32_t * pos_a = (int32_t *) g.inp_pos_a->data;
            for (int64_t i = 0; i < n_a_cand; ++i) {
                const int32_t pp = (int32_t) (p0 + i);
                pos_a[i] = pos_a[n_a_cand + i] = pos_a[2 * n_a_cand + i] = pp;
                pos_a[3 * n_a_cand + i] = 0;
            }
            int32_t * pos_b = (int32_t *) g.inp_pos_b->data;
            for (int64_t i = 0; i < n_b_cand; ++i) {
                const int32_t pp = (int32_t) (p0 + n_a_cand + i);
                pos_b[i] = pos_b[n_b_cand + i] = pos_b[2 * n_b_cand + i] = pp;
                pos_b[3 * n_b_cand + i] = 0;
            }
        }
        if (g.inp_out_ids && g.inp_out_ids->data) {
            if (vmode == 1) for (int i = 0; i < n_tokens; ++i) ((int32_t *) g.inp_out_ids->data)[i] = i;
            else ((int32_t *) g.inp_out_ids->data)[0] = n_tokens - 1;
        }
        if (g.k_idxs && g.k_idxs->data) {
            int64_t * ki = (int64_t *) g.k_idxs->data;
            for (int i = 0; i < n_tokens; ++i) ki[i] = p0 + i;
        }
        if (g.v_idxs && g.v_idxs->data) {
            int64_t * vi = (int64_t *) g.v_idxs->data;
            for (int i = 0; i < n_tokens; ++i) vi[i] = p0 + i;
        }
        if (g.idx_k_idxs && g.idx_k_idxs->data) {
            int64_t * ii = (int64_t *) g.idx_k_idxs->data;
            for (int i = 0; i < n_tokens; ++i) ii[i] = p0 + i;
        }
        // with opts.rs_view no node reads s_copy in a non-fresh ubatch, so gallocr leaves it unallocated (data NULL;
        // ticket 010 segfault): write it only when it is part of the graph
        if (g.s_copy->data) ((int32_t *) g.s_copy->data)[0] = 0;
        // PLE n-gram rows (already computed & pre-launched above)
        std::memcpy(g.ple_rows->data, ple_pre_rows, n_ple_rows * sizeof(int32_t));
        // k-pool (llama_memory_hybrid_idx_context::set_input_kpool, one sequence, cell == position)
        // O(1) incremental update on reused cached decode/verify slots (0..1 pool touched per token).
        const int32_t sentinel = (int32_t) n_kv;
        int32_t * pcell = (int32_t *) g.pool_cells->data;
        int32_t * pidx = (int32_t *) g.pool_idxs->data;
        int32_t * nidx = (g.new_pool_idxs && g.new_pool_idxs->data) ? (int32_t *) g.new_pool_idxs->data : nullptr;
        int64_t * nrep = (g.new_pool_rep && g.new_pool_rep->data) ? (int64_t *) g.new_pool_rep->data : nullptr;
        int32_t * npos = (g.new_pool_pos && g.new_pool_pos->data) ? (int32_t *) g.new_pool_pos->data : nullptr;
        if (npos) std::fill(npos, npos + 4 * n_new_g, 0);
        if (nidx && nrep && npos) {
            for (uint32_t i_new = 0; i_new < n_new; ++i_new) {
                const uint32_t ip = new_pools[i_new];
                const uint32_t j = ip * KPOOL;
                const uint32_t rep = j + KPOOL - 1;
                for (uint32_t k = 0; k < KPOOL; ++k) nidx[i_new * KPOOL + k] = (int32_t) (j + k);
                nrep[i_new] = rep;
                npos[0 * n_new_g + i_new] = (int32_t) j;
                npos[1 * n_new_g + i_new] = (int32_t) j; // ext.y = the token's y position = p for text
                npos[2 * n_new_g + i_new] = (int32_t) j; // ext.x
                npos[3 * n_new_g + i_new] = (int32_t) j;
            }
        }
        if (n_new_g > n_new && nidx && nrep) {
            // pcell[ip] = ip * KPOOL + (KPOOL - 1) for ip in [0, n_pool_real); skip those exact slots in O(1).
            int64_t pad_cell = 0;
            for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
                while (pad_cell < (int64_t) n_pool_real * KPOOL && (pad_cell % KPOOL) == (KPOOL - 1)) ++pad_cell;
                for (uint32_t k = 0; k < KPOOL; ++k) nidx[i * KPOOL + k] = (int32_t) pad_cell;
                nrep[i] = pad_cell;
            }
        }
        if (use_dual_mb) {
            auto fill_slice_pools = [&](const std::vector<uint32_t> & plist, uint32_t ng,
                                        ggml_tensor * t_idx, ggml_tensor * t_rep, ggml_tensor * t_pos) {
                int32_t * sidx = (int32_t *) t_idx->data;
                int64_t * srep = (int64_t *) t_rep->data;
                int32_t * spos = (int32_t *) t_pos->data;
                std::fill(spos, spos + 4 * ng, 0);
                const uint32_t np_s = (uint32_t) plist.size();
                for (uint32_t i = 0; i < np_s; ++i) {
                    const uint32_t j = plist[i] * KPOOL;
                    const uint32_t rep = j + KPOOL - 1;
                    for (uint32_t k = 0; k < KPOOL; ++k) sidx[i * KPOOL + k] = (int32_t) (j + k);
                    srep[i] = rep;
                    spos[0 * ng + i] = (int32_t) j;
                    spos[1 * ng + i] = (int32_t) j;
                    spos[2 * ng + i] = (int32_t) j;
                    spos[3 * ng + i] = (int32_t) j;
                }
                if (ng > np_s) {
                    int64_t pad_cell = 0;
                    for (uint32_t i = np_s; i < ng; ++i, ++pad_cell) {
                        while (pad_cell < (int64_t) n_pool_real * KPOOL && (pad_cell % KPOOL) == (KPOOL - 1)) ++pad_cell;
                        for (uint32_t k = 0; k < KPOOL; ++k) sidx[i * KPOOL + k] = (int32_t) pad_cell;
                        srep[i] = pad_cell;
                    }
                }
            };
            fill_slice_pools(new_pools_a, n_new_g_a, g.new_pool_idxs_a, g.new_pool_rep_a, g.new_pool_pos_a);
            fill_slice_pools(new_pools_b, n_new_g_b, g.new_pool_idxs_b, g.new_pool_rep_b, g.new_pool_pos_b);
        }
        ggml_fp16_t * pm = (ggml_fp16_t *) g.pool_mask->data;
        const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f), drop = ggml_fp32_to_fp16(-INFINITY);
        const bool can_inc_pool = reuse && !need_alloc && dslot && dslot->pool_init &&
                                  dslot->pool_n_pool == n_pool && dslot->pool_sentinel == sentinel &&
                                  n_tokens <= FG_GRAPH_SLOTS;
        if (can_inc_pool) {
            const uint32_t prev_real = dslot->pool_real_written;
            if (n_pool_real > prev_real) {
                for (uint32_t ip = prev_real; ip < n_pool_real; ++ip) {
                    const uint32_t j = ip * KPOOL;
                    pcell[ip] = (int32_t) (j + KPOOL - 1);
                    for (uint32_t k = 0; k < KPOOL; ++k) pidx[ip * KPOOL + k] = (int32_t) (j + k);
                }
            } else if (n_pool_real < prev_real) {
                for (uint32_t ip = n_pool_real; ip < prev_real; ++ip) {
                    pcell[ip] = 0;
                    for (uint32_t k = 0; k < KPOOL; ++k) pidx[ip * KPOOL + k] = sentinel;
                }
            }
            dslot->pool_real_written = n_pool_real;
            for (int i = 0; i < n_tokens; ++i) {
                ggml_fp16_t * row = pm + (size_t) i * n_pool;
                const uint32_t nv = is_tree
                    ? (p0 / KPOOL)
                    : std::min<uint32_t>(n_pool_real, (uint32_t) ((p0 + i + 1) / KPOOL));
                const uint32_t prev_nv = dslot->pool_mask_nv[i];
                if (nv > prev_nv) {
                    std::fill(row + prev_nv, row + nv, keep);
                } else if (nv < prev_nv) {
                    std::fill(row + nv, row + prev_nv, drop);
                }
                dslot->pool_mask_nv[i] = nv;
            }
        } else {
            for (uint32_t ip = 0; ip < n_pool_real; ++ip) {
                const uint32_t j = ip * KPOOL;
                pcell[ip] = (int32_t) (j + KPOOL - 1);
                for (uint32_t k = 0; k < KPOOL; ++k) pidx[ip * KPOOL + k] = (int32_t) (j + k);
            }
            for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
                pcell[ip] = 0; // valid in-bounds dummy cell (masked out by pool_mask == -INFINITY)
                for (uint32_t k = 0; k < KPOOL; ++k) pidx[ip * KPOOL + k] = sentinel;
            }
            for (int i = 0; i < n_tokens; ++i) {
                ggml_fp16_t * row = pm + (size_t) i * n_pool;
                std::fill(row, row + n_pool, drop);
                const uint32_t nv = is_tree
                    ? (p0 / KPOOL)
                    : std::min<uint32_t>(n_pool_real, (uint32_t) ((p0 + i + 1) / KPOOL));
                std::fill(row, row + nv, keep);
                if (dslot && n_tokens <= FG_GRAPH_SLOTS) dslot->pool_mask_nv[i] = nv;
            }
            if (dslot && n_tokens <= FG_GRAPH_SLOTS) {
                dslot->pool_init = true;
                dslot->pool_n_pool = n_pool;
                dslot->pool_sentinel = sentinel;
                dslot->pool_real_written = n_pool_real;
            }
        }
        int32_t * tidx = (int32_t *) g.tail_idxs->data;
        if (is_tree && c->qwen4_attn) {
            c->qwen4_attn->tree_active = true;
            const uint32_t pre_start = (p0 / KPOOL) * KPOOL;
            c->qwen4_attn->tree_pre_start = pre_start;
            for (int i = 0; i < n_tokens; ++i) {
                for (uint32_t k = 0; k < KPOOL - 1; ++k) tidx[i * (KPOOL - 1) + k] = sentinel;
                int32_t cnt = 0;
                for (uint32_t p = pre_start; p < p0; ++p) {
                    c->qwen4_attn->tree_tail[i][cnt++] = (int32_t) p;
                }
                int32_t chain[FG_GRAPH_SLOTS];
                int clen = 0;
                for (int32_t u = i; u >= 0; u = c->tree.parent[u]) chain[clen++] = u;
                for (int k = clen - 1; k >= 0; --k) {
                    c->qwen4_attn->tree_tail[i][cnt++] = (int32_t) (p0 + (uint32_t) chain[k]);
                }
                c->qwen4_attn->tree_tail_cnt[i] = cnt;
            }
        } else {
            if (c->qwen4_attn) c->qwen4_attn->tree_active = false;
            for (int i = 0; i < n_tokens; ++i) {
                const int64_t rank = p0 + i;
                const uint32_t n_tail = (uint32_t) ((rank + 1) % KPOOL);
                for (uint32_t k = 0; k < KPOOL - 1; ++k) tidx[i * (KPOOL - 1) + k] = k < n_tail ? (int32_t) (rank - k) : sentinel;
            }
        }
    }

    lap(2, tt);
    c->active_lanes.store(n_tokens, std::memory_order_relaxed);
    c->lane_drop_enabled = (vmode == 1 && c->lane_drop_armed != 0 && n_tokens >= 2 && n_tokens <= FG_GRAPH_SLOTS) ? 1u : 0u;
    c->lane_drop_armed = 0; // armed per-verify-call via fg_ctx_set_verify_survival
    for (int il = 0; il < N_LAYER; ++il) c->pend.layer_n[il] = n_tokens;
    c->fused_am.active = (vmode == 1 && ext && ext->argmax_out != nullptr && !ext->logits_all && n_tokens <= 16);
    c->fused_am.done = false;
    c->fused_am.two_wave_skip_b = false;
    if (c->fused_am.active) {
        c->fused_am.has_surv = (c->lane_drop_enabled != 0);
        for (int i = 0; i < n_tokens; ++i) {
            c->fused_am.toks[i] = tokens[i];
            c->fused_am.parents[i] = is_tree ? c->tree.parent[i] : (i - 1);
            c->fused_am.surv[i] = c->lane_drop_enabled ? c->lane_surv[i] : 1.0f;
        }
    }
    ggml_backend_cpu_set_n_threads(c->backend, n_threads);
    if (c->opts.profile) {
        // node by node: each node in a one-node graph (its sources are already computed)
        const int nn = ggml_graph_n_nodes(gf);
        std::vector<uint8_t> pm(ggml_graph_overhead_custom(1, false) + 1024);
        for (int i = 0; i < nn; ++i) {
            ggml_tensor * t = ggml_graph_node(gf, i);
            ggml_init_params pp = {pm.size(), pm.data(), true};
            ggml_context * pc = ggml_init(pp);
            ggml_cgraph * g1 = ggml_new_graph_custom(pc, 1, false);
            ggml_graph_add_node(g1, t);
            const auto t0 = std::chrono::steady_clock::now();
            const ggml_status st = ggml_backend_graph_compute(c->backend, g1);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ggml_free(pc);
            if (st != GGML_STATUS_SUCCESS) {
                finish();
                if (dslot) dslot->reset();
                return -3;
            }
            std::string kind = t->name;
            const size_t dash = kind.rfind('-');
            if (dash != std::string::npos && dash + 1 < kind.size() && std::isdigit((unsigned char) kind[dash + 1])) kind.resize(dash);
            if (kind.rfind("node_", 0) == 0) kind = std::string("op:") + ggml_op_desc(t);
            if (kind.empty() || kind.find("(view)") != std::string::npos || kind.find("(reshaped)") != std::string::npos ||
                kind.find("(permuted)") != std::string::npos || kind.find("(copy") != std::string::npos)
                kind = std::string("op:") + ggml_op_desc(t);
            auto & e = c->prof[kind];
            e.first += 1;
            e.second += ms;
        }
        // calibration: the same one-node dispatch with a trivial node (a 1-float scale on all threads),
        // 64 times per profiled step; "_empty_node" ms / calls = the dispatch cost inside every row above
        {
            alignas(64) static uint8_t cm[16 * 1024];
            ggml_init_params cp = {sizeof cm, cm, false};
            ggml_context * cc = ggml_init(cp);
            ggml_tensor * x = ggml_new_tensor_1d(cc, GGML_TYPE_F32, 1);
            ((float *) x->data)[0] = 1.0f;
            ggml_tensor * y = ggml_scale(cc, x, 1.0f);
            ggml_cgraph * g1 = ggml_new_graph_custom(cc, 1, false);
            ggml_graph_add_node(g1, y);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 64; ++i) ggml_backend_graph_compute(c->backend, g1);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ggml_free(cc);
            auto & e = c->prof["_empty_node"];
            e.first += 64;
            e.second += ms;
        }
    } else if (c->opts.executor && dslot && (dslot->ex_built ? dslot->ex_ok && dslot->ex_nth == n_threads : true) &&
               (dslot->ex_built || (ex_build(c, gf, n_threads), dslot->ex_ok))) {
        if (!ex_run(c, gf)) {
            c->fused_am.active = false;
            c->toks.resize(p0);
            c->rs_dirty = true;
            finish();
            dslot->reset();
            return -6;
        }
    } else if (!dslot && n_tokens > FG_GRAPH_SLOTS && fg_prefill_ex_run_enabled() && !c->force_ggml_compute) {
        // Wave 3A: Prefill ex_run — single OpenMP region with data-dependency barriers only (~40-50% fewer barriers).
        fg_ctx::DecCache * prev_dc = c->cur_dc;
        c->cur_dc = &c->prefill_ex;
        ex_build(c, gf, n_threads);
        if (c->prefill_ex.ex_ok) {
            const bool ok = ex_run(c, gf);
            c->cur_dc = prev_dc;
            if (!ok) {
                c->fused_am.active = false;
                c->toks.resize(p0);
                c->rs_dirty = true;
                finish();
                return -6;
            }
        } else {
            c->cur_dc = prev_dc;
            const ggml_status st = ggml_backend_graph_compute(c->backend, gf);
            if (st != GGML_STATUS_SUCCESS) {
                c->fused_am.active = false;
                c->toks.resize(p0);
                c->rs_dirty = true;
                finish();
                return st == GGML_STATUS_ABORTED ? -6 : -3;
            }
        }
    } else {
        const ggml_status st = ggml_backend_graph_compute(c->backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            c->fused_am.active = false;
            // positions back to before the call; attention cells past p0 are dead (overwritten later); the recurrent
            // state ran part of the ubatch, so the caller must restore its snapshot (or clear) before the next decode
            c->toks.resize(p0);
            c->rs_dirty = true;
            finish();
            if (dslot) dslot->reset();
            return st == GGML_STATUS_ABORTED ? -6 : -3;
        }
    }
    lap(3, tt);
    c->tim[4] += 1;
    c->fresh = false;
    if (vmode) {
        const int n_h = n_tokens;
        if (ext->h_all) std::memcpy(ext->h_all, g.h_src->data, sizeof(float) * (size_t) m.shape.embedding * HC * (size_t) n_h);
        c->mtp_stats[2] += g.cols_fallback;
    }
    if (vmode == 1) {
        const int n_active = c->lane_drop_enabled
            ? std::min<int>(n_tokens, std::max<int>(1, c->active_lanes.load(std::memory_order_relaxed)))
            : n_tokens;
        c->lane_drop_enabled = 0;
        const float * out_f = (const float *) out->data;
        c->last_verify_logits = out_f;
        c->last_verify_n = n_active;
        if (ext->logits_all) {
            std::memcpy(ext->logits_all, out_f, sizeof(float) * N_VOCAB * (size_t) n_active);
        }
        if (ext->argmax_out) {
            if (c->fused_am.done && c->fused_am.nt == n_active && c->fused_am.nth > 0) {
                for (int t = 0; t < n_active; ++t) {
                    int32_t best = c->fused_am.idx[0][t];
                    float bv = c->fused_am.val[0][t];
                    for (int th = 1; th < c->fused_am.nth; ++th) {
                        if (c->fused_am.val[th][t] > bv) {
                            bv = c->fused_am.val[th][t];
                            best = c->fused_am.idx[th][t];
                        }
                    }
                    ext->argmax_out[t] = best;
                }
                for (int t = n_active; t < n_tokens; ++t) ext->argmax_out[t] = -1;
            } else {
                // Parallel NEON argmax fallback when output.weight did not run through repack_mm_op.
                const int nth_am = n_threads > 1 ? n_threads : 1;
                if (nth_am > 1) {
                    float pval[64][16];
                    int32_t pidx[64][16];
                    const int nth_cap = nth_am < 64 ? nth_am : 64;
                    const int ntok_cap = n_active < 16 ? n_active : 16;
                    if (n_active <= ntok_cap) {
#pragma omp parallel num_threads(nth_cap)
                        {
                            const int ith = omp_get_thread_num();
                            const int64_t j0 = (int64_t) N_VOCAB * ith / nth_cap;
                            const int64_t j1 = (int64_t) N_VOCAB * (ith + 1) / nth_cap;
                            for (int t = 0; t < n_active; ++t) {
                                const float * row = out_f + (size_t) t * N_VOCAB;
                                const int32_t loc = fg_row_argmax_neon(row + j0, j1 - j0);
                                pidx[ith][t] = (int32_t) j0 + loc;
                                pval[ith][t] = row[j0 + loc];
                            }
                        }
                        for (int t = 0; t < n_active; ++t) {
                            int32_t best = pidx[0][t];
                            float bv = pval[0][t];
                            for (int th = 1; th < nth_cap; ++th) {
                                if (pval[th][t] > bv) {
                                    bv = pval[th][t];
                                    best = pidx[th][t];
                                }
                            }
                            ext->argmax_out[t] = best;
                        }
                    } else {
                        for (int t = 0; t < n_active; ++t) {
                            ext->argmax_out[t] = fg_row_argmax_neon(out_f + (size_t) t * N_VOCAB, N_VOCAB);
                        }
                    }
                } else {
                    for (int t = 0; t < n_active; ++t) {
                        ext->argmax_out[t] = fg_row_argmax_neon(out_f + (size_t) t * N_VOCAB, N_VOCAB);
                    }
                }
                for (int t = n_active; t < n_tokens; ++t) ext->argmax_out[t] = -1;
            }
        }
        c->fused_am.active = false;
        // the provisional recurrent results stay in the allocator's buffer (output-flagged) until fg_commit
        c->pend.gdn.clear();
        c->pend.gdn_layers = g.pend_gdn_two_bank;
        c->pend.two_bank = !g.pend_gdn_two_bank.empty();
        c->pend.conv.clear();
        for (auto & e : g.pend_gdn)
            c->pend.gdn.push_back({(float *) e.first->data, (const float *) e.second->data + SSM_D * m.shape.value_heads * n_tokens});
        for (auto & e : g.pend_conv) c->pend.conv.push_back({(float *) e.state->data, (const float *) e.input->data, e.cols, e.ch});
        c->pend.n = n_tokens;
        c->pend.active_n = n_active;
        c->pend.p0 = p0;
        c->pend.tree_mode = is_tree;
        c->pend.tree_primary_leaf = is_tree ? c->tree.primary_leaf : -1;
        if (is_tree) {
            for (int i = 0; i < n_tokens; ++i) c->pend.tree_toks[i] = tokens[i];
        }
        c->pend.active = true;
        c->pend.rewind_ok = (dslot != nullptr);
        c->pend.committed = 0;
        c->mtp_stats[0] += 1;
        c->mtp_stats[1] += n_active;
    } else if (logits) std::memcpy(logits, out->data, sizeof(float) * N_VOCAB);
    if (dump && dump->dir) {
        const std::string d = std::string(dump->dir);
        ::mkdir(d.c_str(), 0700);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * t = ggml_graph_node(gf, i);
            if (t->op != GGML_OP_RMS_NORM && name_match(t->name, pats) && t->data) write_dump(d + "/" + t->name + ".bin", t);
        }
    }
    finish();
    return 0;
}

int fg_decode(fg_ctx * c, const int32_t * tokens, int n_tokens, int n_threads, float * logits, const fg_dump * dump) {
    return fg_decode_impl(c, tokens, n_tokens, n_threads, logits, dump, nullptr);
}

void fg_ctx_set_graph_reuse(fg_ctx * c, int on) {
    c->reuse_graph = on;
    if (!on) {
        for (auto & d : c->dcs) d.reset();
        c->verify_galloc_owner = nullptr;
    }
}

void fg_set_repack_ops(const fg_repack_ops * ops) {
    if (ops) g_repack_ops = *ops;
    else     g_repack_ops = fg_repack_ops{};
}

int fg_model_mark_repacked(fg_model * m, const char * name) {
    if (!m || !name) return -1;
    auto it = m->by_name.find(name);
    if (it == m->by_name.end() || !it->second) return -1;
    it->second->extra = (void *) &g_repack_tag;
    return 0;
}

int fg_model_mark_npu(fg_model * m, const char * name) {
    if (!m || !name) return -1;
    std::string s(name);
    const std::string suffix = ".attn_qkv_gate.fused";
    if (s.size() > suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0) {
        std::string qkv_name = s.substr(0, s.size() - suffix.size()) + ".attn_qkv.weight";
        auto it = m->by_name.find(qkv_name);
        if (it == m->by_name.end() || !it->second) return -1;
        m->npu_fused_qkv_gate.insert(it->second);
        return 0;
    }
    const std::string shexp_suffix = ".ffn_gate_up_shexp.fused";
    if (s.size() > shexp_suffix.size() && s.compare(s.size() - shexp_suffix.size(), shexp_suffix.size(), shexp_suffix) == 0) {
        std::string g_name = s.substr(0, s.size() - shexp_suffix.size()) + ".ffn_gate_shexp.weight";
        auto it = m->by_name.find(g_name);
        if (it == m->by_name.end() || !it->second) return -1;
        m->npu_fused_shexp.insert(it->second);
        return 0;
    }
    const std::string kv_idx_suffix = ".attn_kv_index_qk.fused";
    if (s.size() > kv_idx_suffix.size() && s.compare(s.size() - kv_idx_suffix.size(), kv_idx_suffix.size(), kv_idx_suffix) == 0) {
        std::string k_name = s.substr(0, s.size() - kv_idx_suffix.size()) + ".attn_k.weight";
        auto it = m->by_name.find(k_name);
        if (it == m->by_name.end() || !it->second) return -1;
        m->npu_fused_kv_idx.insert(it->second);
        return 0;
    }
    auto it = m->by_name.find(name);
    if (it != m->by_name.end() && it->second) {
        m->npu_tensors.insert(it->second);
        return 0;
    }
    if (ggml_tensor * mtp_t = fg_mtp_find_tensor(m, name)) {
        m->npu_tensors.insert(mtp_t);
        return 0;
    }
    return -1;
}

void fg_ctx_set_npu_mm_fn(fg_ctx * c, fg_npu_mm_fn fn, void * userdata, int min_tokens) {
    if (!c) return;
    c->npu_mm_fn = fn;
    c->npu_mm_ud = userdata;
    c->npu_min_tokens = min_tokens > 0 ? min_tokens : 64;
    c->npu_failed = false;
}

void fg_ctx_set_npu_limits(fg_ctx * c, size_t max_act_bytes, size_t max_out_bytes) {
    if (!c) return;
    if (max_act_bytes > 0) c->npu_max_act_bytes = (int64_t) max_act_bytes;
    if (max_out_bytes > 0) c->npu_max_out_bytes = (int64_t) max_out_bytes;
}

void fg_ctx_set_npu_hc_mix_fn(fg_ctx * c, fg_npu_hc_mix_fn fn, void * userdata) {
    if (!c) return;
    c->npu_hc_mix_fn = fn;
    c->npu_hc_mix_ud = userdata;
}

void fg_ctx_set_npu_hc_chain_fn(fg_ctx * c, fg_npu_hc_chain_fn fn, void * userdata) {
    if (!c) return;
    c->npu_hc_chain_fn = fn;
    c->npu_hc_chain_ud = userdata;
}

void fg_ctx_set_npu_shexp_chain_fn(fg_ctx * c, fg_npu_shexp_chain_fn fn, void * userdata) {
    if (!c) return;
    c->npu_shexp_chain_fn = fn;
    c->npu_shexp_chain_ud = userdata;
}

void fg_ctx_set_npu_direct_act_fn(fg_ctx * c, fg_npu_direct_act_fn fn, void * userdata) {
    if (!c) return;
    c->npu_direct_act_fn = fn;
    c->npu_direct_act_ud = userdata;
}

int fg_npu_acquire_act_ptr(fg_ctx * c, uintptr_t xn_key, int64_t T, int64_t K,
                           uint16_t ** act_ptr_out, volatile uint8_t ** overflow_out,
                           int ith, int nth) {
    if (!c || c->npu_failed || !c->npu_direct_act_fn || !act_ptr_out || !overflow_out) return -1;
    return c->npu_direct_act_fn(FG_DIRECT_ACT_ACQUIRE, xn_key, T, K,
                                act_ptr_out, overflow_out, nullptr, ith, nth, c->npu_direct_act_ud);
}

int fg_model_mark_gpu(fg_model * m, const char * name) {
    if (!m || !name) return -1;
    auto it = m->by_name.find(name);
    if (it == m->by_name.end() || !it->second) return -1;
    m->gpu_tensors.insert(it->second);
    return 0;
}

void fg_ctx_set_gpu_mm_fn(fg_ctx * c, fg_npu_mm_fn fn, void * userdata, int min_tokens) {
    if (!c) return;
    c->gpu_mm_fn = fn;
    c->gpu_mm_ud = userdata;
    c->gpu_min_tokens = min_tokens > 0 ? min_tokens : 64;
    c->gpu_failed = false;
}

void fg_model_set_ple_fn(fg_model * m, fg_ple_io_fn fn, void * userdata) {
    if (!m) return;
    m->ple_fn = fn;
    m->ple_ud = userdata;
}

int fg_selftest_repack(int nth) {
    if (!g_repack_ops.gemv_q4k) {
        std::fprintf(stderr, "fg_selftest_repack: repack ops not registered\n");
        return -1;
    }
    const size_t mem = 64u << 20;
    std::vector<uint8_t> buf(mem);
    ggml_init_params ip = {mem, buf.data(), false};
    ggml_context * ctx = ggml_init(ip);
    uint64_t s = 0x517CC1B727220A95ull;
    auto rnd = [&]() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return (float) ((s >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
    };
    const int64_t K = 512, R = 64;
    const ggml_type tys[] = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};
    const int64_t ts[] = {1, 2, 3, 4, 5, 16, 19};
    bool ok = true;
    for (ggml_type ty : tys) {
        ggml_tensor * w_raw = ggml_new_tensor_2d(ctx, ty, K, R);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, ty, K, R);
        w->extra = (void *) &g_repack_tag;
        std::vector<float> wf((size_t) K * R);
        for (auto & v : wf) v = rnd() * 0.1f;
        ggml_quantize_chunk(ty, wf.data(), w_raw->data, 0, R, K, nullptr);
        int rok = -1;
        if (ty == GGML_TYPE_Q4_K)      rok = g_repack_ops.repack_q4k(w_raw->data, w->data, R, K);
        else if (ty == GGML_TYPE_Q5_K) rok = g_repack_ops.repack_q5k(w_raw->data, w->data, R, K);
        else if (ty == GGML_TYPE_Q6_K) rok = g_repack_ops.repack_q6k(w_raw->data, w->data, R, K);
        else                           rok = g_repack_ops.repack_q80(w_raw->data, w->data, R, K);
        if (rok != 0) {
            std::fprintf(stderr, "fg_selftest_repack FAIL repack %s\n", ggml_type_name(ty));
            ok = false;
            continue;
        }

        ggml_tensor * xall = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 19);
        for (int64_t i = 0; i < K * 19; ++i) ((float *) xall->data)[i] = rnd();

        // Reference: production ggml_mul_mat on raw weights (1 token at a time)
        std::vector<std::vector<float>> ref_ggml(19, std::vector<float>(R));
        std::vector<std::vector<float>> ref1(19, std::vector<float>(R));
        for (int64_t t = 0; t < 19; ++t) {
            ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
            std::memcpy(x1->data, (const float *) xall->data + t * K, sizeof(float) * K);
            ggml_tensor * yg = ggml_mul_mat(ctx, w_raw, x1);
            ggml_tensor * a[2] = {w, x1};
            ggml_tensor * y = ggml_custom_4d(ctx, GGML_TYPE_F32, R, 1, 1, 1, a, 2, repack_mm_op, GGML_N_TASKS_MAX, nullptr);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, yg);
            ggml_build_forward_expand(gf, y);
            ggml_graph_compute_with_ctx(ctx, gf, nth);
            std::memcpy(ref_ggml[t].data(), yg->data, sizeof(float) * R);
            std::memcpy(ref1[t].data(), y->data, sizeof(float) * R);
            float max_d = 0.0f;
            for (int64_t r = 0; r < R; ++r) {
                float d = std::fabs(ref1[t][r] - ref_ggml[t][r]);
                if (d > max_d) max_d = d;
            }
            if (!(max_d < 5e-4f)) {
                std::fprintf(stderr, "fg_selftest_repack FAIL %s T=1 vs ggml_mul_mat max_diff=%.3e\n",
                             ggml_type_name(ty), max_d);
                ok = false;
            }
        }
        for (int64_t T : ts) {
            if (T == 1) continue;
            ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            std::memcpy(xt->data, xall->data, sizeof(float) * K * T);
            ggml_tensor * y = nullptr;
            if (T >= 5) {
                const bool is_q80 = ty == GGML_TYPE_Q8_0;
                const size_t bytes = (size_t) T * repack_act_row_bytes(ty, K);
                ggml_tensor * pa[1] = {xt};
                ggml_tensor * pk = ggml_custom_4d(ctx, GGML_TYPE_I8, (int64_t) bytes, 1, 1, 1, pa, 1, repack_pack_op,
                                                  GGML_N_TASKS_MAX, (void *) (uintptr_t) (is_q80 ? 1u : 0u));
                ggml_tensor * a[2] = {w, pk};
                y = ggml_custom_4d(ctx, GGML_TYPE_F32, R, T, 1, 1, a, 2, repack_mm_op, GGML_N_TASKS_MAX, nullptr);
            } else {
                ggml_tensor * a[2] = {w, xt};
                y = ggml_custom_4d(ctx, GGML_TYPE_F32, R, T, 1, 1, a, 2, repack_mm_op, GGML_N_TASKS_MAX, nullptr);
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_graph_compute_with_ctx(ctx, gf, nth);
            bool exact = true;
            float max_diff = 0.0f;
            for (int64_t t = 0; t < T; ++t) {
                const float * row = (const float *) y->data + t * R;
                for (int64_t r = 0; r < R; ++r) {
                    if (row[r] != ref1[t][r]) exact = false;
                    float d = std::fabs(row[r] - ref1[t][r]);
                    if (d > max_diff) max_diff = d;
                }
            }
            if (T <= 4 && !exact) {
                std::fprintf(stderr, "fg_selftest_repack FAIL %s T=%lld not bitwise vs T=1 (max_diff=%.3e)\n",
                             ggml_type_name(ty), (long long) T, max_diff);
                ok = false;
            }
            if (T >= 5 && !(max_diff < 1e-3f)) {
                std::fprintf(stderr, "fg_selftest_repack FAIL %s T=%lld max_diff=%.3e\n",
                             ggml_type_name(ty), (long long) T, max_diff);
                ok = false;
            }
        }
    }
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, R);
        std::vector<float> wf((size_t) K * R);
        for (auto & v : wf) v = rnd() * 0.1f;
        ggml_quantize_chunk(GGML_TYPE_BF16, wf.data(), w->data, 0, R, K, nullptr);
        ggml_tensor * xall = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 19);
        for (int64_t i = 0; i < K * 19; ++i) ((float *) xall->data)[i] = rnd();
        std::vector<std::vector<float>> ref1(19, std::vector<float>(R));
        for (int64_t t = 0; t < 19; ++t) {
            ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
            std::memcpy(x1->data, (const float *) xall->data + t * K, sizeof(float) * K);
            ggml_tensor * yg = ggml_mul_mat(ctx, w, x1);
            ggml_tensor * a[2] = {w, x1};
            ggml_tensor * y = ggml_custom_4d(ctx, GGML_TYPE_F32, R, 1, 1, 1, a, 2, bf16_mm_op, GGML_N_TASKS_MAX, nullptr);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, yg);
            ggml_build_forward_expand(gf, y);
            ggml_graph_compute_with_ctx(ctx, gf, nth);
            std::memcpy(ref1[t].data(), y->data, sizeof(float) * R);
            float max_d = 0.0f;
            for (int64_t r = 0; r < R; ++r) max_d = std::max(max_d, std::fabs(ref1[t][r] - ((float *) yg->data)[r]));
            if (!(max_d < 5e-4f)) {
                std::fprintf(stderr, "fg_selftest_repack FAIL BF16 T=1 vs ggml max_diff=%.3e\n", max_d);
                ok = false;
            }
        }
        for (int64_t T : ts) {
            if (T == 1) continue;
            ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            std::memcpy(xt->data, xall->data, sizeof(float) * K * T);
            ggml_tensor * y = nullptr;
            if (T >= 5) {
                const size_t bytes = (size_t) ((T + 7) / 8) * (size_t) K * 8u * sizeof(uint16_t);
                ggml_tensor * pa[1] = {xt};
                ggml_tensor * pk = ggml_custom_4d(ctx, GGML_TYPE_I8, (int64_t) bytes, 1, 1, 1, pa, 1, bf16_pack_op, GGML_N_TASKS_MAX, nullptr);
                ggml_tensor * a[2] = {w, pk};
                y = ggml_custom_4d(ctx, GGML_TYPE_F32, R, T, 1, 1, a, 2, bf16_mm_op, GGML_N_TASKS_MAX, nullptr);
            } else {
                ggml_tensor * a[2] = {w, xt};
                y = ggml_custom_4d(ctx, GGML_TYPE_F32, R, T, 1, 1, a, 2, bf16_mm_op, GGML_N_TASKS_MAX, nullptr);
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_graph_compute_with_ctx(ctx, gf, nth);
            bool exact = true;
            float max_d = 0.0f;
            for (int64_t t = 0; t < T; ++t) {
                const float * row = (const float *) y->data + t * R;
                for (int64_t r = 0; r < R; ++r) {
                    if (row[r] != ref1[t][r]) exact = false;
                    max_d = std::max(max_d, std::fabs(row[r] - ref1[t][r]));
                }
            }
            if (T <= 4 && !exact) {
                std::fprintf(stderr, "fg_selftest_repack FAIL BF16 T=%lld not bitwise vs T=1\n", (long long) T);
                ok = false;
            }
            if (T >= 5 && !(max_d < 5e-4f)) {
                std::fprintf(stderr, "fg_selftest_repack FAIL BF16 T=%lld max_diff=%.3e\n", (long long) T, max_d);
                ok = false;
            }
        }
    }
#endif
    // Model-free test of repack_moe_op (3D repacked Q5_K gate/up/down experts) vs ggml_mul_mat_id + ggml_swiglu_split.
    {
        const int64_t E = 256, FF = 256, NE = 6, NU = 4, NT = 2;
        const ggml_type ety = GGML_TYPE_Q5_K;
        ggml_tensor * wg_raw = ggml_new_tensor_3d(ctx, ety, E, FF, NE);
        ggml_tensor * wu_raw = ggml_new_tensor_3d(ctx, ety, E, FF, NE);
        ggml_tensor * wd_raw = ggml_new_tensor_3d(ctx, ety, FF, E, NE);
        ggml_tensor * wg = ggml_new_tensor_3d(ctx, ety, E, FF, NE);
        ggml_tensor * wu = ggml_new_tensor_3d(ctx, ety, E, FF, NE);
        ggml_tensor * wd = ggml_new_tensor_3d(ctx, ety, FF, E, NE);
        wg->extra = wu->extra = wd->extra = (void *) &g_repack_tag;
        std::vector<float> tmp((size_t) E * FF);
        auto init_exp = [&](ggml_tensor * raw, ggml_tensor * rep, int64_t k, int64_t r) {
            for (int64_t e = 0; e < NE; ++e) {
                for (auto & v : tmp) v = rnd() * 0.1f;
                void * pr = (char *) raw->data + (size_t) e * raw->nb[2];
                void * pp = (char *) rep->data + (size_t) e * rep->nb[2];
                ggml_quantize_chunk(ety, tmp.data(), pr, 0, r, k, nullptr);
                if (g_repack_ops.repack_q5k(pr, pp, r, k) != 0) ok = false;
            }
        };
        init_exp(wg_raw, wg, E, FF);
        init_exp(wu_raw, wu, E, FF);
        init_exp(wd_raw, wd, FF, E);
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, 1, NT);
        for (int64_t i = 0; i < E * NT; ++i) ((float *) x->data)[i] = rnd();
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, NU, NT);
        const int32_t sel[8] = {0, 2, 3, 5, 1, 2, 4, 5};
        std::memcpy(ids->data, sel, sizeof(sel));
        ggml_tensor * ref_u = ggml_mul_mat_id(ctx, wu_raw, x, ids);
        ggml_tensor * ref_g = ggml_mul_mat_id(ctx, wg_raw, x, ids);
        ggml_tensor * ref_a = ggml_swiglu_split(ctx, ref_g, ref_u);
        ggml_tensor * ref_y = ggml_mul_mat_id(ctx, wd_raw, ref_a, ids);
        ggml_tensor * a[5] = {wg, wu, wd, x, ids};
        ggml_tensor * got_y = ggml_custom_4d(ctx, GGML_TYPE_F32, E, NU, NT, 1, a, 5, repack_moe_op, GGML_N_TASKS_MAX, nullptr);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ref_y);
        ggml_build_forward_expand(gf, got_y);
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        float max_d = 0.0f;
        const float * ry = (const float *) ref_y->data;
        const float * gy = (const float *) got_y->data;
        for (int64_t i = 0; i < E * NU * NT; ++i) {
            float d = std::fabs(ry[i] - gy[i]);
            if (d > max_d) max_d = d;
        }
        if (!(max_d < 5e-4f)) {
            std::fprintf(stderr, "fg_selftest_repack FAIL repack_moe_op max_diff=%.3e\n", max_d);
            ok = false;
        }
    }
    ggml_free(ctx);
    int fg_selftest_two_wave_head(int nth);
    if (fg_selftest_two_wave_head(nth) != 0) ok = false;
    return ok ? 0 : 1;
}

int fg_selftest_two_wave_head(int nth) {
    if (nth < 1) nth = 1;
    if (!g_repack_ops.repack_q6k || !g_repack_ops.gemv_q6k) return 0;
    ggml_init_params gp = { 64u * 1024u * 1024u, nullptr, false };
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) return 1;
    uint32_t rng = 0x2468ace1u;
    auto rnd = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((int32_t) (rng >> 8) / 8388608.0f) - 1.0f;
    };
    const int64_t K = 256, R = 512;
    ggml_tensor * w_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, K, R);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, K, R);
    w->extra = (void *) &g_repack_tag;
    std::vector<float> wf((size_t) K * R);
    for (auto & v : wf) v = rnd() * 0.1f;
    ggml_quantize_chunk(GGML_TYPE_Q6_K, wf.data(), w_raw->data, 0, R, K, nullptr);
    if (g_repack_ops.repack_q6k(w_raw->data, w->data, R, K) != 0) {
        ggml_free(ctx);
        return 1;
    }

    auto reduce_am = [](const fg_ctx & fc, int nt, std::vector<int32_t> & out_am) {
        out_am.resize(nt);
        for (int t = 0; t < nt; ++t) {
            int32_t best = fc.fused_am.idx[0][t];
            float bv = fc.fused_am.val[0][t];
            for (int th = 1; th < fc.fused_am.nth; ++th) {
                if (fc.fused_am.val[th][t] > bv) {
                    bv = fc.fused_am.val[th][t];
                    best = fc.fused_am.idx[th][t];
                }
            }
            out_am[t] = best;
        }
    };

    // Test both T = 6 (4+2, entry_prob <= 0.25) and T = 12 (8+4, entry_prob <= 0.35),
    // verifying skip-B, run-B, and high-prob single-wave cases are 100% bitwise exact.
    bool ok = true;
    auto run_two_wave_suite = [&](int64_t T, int wave_a, const int32_t * parents,
                                  int entry_ln_a, int entry_ln_b, float low_each, float high_each,
                                  int enter_parent, int enter_child) {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        for (int64_t i = 0; i < K * T; ++i) ((float *) x->data)[i] = rnd();

        auto fc = std::make_unique<fg_ctx>();
        fc->lane_drop_enabled = 1;
        fc->active_lanes.store((int) T, std::memory_order_relaxed);
        fc->fused_am.active = true;
        fc->fused_am.has_surv = false;
        fc->fused_am.done = false;
        fc->fused_am.two_wave_skip_b = false;
        ggml_tensor * a[2] = {w, x};
        ggml_tensor * y_ref = ggml_custom_4d(ctx, GGML_TYPE_F32, R, T, 1, 1, a, 2, repack_mm_head_op, GGML_N_TASKS_MAX, fc.get());
        ggml_cgraph * gf_ref = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf_ref, y_ref);
        ggml_graph_compute_with_ctx(ctx, gf_ref, nth);

        if (!fc->fused_am.done || fc->fused_am.nt != T) {
            std::fprintf(stderr, "fg_selftest_two_wave_head FAIL T=%lld ref done=%d nt=%d\n",
                         (long long) T, (int) fc->fused_am.done, fc->fused_am.nt);
            ok = false;
            return;
        }
        std::vector<int32_t> ref_am;
        reduce_am(*fc, (int) T, ref_am);
        std::vector<float> ref_logits((const float *) y_ref->data, (const float *) y_ref->data + (size_t) T * R);

        // Case 1: low entry_prob, greedy path rejects inside Wave A -> Wave B skipped!
        {
            fc->active_lanes.store((int) T, std::memory_order_relaxed);
            fc->fused_am.active = true;
            fc->fused_am.has_surv = true;
            fc->fused_am.done = false;
            fc->fused_am.two_wave_skip_b = false;
            for (int i = 0; i < T; ++i) {
                fc->fused_am.parents[i] = parents[i];
                fc->fused_am.surv[i] = (i == entry_ln_a || i == entry_ln_b) ? low_each : 0.90f;
                fc->fused_am.toks[i] = (i == 0) ? 0 : (ref_am[parents[i]] ^ 1);
            }
            fc->fused_am.toks[1] = ref_am[0];
            fc->fused_am.toks[2] = ref_am[1];
            // Lane 3 mismatches ref_am[2] -> stops at lane 2 (< wave_a)!
            ggml_tensor * y1 = ggml_custom_4d(ctx, GGML_TYPE_F32, R, T, 1, 1, a, 2, repack_mm_head_op, GGML_N_TASKS_MAX, fc.get());
            ggml_cgraph * gf1 = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf1, y1);
            ggml_graph_compute_with_ctx(ctx, gf1, nth);
            if (!fc->fused_am.done || !fc->fused_am.two_wave_skip_b ||
                fc->fused_am.nt != wave_a || fc->active_lanes.load() != wave_a) {
                std::fprintf(stderr, "fg_selftest_two_wave_head FAIL T=%lld case1 skip_b=%d nt=%d active=%d\n",
                             (long long) T, (int) fc->fused_am.two_wave_skip_b, fc->fused_am.nt, fc->active_lanes.load());
                ok = false;
            }
            std::vector<int32_t> am1;
            reduce_am(*fc, wave_a, am1);
            for (int t = 0; t < wave_a; ++t) {
                if (am1[t] != ref_am[t]) {
                    std::fprintf(stderr, "fg_selftest_two_wave_head FAIL T=%lld case1 am[%d] %d != %d\n",
                                 (long long) T, t, am1[t], ref_am[t]);
                    ok = false;
                }
                const float * r_got = (const float *) y1->data + (size_t) t * R;
                const float * r_ref = ref_logits.data() + (size_t) t * R;
                if (std::memcmp(r_got, r_ref, sizeof(float) * (size_t) R) != 0) {
                    std::fprintf(stderr, "fg_selftest_two_wave_head FAIL T=%lld case1 logits[%d] not bitwise exact\n",
                                 (long long) T, t);
                    ok = false;
                }
            }
        }

        // Case 2: low entry_prob, greedy path matches into Wave B -> Wave B runs & bitwise exact!
        {
            fc->active_lanes.store((int) T, std::memory_order_relaxed);
            fc->fused_am.active = true;
            fc->fused_am.has_surv = true;
            fc->fused_am.done = false;
            fc->fused_am.two_wave_skip_b = false;
            for (int i = 0; i < T; ++i) {
                fc->fused_am.parents[i] = parents[i];
                fc->fused_am.surv[i] = (i == entry_ln_a || i == entry_ln_b) ? low_each : 0.90f;
                fc->fused_am.toks[i] = (i == 0) ? 0 : (ref_am[parents[i]] ^ 1);
            }
            // Match chain 0 -> ... -> enter_parent -> enter_child (>= wave_a).
            for (int ln = enter_child; ln > 0; ln = parents[ln]) {
                fc->fused_am.toks[ln] = ref_am[parents[ln]];
            }
            (void) enter_parent;
            ggml_tensor * y2 = ggml_custom_4d(ctx, GGML_TYPE_F32, R, T, 1, 1, a, 2, repack_mm_head_op, GGML_N_TASKS_MAX, fc.get());
            ggml_cgraph * gf2 = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf2, y2);
            ggml_graph_compute_with_ctx(ctx, gf2, nth);
            if (!fc->fused_am.done || fc->fused_am.two_wave_skip_b ||
                fc->fused_am.nt != T || fc->active_lanes.load() != T) {
                std::fprintf(stderr, "fg_selftest_two_wave_head FAIL T=%lld case2 skip_b=%d nt=%d active=%d\n",
                             (long long) T, (int) fc->fused_am.two_wave_skip_b, fc->fused_am.nt, fc->active_lanes.load());
                ok = false;
            }
            std::vector<int32_t> am2;
            reduce_am(*fc, (int) T, am2);
            for (int t = 0; t < T; ++t) {
                if (am2[t] != ref_am[t]) {
                    std::fprintf(stderr, "fg_selftest_two_wave_head FAIL T=%lld case2 am[%d] %d != %d\n",
                                 (long long) T, t, am2[t], ref_am[t]);
                    ok = false;
                }
                const float * r_got = (const float *) y2->data + (size_t) t * R;
                const float * r_ref = ref_logits.data() + (size_t) t * R;
                if (std::memcmp(r_got, r_ref, sizeof(float) * (size_t) R) != 0) {
                    std::fprintf(stderr, "fg_selftest_two_wave_head FAIL T=%lld case2 logits[%d] not bitwise exact\n",
                                 (long long) T, t);
                    ok = false;
                }
            }
        }

        // Case 3: high entry_prob > threshold -> single-wave Head runs all T lanes bitwise exact!
        {
            fc->active_lanes.store((int) T, std::memory_order_relaxed);
            fc->fused_am.active = true;
            fc->fused_am.has_surv = true;
            fc->fused_am.done = false;
            fc->fused_am.two_wave_skip_b = false;
            for (int i = 0; i < T; ++i) {
                fc->fused_am.parents[i] = parents[i];
                fc->fused_am.surv[i] = (i == entry_ln_a || i == entry_ln_b) ? high_each : 0.90f;
                fc->fused_am.toks[i] = (i == 0) ? 0 : (ref_am[parents[i]] ^ 1);
            }
            ggml_tensor * y3 = ggml_custom_4d(ctx, GGML_TYPE_F32, R, T, 1, 1, a, 2, repack_mm_head_op, GGML_N_TASKS_MAX, fc.get());
            ggml_cgraph * gf3 = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf3, y3);
            ggml_graph_compute_with_ctx(ctx, gf3, nth);
            if (!fc->fused_am.done || fc->fused_am.two_wave_skip_b ||
                fc->fused_am.nt != T || fc->active_lanes.load() != T) {
                std::fprintf(stderr, "fg_selftest_two_wave_head FAIL T=%lld case3 skip_b=%d nt=%d active=%d\n",
                             (long long) T, (int) fc->fused_am.two_wave_skip_b, fc->fused_am.nt, fc->active_lanes.load());
                ok = false;
            }
            std::vector<int32_t> am3;
            reduce_am(*fc, (int) T, am3);
            for (int t = 0; t < T; ++t) {
                if (am3[t] != ref_am[t]) ok = false;
                const float * r_got = (const float *) y3->data + (size_t) t * R;
                const float * r_ref = ref_logits.data() + (size_t) t * R;
                if (std::memcmp(r_got, r_ref, sizeof(float) * (size_t) R) != 0) ok = false;
            }
        }
    };

    // T = 6 (4+2): tree 0->1->2->3->4 plus branch 2->5; entry_prob = 0.20 (<= 0.25) vs 0.30 (> 0.25).
    const int32_t parents6[6] = {-1, 0, 1, 2, 3, 2};
    run_two_wave_suite(6, 4, parents6, 4, 5, 0.10f, 0.15f, 2, 5);

    // T = 12 (8+4): tree 0->1->2->3->4->5->6->7 plus branches 3->8->9 and 7->10->11;
    // entry_prob = 0.20 (<= 0.35) vs 0.60 (> 0.35).
    const int32_t parents12[12] = {-1, 0, 1, 2, 3, 4, 5, 6, 3, 8, 7, 10};
    run_two_wave_suite(12, 8, parents12, 8, 10, 0.10f, 0.30f, 3, 8);

    ggml_free(ctx);
    return ok ? 0 : 1;
}

int fg_selftest_gdn_chunked(int nth) {
    if (nth < 1) nth = 1;
#if !defined(__ARM_NEON)
    return 0;
#else
    ggml_init_params gp = { 256u * 1024u * 1024u, nullptr, false };
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) return 1;
    uint32_t rng = 0x9e3779b9u;
    auto rnd = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((int32_t) (rng >> 8) / 8388608.0f) - 1.0f;
    };
    const int64_t S_v = 128, H_k = 4, H_v = 8;
    bool ok = true;

    struct Case {
        const char * name;
        int64_t T;
        float g_scale;
        float g_bias;
        bool zero_init;
    };
    const Case cases[] = {
        {"c64_single",         64,  0.15f,  0.0f,  false},
        {"c64_two_chunks",    128,  0.15f,  0.0f,  false},
        {"c64_non_mult4",     137,  0.15f,  0.0f,  false},
        {"c64_scalar_tail",    67,  0.15f,  0.0f,  false},
        {"c64_to_c32_decay",  128,  0.20f, -0.95f, false}, // |acc_g| > 40 over 64, <= 40 over 32
        {"c64_to_scalar_dec",  64,  0.20f, -2.80f, false}, // |acc_g| > 40 even over 16 -> scalar
        {"c64_zero_state",    128,  0.15f,  0.0f,  true},
    };

    for (const auto & tc : cases) {
        ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, tc.T, 1);
        ggml_tensor * k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, tc.T, 1);
        ggml_tensor * v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_v, tc.T, 1);
        ggml_tensor * gt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, tc.T, 1);
        ggml_tensor * bt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, tc.T, 1);
        ggml_tensor * st = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H_v, 1);
        // L2-normalized Q/K (matching Qwen4 GDN RMS/L2 norm) so state remains well-conditioned.
        for (int64_t t = 0; t < tc.T; ++t) {
            for (int64_t hk = 0; hk < H_k; ++hk) {
                float * qp = (float *) ((char *) q->data + (size_t) hk * q->nb[1] + (size_t) t * q->nb[2]);
                float * kp = (float *) ((char *) k->data + (size_t) hk * k->nb[1] + (size_t) t * k->nb[2]);
                float nq = 0.0f, nk = 0.0f;
                for (int i = 0; i < S_v; ++i) {
                    qp[i] = rnd();
                    kp[i] = rnd();
                    nq += qp[i] * qp[i];
                    nk += kp[i] * kp[i];
                }
                const float iq = 1.0f / std::sqrt(nq + 1e-6f);
                const float ik = 1.0f / std::sqrt(nk + 1e-6f);
                for (int i = 0; i < S_v; ++i) {
                    qp[i] *= iq;
                    kp[i] *= ik;
                }
            }
        }
        for (int64_t i = 0; i < ggml_nelements(v);  ++i) ((float *) v->data)[i]  = rnd() * 0.5f;
        for (int64_t i = 0; i < ggml_nelements(gt); ++i) ((float *) gt->data)[i] = tc.g_bias - std::fabs(rnd()) * tc.g_scale;
        for (int64_t i = 0; i < ggml_nelements(bt); ++i) ((float *) bt->data)[i] = 0.05f + 0.45f * (rnd() + 1.0f);
        if (tc.zero_init) {
            std::memset(st->data, 0, ggml_nbytes(st));
        } else {
            for (int64_t i = 0; i < ggml_nelements(st); ++i) ((float *) st->data)[i] = rnd() * 0.05f;
        }

        ggml_tensor * ref = ggml_gated_delta_net(ctx, q, k, v, gt, bt, st, 1);
        ggml_tensor * ga[6] = {q, k, v, gt, bt, st};
        const int64_t total_out = S_v * H_v * (tc.T + S_v);
        ggml_tensor * got = ggml_custom_4d(ctx, GGML_TYPE_F32, total_out, 1, 1, 1, ga, 6, fg_gdn_x4_op,
                                           GGML_N_TASKS_MAX, (void *) (uintptr_t) 1);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ref);
        ggml_build_forward_expand(gf, got);
        ggml_graph_compute_with_ctx(ctx, gf, nth);

        const float * rp = (const float *) ref->data;
        const float * gp_out = (const float *) got->data;
        float max_d = 0.0f;
        for (int64_t i = 0; i < total_out; ++i) {
            if (!std::isfinite(gp_out[i])) {
                std::fprintf(stderr, "fg_selftest_gdn_chunked FAIL %s non-finite at %lld\n", tc.name, (long long) i);
                ok = false;
                break;
            }
            const float d = std::fabs(rp[i] - gp_out[i]);
            if (d > max_d) max_d = d;
        }
        if (!(max_d < 1e-5f)) {
            std::fprintf(stderr, "fg_selftest_gdn_chunked FAIL %s (T=%lld nth=%d) max_d=%.3e >= 1e-5\n",
                         tc.name, (long long) tc.T, nth, max_d);
            ok = false;
        }

        // For zero_init, also verify the st_is_zero=true fast path directly against ref!
        if (tc.zero_init) {
            std::vector<float> direct_out((size_t) total_out, 0.0f);
            float * direct_st = direct_out.data() + (size_t) (S_v * H_v * tc.T);
            for (int64_t h = 0; h < H_v; ++h) {
                fg_gdn_chunked_head_128(q, k, v, gt, bt, nullptr,
                                        direct_st + (size_t) h * (size_t) (S_v * S_v),
                                        direct_out.data(), 0, h, h % H_k, H_v, tc.T, true);
            }
            float max_dz = 0.0f;
            for (int64_t i = 0; i < total_out; ++i) {
                const float d = std::fabs(rp[i] - direct_out[(size_t) i]);
                if (d > max_dz) max_dz = d;
            }
            if (!(max_dz < 1e-5f)) {
                std::fprintf(stderr, "fg_selftest_gdn_chunked FAIL %s st_is_zero max_d=%.3e >= 1e-5\n",
                             tc.name, max_dz);
                ok = false;
            }
        }

        // Verify thread-count determinism (nth vs nth=1 bitwise exact).
        if (nth > 1 && tc.T == 137) {
            ggml_tensor * got1 = ggml_custom_4d(ctx, GGML_TYPE_F32, total_out, 1, 1, 1, ga, 6, fg_gdn_x4_op,
                                                GGML_N_TASKS_MAX, (void *) (uintptr_t) 1);
            ggml_cgraph * gf1 = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf1, got1);
            ggml_graph_compute_with_ctx(ctx, gf1, 1);
            if (std::memcmp(got->data, got1->data, (size_t) total_out * sizeof(float)) != 0) {
                std::fprintf(stderr, "fg_selftest_gdn_chunked FAIL %s nth=%d vs nth=1 not bitwise exact\n",
                             tc.name, nth);
                ok = false;
            }
        }
    }

    ggml_free(ctx);
    return ok ? 0 : 1;
#endif
}

int fg_selftest_fast_ops(int nth) {
    if (nth < 1) nth = 1;
#if !defined(__ARM_NEON)
    return 0;
#else
    if (fg_selftest_gdn_chunked(nth) != 0) return 1;
    ggml_init_params gp = { 256u * 1024u * 1024u, nullptr, false };
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) return 1;
    uint32_t rng = 0x51a7f00du;
    auto rnd = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((int32_t) (rng >> 8) / 8388608.0f) - 1.0f;
    };
    bool ok = true;

    // 1. Parity of fg_gdn_x4_op (bitwise for T=1, T=3 K=3, T=16 K=1; Chunked WY SGEMM < 5e-4 for T=64 K=1).
    const int64_t S_v = 128, H_k = 4, H_v = 8;
    const struct { int64_t T; int64_t K; float tol; } cases[4] = {
        {1, 1, 1e-6f}, {3, 3, 1e-6f}, {16, 1, 1e-6f}, {64, 1, 5e-4f}
    };
    for (const auto & tc : cases) {
        ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, tc.T, 1);
        ggml_tensor * k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, tc.T, 1);
        ggml_tensor * v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_v, tc.T, 1);
        ggml_tensor * gt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, tc.T, 1);
        ggml_tensor * bt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, tc.T, 1);
        ggml_tensor * st = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H_v, 1);
        for (int64_t i = 0; i < ggml_nelements(q);  ++i) ((float *) q->data)[i]  = rnd() * 0.1f;
        for (int64_t i = 0; i < ggml_nelements(k);  ++i) ((float *) k->data)[i]  = rnd() * 0.1f;
        for (int64_t i = 0; i < ggml_nelements(v);  ++i) ((float *) v->data)[i]  = rnd() * 0.5f;
        for (int64_t i = 0; i < ggml_nelements(gt); ++i) ((float *) gt->data)[i] = -std::fabs(rnd()) * 0.2f;
        for (int64_t i = 0; i < ggml_nelements(bt); ++i) ((float *) bt->data)[i] = 0.5f * (rnd() + 1.0f);
        for (int64_t i = 0; i < ggml_nelements(st); ++i) ((float *) st->data)[i] = rnd() * 0.05f;

        ggml_tensor * ref = ggml_gated_delta_net(ctx, q, k, v, gt, bt, st, tc.K);
        ggml_tensor * ga[6] = {q, k, v, gt, bt, st};
        const int64_t total_out = S_v * H_v * (tc.T + S_v * tc.K);
        ggml_tensor * got = ggml_custom_4d(ctx, GGML_TYPE_F32, total_out, 1, 1, 1, ga, 6, fg_gdn_x4_op,
                                           GGML_N_TASKS_MAX, (void *) (uintptr_t) tc.K);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ref);
        ggml_build_forward_expand(gf, got);
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        if (ggml_nelements(ref) != ggml_nelements(got)) {
            std::fprintf(stderr, "fg_selftest_fast_ops FAIL gdn size mismatch T=%lld K=%lld\n",
                         (long long) tc.T, (long long) tc.K);
            ok = false;
            continue;
        }
        const float * rp = (const float *) ref->data;
        const float * gp_out = (const float *) got->data;
        float max_d = 0.0f;
        bool exact = true;
        for (int64_t i = 0; i < total_out; ++i) {
            if (std::memcmp(&rp[i], &gp_out[i], sizeof(float)) != 0) exact = false;
            float d = std::fabs(rp[i] - gp_out[i]);
            if (d > max_d) max_d = d;
        }
        if (!exact && !(max_d < tc.tol)) {
            std::fprintf(stderr, "fg_selftest_fast_ops FAIL gdn T=%lld K=%lld exact=%d max_d=%.3e (tol %.3e)\n",
                         (long long) tc.T, (long long) tc.K, (int) exact, max_d, tc.tol);
            ok = false;
        }
    }

    // 1b. Parity of fg_ssm_conv_silu_op (strided qkv + in-place state update) vs concat + ssm_conv + silu.
    for (int64_t tc_t : {1, 2, 3, 16, 37}) {
        const int64_t CH = 64, PAD_CH = 96;
        ggml_tensor * comb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, PAD_CH, tc_t);
        ggml_tensor * qkv_v = ggml_view_3d(ctx, comb, CH, tc_t, 1, comb->nb[1], comb->nb[1] * tc_t, 0);
        ggml_tensor * st_ref = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * CH, 1);
        ggml_tensor * st_got = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * CH, 1);
        ggml_tensor * ckern  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, CH);
        for (int64_t i = 0; i < ggml_nelements(comb);  ++i) ((float *) comb->data)[i]   = rnd() * 2.0f;
        for (int64_t i = 0; i < ggml_nelements(ckern); ++i) ((float *) ckern->data)[i]  = rnd() * 0.5f;
        for (int64_t i = 0; i < 3 * CH; ++i) {
            float v = rnd() * 1.5f;
            ((float *) st_ref->data)[i] = v;
            ((float *) st_got->data)[i] = v;
        }
        ggml_tensor * st3 = ggml_reshape_3d(ctx, st_ref, 3, CH, 1);
        ggml_tensor * cin = ggml_concat(ctx, st3, ggml_transpose(ctx, qkv_v), 0);
        ggml_tensor * ref_y = ggml_silu(ctx, ggml_ssm_conv(ctx, cin, ckern));
        ggml_tensor * ca[3] = {qkv_v, st_got, ckern};
        ggml_tensor * got_y = ggml_custom_4d(ctx, GGML_TYPE_F32, CH, tc_t, 1, 1, ca, 3, fg_ssm_conv_silu_op, GGML_N_TASKS_MAX, nullptr);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cin);
        ggml_build_forward_expand(gf, ref_y);
        ggml_build_forward_expand(gf, got_y);
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        float max_d = 0.0f;
        for (int64_t i = 0; i < CH * tc_t; ++i) {
            float d = std::fabs(((const float *) ref_y->data)[i] - ((const float *) got_y->data)[i]);
            if (d > max_d) max_d = d;
        }
        if (!(max_d < 5e-6f)) {
            std::fprintf(stderr, "fg_selftest_fast_ops FAIL ssm_conv_silu T=%lld max_d=%.3e\n", (long long) tc_t, max_d);
            ok = false;
        }
        // Check updated conv_state matches tail columns [tc_t .. tc_t + 3) of cin.
        const float * cin_f = (const float *) cin->data;
        const float * stg_f = (const float *) st_got->data;
        const int64_t cw = 3 + tc_t;
        for (int64_t c = 0; c < CH; ++c) {
            for (int64_t j = 0; j < 3; ++j) {
                float d = std::fabs(cin_f[c * cw + tc_t + j] - stg_f[c * 3 + j]);
                if (!(d < 1e-6f)) {
                    std::fprintf(stderr, "fg_selftest_fast_ops FAIL ssm_conv_silu state T=%lld ch=%lld j=%lld d=%.3e\n",
                                 (long long) tc_t, (long long) c, (long long) j, d);
                    ok = false;
                    break;
                }
            }
        }
    }

    // 2. Parity of fused NEON rms_norm_mul, l2_norm, sigmoid, mul_sigmoid, and norm_gated.
    {
        const int64_t D = 128, H = 8, T = 16;
        ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, T, 1);
        ggml_tensor * z = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, T, 1);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        ggml_tensor * w2d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, H);
        for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = rnd() * 2.0f;
        for (int64_t i = 0; i < ggml_nelements(z); ++i) ((float *) z->data)[i] = rnd() * 12.0f;
        for (int64_t i = 0; i < D; ++i) ((float *) w->data)[i] = 1.0f + rnd() * 0.25f;
        for (int64_t i = 0; i < D * H; ++i) ((float *) w2d->data)[i] = 1.0f + rnd() * 0.25f;

        ggml_tensor * ref_rm = ggml_mul(ctx, ggml_rms_norm(ctx, x, EPS), w);
        ggml_tensor * ra[2] = {x, w};
        ggml_tensor * got_rm = ggml_custom_4d(ctx, GGML_TYPE_F32, D, H, T, 1, ra, 2, fg_rms_norm_mul_op, GGML_N_TASKS_MAX, nullptr);

        ggml_tensor * ref_rm2 = ggml_mul(ctx, ggml_rms_norm(ctx, x, EPS), w2d);
        ggml_tensor * ra2[2] = {x, w2d};
        ggml_tensor * got_rm2 = ggml_custom_4d(ctx, GGML_TYPE_F32, D, H, T, 1, ra2, 2, fg_rms_norm_mul_op, GGML_N_TASKS_MAX, nullptr);

        ggml_tensor * ref_l2 = ggml_scale(ctx, ggml_rms_norm(ctx, x, EPS / (float) D), 1.0f / sqrtf((float) D));
        ggml_tensor * la[1] = {x};
        ggml_tensor * got_l2 = ggml_custom_4d(ctx, GGML_TYPE_F32, D, H, T, 1, la, 1, fg_l2_norm_op, GGML_N_TASKS_MAX, nullptr);

        ggml_tensor * ref_sig = ggml_sigmoid(ctx, z);
        ggml_tensor * sa[1] = {z};
        ggml_tensor * got_sig = ggml_custom_4d(ctx, GGML_TYPE_F32, D, H, T, 1, sa, 1, fg_sigmoid_op, GGML_N_TASKS_MAX, nullptr);

        ggml_tensor * ref_ms = ggml_mul(ctx, x, ref_sig);
        ggml_tensor * ma[2] = {x, z};
        ggml_tensor * got_ms = ggml_custom_4d(ctx, GGML_TYPE_F32, D, H, T, 1, ma, 2, fg_mul_sigmoid_op, GGML_N_TASKS_MAX, nullptr);

        ggml_tensor * ref_ng = ggml_mul(ctx, ref_rm, ref_sig);
        ggml_tensor * na[3] = {x, w, z};
        ggml_tensor * got_ng = ggml_custom_4d(ctx, GGML_TYPE_F32, D, H, T, 1, na, 3, fg_norm_gated_op, GGML_N_TASKS_MAX, nullptr);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (ggml_tensor * t : {ref_rm, got_rm, ref_rm2, got_rm2, ref_l2, got_l2, ref_sig, got_sig, ref_ms, got_ms, ref_ng, got_ng}) {
            ggml_build_forward_expand(gf, t);
        }
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        auto check = [&](const char * label, ggml_tensor * a, ggml_tensor * b, float tol) {
            const int64_t n = ggml_nelements(a);
            float max_d = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                float d = std::fabs(((const float *) a->data)[i] - ((const float *) b->data)[i]);
                if (d > max_d) max_d = d;
            }
            if (!(max_d < tol)) {
                std::fprintf(stderr, "fg_selftest_fast_ops FAIL %s max_d=%.3e (tol %.3e)\n", label, max_d, tol);
                ok = false;
            }
        };
        check("rms_norm_mul",   ref_rm, got_rm, 2e-6f);
        check("rms_norm_mul2d", ref_rm2, got_rm2, 2e-6f);
        check("l2_norm",      ref_l2, got_l2, 2e-6f);
        check("sigmoid",      ref_sig, got_sig, 2e-6f);
        check("mul_sigmoid",  ref_ms, got_ms, 5e-6f);
        check("norm_gated",   ref_ng, got_ng, 5e-6f);

        // 3. Parity of fg_hc_pre_gated_op, fg_hc_post_op, and fg_moe_combine_op.
        const int64_t E = 128, NH = 4, NT = 8, ACT = 8;
        ggml_tensor * h_xn  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, NH, NT);
        ggml_tensor * h_g   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, NH, NT);
        ggml_tensor * h_res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, NH, NT);
        ggml_tensor * h_blk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, NT);
        ggml_tensor * h_inj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NH, NT);
        ggml_tensor * m_exp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, ACT, NT);
        ggml_tensor * m_wgt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, ACT, NT);
        for (ggml_tensor * t : {h_xn, h_g, h_res, h_blk, h_inj, m_exp, m_wgt}) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i) ((float *) t->data)[i] = rnd() * 2.0f;
        }
        ggml_tensor * ref_pre = ggml_dsv4_hc_pre_gated(ctx, h_xn, h_g, 1.0f / (float) NH);
        ggml_tensor * pre_a[2] = {h_xn, h_g};
        ggml_tensor * got_pre = ggml_custom_4d(ctx, GGML_TYPE_F32, E, NT, 1, 1, pre_a, 2, fg_hc_pre_gated_op, GGML_N_TASKS_MAX, nullptr);

        ggml_tensor * ref_post = ggml_dsv4_hc_post(ctx, h_blk, h_res, ggml_scale(ctx, ggml_sigmoid(ctx, h_inj), 2.0f), nullptr);
        ggml_tensor * post_a[3] = {h_res, h_blk, h_inj};
        ggml_tensor * got_post = ggml_custom_4d(ctx, GGML_TYPE_F32, E, NH, NT, 1, post_a, 3, fg_hc_post_op, GGML_N_TASKS_MAX, nullptr);

        ggml_tensor * mw = ggml_mul(ctx, m_exp, m_wgt);
        ggml_tensor * ref_moe = ggml_view_2d(ctx, mw, E, NT, mw->nb[2], 0);
        for (int64_t k = 1; k < ACT; ++k) {
            ref_moe = ggml_add(ctx, ref_moe, ggml_view_2d(ctx, mw, E, NT, mw->nb[2], k * mw->nb[1]));
        }
        ggml_tensor * moe_a[2] = {m_exp, m_wgt};
        ggml_tensor * got_moe = ggml_custom_4d(ctx, GGML_TYPE_F32, E, NT, 1, 1, moe_a, 2, fg_moe_combine_op, GGML_N_TASKS_MAX, nullptr);

        ggml_cgraph * gf2 = ggml_new_graph(ctx);
        for (ggml_tensor * t : {ref_pre, got_pre, ref_post, got_post, ref_moe, got_moe}) {
            ggml_build_forward_expand(gf2, t);
        }
        ggml_graph_compute_with_ctx(ctx, gf2, nth);
        check("hc_pre_gated", ref_pre, got_pre, 5e-6f);
        check("hc_post",      ref_post, got_post, 5e-6f);
        check("moe_combine",  ref_moe, got_moe, 5e-6f);

        // 3b. Parity of fg_scale_silu_op vs ggml_silu(ggml_scale(x, 0.25)) and npu_hc_up_mix_op
        // (both CPU fallback & hybrid mock NPU+CPU split) vs ggml_mul_mat + ggml_dsv4_hc_pre_gated.
        {
            const float sc = 0.25f;
            uint32_t sb = 0;
            std::memcpy(&sb, &sc, sizeof(float));
            ggml_tensor * ref_ss = ggml_silu(ctx, ggml_scale(ctx, z, sc));
            ggml_tensor * ssa[1] = {z};
            ggml_tensor * got_ss = ggml_custom_4d(ctx, GGML_TYPE_F32, D, H, T, 1, ssa, 1,
                                                  fg_scale_silu_op, GGML_N_TASKS_MAX, (void *) (uintptr_t) sb);
            ggml_cgraph * gf_ss = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf_ss, ref_ss);
            ggml_build_forward_expand(gf_ss, got_ss);
            ggml_graph_compute_with_ctx(ctx, gf_ss, nth);
            check("scale_silu", ref_ss, got_ss, 2e-6f);

            const int64_t HK = 256, HE = 64, HO = 4 * HE, HT = 67;
            ggml_tensor * w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HK, HO);
            ggml_tensor * lo_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HK, HT);
            ggml_tensor * xn_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HO, HT);
            for (int64_t i = 0; i < ggml_nelements(w_up); ++i) ((float *) w_up->data)[i] = rnd() * 0.1f;
            for (int64_t i = 0; i < ggml_nelements(lo_t); ++i) ((float *) lo_t->data)[i] = rnd() * 0.5f;
            for (int64_t i = 0; i < ggml_nelements(xn_t); ++i) ((float *) xn_t->data)[i] = rnd() * 1.0f;

            ggml_tensor * ref_g = ggml_mul_mat(ctx, w_up, lo_t);
            ggml_tensor * ref_m = ggml_dsv4_hc_pre_gated(
                ctx, ggml_reshape_3d(ctx, xn_t, HE, 4, HT),
                ggml_reshape_3d(ctx, ref_g, HE, 4, HT), 0.25f);

            struct MockHcNpu { const float * w; int64_t K, O; } mock{ (const float *) w_up->data, HK, HO };
            auto mock_cb = [](const char *, int64_t K, int64_t embd, int64_t hc, int64_t T_n,
                              const float * lo_p, const float * xn_p, float * mix_p,
                              int ith_m, int nth_m, void * ud_m) -> int {
                if (hc != 4 || !ud_m) return -1;
                if (!mix_p) return 0; // async launch ack
                const auto * mk = (const MockHcNpu *) ud_m;
                const int64_t O_m = 4 * embd;
                const int64_t r0 = T_n * ith_m / nth_m;
                const int64_t r1 = T_n * (ith_m + 1) / nth_m;
                std::vector<float> grow((size_t) O_m);
                for (int64_t t = r0; t < r1; ++t) {
                    const float * lp = lo_p + (size_t) t * (size_t) K;
                    for (int64_t r = 0; r < O_m; ++r) {
                        const float * wr = mk->w + (size_t) r * (size_t) K;
                        float s = 0.0f;
                        for (int64_t k = 0; k < K; ++k) s += lp[k] * wr[k];
                        grow[(size_t) r] = s;
                    }
                    fg_hc4_reduce_rows(xn_p + (size_t) t * (size_t) O_m, grow.data(),
                                       mix_p + (size_t) t * (size_t) embd, embd, 1);
                }
                return 0;
            };
            fg_ctx fake_c{};
            fake_c.npu_hc_mix_fn = mock_cb;
            fake_c.npu_hc_mix_ud = &mock;
            ggml_tensor * ha_n[3] = {w_up, lo_t, xn_t};
            ggml_tensor * got_m = ggml_custom_4d(ctx, GGML_TYPE_F32, HE, HT, 1, 1, ha_n, 3,
                                                 npu_hc_up_mix_op, GGML_N_TASKS_MAX, &fake_c);
            // Also test fallback path (npu_hc_mix_fn = nullptr) on the same inputs.
            fg_ctx fake_fb{};
            ggml_tensor * got_fb = ggml_custom_4d(ctx, GGML_TYPE_F32, HE, HT, 1, 1, ha_n, 3,
                                                  npu_hc_up_mix_op, GGML_N_TASKS_MAX, &fake_fb);
            ggml_cgraph * gf_hc = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf_hc, ref_m);
            ggml_build_forward_expand(gf_hc, got_m);
            ggml_build_forward_expand(gf_hc, got_fb);
            ggml_graph_compute_with_ctx(ctx, gf_hc, nth);
            check("npu_hc_up_mix",    ref_m, got_m,  1e-5f);
            check("npu_hc_up_mix_fb", ref_m, got_fb, 1e-5f);
        }

        // 4. Parity of K-blocked F32 router_fused (nt = 32) vs ggml_mul_mat + soft_max + top_k.
        const int64_t R_E = 512, R_EXP = 64, R_USED = 8, R_NT = 32;
        ggml_tensor * r_cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R_E, R_NT);
        ggml_tensor * r_w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R_E, R_EXP);
        for (int64_t i = 0; i < ggml_nelements(r_cur); ++i) ((float *) r_cur->data)[i] = rnd() * 0.5f;
        for (int64_t i = 0; i < ggml_nelements(r_w);   ++i) ((float *) r_w->data)[i]   = rnd() * 0.1f;
        ggml_tensor * ref_lg = ggml_mul_mat(ctx, r_w, r_cur);
        ggml_tensor * ref_pr = ggml_soft_max(ctx, ref_lg);
        ggml_tensor * ref_tk = ggml_argsort_top_k(ctx, ref_pr, R_USED);
        ggml_tensor * ref_pr3 = ggml_reshape_3d(ctx, ref_pr, 1, R_EXP, R_NT);
        ggml_tensor * ref_rw = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ref_pr3, ref_tk), R_USED, R_NT);
        ggml_tensor * ref_ws = ggml_clamp(ctx, ggml_sum_rows(ctx, ref_rw), 6.103515625e-5, INFINITY);
        ggml_tensor * ref_rwn = ggml_div(ctx, ref_rw, ref_ws);

        FuseBarrier r_bar;
        ggml_tensor * got_rn = fuse_build_router(ctx, &r_bar, r_cur, r_w, R_USED);
        ggml_tensor * got_sel = fuse_router_selected(ctx, got_rn, R_NT, R_USED);
        ggml_tensor * got_wgt = fuse_router_weights(ctx, got_rn, R_NT, R_USED);

        ggml_cgraph * gf3 = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf3, ref_rwn);
        ggml_build_forward_expand(gf3, ref_tk);
        ggml_build_forward_expand(gf3, got_sel);
        ggml_build_forward_expand(gf3, got_wgt);
        ggml_graph_compute_with_ctx(ctx, gf3, nth);
        int r_id_diff = 0;
        float r_w_maxd = 0.0f;
        for (int64_t t = 0; t < R_NT; ++t) {
            for (int64_t j = 0; j < R_USED; ++j) {
                const int32_t a = *(const int32_t *) ((const char *) ref_tk->data + j * ref_tk->nb[0] + t * ref_tk->nb[1]);
                const int32_t b = *(const int32_t *) ((const char *) got_sel->data + j * got_sel->nb[0] + t * got_sel->nb[1]);
                if (a != b) ++r_id_diff;
                const float wa = *(const float *) ((const char *) ref_rwn->data + j * ref_rwn->nb[0] + t * ref_rwn->nb[1]);
                const float wb = *(const float *) ((const char *) got_wgt->data + j * got_wgt->nb[1] + t * got_wgt->nb[2]);
                r_w_maxd = std::max(r_w_maxd, std::fabs(wa - wb));
            }
        }
        if (r_id_diff != 0 || !(r_w_maxd < 1e-5f)) {
            std::fprintf(stderr, "fg_selftest_fast_ops FAIL router_fused32 id_diff=%d w_maxd=%.3e\n", r_id_diff, r_w_maxd);
            ok = false;
        }
    }

    ggml_free(ctx);
    return ok ? 0 : 1;
#endif
}

int fg_selftest_ple_conv(int nth) {
    ggml_init_params gp = { 256u * 1024u * 1024u, nullptr, false };
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) return 1;
    uint32_t rng = 0x9e3779b9u;
    auto rnd = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((int32_t) (rng >> 8) / 8388608.0f) - 1.0f;
    };
    bool ok = true;
    const int64_t hc_dim = 512; // representative multiple of 4 & 16
    const int64_t kern = PLE_KERN, dil = PLE_NGRAM, hist = PLE_HIST;
    const ggml_type wtypes[3] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    for (ggml_type wty : wtypes) {
        for (int64_t nt : {1, 5, 64, 512}) {
            ggml_tensor * padded = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hist + nt, hc_dim, 1);
            ggml_tensor * w = ggml_new_tensor_2d(ctx, wty, kern, hc_dim);
            for (int64_t i = 0; i < ggml_nelements(padded); ++i) ((float *) padded->data)[i] = rnd() * 1.5f;
            std::vector<float> wf((size_t) (kern * hc_dim));
            for (auto & v : wf) v = rnd() * 0.5f;
            if (wty == GGML_TYPE_F32) {
                std::memcpy(w->data, wf.data(), wf.size() * sizeof(float));
            } else {
                ggml_quantize_chunk(wty, wf.data(), w->data, 0, hc_dim, kern, nullptr);
            }

            // Reference path (previous prefill graph: im2col -> mul_mat -> permute -> cont -> silu)
            ggml_tensor * history = ggml_reshape_3d(ctx, padded, padded->ne[0], 1, hc_dim);
            ggml_tensor * kernel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kern, 1);
            ggml_tensor * windows = ggml_im2col(ctx, kernel, history, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
            windows = ggml_reshape_4d(ctx, windows, kern, nt, hc_dim, 1);
            ggml_tensor * wf32 = ggml_cast(ctx, w, GGML_TYPE_F32);
            wf32 = ggml_reshape_3d(ctx, wf32, kern, 1, hc_dim);
            ggml_tensor * ref = ggml_mul_mat(ctx, wf32, windows);
            ref = ggml_cont(ctx, ggml_permute(ctx, ref, 2, 1, 0, 3));
            ref = ggml_silu(ctx, ref);
            ref = ggml_cont(ctx, ref);

            // Fast op under test
            ggml_tensor * pa[2] = {padded, w};
            ggml_tensor * got = ggml_custom_4d(ctx, GGML_TYPE_F32, hc_dim, nt, 1, 1, pa, 2,
                                               fg_ple_conv_silu_op, GGML_N_TASKS_MAX, nullptr);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, ref);
            ggml_build_forward_expand(gf, got);
            ggml_graph_compute_with_ctx(ctx, gf, nth);

            const int64_t n = hc_dim * nt;
            const float * rp = (const float *) ref->data;
            const float * gp_out = (const float *) got->data;
            float max_d = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                float d = std::fabs(rp[i] - gp_out[i]);
                if (d > max_d) max_d = d;
            }
            if (!(max_d < 2e-6f)) {
                std::fprintf(stderr, "fg_selftest_ple_conv FAIL ty=%d nt=%lld nth=%d max_d=%.3e\n",
                             (int) wty, (long long) nt, nth, max_d);
                ok = false;
            }
        }
    }
    ggml_free(ctx);
    return ok ? 0 : 1;
}

int fg_selftest_tok_embd(int nth) {
    if (nth < 1) nth = 1;
    const size_t mem = 64u << 20;
    std::vector<uint8_t> buf(mem);
    ggml_init_params ip = {mem, buf.data(), false};
    ggml_context * ctx = ggml_init(ip);
    uint32_t rng = 0x13579bdfu;
    auto rnd = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((int32_t) (rng >> 8) / 8388608.0f) - 1.0f;
    };
    bool ok = true;
    const int64_t E = 256;
    // Include >= 4200 rows so we explicitly exercise intra-batch dyn slot collision (tok and tok + 4096).
    const int64_t V = 4300;
    const int32_t PREF = 64;

    for (ggml_type ty : {GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_NL}) {
        ggml_tensor * emb = ggml_new_tensor_2d(ctx, ty, E, V);
        std::vector<float> f32_rows((size_t) (E * V));
        for (auto & v : f32_rows) v = rnd() * 0.5f;
        if (ty == GGML_TYPE_F32) {
            std::memcpy(emb->data, f32_rows.data(), f32_rows.size() * sizeof(float));
        } else {
            ggml_quantize_chunk(ty, f32_rows.data(), emb->data, 0, V, E, nullptr);
        }
        const size_t total_bytes = ggml_nbytes(emb);
        int fd = -1;
#if defined(__linux__)
        FILE * tmpf = std::tmpfile();
        if (!tmpf) { ok = false; break; }
        const uint64_t file_off = 4096;
        std::vector<uint8_t> pad(file_off, 0x5Au);
        if (std::fwrite(pad.data(), 1, file_off, tmpf) != file_off ||
            std::fwrite(emb->data, 1, total_bytes, tmpf) != total_bytes ||
            std::fflush(tmpf) != 0) {
            std::fclose(tmpf);
            ok = false;
            break;
        }
        fd = fileno(tmpf);
#endif
        fg_model m{};
        m.tok_embd = emb;
        if (fg_model_init_tok_cache(&m, fd, 4096, PREF) != 0) {
            std::fprintf(stderr, "fg_selftest_tok_embd FAIL init ty=%d\n", (int) ty);
#if defined(__linux__)
            std::fclose(tmpf);
#endif
            ok = false;
            continue;
        }

        // Test 1: T=1 (prefix hit, dyn miss, dyn hit, collision replacement)
        const int32_t single_seq[] = {0, 63, 100, 100, 100 + 4096, 100, 4299};
        for (int32_t tok_id : single_seq) {
            ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            ((int32_t *) ids->data)[0] = tok_id;
            ggml_tensor * ref = ggml_get_rows(ctx, emb, ids);
            ggml_tensor * a[2] = {emb, ids};
            ggml_tensor * got = ggml_custom_4d(ctx, GGML_TYPE_F32, E, 1, 1, 1, a, 2, fg_tok_embd_op, GGML_N_TASKS_MAX, &m);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, ref);
            ggml_build_forward_expand(gf, got);
            ggml_graph_compute_with_ctx(ctx, gf, nth);
            if (std::memcmp(ref->data, got->data, (size_t) E * sizeof(float)) != 0) {
                std::fprintf(stderr, "fg_selftest_tok_embd FAIL T=1 ty=%d tok=%d\n", (int) ty, tok_id);
                ok = false;
            }
        }

        // Test 2: T=64 batch with prefix hits, duplicates, cold misses, and intra-batch dyn slot collisions;
        // run twice (cold then warm) to verify cache commit & blk.40-style repeated batch hit.
        ggml_tensor * ids64 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64);
        int32_t * ip64 = (int32_t *) ids64->data;
        for (int i = 0; i < 64; ++i) {
            if (i % 4 == 0) ip64[i] = i % PREF;            // prefix
            else if (i == 1) ip64[i] = 123;                 // collision pair A
            else if (i == 2) ip64[i] = 123 + 4096;          // collision pair B (same dyn slot!)
            else if (i == 3) ip64[i] = 123;                 // duplicate of A
            else if (i == 5) ip64[i] = 123 + 4096;          // duplicate of B
            else ip64[i] = PREF + ((i * 73) % (int) (V - PREF));
        }
        ggml_tensor * ref64 = ggml_get_rows(ctx, emb, ids64);
        ggml_tensor * a64[2] = {emb, ids64};
        ggml_tensor * got64 = ggml_custom_4d(ctx, GGML_TYPE_F32, E, 64, 1, 1, a64, 2, fg_tok_embd_op, GGML_N_TASKS_MAX, &m);
        ggml_cgraph * gf64 = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf64, ref64);
        ggml_build_forward_expand(gf64, got64);
        for (int pass = 0; pass < 2; ++pass) {
            ggml_graph_compute_with_ctx(ctx, gf64, nth);
            if (std::memcmp(ref64->data, got64->data, (size_t) (64 * E) * sizeof(float)) != 0) {
                std::fprintf(stderr, "fg_selftest_tok_embd FAIL T=64 ty=%d pass=%d\n", (int) ty, pass);
                ok = false;
            }
        }
        delete m.tok_cache;
        m.tok_cache = nullptr;
#if defined(__linux__)
        std::fclose(tmpf);
#endif
    }
    ggml_free(ctx);
    return ok ? 0 : 1;
}

int fg_quantize_test_rows(int32_t ggml_ty, const float * src, void * dst, int64_t n_rows, int64_t ne0) {
    const ggml_type ty = (ggml_type) ggml_ty;
    if (ty == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n_rows * (size_t) ne0 * sizeof(float));
        return 0;
    }
    ggml_quantize_chunk(ty, src, dst, 0, n_rows, ne0, nullptr);
    return 0;
}

int fg_selftest_ple_gather(int32_t ggml_ty, int64_t ne0, int64_t n_rows_total, const void * weight_data,
                           const int32_t * row_ids, int64_t n_lookup, int nth,
                           fg_ple_io_fn ple_fn, void * ple_ud) {
    const ggml_type ty = (ggml_type) ggml_ty;
    const size_t out_bytes = (size_t) ne0 * (size_t) n_lookup * sizeof(float);
    const size_t mem = std::max<size_t>(32u << 20, out_bytes * 4 + (16u << 20));
    std::vector<uint8_t> buf(mem);
    ggml_init_params gp = { mem, buf.data(), false };
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) return 1;

    // Weight tensor points directly at caller's buffer (zero-copy view).
    ggml_init_params wp = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, ty, ne0, n_rows_total);
    w->data = (void *) weight_data;

    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_lookup);
    std::memcpy(ids->data, row_ids, (size_t) n_lookup * sizeof(int32_t));

    ggml_tensor * ref = ggml_get_rows(ctx, w, ids);

    fg_model dummy_m{};
    dummy_m.per_layer_tok_embd = w;
    dummy_m.ple_fn = ple_fn;
    dummy_m.ple_ud = ple_ud;
    ggml_tensor * la[2] = {w, ids};
    ggml_tensor * tok = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, la, 2,
                                       fg_ple_launch_op, GGML_N_TASKS_MAX, &dummy_m);
    ggml_tensor * ga[3] = {w, ids, tok};
    ggml_tensor * got = ggml_custom_4d(ctx, GGML_TYPE_F32, ne0, n_lookup, 1, 1, ga, 3,
                                       fg_ple_gather_op, GGML_N_TASKS_MAX, &dummy_m);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, tok);
    ggml_build_forward_expand(gf, ref);
    ggml_build_forward_expand(gf, got);
    ggml_graph_compute_with_ctx(ctx, gf, nth);

    const bool exact = (std::memcmp(ref->data, got->data, out_bytes) == 0);
    if (!exact) {
        const float * rp = (const float *) ref->data;
        const float * gp_out = (const float *) got->data;
        int64_t mismatches = 0;
        for (int64_t i = 0; i < ne0 * n_lookup; ++i) {
            if (std::memcmp(&rp[i], &gp_out[i], sizeof(float)) != 0) {
                if (mismatches < 5) {
                    std::fprintf(stderr, "fg_selftest_ple_gather FAIL ty=%d row=%lld col=%lld ref=%g got=%g\n",
                                 (int) ty, (long long) (i / ne0), (long long) (i % ne0), rp[i], gp_out[i]);
                }
                ++mismatches;
            }
        }
        std::fprintf(stderr, "fg_selftest_ple_gather FAIL total mismatches=%lld\n", (long long) mismatches);
    }
    ggml_free(wctx);
    ggml_free(ctx);
    return exact ? 0 : 1;
}

int fg_selftest_fuse_barrier(void) {
    constexpr int kIters = 10000;
    const int nths[] = {1, 4, 5, 6, 8, 12};
    FuseBarrier shared_bar;

    auto run_case = [](FuseBarrier & bar, int nth, int iters) -> int {
        std::vector<uint64_t> slots((size_t) nth, 0);
        std::atomic<int> errs{0};
        auto worker = [&](int ith) {
            for (int it = 0; it < iters; ++it) {
                slots[(size_t) ith] = (uint64_t) it * 131u + (uint64_t) ith + 1u;
                bar.wait(ith, nth);
                for (int j = 0; j < nth; ++j) {
                    const uint64_t want = (uint64_t) it * 131u + (uint64_t) j + 1u;
                    if (slots[(size_t) j] != want) {
                        errs.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                bar.wait(ith, nth);
            }
        };
        if (nth == 1) {
            worker(0);
        } else {
            std::vector<std::thread> ts;
            ts.reserve((size_t) nth);
            for (int i = 0; i < nth; ++i) {
                ts.emplace_back(worker, i);
            }
            for (auto & t : ts) t.join();
        }
        return errs.load(std::memory_order_relaxed);
    };

    for (int nth : nths) {
        FuseBarrier bar;
        const int e = run_case(bar, nth, kIters);
        if (e != 0) {
            std::fprintf(stderr, "fg_selftest_fuse_barrier FAIL nth=%d errs=%d\n", nth, e);
            return 1;
        }
    }
    // Reuse a single FuseBarrier across varying nth (switching between flat <=4 and hierarchical >4).
    const int reuse_seq[] = {12, 4, 8, 5, 6, 1, 12};
    for (int nth : reuse_seq) {
        const int e = run_case(shared_bar, nth, 1000);
        if (e != 0) {
            std::fprintf(stderr, "fg_selftest_fuse_barrier REUSE FAIL nth=%d errs=%d\n", nth, e);
            return 2;
        }
    }
    return 0;
}

// Model-free end-to-end parity selftest for Two-Microbatch CPU<->HMX Pipelining:
// Builds a synthetic 8-layer Qwen4-architecture model (GDN + PLE + QSA + HC + MoE) with a strict
// state-machine mock async NPU + async MoE callback that asserts single-in-flight async_slot
// discipline, zero dense-during-MoE launches, and compares dual-microbatch vs single-batch across:
//   - Pass 1 (vmode=2, fresh p0=0, nt=131 -> n_a=64, n_b=67): all 131 h_all rows + logits + states
//   - Pass 2 (vmode=0, non-fresh p0=131 [p0%4==3], nt=137 -> n_a=64, n_b=73): logits + argmax + states
//   - Pass 3 (vmode=0, non-fresh p0=268, nt=161 -> n_a=64, n_b=97, total 429 > 256): logits + argmax
int fg_selftest_dual_microbatch(int nth) {
    if (nth < 1) nth = 1;
    // Synthetic 8-layer Qwen4-shaped model: L0 GDN, L1 GDN+PLE, L2 GDN, L3 QSA, L4-6 GDN, L7 QSA.
    constexpr ModelShape S{64, 8, 4, 16, 4, 64, 16, 16, 262144};
    constexpr int64_t HC_DIM = HC * S.embedding; // 256
    constexpr int64_t HC_LR_T = 32;
    constexpr int64_t VOC_TOK = 256;
    constexpr int64_t PLE_ROWS_TOT = 512;
    constexpr uint32_t N_CTX = 640;

    auto * m = new fg_model();
    m->shape = S;
    m->test_fast_ops = true;
    m->ple_mult[0] = 1000003ULL; m->ple_mult[1] = 2000003ULL; m->ple_mult[2] = 3000017ULL;
    for (int i = 0; i < PLE_HEADS; ++i) {
        m->ple_off[i] = (uint32_t) (i * 32);
        m->ple_voc[i] = 32u;
    }
    m->ple_eos = 0;

    std::vector<std::vector<float>> f32_bufs;
    std::vector<ggml_fp16_t> out_w_f16;
    f32_bufs.reserve(256);

    ggml_init_params ip = {(size_t) 512 * ggml_tensor_overhead(), nullptr, true};
    m->ctx = ggml_init(ip);

    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_f32 = [&](float scale) -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t v = (int32_t) ((rng >> 40) & 0xFFFF) - 32768;
        return ((float) v / 32768.0f) * scale;
    };

    auto make_f32 = [&](const std::string & name, int64_t n0, int64_t n1 = 1, int64_t n2 = 1,
                        float scale = 0.06f, float bias = 0.0f) -> ggml_tensor * {
        int nd = 1;
        int64_t ne[4] = {n0, n1, n2, 1};
        if (n2 > 1) nd = 3;
        else if (n1 > 1) nd = 2;
        ggml_tensor * t = ggml_new_tensor(m->ctx, GGML_TYPE_F32, nd, ne);
        ggml_set_name(t, name.c_str());
        f32_bufs.emplace_back((size_t) (n0 * n1 * n2));
        auto & buf = f32_bufs.back();
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = bias + next_f32(scale);
        t->data = buf.data();
        m->by_name[name] = t;
        return t;
    };

    m->tok_embd = make_f32("token_embd.weight", S.embedding, VOC_TOK, 1, 0.25f, 0.0f);
    {
        // output.weight: F16 [S.embedding, N_VOCAB] (31.8 MiB) so fg_decode logits + argmax run end-to-end.
        out_w_f16.resize((size_t) S.embedding * (size_t) N_VOCAB);
        for (size_t i = 0; i < out_w_f16.size(); ++i) {
            out_w_f16[i] = ggml_fp32_to_fp16(next_f32(0.08f));
        }
        ggml_tensor * ow = ggml_new_tensor_2d(m->ctx, GGML_TYPE_F16, S.embedding, N_VOCAB);
        ggml_set_name(ow, "output.weight");
        ow->data = out_w_f16.data();
        m->by_name["output.weight"] = ow;
        m->output = ow;
    }
    m->hc_head_norm = make_f32("output_hc_norm.weight", S.embedding, HC, 1, 0.1f, 1.0f);
    m->hc_head_down = make_f32("output_hc_down.weight", HC_DIM, HC_LR_T, 1, 0.06f);
    m->hc_head_up   = make_f32("output_hc_up.weight", HC_LR_T, HC_DIM, 1, 0.06f);
    m->per_layer_tok_embd = make_f32("per_layer_token_embd.weight", S.ple_width, PLE_ROWS_TOT, 1, 0.15f);

    for (int il = 0; il < S.layers; ++il) {
        Layer & L = m->layers[il];
        auto n = [&](const char * s) { return "blk." + std::to_string(il) + "." + s; };
        L.hc_attn_norm   = make_f32(n("hc_attn_norm.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
        L.hc_attn_down   = make_f32(n("hc_attn_down.weight"), HC_DIM, HC_LR_T, 1, 0.06f);
        L.hc_attn_up     = make_f32(n("hc_attn_up.weight"), HC_LR_T, HC_DIM, 1, 0.06f);
        L.hc_attn_inject = make_f32(n("hc_attn_inject.weight"), HC_DIM, HC, 1, 0.06f);
        L.hc_ffn_norm    = make_f32(n("hc_ffn_norm.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
        L.hc_ffn_down    = make_f32(n("hc_ffn_down.weight"), HC_DIM, HC_LR_T, 1, 0.06f);
        L.hc_ffn_up      = make_f32(n("hc_ffn_up.weight"), HC_LR_T, HC_DIM, 1, 0.06f);
        L.hc_ffn_inject  = make_f32(n("hc_ffn_inject.weight"), HC_DIM, HC, 1, 0.06f);

        fg_model_mark_npu(m, n("hc_attn_down.weight").c_str());
        fg_model_mark_npu(m, n("hc_attn_up.weight").c_str());
        fg_model_mark_npu(m, n("hc_ffn_down.weight").c_str());
        fg_model_mark_npu(m, n("hc_ffn_up.weight").c_str());

        if (is_recr(il)) {
            const int64_t cch = S.conv_channels();
            const int64_t vh_dim = SSM_D * S.value_heads;
            L.wqkv       = make_f32(n("attn_qkv.weight"), S.embedding, cch, 1, 0.04f);
            L.wqkv_gate  = make_f32(n("attn_gate.weight"), S.embedding, vh_dim, 1, 0.04f);
            L.ssm_conv1d = make_f32(n("ssm_conv1d.weight"), SSM_CONV, cch, 1, 0.15f);
            L.ssm_dt     = make_f32(n("ssm_dt.bias"), S.value_heads, 1, 1, 0.1f, -0.5f);
            L.ssm_a      = make_f32(n("ssm_a"), S.value_heads, 1, 1, 0.1f, -0.5f);
            L.ssm_beta   = make_f32(n("ssm_beta.weight"), S.embedding, S.value_heads, 1, 0.06f);
            L.ssm_alpha  = make_f32(n("ssm_alpha.weight"), S.embedding, S.value_heads, 1, 0.06f);
            L.ssm_norm   = make_f32(n("ssm_norm.weight"), SSM_D, 1, 1, 0.1f, 1.0f);
            L.ssm_out    = make_f32(n("ssm_out.weight"), vh_dim, S.embedding, 1, 0.03f);
            fg_model_mark_npu(m, n("attn_qkv_gate.fused").c_str());
            fg_model_mark_npu(m, n("ssm_out.weight").c_str());
        } else {
            L.wq           = make_f32(n("attn_q.weight"), S.embedding, HEAD_D * S.heads * 2, 1, 0.04f);
            L.wk           = make_f32(n("attn_k.weight"), S.embedding, HEAD_D * N_HEAD_KV, 1, 0.05f);
            L.wv           = make_f32(n("attn_v.weight"), S.embedding, HEAD_D * N_HEAD_KV, 1, 0.05f);
            L.wo           = make_f32(n("attn_output.weight"), HEAD_D * S.heads, S.embedding, 1, 0.03f);
            L.attn_q_norm  = make_f32(n("attn_q_norm.weight"), HEAD_D, 1, 1, 0.1f, 1.0f);
            L.attn_k_norm  = make_f32(n("attn_k_norm.weight"), HEAD_D, 1, 1, 0.1f, 1.0f);
            L.index_q_proj = make_f32(n("indexer.q_proj.weight"), S.embedding, IDX_D * IDX_H, 1, 0.05f);
            L.index_k_proj = make_f32(n("indexer.k_proj.weight"), S.embedding, IDX_D, 1, 0.05f);
            L.index_q_norm = make_f32(n("indexer.q_norm.weight"), IDX_D, 1, 1, 0.1f, 1.0f);
            L.index_k_norm = make_f32(n("indexer.k_norm.weight"), IDX_D, 1, 1, 0.1f, 1.0f);
            fg_model_mark_npu(m, n("attn_q.weight").c_str());
            fg_model_mark_npu(m, n("attn_kv_index_qk.fused").c_str());
            fg_model_mark_npu(m, n("attn_output.weight").c_str());
        }
        if (il == PLE_LAYER) {
            L.ple_key        = make_f32(n("ple_key.weight"), S.ple_width * PLE_HEADS, HC_DIM, 1, 0.05f);
            L.ple_value      = make_f32(n("ple_value.weight"), S.ple_width * PLE_HEADS, S.embedding, 1, 0.05f);
            L.ple_norm_key   = make_f32(n("ple_norm_key.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
            L.ple_norm_query = make_f32(n("ple_norm_query.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
            L.ple_norm_conv  = make_f32(n("ple_norm_conv.weight"), S.embedding, HC, 1, 0.1f, 1.0f);
            L.ple_conv1d     = make_f32(n("ple_conv1d.weight"), PLE_KERN, HC_DIM, 1, 0.15f);
        }
        L.ffn_gate_inp       = make_f32(n("ffn_gate_inp.weight"), S.embedding, S.experts, 1, 0.08f);
        L.ffn_gate_exps      = make_f32(n("ffn_gate_exps.weight"), S.embedding, S.expert_width, S.experts, 0.05f);
        L.ffn_up_exps        = make_f32(n("ffn_up_exps.weight"), S.embedding, S.expert_width, S.experts, 0.05f);
        L.ffn_down_exps      = make_f32(n("ffn_down_exps.weight"), S.expert_width, S.embedding, S.experts, 0.05f);
        L.ffn_gate_inp_shexp = make_f32(n("ffn_gate_inp_shexp.weight"), S.embedding, 1, 1, 0.06f);
        L.ffn_gate_shexp     = make_f32(n("ffn_gate_shexp.weight"), S.embedding, S.expert_width, 1, 0.05f);
        L.ffn_up_shexp       = make_f32(n("ffn_up_shexp.weight"), S.embedding, S.expert_width, 1, 0.05f);
        L.ffn_down_shexp     = make_f32(n("ffn_down_shexp.weight"), S.expert_width, S.embedding, 1, 0.05f);
        fg_model_mark_npu(m, n("ffn_gate_up_shexp.fused").c_str());
        fg_model_mark_npu(m, n("ffn_down_shexp.weight").c_str());
    }

    // Strict mock async NPU + async MoE harness enforcing exact single-in-flight `async_slot` discipline.
    struct MockNpu {
        fg_model * m = nullptr;
        FuseBarrier bar;
        bool dense_in_flight = false;
        bool moe_in_flight = false;
        bool protocol_err = false;
        std::string pending_name;
        int64_t pending_K = 0, pending_O = 0, pending_T = 0;
        std::vector<float> pending_out;
        int64_t n_dense_launches = 0;
        int64_t n_kv_idx_launches = 0;
        int64_t n_hc_launches = 0;
        int64_t n_hc_chain_launches = 0;
        int64_t n_moe_async = 0;
        int64_t n_moe_sched_inv = 0;
        // Pending async MoE result staged between FG_EXP_BATCH_LAUNCH and FG_EXP_BATCH_WAIT / HMX_COLLECT
        bool prep_active = false;
        int pending_moe_il = -1;
        int pending_moe_nt = 0;
        int prep_t1 = 0;
        int prep_t2 = 0;
        std::vector<float> pending_moe_out;

        bool compute_mm(const char * name, int64_t K, int64_t O, int64_t T, const float * x, float * y) {
            std::string s(name);
            const float * ws[4] = {nullptr, nullptr, nullptr, nullptr};
            int64_t os[4] = {0, 0, 0, 0};
            int nw = 0;
            if (s.size() > 20 && s.compare(s.size() - 20, 20, ".attn_qkv_gate.fused") == 0) {
                std::string p = s.substr(0, s.size() - 20);
                ggml_tensor * t1 = m->by_name[p + ".attn_qkv.weight"];
                ggml_tensor * t2 = m->by_name[p + ".attn_gate.weight"];
                if (!t1 || !t2 || t1->ne[0] != K || t1->ne[1] + t2->ne[1] != O) return false;
                ws[0] = (const float *) t1->data; os[0] = t1->ne[1];
                ws[1] = (const float *) t2->data; os[1] = t2->ne[1];
                nw = 2;
            } else if (s.size() > 24 && s.compare(s.size() - 24, 24, ".ffn_gate_up_shexp.fused") == 0) {
                std::string p = s.substr(0, s.size() - 24);
                ggml_tensor * t1 = m->by_name[p + ".ffn_gate_shexp.weight"];
                ggml_tensor * t2 = m->by_name[p + ".ffn_up_shexp.weight"];
                if (!t1 || !t2 || t1->ne[0] != K || t1->ne[1] + t2->ne[1] != O) return false;
                ws[0] = (const float *) t1->data; os[0] = t1->ne[1];
                ws[1] = (const float *) t2->data; os[1] = t2->ne[1];
                nw = 2;
            } else if (s.size() > 23 && s.compare(s.size() - 23, 23, ".attn_kv_index_qk.fused") == 0) {
                std::string p = s.substr(0, s.size() - 23);
                ggml_tensor * t1 = m->by_name[p + ".attn_k.weight"];
                ggml_tensor * t2 = m->by_name[p + ".attn_v.weight"];
                ggml_tensor * t3 = m->by_name[p + ".indexer.q_proj.weight"];
                ggml_tensor * t4 = m->by_name[p + ".indexer.k_proj.weight"];
                if (!t1 || !t2 || !t3 || !t4 || t1->ne[0] != K ||
                    t1->ne[1] + t2->ne[1] + t3->ne[1] + t4->ne[1] != O) return false;
                ws[0] = (const float *) t1->data; os[0] = t1->ne[1];
                ws[1] = (const float *) t2->data; os[1] = t2->ne[1];
                ws[2] = (const float *) t3->data; os[2] = t3->ne[1];
                ws[3] = (const float *) t4->data; os[3] = t4->ne[1];
                nw = 4;
                n_kv_idx_launches++;
            } else {
                auto it = m->by_name.find(s);
                if (it == m->by_name.end() || !it->second || it->second->ne[0] != K || it->second->ne[1] != O) return false;
                ws[0] = (const float *) it->second->data; os[0] = O;
                nw = 1;
            }
            for (int64_t t = 0; t < T; ++t) {
                const float * xt = x + (size_t) t * (size_t) K;
                float * yt = y + (size_t) t * (size_t) O;
                int64_t off = 0;
                for (int w = 0; w < nw; ++w) {
                    for (int64_t r = 0; r < os[w]; ++r) {
                        const float * wr = ws[w] + (size_t) r * (size_t) K;
                        float acc = 0.0f;
                        for (int64_t k = 0; k < K; ++k) acc += wr[k] * xt[k];
                        yt[off + r] = acc;
                    }
                    off += os[w];
                }
            }
            return true;
        }
    };

    auto mock_mm_cb = [](const char * w_name, int64_t K, int64_t O, int64_t T,
                         const float * x, float * y, int ith, int nth, void * ud) -> int {
        auto * npu = (MockNpu *) ud;
        if (ith == 0) {
            if (x && !y) {
                // Async launch: MUST NOT overlap with an already-in-flight dense op OR an active MoE op!
                if (npu->dense_in_flight || npu->moe_in_flight) {
                    std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL protocol violation on launch %s (dense=%d moe=%d)\n",
                                 w_name, (int) npu->dense_in_flight, (int) npu->moe_in_flight);
                    npu->protocol_err = true;
                }
                npu->pending_name = w_name;
                npu->pending_K = K;
                npu->pending_O = O;
                npu->pending_T = T;
                npu->pending_out.resize((size_t) (O * T));
                if (!npu->compute_mm(w_name, K, O, T, x, npu->pending_out.data())) npu->protocol_err = true;
                npu->dense_in_flight = true;
                npu->n_dense_launches++;
            } else if (!x && y) {
                if (!npu->dense_in_flight || npu->pending_O != O || npu->pending_T != T) {
                    std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL protocol violation on wait %s\n", w_name);
                    npu->protocol_err = true;
                } else {
                    std::memcpy(y, npu->pending_out.data(), (size_t) (O * T) * sizeof(float));
                }
                npu->dense_in_flight = false;
            } else if (x && y) {
                if (npu->dense_in_flight || npu->moe_in_flight) npu->protocol_err = true;
                if (!npu->compute_mm(w_name, K, O, T, x, y)) npu->protocol_err = true;
            }
        }
        npu->bar.wait(nth);
        return npu->protocol_err ? -1 : 0;
    };

    auto mock_hc_cb = [](const char * w_name, int64_t K, int64_t embd, int64_t hc, int64_t T,
                         const float * lo, const float * xn, float * mixed,
                         int ith, int nth, void * ud) -> int {
        auto * npu = (MockNpu *) ud;
        const int64_t O = hc * embd;
        if (ith == 0) {
            if (lo && !mixed) {
                if (npu->dense_in_flight || npu->moe_in_flight) {
                    std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL protocol violation on hc launch %s\n", w_name);
                    npu->protocol_err = true;
                }
                npu->pending_name = w_name;
                npu->pending_K = K;
                npu->pending_O = O;
                npu->pending_T = T;
                npu->pending_out.resize((size_t) (O * T));
                if (!npu->compute_mm(w_name, K, O, T, lo, npu->pending_out.data())) npu->protocol_err = true;
                npu->dense_in_flight = true;
                npu->n_hc_launches++;
            } else if (!lo && mixed) {
                if (!npu->dense_in_flight || npu->pending_O != O || npu->pending_T != T) {
                    npu->protocol_err = true;
                } else {
                    fg_hc4_reduce_rows(xn, npu->pending_out.data(), mixed, embd, T);
                }
                npu->dense_in_flight = false;
            } else if (lo && mixed) {
                if (npu->dense_in_flight || npu->moe_in_flight) npu->protocol_err = true;
                std::vector<float> gate((size_t) (O * T));
                if (!npu->compute_mm(w_name, K, O, T, lo, gate.data())) npu->protocol_err = true;
                else fg_hc4_reduce_rows(xn, gate.data(), mixed, embd, T);
            }
        }
        npu->bar.wait(nth);
        return npu->protocol_err ? -1 : 0;
    };

    auto mock_hc_chain_cb = [](int phase, const char * w_down_name, const char * w_up_name,
                               int64_t K, int64_t M, int64_t embd, int64_t hc, int64_t T,
                               const float * xn, float * mixed,
                               int ith, int nth, void * ud) -> int {
        auto * npu = (MockNpu *) ud;
        const int64_t O = hc * embd;
        const float inv_hc = 1.0f / (float) hc;
        if (ith == 0) {
            auto run_chain = [&](std::vector<float> & gate_out) -> bool {
                std::vector<float> lo((size_t) (M * T));
                if (!npu->compute_mm(w_down_name, K, M, T, xn, lo.data())) return false;
                for (float & v : lo) {
                    const float g = v * inv_hc;
                    v = g / (1.0f + std::exp(-g));
                }
                gate_out.resize((size_t) (O * T));
                return npu->compute_mm(w_up_name, M, O, T, lo.data(), gate_out.data());
            };
            if (phase == FG_HC_CHAIN_LAUNCH) {
                if (npu->dense_in_flight || npu->moe_in_flight) {
                    std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL protocol violation on hc_chain launch %s\n", w_down_name);
                    npu->protocol_err = true;
                }
                npu->pending_name = w_down_name;
                npu->pending_K = K;
                npu->pending_O = O;
                npu->pending_T = T;
                if (!run_chain(npu->pending_out)) npu->protocol_err = true;
                npu->dense_in_flight = true;
                npu->n_hc_chain_launches++;
            } else if (phase == FG_HC_CHAIN_WAIT) {
                if (!npu->dense_in_flight || npu->pending_O != O || npu->pending_T != T) {
                    npu->protocol_err = true;
                } else {
                    fg_hc4_reduce_rows(xn, npu->pending_out.data(), mixed, embd, T);
                }
                npu->dense_in_flight = false;
            } else if (phase == FG_HC_CHAIN_SYNC) {
                if (npu->dense_in_flight || npu->moe_in_flight) npu->protocol_err = true;
                std::vector<float> gate;
                if (!run_chain(gate)) npu->protocol_err = true;
                else fg_hc4_reduce_rows(xn, gate.data(), mixed, embd, T);
                npu->n_hc_chain_launches++;
            } else {
                npu->protocol_err = true;
            }
        }
        npu->bar.wait(nth);
        return npu->protocol_err ? -1 : 0;
    };

    auto mock_expert_cb = [](const fg_expert_call * call, void * ud) {
        auto * npu = (MockNpu *) ud;
        if (call->kind == FG_EXP_CAP) {
            if (call->dst) call->dst[0] = 0.0f;
            return;
        }
        const Layer & L = npu->m->layers[call->il];
        const int64_t embd = npu->m->shape.embedding;
        const int64_t ff = npu->m->shape.expert_width;
        const int64_t active = npu->m->shape.active;
        auto compute_moe_range = [&](float * out_base, size_t d_nb1, size_t d_nb2, int t_begin, int t_end) {
            const float * wg_all = (const float *) L.ffn_gate_exps->data;
            const float * wu_all = (const float *) L.ffn_up_exps->data;
            const float * wd_all = (const float *) L.ffn_down_exps->data;
            std::vector<float> gv((size_t) ff), uv((size_t) ff), av((size_t) ff);
            for (int t = t_begin; t < t_end; ++t) {
                const float * xt = (const float *) ((const char *) call->src + (size_t) t * call->src_nb2);
                const int32_t * ids = (const int32_t *) ((const char *) call->ids + (size_t) t * call->ids_nb1);
                for (int64_t s = 0; s < active; ++s) {
                    const int64_t e = ids[s];
                    const float * wg = wg_all + (size_t) e * (size_t) (embd * ff);
                    const float * wu = wu_all + (size_t) e * (size_t) (embd * ff);
                    const float * wd = wd_all + (size_t) e * (size_t) (ff * embd);
                    for (int64_t r = 0; r < ff; ++r) {
                        float ag = 0.0f, au = 0.0f;
                        for (int64_t k = 0; k < embd; ++k) {
                            ag += wg[r * embd + k] * xt[k];
                            au += wu[r * embd + k] * xt[k];
                        }
                        gv[r] = ag;
                        uv[r] = au;
                    }
                    ggml_vec_swiglu_f32((int) ff, av.data(), gv.data(), uv.data());
                    float * dst_row = (float *) ((char *) out_base + (size_t) t * d_nb2 + (size_t) s * d_nb1);
                    for (int64_t r = 0; r < embd; ++r) {
                        float ad = 0.0f;
                        for (int64_t k = 0; k < ff; ++k) ad += wd[r * ff + k] * av[k];
                        dst_row[r] = ad;
                    }
                }
            }
        };
        if (call->kind == FG_EXP_BATCH) {
            if (call->ith == 0) compute_moe_range(call->dst, call->dst_nb1, call->dst_nb2, 0, call->n_tokens);
            npu->bar.wait(call->nth);
        } else if (call->kind == FG_EXP_BATCH_PREP_STEAL) {
            if (call->ith == 0) {
                if (npu->moe_in_flight || npu->prep_active || !npu->dense_in_flight) npu->protocol_err = true;
                npu->prep_active = true;
                npu->pending_moe_il = call->il;
                npu->pending_moe_nt = call->n_tokens;
                npu->prep_t1 = call->n_tokens / 3;
                npu->prep_t2 = (call->n_tokens * 2) / 3;
                compute_moe_range(call->dst, call->dst_nb1, call->dst_nb2, 0, npu->prep_t1);
            }
            npu->bar.wait(call->nth);
        } else if (call->kind == FG_EXP_BATCH_LAUNCH) {
            if (call->ith == 0) {
                if (npu->moe_in_flight) npu->protocol_err = true;
                npu->moe_in_flight = true;
                npu->pending_moe_il = call->il;
                npu->pending_moe_nt = call->n_tokens;
                npu->pending_moe_out.resize((size_t) (embd * active * call->n_tokens));
                const int tb = npu->prep_active ? npu->prep_t1 : 0;
                const int te = npu->prep_active ? npu->prep_t2 : call->n_tokens;
                compute_moe_range(npu->pending_moe_out.data(),
                                  (size_t) embd * sizeof(float),
                                  (size_t) (embd * active) * sizeof(float),
                                  tb, te);
                npu->n_moe_async++;
                if (call->dst) call->dst[0] = 0.0f;
            }
            npu->bar.wait(call->nth);
        } else if (call->kind == FG_EXP_BATCH_HMX_COLLECT) {
            if (call->ith == 0) {
                if (!npu->moe_in_flight || !npu->prep_active ||
                    npu->pending_moe_il != call->il || npu->pending_moe_nt != call->n_tokens) {
                    npu->protocol_err = true;
                } else {
                    for (int t = npu->prep_t1; t < npu->prep_t2; ++t) {
                        for (int64_t s = 0; s < active; ++s) {
                            const float * src_r = npu->pending_moe_out.data() + ((size_t) t * (size_t) active + (size_t) s) * (size_t) embd;
                            float * dst_r = (float *) ((char *) call->dst + (size_t) t * call->dst_nb2 + (size_t) s * call->dst_nb1);
                            std::memcpy(dst_r, src_r, (size_t) embd * sizeof(float));
                        }
                    }
                }
                npu->moe_in_flight = false;
            }
            npu->bar.wait(call->nth);
        } else if (call->kind == FG_EXP_BATCH_TAIL) {
            if (call->ith == 0) {
                if (npu->moe_in_flight || !npu->prep_active ||
                    npu->pending_moe_il != call->il || npu->pending_moe_nt != call->n_tokens) {
                    npu->protocol_err = true;
                } else {
                    compute_moe_range(call->dst, call->dst_nb1, call->dst_nb2, npu->prep_t2, call->n_tokens);
                    npu->n_moe_sched_inv++;
                }
                npu->prep_active = false;
            }
            npu->bar.wait(call->nth);
        } else if (call->kind == FG_EXP_BATCH_WAIT) {
            if (call->ith == 0) {
                if (!npu->moe_in_flight || npu->pending_moe_il != call->il || npu->pending_moe_nt != call->n_tokens) {
                    npu->protocol_err = true;
                } else {
                    for (int t = 0; t < call->n_tokens; ++t) {
                        for (int64_t s = 0; s < active; ++s) {
                            const float * src_r = npu->pending_moe_out.data() + ((size_t) t * (size_t) active + (size_t) s) * (size_t) embd;
                            float * dst_r = (float *) ((char *) call->dst + (size_t) t * call->dst_nb2 + (size_t) s * call->dst_nb1);
                            std::memcpy(dst_r, src_r, (size_t) embd * sizeof(float));
                        }
                    }
                }
                npu->moe_in_flight = false;
            }
            npu->bar.wait(call->nth);
        }
    };

    fg_ctx * ctx_ref = fg_ctx_new(m, N_CTX);
    fg_ctx * ctx_dual = fg_ctx_new(m, N_CTX);
    fg_ctx * ctx_chain = fg_ctx_new(m, N_CTX);
    fg_options opts{};
    opts.rs_view = 1;
    opts.batch_min_tokens = 1;
    opts.fuse = 0;
    fg_ctx_set_options(ctx_ref, &opts);
    fg_ctx_set_options(ctx_dual, &opts);
    fg_ctx_set_options(ctx_chain, &opts);

    MockNpu npu_ref{m}, npu_dual{m}, npu_chain{m};
    fg_ctx_set_npu_mm_fn(ctx_ref, mock_mm_cb, &npu_ref, 32);
    fg_ctx_set_npu_hc_mix_fn(ctx_ref, mock_hc_cb, &npu_ref);
    fg_ctx_set_expert_fn(ctx_ref, mock_expert_cb, &npu_ref);
    fg_ctx_set_dual_microbatch(ctx_ref, 0);

    fg_ctx_set_npu_mm_fn(ctx_dual, mock_mm_cb, &npu_dual, 32);
    fg_ctx_set_npu_hc_mix_fn(ctx_dual, mock_hc_cb, &npu_dual);
    fg_ctx_set_expert_fn(ctx_dual, mock_expert_cb, &npu_dual);
    fg_ctx_set_expert_async(ctx_dual, 1);
    fg_ctx_set_dual_microbatch(ctx_dual, 1);

    fg_ctx_set_npu_mm_fn(ctx_chain, mock_mm_cb, &npu_chain, 32);
    fg_ctx_set_npu_hc_mix_fn(ctx_chain, mock_hc_cb, &npu_chain);
    fg_ctx_set_npu_hc_chain_fn(ctx_chain, mock_hc_chain_cb, &npu_chain);
    fg_ctx_set_expert_fn(ctx_chain, mock_expert_cb, &npu_chain);
    fg_ctx_set_expert_async(ctx_chain, 1);
    fg_ctx_set_dual_microbatch(ctx_chain, 1);

    auto max_diff_f32 = [](const float * a, const float * b, size_t n) -> double {
        double md = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
            const double d = std::fabs((double) a[i] - (double) b[i]);
            if (d > md) md = d;
        }
        return md;
    };

    auto check_states = [&](const char * tag) -> bool {
        for (int il = 0; il < S.layers; ++il) {
            if (is_recr(il)) {
                const double dr = max_diff_f32((const float *) ctx_ref->r_l[il]->data,
                                               (const float *) ctx_dual->r_l[il]->data,
                                               (size_t) S.conv_state());
                const double ds = max_diff_f32((const float *) ctx_ref->s_l[il]->data,
                                               (const float *) ctx_dual->s_l[il]->data,
                                               (size_t) S.ssm_state());
                if (dr > 1e-4 || ds > 1e-4) {
                    std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL %s L%d state dr=%.3e ds=%.3e\n", tag, il, dr, ds);
                    return false;
                }
            } else {
                const size_t n_pk = (size_t) ((ctx_ref->toks.size() / KPOOL) * IDX_D);
                const auto * p1 = (const ggml_fp16_t *) ctx_ref->pk_l[il]->data;
                const auto * p2 = (const ggml_fp16_t *) ctx_dual->pk_l[il]->data;
                double dp = 0.0;
                for (size_t i = 0; i < n_pk; ++i) {
                    const double d = std::fabs((double) ggml_fp16_to_fp32(p1[i]) - (double) ggml_fp16_to_fp32(p2[i]));
                    if (d > dp) dp = d;
                }
                if (dp > 1e-3) {
                    std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL %s L%d pk_l dp=%.3e\n", tag, il, dp);
                    return false;
                }
            }
        }
        return true;
    };

    bool ok = true;
    std::vector<float> logits_ref((size_t) N_VOCAB), logits_dual((size_t) N_VOCAB);

    // Pass 1: fresh p0=0, nt=131 (n_a=64, n_b=67), vmode=2 (checks ALL 131 rows of h_all + logits + argmax + states!)
    {
        constexpr int NT1 = 131;
        std::vector<int32_t> toks(NT1);
        for (int i = 0; i < NT1; ++i) toks[i] = (int32_t) ((i * 37 + 11) % VOC_TOK);
        std::vector<float> h_ref((size_t) NT1 * HC_DIM), h_dual((size_t) NT1 * HC_DIM);
        fg_ext ext_ref{2, nullptr, h_ref.data(), nullptr, nullptr};
        fg_ext ext_dual{2, nullptr, h_dual.data(), nullptr, nullptr};
        const int r1 = fg_decode_impl(ctx_ref, toks.data(), NT1, nth, logits_ref.data(), nullptr, &ext_ref);
        const int r2 = fg_decode_impl(ctx_dual, toks.data(), NT1, nth, logits_dual.data(), nullptr, &ext_dual);
        if (r1 != 0 || r2 != 0 || npu_ref.protocol_err || npu_dual.protocol_err) {
            std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL pass1 rc=(%d,%d) proto=(%d,%d)\n",
                         r1, r2, (int) npu_ref.protocol_err, (int) npu_dual.protocol_err);
            ok = false;
        }
        const double dh = max_diff_f32(h_ref.data(), h_dual.data(), h_ref.size());
        const double dl = max_diff_f32(logits_ref.data(), logits_dual.data(), (size_t) N_VOCAB);
        const int32_t am1 = fg_row_argmax_neon(logits_ref.data(), N_VOCAB);
        const int32_t am2 = fg_row_argmax_neon(logits_dual.data(), N_VOCAB);
        if (dh > 1e-4 || dl > 1e-4 || am1 != am2 || !check_states("pass1")) {
            std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL pass1 (nth=%d) dh=%.3e dl=%.3e am=(%d,%d)\n",
                         nth, dh, dl, am1, am2);
            ok = false;
        }
    }

    // Pass 2: non-fresh continuation p0=131 (131 % 4 == 3!), nt=137 (n_a=64, n_b=73), vmode=0 (last-token crop + argmax!)
    if (ok) {
        constexpr int NT2 = 137;
        std::vector<int32_t> toks(NT2);
        for (int i = 0; i < NT2; ++i) toks[i] = (int32_t) ((i * 53 + 7) % VOC_TOK);
        const int r1 = fg_decode(ctx_ref, toks.data(), NT2, nth, logits_ref.data(), nullptr);
        const int r2 = fg_decode(ctx_dual, toks.data(), NT2, nth, logits_dual.data(), nullptr);
        if (r1 != 0 || r2 != 0 || npu_ref.protocol_err || npu_dual.protocol_err) {
            std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL pass2 rc=(%d,%d)\n", r1, r2);
            ok = false;
        }
        const double dl = max_diff_f32(logits_ref.data(), logits_dual.data(), (size_t) N_VOCAB);
        const int32_t am1 = fg_row_argmax_neon(logits_ref.data(), N_VOCAB);
        const int32_t am2 = fg_row_argmax_neon(logits_dual.data(), N_VOCAB);
        if (dl > 1e-4 || am1 != am2 || !check_states("pass2")) {
            std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL pass2 (nth=%d) dl=%.3e am=(%d,%d)\n",
                         nth, dl, am1, am2);
            ok = false;
        }
    }

    // Pass 3: non-fresh continuation p0=268, nt=161 (n_a=64, n_b=97, total 429 tokens > 256!), vmode=0
    if (ok) {
        constexpr int NT3 = 161;
        std::vector<int32_t> toks(NT3);
        for (int i = 0; i < NT3; ++i) toks[i] = (int32_t) ((i * 29 + 3) % VOC_TOK);
        const int r1 = fg_decode(ctx_ref, toks.data(), NT3, nth, logits_ref.data(), nullptr);
        const int r2 = fg_decode(ctx_dual, toks.data(), NT3, nth, logits_dual.data(), nullptr);
        if (r1 != 0 || r2 != 0 || npu_ref.protocol_err || npu_dual.protocol_err) {
            std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL pass3 rc=(%d,%d)\n", r1, r2);
            ok = false;
        }
        const double dl = max_diff_f32(logits_ref.data(), logits_dual.data(), (size_t) N_VOCAB);
        const int32_t am1 = fg_row_argmax_neon(logits_ref.data(), N_VOCAB);
        const int32_t am2 = fg_row_argmax_neon(logits_dual.data(), N_VOCAB);
        if (dl > 1e-4 || am1 != am2 || !check_states("pass3")) {
            std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL pass3 (nth=%d) dl=%.3e am=(%d,%d)\n",
                         nth, dl, am1, am2);
            ok = false;
        }
    }

    if (ok && (npu_dual.n_dense_launches == 0 || npu_dual.n_hc_launches == 0 || npu_dual.n_moe_async == 0 ||
               npu_dual.n_kv_idx_launches == 0 ||
               (fg_prefill_sched_inv_enabled() && npu_dual.n_moe_sched_inv == 0) ||
               (fg_prefill_ex_run_enabled() && (!ctx_dual->prefill_ex.ex_ok ||
                                                ctx_dual->prefill_ex.ex_barriers >= (int) ctx_dual->prefill_ex.ex_node.size())) ||
               npu_dual.dense_in_flight || npu_dual.moe_in_flight || npu_dual.prep_active)) {
        std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL overlap counters dense=%lld kv_idx=%lld hc=%lld moe=%lld sched_inv=%lld ex=(%d,%d/%zu) inflight=(%d,%d,%d)\n",
                     (long long) npu_dual.n_dense_launches, (long long) npu_dual.n_kv_idx_launches,
                     (long long) npu_dual.n_hc_launches, (long long) npu_dual.n_moe_async,
                     (long long) npu_dual.n_moe_sched_inv,
                     (int) ctx_dual->prefill_ex.ex_ok, ctx_dual->prefill_ex.ex_barriers, ctx_dual->prefill_ex.ex_node.size(),
                     (int) npu_dual.dense_in_flight, (int) npu_dual.moe_in_flight, (int) npu_dual.prep_active);
        ok = false;
    }

    // Pass 4: verify PLE pre-launch fires exactly once per fg_decode (no double launch in fg_ple_launch_ctx_op)
    // and produces 100% bitwise identical logits to mmap ggml_get_rows.
    if (ok) {
        struct MockPle {
            const uint8_t * weight_base = nullptr;
            size_t row_bytes = 0;
            int64_t launches = 0;
            int64_t waits = 0;
            std::vector<uint8_t> raw;
        } mple;
        mple.weight_base = (const uint8_t *) m->per_layer_tok_embd->data;
        mple.row_bytes = m->per_layer_tok_embd->nb[1];
        auto ple_cb = [](int phase, const int32_t * rows, int64_t n_rows, const uint8_t ** raw_out,
                         int ith, int /*nth*/, void * ud) -> int {
            auto * mp = (MockPle *) ud;
            if (phase == FG_PLE_LAUNCH) {
                if (ith != 0) return 0;
                mp->launches++;
                mp->raw.resize((size_t) n_rows * mp->row_bytes);
                for (int64_t r = 0; r < n_rows; ++r) {
                    std::memcpy(mp->raw.data() + (size_t) r * mp->row_bytes,
                                mp->weight_base + (size_t) rows[r] * mp->row_bytes, mp->row_bytes);
                }
                return 0;
            }
            if (phase == FG_PLE_WAIT) {
                if (ith == 0) mp->waits++;
                if (raw_out) *raw_out = mp->raw.data();
                return 0;
            }
            return -1;
        };
        constexpr int NT4 = 16;
        std::vector<int32_t> toks(NT4);
        for (int i = 0; i < NT4; ++i) toks[i] = (int32_t) ((i * 19 + 11) % VOC_TOK);
        fg_model_set_ple_fn(m, nullptr, nullptr);
        const int r1 = fg_decode(ctx_ref, toks.data(), NT4, nth, logits_ref.data(), nullptr);
        fg_model_set_ple_fn(m, ple_cb, &mple);
        const int r2 = fg_decode(ctx_dual, toks.data(), NT4, nth, logits_dual.data(), nullptr);
        fg_model_set_ple_fn(m, nullptr, nullptr);
        const double dl = max_diff_f32(logits_ref.data(), logits_dual.data(), (size_t) N_VOCAB);
        if (r1 != 0 || r2 != 0 || mple.launches != 1 || mple.waits != 1 || dl > 1e-4) {
            std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL ple_prelaunch rc=(%d,%d) launches=%lld waits=%lld dl=%.3e\n",
                         r1, r2, (long long) mple.launches, (long long) mple.waits, dl);
            ok = false;
        }
    }

    // Pass 5: Wave 3C `OXN_OP_HC_CHAIN` active on `ctx_chain` vs exact `ctx_ref` fresh pass!
    if (ok) {
        fg_ctx_free(ctx_ref);
        ctx_ref = fg_ctx_new(m, N_CTX);
        ctx_ref->force_ggml_compute = true; // Direct parity: prefill ex_run (ctx_chain) vs ggml_backend_graph_compute (ctx_ref)!
        fg_ctx_set_options(ctx_ref, &opts);
        MockNpu npu_ref2{m};
        fg_ctx_set_npu_mm_fn(ctx_ref, mock_mm_cb, &npu_ref2, 32);
        fg_ctx_set_npu_hc_mix_fn(ctx_ref, mock_hc_cb, &npu_ref2);
        fg_ctx_set_expert_fn(ctx_ref, mock_expert_cb, &npu_ref2);
        fg_ctx_set_dual_microbatch(ctx_ref, 0);

        constexpr int NT5 = 131;
        std::vector<int32_t> toks(NT5);
        for (int i = 0; i < NT5; ++i) toks[i] = (int32_t) ((i * 37 + 11) % VOC_TOK);
        std::vector<float> h_ref((size_t) NT5 * HC_DIM), h_chain((size_t) NT5 * HC_DIM);
        std::vector<float> logits_chain((size_t) N_VOCAB);
        fg_ext ext_ref{2, nullptr, h_ref.data(), nullptr, nullptr};
        fg_ext ext_chain{2, nullptr, h_chain.data(), nullptr, nullptr};
        const int r1 = fg_decode_impl(ctx_ref, toks.data(), NT5, nth, logits_ref.data(), nullptr, &ext_ref);
        const int r2 = fg_decode_impl(ctx_chain, toks.data(), NT5, nth, logits_chain.data(), nullptr, &ext_chain);
        const double dh = max_diff_f32(h_ref.data(), h_chain.data(), h_ref.size());
        const double dl = max_diff_f32(logits_ref.data(), logits_chain.data(), (size_t) N_VOCAB);
        const int32_t am1 = fg_row_argmax_neon(logits_ref.data(), N_VOCAB);
        const int32_t am2 = fg_row_argmax_neon(logits_chain.data(), N_VOCAB);
        if (r1 != 0 || r2 != 0 || npu_ref2.protocol_err || npu_chain.protocol_err ||
            dh > 1e-4 || dl > 5e-4 || am1 != am2 ||
            npu_chain.n_hc_chain_launches == 0 || npu_chain.n_hc_launches != 0 ||
            npu_chain.n_kv_idx_launches == 0 ||
            (fg_prefill_sched_inv_enabled() && npu_chain.n_moe_sched_inv == 0) ||
            npu_chain.dense_in_flight || npu_chain.moe_in_flight || npu_chain.prep_active) {
            std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL hc_chain rc=(%d,%d) dh=%.3e dl=%.3e am=(%d,%d) hc_chain=%lld hc_legacy=%lld kv_idx=%lld sched_inv=%lld\n",
                         r1, r2, dh, dl, am1, am2, (long long) npu_chain.n_hc_chain_launches, (long long) npu_chain.n_hc_launches,
                         (long long) npu_chain.n_kv_idx_launches, (long long) npu_chain.n_moe_sched_inv);
            ok = false;
        }
    }

    // Pass 6: Wave 5A full integration — OXN_HC_F_SWIGLU (`shexp_chain`) + Direct-to-NpuAct FP16
    // HMX 32x32 tiles (`act[0]/act[1]` ping-pong) + async tri-engine `FG_VK_QSA_LAUNCH/WAIT`
    // overlapping Adreno QSA with Hexagon HMX MoE and Oryon CPU `FG_EXP_BATCH_TAIL`!
    if (ok) {
        fg_ctx * ctx_w5 = fg_ctx_new(m, N_CTX);
        fg_ctx_set_options(ctx_w5, &opts);
        struct Wave5Mock : MockNpu {
            int64_t n_shexp_chain_launches = 0;
            int64_t n_direct_acquires = 0;
            int64_t n_direct_hits = 0;
            int64_t n_vk_qsa_submits = 0;
            int64_t n_vk_qsa_waits = 0;
            int64_t n_vk_qsa_tail_overlaps = 0;
            bool vk_qsa_in_flight = false;
            std::vector<float> pending_vk_qsa;
            int64_t vk_qsa_rows = 0, vk_qsa_heads = 0;
            std::vector<uint16_t> act_buf[2];
            int next_buf = 0;
            bool direct_valid = false;
            uintptr_t direct_key = 0;
            int direct_buf_id = 0;
            int64_t direct_t = 0, direct_k = 0;
            uint8_t direct_ov = 0;
        };
        Wave5Mock w5{};
        w5.m = m;
        w5.act_buf[0].resize(8 * 1024 * 1024);
        w5.act_buf[1].resize(8 * 1024 * 1024);

        auto unpack_hmx_act = [](const uint16_t * tile_u16, int64_t T, int64_t K, std::vector<float> & out) {
            const int64_t kct = K / 32;
            out.assign((size_t) (T * K), 0.0f);
            for (int64_t r = 0; r < T; ++r) {
                const int64_t rt = r / 32;
                const int64_t ml = r % 32;
                const int64_t line = ml / 2;
                const int64_t par = ml & 1;
                for (int64_t kt = 0; kt < kct; ++kt) {
                    const uint16_t * tp = tile_u16 + (size_t) (rt * kct + kt) * 1024 + (size_t) line * 64;
                    for (int64_t kl = 0; kl < 32; ++kl) {
                        ggml_fp16_t h = tp[2 * kl + par];
                        out[(size_t) r * (size_t) K + (size_t) (kt * 32 + kl)] = ggml_fp16_to_fp32(h);
                    }
                }
            }
        };

        auto w5_direct_cb = [](int phase, uintptr_t xn_key, int64_t T, int64_t K,
                               uint16_t ** act_ptr_out, volatile uint8_t ** ov_out,
                               float * unpack_dst, int ith, int nth, void * ud) -> int {
            auto * w = (Wave5Mock *) ud;
            if (phase == FG_DIRECT_ACT_ACQUIRE) {
                if (ith == 0) {
                    const int bid = w->next_buf & 1;
                    const int64_t t_pad = ((T + 31) / 32) * 32;
                    const size_t need = (size_t) (t_pad * K);
                    if (w->act_buf[bid].size() < need) w->act_buf[bid].resize(need);
                    // Zero trailing partial tile when T % 32 != 0 (matches NpuAct::from_raw_zero_pad)
                    if ((T % 32) != 0) {
                        const size_t last_rt = (size_t) (T / 32);
                        std::memset(w->act_buf[bid].data() + last_rt * 32 * (size_t) K, 0,
                                    32 * (size_t) K * sizeof(uint16_t));
                    }
                    w->direct_key = xn_key;
                    w->direct_buf_id = bid;
                    w->direct_t = T;
                    w->direct_k = K;
                    w->direct_ov = 0;
                    w->direct_valid = true;
                    w->n_direct_acquires++;
                }
                w->bar.wait(nth);
                *act_ptr_out = w->act_buf[w->direct_buf_id].data();
                *ov_out = &w->direct_ov;
                return 0;
            }
            (void) unpack_dst;
            return -1;
        };

        auto w5_hc_chain_cb = [&](int phase, const char * w_down_name, const char * w_up_name,
                                  int64_t K, int64_t M, int64_t embd, int64_t hc, int64_t T,
                                  const float * xn, float * mixed, int ith, int nth, void * ud) -> int {
            auto * w = (Wave5Mock *) ud;
            const int64_t O = hc * embd;
            const float inv_hc = 1.0f / (float) hc;
            if (ith == 0) {
                auto resolve_x = [&](std::vector<float> & x_use) -> const float * {
                    if (w->direct_valid && w->direct_key == (uintptr_t) xn &&
                        w->direct_t == T && w->direct_k == K) {
                        if (w->direct_ov != 0) {
                            w->protocol_err = true;
                            return xn;
                        }
                        // Verify tail padding rows in act_buf are strictly zero when T % 32 != 0
                        const int64_t t_pad = ((T + 31) / 32) * 32;
                        const int64_t kct = K / 32;
                        for (int64_t r = T; r < t_pad; ++r) {
                            const int64_t rt = r / 32, ml = r % 32, line = ml / 2, par = ml & 1;
                            for (int64_t kt = 0; kt < kct; ++kt) {
                                const uint16_t * tp = w->act_buf[w->direct_buf_id].data() +
                                                      (size_t) (rt * kct + kt) * 1024 + (size_t) line * 64;
                                for (int64_t kl = 0; kl < 32; ++kl) {
                                    if (tp[2 * kl + par] != 0) w->protocol_err = true;
                                }
                            }
                        }
                        unpack_hmx_act(w->act_buf[w->direct_buf_id].data(), T, K, x_use);
                        w->next_buf = (w->direct_buf_id ^ 1);
                        w->n_direct_hits++;
                        return x_use.data();
                    }
                    w->next_buf ^= 1;
                    return xn;
                };
                if (phase == FG_HC_CHAIN_LAUNCH) {
                    if (w->dense_in_flight || w->moe_in_flight) {
                        w->protocol_err = true;
                    }
                    std::vector<float> x_use;
                    const float * x_ptr = resolve_x(x_use);
                    std::vector<float> lo((size_t) (M * T)), gate((size_t) (O * T));
                    if (!w->compute_mm(w_down_name, K, M, T, x_ptr, lo.data())) w->protocol_err = true;
                    for (float & v : lo) {
                        const float g = v * inv_hc;
                        v = g / (1.0f + std::exp(-g));
                    }
                    if (!w->compute_mm(w_up_name, M, O, T, lo.data(), gate.data())) w->protocol_err = true;
                    // In-DSP OXN_HC_F_PRE_GATED reduction using the exact same x_ptr (FP16 tiles when direct!)
                    w->pending_out.resize((size_t) (embd * T));
                    fg_hc4_reduce_rows(x_ptr, gate.data(), w->pending_out.data(), embd, T);
                    w->pending_O = embd;
                    w->pending_T = T;
                    w->dense_in_flight = true;
                    w->n_hc_chain_launches++;
                } else if (phase == FG_HC_CHAIN_WAIT) {
                    if (w->direct_valid && w->direct_key == (uintptr_t) xn) {
                        w->direct_valid = false;
                    }
                    if (!w->dense_in_flight || w->pending_O != embd || w->pending_T != T) {
                        w->protocol_err = true;
                    } else {
                        std::memcpy(mixed, w->pending_out.data(), (size_t) (embd * T) * sizeof(float));
                    }
                    w->dense_in_flight = false;
                } else if (phase == FG_HC_CHAIN_SYNC) {
                    if (w->dense_in_flight || w->moe_in_flight) {
                        w->protocol_err = true;
                    }
                    std::vector<float> x_use;
                    const float * x_ptr = resolve_x(x_use);
                    if (w->direct_valid && w->direct_key == (uintptr_t) xn) {
                        w->direct_valid = false;
                    }
                    std::vector<float> lo((size_t) (M * T)), gate((size_t) (O * T));
                    if (!w->compute_mm(w_down_name, K, M, T, x_ptr, lo.data())) w->protocol_err = true;
                    for (float & v : lo) {
                        const float g = v * inv_hc;
                        v = g / (1.0f + std::exp(-g));
                    }
                    if (!w->compute_mm(w_up_name, M, O, T, lo.data(), gate.data())) w->protocol_err = true;
                    fg_hc4_reduce_rows(x_ptr, gate.data(), mixed, embd, T);
                } else {
                    w->protocol_err = true;
                }
            }
            w->bar.wait(nth);
            return w->protocol_err ? -1 : 0;
        };
        // Non-capturing trampoline via ud for w5_hc_chain_cb
        struct W5Bind {
            Wave5Mock * w;
            decltype(w5_hc_chain_cb) * fn;
        } w5_bind{&w5, &w5_hc_chain_cb};
        auto w5_hc_chain_tramp = [](int phase, const char * wd, const char * wu,
                                    int64_t K, int64_t M, int64_t embd, int64_t hc, int64_t T,
                                    const float * xn, float * mixed, int ith, int nth, void * ud) -> int {
            auto * b = (W5Bind *) ud;
            return (*b->fn)(phase, wd, wu, K, M, embd, hc, T, xn, mixed, ith, nth, b->w);
        };

        auto w5_shexp_chain_cb = [](int phase, const char * w_gu_name, const char * w_down_name,
                                    int64_t K, int64_t M, int64_t O, int64_t T,
                                    const float * x, float * y, int ith, int nth, void * ud) -> int {
            auto * w = (Wave5Mock *) ud;
            if (ith == 0) {
                if (phase == FG_SHEXP_CHAIN_LAUNCH) {
                    if (w->dense_in_flight || w->moe_in_flight) {
                        std::fprintf(stderr, "fg_selftest_dual_microbatch FAIL w5 shexp_chain launch overlap\n");
                        w->protocol_err = true;
                    }
                    std::vector<float> gu((size_t) (2 * M * T)), act((size_t) (M * T));
                    if (!w->compute_mm(w_gu_name, K, 2 * M, T, x, gu.data())) w->protocol_err = true;
                    for (int64_t t = 0; t < T; ++t) {
                        ggml_vec_swiglu_f32((int) M, act.data() + t * M,
                                            gu.data() + t * 2 * M, gu.data() + t * 2 * M + M);
                    }
                    w->pending_out.resize((size_t) (O * T));
                    if (!w->compute_mm(w_down_name, M, O, T, act.data(), w->pending_out.data())) w->protocol_err = true;
                    w->pending_O = O;
                    w->pending_T = T;
                    w->dense_in_flight = true;
                    w->n_shexp_chain_launches++;
                } else if (phase == FG_SHEXP_CHAIN_WAIT) {
                    if (!w->dense_in_flight || w->pending_O != O || w->pending_T != T) {
                        w->protocol_err = true;
                    } else {
                        std::memcpy(y, w->pending_out.data(), (size_t) (O * T) * sizeof(float));
                    }
                    w->dense_in_flight = false;
                } else {
                    w->protocol_err = true;
                }
            }
            w->bar.wait(nth);
            return w->protocol_err ? -1 : 0;
        };

        auto w5_expert_cb = [](const fg_expert_call * call, void * ud) {
            auto * w = (Wave5Mock *) ud;
            if (call->kind == FG_EXP_BATCH_TAIL && call->ith == 0 && w->vk_qsa_in_flight) {
                w->n_vk_qsa_tail_overlaps++;
            }
            // Delegate to exact same MoE logic as mock_expert_cb
            if (call->kind == FG_EXP_CAP) {
                if (call->dst) call->dst[0] = 0.0f;
                return;
            }
            const Layer & L = w->m->layers[call->il];
            const int64_t embd = w->m->shape.embedding;
            const int64_t ff = w->m->shape.expert_width;
            const int64_t active = w->m->shape.active;
            auto compute_moe_range = [&](float * out_base, size_t d_nb1, size_t d_nb2, int t_begin, int t_end) {
                const float * wg_all = (const float *) L.ffn_gate_exps->data;
                const float * wu_all = (const float *) L.ffn_up_exps->data;
                const float * wd_all = (const float *) L.ffn_down_exps->data;
                std::vector<float> gv((size_t) ff), uv((size_t) ff), av((size_t) ff);
                for (int t = t_begin; t < t_end; ++t) {
                    const float * xt = (const float *) ((const char *) call->src + (size_t) t * call->src_nb2);
                    const int32_t * ids = (const int32_t *) ((const char *) call->ids + (size_t) t * call->ids_nb1);
                    for (int64_t s = 0; s < active; ++s) {
                        const int64_t e = ids[s];
                        const float * wg = wg_all + (size_t) e * (size_t) (embd * ff);
                        const float * wu = wu_all + (size_t) e * (size_t) (embd * ff);
                        const float * wd = wd_all + (size_t) e * (size_t) (ff * embd);
                        for (int64_t r = 0; r < ff; ++r) {
                            float ag = 0.0f, au = 0.0f;
                            for (int64_t k = 0; k < embd; ++k) {
                                ag += wg[r * embd + k] * xt[k];
                                au += wu[r * embd + k] * xt[k];
                            }
                            gv[r] = ag;
                            uv[r] = au;
                        }
                        ggml_vec_swiglu_f32((int) ff, av.data(), gv.data(), uv.data());
                        float * dst_row = (float *) ((char *) out_base + (size_t) t * d_nb2 + (size_t) s * d_nb1);
                        for (int64_t r = 0; r < embd; ++r) {
                            float ad = 0.0f;
                            for (int64_t k = 0; k < ff; ++k) ad += wd[r * ff + k] * av[k];
                            dst_row[r] = ad;
                        }
                    }
                }
            };
            if (call->kind == FG_EXP_BATCH) {
                if (call->ith == 0) compute_moe_range(call->dst, call->dst_nb1, call->dst_nb2, 0, call->n_tokens);
                w->bar.wait(call->nth);
            } else if (call->kind == FG_EXP_BATCH_PREP_STEAL) {
                if (call->ith == 0) {
                    if (w->moe_in_flight || w->prep_active || !w->dense_in_flight) w->protocol_err = true;
                    w->prep_active = true;
                    w->pending_moe_il = call->il;
                    w->pending_moe_nt = call->n_tokens;
                    w->prep_t1 = call->n_tokens / 3;
                    w->prep_t2 = (call->n_tokens * 2) / 3;
                    compute_moe_range(call->dst, call->dst_nb1, call->dst_nb2, 0, w->prep_t1);
                }
                w->bar.wait(call->nth);
            } else if (call->kind == FG_EXP_BATCH_LAUNCH) {
                if (call->ith == 0) {
                    if (w->moe_in_flight) w->protocol_err = true;
                    w->moe_in_flight = true;
                    w->pending_moe_il = call->il;
                    w->pending_moe_nt = call->n_tokens;
                    w->pending_moe_out.resize((size_t) (embd * active * call->n_tokens));
                    const int tb = w->prep_active ? w->prep_t1 : 0;
                    const int te = w->prep_active ? w->prep_t2 : call->n_tokens;
                    compute_moe_range(w->pending_moe_out.data(),
                                      (size_t) embd * sizeof(float),
                                      (size_t) (embd * active) * sizeof(float),
                                      tb, te);
                    w->n_moe_async++;
                    if (call->dst) call->dst[0] = 0.0f;
                }
                w->bar.wait(call->nth);
            } else if (call->kind == FG_EXP_BATCH_HMX_COLLECT) {
                if (call->ith == 0) {
                    if (!w->moe_in_flight || !w->prep_active ||
                        w->pending_moe_il != call->il || w->pending_moe_nt != call->n_tokens) {
                        w->protocol_err = true;
                    } else {
                        for (int t = w->prep_t1; t < w->prep_t2; ++t) {
                            for (int64_t s = 0; s < active; ++s) {
                                const float * src_r = w->pending_moe_out.data() + ((size_t) t * (size_t) active + (size_t) s) * (size_t) embd;
                                float * dst_r = (float *) ((char *) call->dst + (size_t) t * call->dst_nb2 + (size_t) s * call->dst_nb1);
                                std::memcpy(dst_r, src_r, (size_t) embd * sizeof(float));
                            }
                        }
                    }
                    w->moe_in_flight = false;
                }
                w->bar.wait(call->nth);
            } else if (call->kind == FG_EXP_BATCH_TAIL) {
                if (call->ith == 0) {
                    if (w->moe_in_flight || !w->prep_active ||
                        w->pending_moe_il != call->il || w->pending_moe_nt != call->n_tokens) {
                        w->protocol_err = true;
                    } else {
                        compute_moe_range(call->dst, call->dst_nb1, call->dst_nb2, w->prep_t2, call->n_tokens);
                        w->n_moe_sched_inv++;
                    }
                    w->prep_active = false;
                }
                w->bar.wait(call->nth);
            } else if (call->kind == FG_EXP_BATCH_WAIT) {
                if (call->ith == 0) {
                    if (!w->moe_in_flight || w->pending_moe_il != call->il || w->pending_moe_nt != call->n_tokens) {
                        w->protocol_err = true;
                    } else {
                        for (int t = 0; t < call->n_tokens; ++t) {
                            for (int64_t s = 0; s < active; ++s) {
                                const float * src_r = w->pending_moe_out.data() + ((size_t) t * (size_t) active + (size_t) s) * (size_t) embd;
                                float * dst_r = (float *) ((char *) call->dst + (size_t) t * call->dst_nb2 + (size_t) s * call->dst_nb1);
                                std::memcpy(dst_r, src_r, (size_t) embd * sizeof(float));
                            }
                        }
                    }
                    w->moe_in_flight = false;
                }
                w->bar.wait(call->nth);
            }
        };

        // Mock async Vulkan QSA submit/wait computing exact QSA reference asynchronously and verifying overlap with FG_EXP_BATCH_TAIL!
        auto w5_vk_qsa_submit = [](int64_t n_rows, int64_t heads, int64_t n_kvh, int64_t n_kv,
                                   const float * q_data, size_t q_nb1, size_t q_nb2,
                                   const uint8_t * k_data, size_t k_nb1, size_t k_nb2,
                                   const uint8_t * v_data, size_t v_nb1, size_t v_nb2,
                                   const int32_t * sel_data, size_t sel_nb1,
                                   float scale, int v_q40,
                                   int ith, int nth, void * ud) -> int {
            auto * w = (Wave5Mock *) ud;
            if (ith == 0) {
                if (w->vk_qsa_in_flight || v_q40 != 0) {
                    w->protocol_err = true;
                } else {
                    w->vk_qsa_in_flight = true;
                    w->vk_qsa_rows = n_rows;
                    w->vk_qsa_heads = heads;
                    w->pending_vk_qsa.assign((size_t) (n_rows * heads * HEAD_D), 0.0f);
                    const int64_t groups = heads / n_kvh;
                    for (int64_t t = 0; t < n_rows; ++t) {
                        const int32_t * srow = (const int32_t *) ((const char *) sel_data + (size_t) t * sel_nb1);
                        const int64_t na = srow[0];
                        const int32_t * pos = srow + 1;
                        for (int64_t g = 0; g < n_kvh; ++g) {
                            const float * qs[16];
                            for (int64_t qi = 0; qi < groups; ++qi) {
                                qs[qi] = (const float *) ((const char *) q_data + (size_t) t * q_nb1 + (size_t) (g * groups + qi) * q_nb2);
                            }
                            float bM[16], bS[16];
                            float out_blk[16 * HEAD_D];
                            qwen4_attn_block_gqa(
                                qs, groups,
                                (const char *) k_data + (size_t) g * k_nb2, k_nb1,
                                (const char *) v_data + (size_t) g * v_nb2, v_nb1,
                                pos, nullptr, na,
                                scale, /*is_q80=*/true, bM, bS, out_blk, HEAD_D, /*v_q40=*/false);
                            for (int64_t qi = 0; qi < groups; ++qi) {
                                float * dst_h = w->pending_vk_qsa.data() + ((size_t) t * (size_t) heads + (size_t) (g * groups + qi)) * HEAD_D;
                                const float inv = (bS[qi] > 0.0f) ? (1.0f / bS[qi]) : 0.0f;
                                for (int64_t d = 0; d < HEAD_D; ++d) dst_h[d] = out_blk[qi * HEAD_D + d] * inv;
                            }
                        }
                    }
                    w->n_vk_qsa_submits++;
                }
            }
            (void) n_kv;
            w->bar.wait(nth);
            return w->protocol_err ? -1 : 0;
        };

        auto w5_vk_qsa_wait = [](int64_t n_rows, int64_t heads,
                                 float * dst_data, size_t dst_nb1, size_t dst_nb2,
                                 int ith, int nth, void * ud) -> int {
            auto * w = (Wave5Mock *) ud;
            if (ith == 0) {
                if (!w->vk_qsa_in_flight || w->vk_qsa_rows != n_rows || w->vk_qsa_heads != heads) {
                    w->protocol_err = true;
                } else {
                    for (int64_t t = 0; t < n_rows; ++t) {
                        for (int64_t h = 0; h < heads; ++h) {
                            const float * src_h = w->pending_vk_qsa.data() + ((size_t) t * (size_t) heads + (size_t) h) * HEAD_D;
                            float * dst_h = (float *) ((char *) dst_data + (size_t) h * dst_nb1 + (size_t) t * dst_nb2);
                            std::memcpy(dst_h, src_h, HEAD_D * sizeof(float));
                        }
                    }
                    w->n_vk_qsa_waits++;
                }
                w->vk_qsa_in_flight = false;
            }
            w->bar.wait(nth);
            return w->protocol_err ? -1 : 0;
        };

        fg_ctx_set_npu_mm_fn(ctx_w5, mock_mm_cb, (MockNpu *) &w5, 32);
        fg_ctx_set_npu_hc_mix_fn(ctx_w5, mock_hc_cb, (MockNpu *) &w5);
        fg_ctx_set_npu_hc_chain_fn(ctx_w5, w5_hc_chain_tramp, &w5_bind);
        fg_ctx_set_npu_shexp_chain_fn(ctx_w5, w5_shexp_chain_cb, &w5);
        fg_ctx_set_npu_direct_act_fn(ctx_w5, w5_direct_cb, &w5);
        fg_ctx_set_expert_fn(ctx_w5, w5_expert_cb, &w5);
        fg_ctx_set_expert_async(ctx_w5, 1);
        fg_ctx_set_dual_microbatch(ctx_w5, 1);
        fg_set_vk_qsa_async_fns(w5_vk_qsa_submit, w5_vk_qsa_wait, &w5);

        constexpr int NT6 = 131;
        std::vector<int32_t> toks(NT6);
        for (int i = 0; i < NT6; ++i) toks[i] = (int32_t) ((i * 37 + 11) % VOC_TOK);
        std::vector<float> h_w5((size_t) NT6 * HC_DIM);
        std::vector<float> logits_w5((size_t) N_VOCAB);
        fg_ext ext_w5{2, nullptr, h_w5.data(), nullptr, nullptr};
        const int r6a = fg_decode_impl(ctx_w5, toks.data(), NT6, nth, logits_w5.data(), nullptr, &ext_w5);

        // Compare Pass 6a vs Pass 5's exact `logits_ref` (same fresh tokens NT6 == NT5 == 131).
        const double dl1 = max_diff_f32(logits_ref.data(), logits_w5.data(), (size_t) N_VOCAB);
        const int32_t am1a = fg_row_argmax_neon(logits_ref.data(), N_VOCAB);
        const int32_t am6a = fg_row_argmax_neon(logits_w5.data(), N_VOCAB);

        // Pass 6b: continuation chunk NT6_2 = 161 (total 292 > 256 -> sparse QSA active!) so
        // FG_VK_QSA_LAUNCH/WAIT + FG_EXP_BATCH_TAIL overlap executes on both QSA layers (L3 & L7)!
        constexpr int NT6_2 = 161;
        std::vector<int32_t> toks2(NT6_2);
        for (int i = 0; i < NT6_2; ++i) toks2[i] = (int32_t) ((i * 23 + 7) % VOC_TOK);
        std::vector<float> logits_ref2((size_t) N_VOCAB);
        // Temporarily disable global async QSA for ctx_ref reference run, then re-enable for ctx_w5.
        fg_set_vk_qsa_async_fns(nullptr, nullptr, nullptr);
        const int r5b = fg_decode(ctx_ref, toks2.data(), NT6_2, nth, logits_ref2.data(), nullptr);
        fg_set_vk_qsa_async_fns(w5_vk_qsa_submit, w5_vk_qsa_wait, &w5);
        const int r6b = fg_decode(ctx_w5, toks2.data(), NT6_2, nth, logits_w5.data(), nullptr);
        fg_set_vk_qsa_async_fns(nullptr, nullptr, nullptr);

        // Note Direct-to-NpuAct rounds HC norm outputs to IEEE binary16 (matching real Hexagon HMX),
        // so allow tight FP16 tolerance (5e-3 on logits, exact argmax match).
        const double dl2 = max_diff_f32(logits_ref2.data(), logits_w5.data(), (size_t) N_VOCAB);
        const int32_t am1b = fg_row_argmax_neon(logits_ref2.data(), N_VOCAB);
        const int32_t am6b = fg_row_argmax_neon(logits_w5.data(), N_VOCAB);
        if (r6a != 0 || r5b != 0 || r6b != 0 || w5.protocol_err ||
            dl1 > 5e-3 || dl2 > 5e-3 || am1a != am6a || am1b != am6b ||
            w5.n_shexp_chain_launches == 0 ||
            w5.n_direct_acquires == 0 || w5.n_direct_hits == 0 ||
            w5.n_vk_qsa_submits == 0 || w5.n_vk_qsa_waits != w5.n_vk_qsa_submits ||
            (fg_prefill_sched_inv_enabled() && w5.n_vk_qsa_tail_overlaps == 0) ||
            w5.dense_in_flight || w5.moe_in_flight || w5.prep_active || w5.vk_qsa_in_flight) {
            std::fprintf(stderr,
                "fg_selftest_dual_microbatch FAIL wave5a (nth=%d) rc=(%d,%d,%d) proto=%d dl=(%.3e,%.3e) am=(%d,%d;%d,%d) "
                "shexp_chain=%lld direct=(%lld/%lld) vk_qsa=(%lld/%lld, tail_ov=%lld)\n",
                nth, r6a, r5b, r6b, (int) w5.protocol_err, dl1, dl2, am1a, am6a, am1b, am6b,
                (long long) w5.n_shexp_chain_launches, (long long) w5.n_direct_acquires, (long long) w5.n_direct_hits,
                (long long) w5.n_vk_qsa_submits, (long long) w5.n_vk_qsa_waits, (long long) w5.n_vk_qsa_tail_overlaps);
            ok = false;
        }
        fg_ctx_free(ctx_w5);
    }

    fg_ctx_free(ctx_ref);
    fg_ctx_free(ctx_dual);
    fg_ctx_free(ctx_chain);
    fg_model_free(m);
    return ok ? 0 : 1;
}

// Wave 5A parity & microbenchmark for 2D-tiled 6x8 exact FP32 MoE router vs legacy 4x4 kernel.
// out4 (optional): [before_4x4_ms, after_6x8_ms, max_abs_diff, top8_flips] at T=1024, K=2048, N=256.
int fg_selftest_router_6x8(int nth, double * out4) {
#if !defined(__ARM_NEON)
    (void) nth;
    if (out4) { out4[0] = out4[1] = out4[2] = out4[3] = 0.0; }
    return 0;
#else
    const int64_t K = 2048;
    const int64_t N = 256;
    const int64_t TOPK = 8;
    uint64_t rng = 0xD1B54A32D192ED03ULL;
    auto next_f32 = [&](float scale) -> float {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint32_t u = (uint32_t) ((rng * 0x2545F4914F6CDD1DULL) >> 40);
        return ((float) u * (2.0f / 16777216.0f) - 1.0f) * scale;
    };

    std::vector<float> W((size_t) (N * K));
    for (float & v : W) v = next_f32(0.08f);

    const int64_t nts[] = {16, 23, 63, 64, 512, 1024};
    double worst_abs = 0.0;
    int64_t total_flips = 0;
    double ms_4x4 = 0.0, ms_6x8 = 0.0;

    for (int64_t nt : nts) {
        std::vector<float> X((size_t) (nt * K));
        for (float & v : X) v = next_f32(0.5f);
        std::vector<float> lg_4x4((size_t) (nt * N), 0.0f);
        std::vector<float> lg_6x8((size_t) (nt * N), 0.0f);
        std::vector<float> pr_a((size_t) (nt * N)), pr_b((size_t) (nt * N));
        std::vector<int32_t> id_a((size_t) (nt * TOPK)), id_b((size_t) (nt * TOPK));
        std::vector<float> wt_a((size_t) (nt * TOPK)), wt_b((size_t) (nt * TOPK));

        const int reps = (nt == 1024) ? 10 : 1;
        // BEFORE: legacy 4x4 kernel
        double t0 = 0.0;
        for (int rep = 0; rep < reps; ++rep) {
            const auto s0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(nth)
            {
                const int ith = omp_get_thread_num();
                const int n_t = omp_get_num_threads();
                fuse_router_gemm_4x4_f32_neon(X.data(), W.data(), lg_4x4.data(), nt, K, N, ith, n_t);
            }
            const auto s1 = std::chrono::steady_clock::now();
            if (rep >= (reps > 1 ? 2 : 0)) {
                t0 += std::chrono::duration<double, std::milli>(s1 - s0).count();
            }
        }
        // AFTER: 2D-tiled 6x8 outer-product kernel
        double t1 = 0.0;
        for (int rep = 0; rep < reps; ++rep) {
            std::atomic<int64_t> work_next{0};
            const auto s0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(nth)
            {
                fuse_router_gemm_6x8_f32_neon(X.data(), W.data(), lg_6x8.data(), nt, K, N, work_next);
            }
            const auto s1 = std::chrono::steady_clock::now();
            if (rep >= (reps > 1 ? 2 : 0)) {
                t1 += std::chrono::duration<double, std::milli>(s1 - s0).count();
            }
        }
        if (nt == 1024) {
            const int meas = reps - 2;
            ms_4x4 = t0 / (double) meas;
            ms_6x8 = t1 / (double) meas;
        }

        for (size_t i = 0; i < lg_4x4.size(); ++i) {
            const double d = std::fabs((double) lg_4x4[i] - (double) lg_6x8[i]);
            if (d > worst_abs) worst_abs = d;
        }
        for (int64_t t = 0; t < nt; ++t) {
            fuse_router_token_fast(lg_4x4.data() + t * N, pr_a.data() + t * N,
                                   id_a.data() + t * TOPK, wt_a.data() + t * TOPK, N, TOPK);
            fuse_router_token_fast(lg_6x8.data() + t * N, pr_b.data() + t * N,
                                   id_b.data() + t * TOPK, wt_b.data() + t * TOPK, N, TOPK);
            for (int64_t j = 0; j < TOPK; ++j) {
                if (id_a[t * TOPK + j] != id_b[t * TOPK + j]) total_flips++;
            }
        }
    }

    if (out4) {
        out4[0] = ms_4x4;
        out4[1] = ms_6x8;
        out4[2] = worst_abs;
        out4[3] = (double) total_flips;
    }
    if (worst_abs >= 1e-5 || total_flips != 0) {
        std::fprintf(stderr, "fg_selftest_router_6x8 FAIL (nth=%d) max_abs=%.3e flips=%lld\n",
                     nth, worst_abs, (long long) total_flips);
        return 1;
    }
    return 0;
#endif
}

int fg_selftest_hc_norm_inject(int nth) {
#if !defined(__ARM_NEON)
    (void) nth;
    return 0;
#else
    if (!g_repack_ops.repack_q80 || !g_repack_ops.quant_row_q80 || !g_repack_ops.gemv_q80) {
        std::fprintf(stderr, "fg_selftest_hc_norm_inject: repack ops not registered\n");
        return 1;
    }
    const int64_t E = 2048;
    const int64_t hc_dim = HC * E;
    const int64_t nts[3] = {1, 64, 512};
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_f32 = [&](float scale, float bias = 0.0f) -> float {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint32_t u = (uint32_t) ((rng * 0x2545F4914F6CDD1DULL) >> 40);
        return ((float) u * (2.0f / 16777216.0f) - 1.0f) * scale + bias;
    };

    std::vector<float> wn_buf((size_t) hc_dim);
    std::vector<float> wi_f32((size_t) (hc_dim * HC));
    for (auto & v : wn_buf) v = next_f32(0.25f, 1.0f);
    for (auto & v : wi_f32) v = next_f32(0.08f);

    // Prepare weights in all supported formats: F32, F16, BF16, plain Q8_0, repacked Q8_0 (4x8)
    std::vector<ggml_fp16_t> wi_f16(wi_f32.size());
    std::vector<uint16_t> wi_bf16(wi_f32.size());
    for (size_t i = 0; i < wi_f32.size(); ++i) {
        wi_f16[i] = ggml_fp32_to_fp16(wi_f32[i]);
        uint32_t bits = 0;
        std::memcpy(&bits, &wi_f32[i], sizeof(float));
        wi_bf16[i] = (uint16_t) (bits >> 16);
    }
    const size_t q80_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, hc_dim);
    std::vector<uint8_t> wi_q80_plain((size_t) HC * q80_row_bytes);
    for (int64_t r = 0; r < HC; ++r) {
        g_repack_ops.quant_row_q80(wi_f32.data() + (size_t) r * (size_t) hc_dim,
                                   wi_q80_plain.data() + (size_t) r * q80_row_bytes, hc_dim);
    }
    std::vector<uint8_t> wi_q80_repack(wi_q80_plain.size());
    if (g_repack_ops.repack_q80(wi_q80_plain.data(), wi_q80_repack.data(), HC, hc_dim) != 0) {
        std::fprintf(stderr, "fg_selftest_hc_norm_inject: repack_q80 failed\n");
        return 1;
    }

    struct Case {
        const char * name;
        ggml_type ty;
        void * data;
        bool repacked;
    };
    const Case cases[5] = {
        {"Q8_0_repack", GGML_TYPE_Q8_0,  wi_q80_repack.data(), true},
        {"Q8_0_plain",  GGML_TYPE_Q8_0,  wi_q80_plain.data(),  false},
        {"F32",         GGML_TYPE_F32,   wi_f32.data(),        false},
        {"F16",         GGML_TYPE_F16,   wi_f16.data(),        false},
        {"BF16",        GGML_TYPE_BF16,  wi_bf16.data(),       false},
    };

    bool ok = true;
    for (int64_t nt : nts) {
        std::vector<float> x_buf((size_t) (hc_dim * nt));
        for (auto & v : x_buf) v = next_f32(1.5f);

        for (const auto & cs : cases) {
            const size_t mem = (size_t) (hc_dim * nt * 4 + 64) * 8 + (4u << 20);
            ggml_init_params ip = {mem, nullptr, false};
            ggml_context * ctx = ggml_init(ip);
            if (!ctx) {
                std::fprintf(stderr, "fg_selftest_hc_norm_inject: ggml_init failed\n");
                return 1;
            }
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, HC, nt);
            std::memcpy(x->data, x_buf.data(), x_buf.size() * sizeof(float));
            ggml_tensor * wn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, HC);
            std::memcpy(wn->data, wn_buf.data(), wn_buf.size() * sizeof(float));

            ggml_tensor * wi_ref = ggml_new_tensor_2d(ctx, cs.ty, hc_dim, HC);
            std::memcpy(wi_ref->data, cs.repacked ? wi_q80_plain.data() : cs.data, ggml_nbytes(wi_ref));

            ggml_tensor * wi_fused = ggml_new_tensor_2d(ctx, cs.ty, hc_dim, HC);
            std::memcpy(wi_fused->data, cs.data, ggml_nbytes(wi_fused));
            if (cs.repacked) wi_fused->extra = (void *) &g_repack_tag;

            // Reference: build_norm + mm + scale(1/HC).
            // For F16/BF16, ggml_mul_mat downcasts F32 activations to F16/BF16, whereas fg_hc_norm_inject_op
            // computes exact FP32 activations x dequantized weight (higher precision), so compare F16/BF16
            // against exact FP32 dot(dequant(w), ref_xn) / HC.
            ggml_tensor * rn_a[2] = {x, wn};
            ggml_tensor * ref_xn = ggml_custom_4d(ctx, GGML_TYPE_F32, E, HC, nt, 1, rn_a, 2, fg_rms_norm_mul_op, GGML_N_TASKS_MAX, nullptr);
            ref_xn = ggml_reshape_2d(ctx, ref_xn, hc_dim, nt);
            ggml_tensor * ref_mm = nullptr;
            if (cs.repacked) {
                ggml_tensor * ma[2] = {wi_fused, ref_xn};
                ref_mm = ggml_custom_4d(ctx, GGML_TYPE_F32, HC, nt, 1, 1, ma, 2, repack_mm_op, GGML_N_TASKS_MAX, nullptr);
            } else if (cs.ty == GGML_TYPE_F16 || cs.ty == GGML_TYPE_BF16) {
                ggml_tensor * wi_deq = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc_dim, HC);
                float * wd_f32 = (float *) wi_deq->data;
                if (cs.ty == GGML_TYPE_F16) {
                    const ggml_fp16_t * src = (const ggml_fp16_t *) cs.data;
                    for (int64_t i = 0; i < hc_dim * HC; ++i) wd_f32[i] = ggml_fp16_to_fp32(src[i]);
                } else {
                    const uint16_t * src = (const uint16_t *) cs.data;
                    for (int64_t i = 0; i < hc_dim * HC; ++i) {
                        uint32_t bits = ((uint32_t) src[i]) << 16;
                        std::memcpy(&wd_f32[i], &bits, sizeof(float));
                    }
                }
                ref_mm = ggml_mul_mat(ctx, wi_deq, ref_xn);
            } else {
                ref_mm = ggml_mul_mat(ctx, wi_ref, ref_xn);
            }
            ggml_tensor * ref_inj = ggml_scale(ctx, ref_mm, 1.0f / (float) HC);

            // Fused: fg_hc_norm_inject_op -> two contiguous zero-copy 2D views
            ggml_tensor * fa[3] = {x, wn, wi_fused};
            ggml_tensor * fused = ggml_custom_4d(ctx, GGML_TYPE_F32, (hc_dim + HC) * nt, 1, 1, 1,
                                                 fa, 3, fg_hc_norm_inject_op, GGML_N_TASKS_MAX, nullptr);
            ggml_tensor * got_xn = ggml_view_2d(ctx, fused, hc_dim, nt, (size_t) hc_dim * sizeof(float), 0);
            ggml_tensor * got_inj = ggml_view_2d(ctx, fused, HC, nt, (size_t) HC * sizeof(float),
                                                 (size_t) hc_dim * (size_t) nt * sizeof(float));

            if (!ggml_is_contiguous(got_xn) || !ggml_is_contiguous(got_inj)) {
                std::fprintf(stderr, "fg_selftest_hc_norm_inject FAIL views not contiguous (%s nt=%lld)\n",
                             cs.name, (long long) nt);
                ok = false;
            }

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, ref_inj);
            ggml_build_forward_expand(gf, got_xn);
            ggml_build_forward_expand(gf, got_inj);
            ggml_graph_compute_with_ctx(ctx, gf, nth);

            double max_dxn = 0.0, max_dinj = 0.0;
            const float * px_ref = (const float *) ref_xn->data;
            const float * px_got = (const float *) got_xn->data;
            for (int64_t i = 0; i < hc_dim * nt; ++i) {
                const double d = std::fabs((double) px_ref[i] - (double) px_got[i]);
                if (d > max_dxn) max_dxn = d;
            }
            const float * pi_ref = (const float *) ref_inj->data;
            const float * pi_got = (const float *) got_inj->data;
            for (int64_t i = 0; i < HC * nt; ++i) {
                const double d = std::fabs((double) pi_ref[i] - (double) pi_got[i]);
                if (d > max_dinj) max_dinj = d;
            }
            if (max_dxn > 1e-6 || max_dinj > 1e-5) {
                std::fprintf(stderr, "fg_selftest_hc_norm_inject FAIL %s nt=%lld nth=%d dxn=%.3e dinj=%.3e\n",
                             cs.name, (long long) nt, nth, max_dxn, max_dinj);
                ok = false;
            }
            ggml_free(ctx);
        }
    }

    // Wave 3A megafusion parity checks (< 1e-5 / bitwise):
    // 1) fg_hc_post_ffn_op vs ggml_mul + ggml_add + fg_hc_post_op
    // 2) fg_hc_post_norm_inject_op vs fg_hc_post_op + fg_hc_norm_inject_op
    // 3) fg_hc_post_ffn_norm_inject_op vs fg_hc_post_ffn_op + fg_hc_norm_inject_op
    // 4) fg_ssm_conv_silu_l2_op vs fg_ssm_conv_silu_op + fg_l2_norm_op(q, k)
    // 5) fg_ssm_beta_alpha_op (Q8_0 repacked/plain + F32 + F16 + BF16) vs mm + sigmoid + fg_gdn_alpha_gate_op
    if (ok) {
        const int64_t nt = 37;
        const size_t mem = 64u << 20;
        ggml_init_params ip = {mem, nullptr, false};
        ggml_context * ctx = ggml_init(ip);
        GGML_ASSERT(ctx != nullptr);

        auto fill_rand = [&](ggml_tensor * t, float sc, float bias = 0.0f) {
            float * p = (float *) t->data;
            for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = next_f32(sc, bias);
        };

        ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, HC, nt);
        ggml_tensor * moe = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, nt);
        ggml_tensor * shexp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, nt);
        ggml_tensor * sgate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, nt);
        ggml_tensor * inj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HC, nt);
        ggml_tensor * wn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, HC);
        ggml_tensor * wi_rp = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, hc_dim, HC);
        fill_rand(res, 1.2f);
        fill_rand(moe, 0.7f);
        fill_rand(shexp, 0.6f);
        fill_rand(sgate, 0.5f, 0.5f);
        fill_rand(inj, 1.1f);
        std::memcpy(wn->data, wn_buf.data(), wn_buf.size() * sizeof(float));
        std::memcpy(wi_rp->data, wi_q80_repack.data(), wi_q80_repack.size());
        wi_rp->extra = (void *) &g_repack_tag;

        // 1) fg_hc_post_ffn_op
        ggml_tensor * ffn_ref = ggml_add(ctx, moe, ggml_mul(ctx, shexp, sgate));
        ggml_tensor * p3[3] = {res, ffn_ref, inj};
        ggml_tensor * ref_post = ggml_custom_4d(ctx, GGML_TYPE_F32, E, HC, nt, 1, p3, 3, fg_hc_post_op, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * p5[5] = {res, moe, shexp, sgate, inj};
        ggml_tensor * got_post_ffn = ggml_custom_4d(ctx, GGML_TYPE_F32, E, HC, nt, 1, p5, 5, fg_hc_post_ffn_op, GGML_N_TASKS_MAX, nullptr);

        // 2) fg_hc_post_norm_inject_op
        ggml_tensor * ni_ref_a[3] = {ref_post, wn, wi_rp};
        ggml_tensor * ref_ni = ggml_custom_4d(ctx, GGML_TYPE_F32, (hc_dim + HC) * nt, 1, 1, 1,
                                              ni_ref_a, 3, fg_hc_norm_inject_op, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * pni_a[5] = {res, ffn_ref, inj, wn, wi_rp};
        ggml_tensor * got_pni = ggml_custom_4d(ctx, GGML_TYPE_F32, (2 * hc_dim + HC) * nt, 1, 1, 1,
                                               pni_a, 5, fg_hc_post_norm_inject_op, GGML_N_TASKS_MAX, nullptr);

        // 3) fg_hc_post_ffn_norm_inject_op
        ggml_tensor * pfni_a[7] = {res, moe, shexp, sgate, inj, wn, wi_rp};
        ggml_tensor * got_pfni = ggml_custom_4d(ctx, GGML_TYPE_F32, (2 * hc_dim + HC) * nt, 1, 1, 1,
                                                pfni_a, 7, fg_hc_post_ffn_norm_inject_op, GGML_N_TASKS_MAX, nullptr);

        // 4) fg_ssm_conv_silu_l2_op
        const int64_t HD = 128, KH = 4, VH = 8;
        const int64_t CCH = (2 * KH + VH) * HD; // 2048
        ggml_tensor * qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, CCH, nt);
        ggml_tensor * cst_ref = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * CCH, 1);
        ggml_tensor * cst_got = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * CCH, 1);
        ggml_tensor * ckern = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, CCH);
        fill_rand(qkv, 1.0f);
        fill_rand(cst_ref, 0.8f);
        std::memcpy(cst_got->data, cst_ref->data, ggml_nbytes(cst_ref));
        fill_rand(ckern, 0.3f);
        ggml_tensor * cr_a[3] = {qkv, cst_ref, ckern};
        ggml_tensor * conv_ref = ggml_custom_4d(ctx, GGML_TYPE_F32, CCH, nt, 1, 1, cr_a, 3, fg_ssm_conv_silu_op, GGML_N_TASKS_MAX, nullptr);
        const size_t nb1_c = (size_t) CCH * sizeof(float);
        ggml_tensor * q_r = ggml_view_4d(ctx, conv_ref, HD, KH, nt, 1, HD * sizeof(float), nb1_c, nb1_c * nt, 0);
        ggml_tensor * k_r = ggml_view_4d(ctx, conv_ref, HD, KH, nt, 1, HD * sizeof(float), nb1_c, nb1_c * nt, HD * KH * sizeof(float));
        ggml_tensor * q_a[1] = {q_r}, * k_a[1] = {k_r};
        ggml_tensor * q_l2 = ggml_custom_4d(ctx, GGML_TYPE_F32, HD, KH, nt, 1, q_a, 1, fg_l2_norm_op, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * k_l2 = ggml_custom_4d(ctx, GGML_TYPE_F32, HD, KH, nt, 1, k_a, 1, fg_l2_norm_op, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * cg_a[3] = {qkv, cst_got, ckern};
        ggml_tensor * conv_got = ggml_custom_4d(ctx, GGML_TYPE_F32, CCH, nt, 1, 1, cg_a, 3, fg_ssm_conv_silu_l2_op, GGML_N_TASKS_MAX, nullptr);
        ((int32_t *) conv_got->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1] = (int32_t) (2 * HD * KH);
        ((int32_t *) conv_got->op_params)[GGML_MAX_OP_PARAMS / sizeof(int32_t) - 2] = (int32_t) HD;

        // 5) fg_ssm_beta_alpha_op (Q8_0 repacked + F32)
        const int64_t HV = 32;
        ggml_tensor * xb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, nt);
        ggml_tensor * dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HV);
        ggml_tensor * sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HV);
        ggml_tensor * wb_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, HV);
        ggml_tensor * wa_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, HV);
        fill_rand(xb, 1.2f);
        fill_rand(dt, 0.3f, -0.5f);
        fill_rand(sa, 0.3f, -0.5f);
        fill_rand(wb_f32, 0.08f);
        fill_rand(wa_f32, 0.08f);

        const size_t q8_eb = ggml_row_size(GGML_TYPE_Q8_0, E);
        ggml_tensor * wb_q8 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, E, HV);
        ggml_tensor * wa_q8 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, E, HV);
        ggml_tensor * wb_q8rp = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, E, HV);
        ggml_tensor * wa_q8rp = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, E, HV);
        for (int64_t r = 0; r < HV; ++r) {
            g_repack_ops.quant_row_q80((const float *) wb_f32->data + r * E, (uint8_t *) wb_q8->data + r * q8_eb, E);
            g_repack_ops.quant_row_q80((const float *) wa_f32->data + r * E, (uint8_t *) wa_q8->data + r * q8_eb, E);
        }
        g_repack_ops.repack_q80(wb_q8->data, wb_q8rp->data, HV, E);
        g_repack_ops.repack_q80(wa_q8->data, wa_q8rp->data, HV, E);
        wb_q8rp->extra = (void *) &g_repack_tag;
        wa_q8rp->extra = (void *) &g_repack_tag;

        ggml_tensor * rb_mm = ggml_mul_mat(ctx, wb_f32, xb);
        ggml_tensor * ra_mm = ggml_mul_mat(ctx, wa_f32, xb);
        ggml_tensor * s1[1] = {rb_mm};
        ggml_tensor * ref_beta_f32 = ggml_custom_4d(ctx, GGML_TYPE_F32, HV, nt, 1, 1, s1, 1, fg_sigmoid_op, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * g3[3] = {ra_mm, dt, sa};
        ggml_tensor * ref_gate_f32 = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, HV, nt, 1, g3, 3, fg_gdn_alpha_gate_op, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * ba_f32_a[5] = {wb_f32, wa_f32, xb, dt, sa};
        ggml_tensor * got_ba_f32 = ggml_custom_4d(ctx, GGML_TYPE_F32, 2 * HV * nt, 1, 1, 1, ba_f32_a, 5, fg_ssm_beta_alpha_op, GGML_N_TASKS_MAX, nullptr);

        ggml_tensor * rbm_q8[2] = {wb_q8rp, xb};
        ggml_tensor * ram_q8[2] = {wa_q8rp, xb};
        ggml_tensor * rb_q8mm = ggml_custom_4d(ctx, GGML_TYPE_F32, HV, nt, 1, 1, rbm_q8, 2, repack_mm_op, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * ra_q8mm = ggml_custom_4d(ctx, GGML_TYPE_F32, HV, nt, 1, 1, ram_q8, 2, repack_mm_op, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * sq1[1] = {rb_q8mm};
        ggml_tensor * ref_beta_q8 = ggml_custom_4d(ctx, GGML_TYPE_F32, HV, nt, 1, 1, sq1, 1, fg_sigmoid_op, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * gq3[3] = {ra_q8mm, dt, sa};
        ggml_tensor * ref_gate_q8 = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, HV, nt, 1, gq3, 3, fg_gdn_alpha_gate_op, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * ba_q8rp_a[5] = {wb_q8rp, wa_q8rp, xb, dt, sa};
        ggml_tensor * got_ba_q8rp = ggml_custom_4d(ctx, GGML_TYPE_F32, 2 * HV * nt, 1, 1, 1, ba_q8rp_a, 5, fg_ssm_beta_alpha_op, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * ba_q8pl_a[5] = {wb_q8, wa_q8, xb, dt, sa};
        ggml_tensor * got_ba_q8pl = ggml_custom_4d(ctx, GGML_TYPE_F32, 2 * HV * nt, 1, 1, 1, ba_q8pl_a, 5, fg_ssm_beta_alpha_op, GGML_N_TASKS_MAX, nullptr);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (ggml_tensor * t : {ref_post, got_post_ffn, ref_ni, got_pni, got_pfni,
                                conv_ref, q_l2, k_l2, conv_got,
                                ref_beta_f32, ref_gate_f32, got_ba_f32,
                                ref_beta_q8, ref_gate_q8, got_ba_q8rp, got_ba_q8pl}) {
            ggml_build_forward_expand(gf, t);
        }
        ggml_graph_compute_with_ctx(ctx, gf, nth);

        auto mdiff = [](const float * a, const float * b, int64_t n) -> double {
            double m = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                const double d = std::fabs((double) a[i] - (double) b[i]);
                if (d > m) m = d;
            }
            return m;
        };
        const double d_pffn = mdiff((const float *) ref_post->data, (const float *) got_post_ffn->data, hc_dim * nt);
        const double d_pni_r = mdiff((const float *) ref_post->data, (const float *) got_pni->data, hc_dim * nt);
        const double d_pni_x = mdiff((const float *) ref_ni->data, (const float *) got_pni->data + hc_dim * nt, (hc_dim + HC) * nt);
        const double d_pfni_r = mdiff((const float *) ref_post->data, (const float *) got_pfni->data, hc_dim * nt);
        const double d_pfni_x = mdiff((const float *) ref_ni->data, (const float *) got_pfni->data + hc_dim * nt, (hc_dim + HC) * nt);
        double d_conv = 0.0;
        for (int64_t t = 0; t < nt; ++t) {
            const float * cr = (const float *) conv_ref->data + t * CCH;
            const float * cg = (const float *) conv_got->data + t * CCH;
            const float * qr = (const float *) q_l2->data + t * HD * KH;
            const float * kr = (const float *) k_l2->data + t * HD * KH;
            d_conv = std::max(d_conv, mdiff(qr, cg, HD * KH));
            d_conv = std::max(d_conv, mdiff(kr, cg + HD * KH, HD * KH));
            d_conv = std::max(d_conv, mdiff(cr + 2 * HD * KH, cg + 2 * HD * KH, HD * VH));
        }
        const double d_cst = mdiff((const float *) cst_ref->data, (const float *) cst_got->data, 3 * CCH);
        const double d_ba_f32 = std::max(
            mdiff((const float *) ref_beta_f32->data, (const float *) got_ba_f32->data, HV * nt),
            mdiff((const float *) ref_gate_f32->data, (const float *) got_ba_f32->data + HV * nt, HV * nt));
        const double d_ba_q8rp = std::max(
            mdiff((const float *) ref_beta_q8->data, (const float *) got_ba_q8rp->data, HV * nt),
            mdiff((const float *) ref_gate_q8->data, (const float *) got_ba_q8rp->data + HV * nt, HV * nt));
        const double d_ba_q8pl = std::max(
            mdiff((const float *) ref_beta_q8->data, (const float *) got_ba_q8pl->data, HV * nt),
            mdiff((const float *) ref_gate_q8->data, (const float *) got_ba_q8pl->data + HV * nt, HV * nt));

        if (d_pffn > 1e-5 || d_pni_r > 1e-5 || d_pni_x > 1e-5 || d_pfni_r > 1e-5 || d_pfni_x > 1e-5 ||
            d_conv > 1e-5 || d_cst > 0.0 || d_ba_f32 > 1e-5 || d_ba_q8rp > 1e-5 || d_ba_q8pl > 1e-5) {
            std::fprintf(stderr,
                         "fg_selftest_wave3a_megafusions FAIL nth=%d pffn=%.3e pni=(%.3e,%.3e) pfni=(%.3e,%.3e) conv=(%.3e,%.3e) ba=(%.3e,%.3e,%.3e)\n",
                         nth, d_pffn, d_pni_r, d_pni_x, d_pfni_r, d_pfni_x, d_conv, d_cst, d_ba_f32, d_ba_q8rp, d_ba_q8pl);
            ok = false;
        }
        ggml_free(ctx);
    }
    return ok ? 0 : 1;
#endif
}

int fg_ctx_set_dflash_taps_mode(fg_ctx * c, const int32_t * layers, int n_layers, int mode) {
    if (!c) return -1;
    if (n_layers <= 0 || !layers) {
        if (c->dflash_taps.active) {
            c->dflash_taps.active = false;
            c->dflash_taps.tap_mode = 0;
            c->dflash_taps.n_taps = 0;
            c->dflash_taps.last_n_tokens = 0;
            c->dflash_taps.buf.clear();
            c->dflash_taps.buf.shrink_to_fit();
            for (auto & d : c->dcs) d.reset();
            c->verify_galloc_owner = nullptr;
        }
        return 0;
    }
    if (n_layers > fg_ctx::DflashTaps::MAX_TAPS) return -2;
    for (int i = 0; i < n_layers; ++i) {
        if (layers[i] < 0 || layers[i] >= (int) c->m->shape.layers) return -3;
        c->dflash_taps.tap_layers[i] = layers[i];
    }
    c->dflash_taps.tap_mode = (mode != 0) ? 1 : 0;
    c->dflash_taps.n_taps = n_layers;
    c->dflash_taps.embd = c->m->shape.embedding;
    c->dflash_taps.active = true;
    c->dflash_taps.last_n_tokens = 0;
    c->dflash_taps.last_skip = 0;
    // Reset cached graphs so tap_slot hooks are rebuilt into every slot.
    for (auto & d : c->dcs) d.reset();
    c->verify_galloc_owner = nullptr;
    return 0;
}

int fg_ctx_set_dflash_taps(fg_ctx * c, const int32_t * layers, int n_layers) {
    return fg_ctx_set_dflash_taps_mode(c, layers, n_layers, 0);
}

int fg_ctx_dflash_taps_n(const fg_ctx * c) {
    return (c && c->dflash_taps.active) ? (int) c->dflash_taps.last_n_tokens : 0;
}

int fg_ctx_dflash_taps_dim(const fg_ctx * c) {
    return (c && c->dflash_taps.active) ? (int) (c->dflash_taps.n_taps * c->dflash_taps.embd) : 0;
}

const float * fg_ctx_dflash_taps_ptr(const fg_ctx * c) {
    return (c && c->dflash_taps.active && !c->dflash_taps.buf.empty()) ? c->dflash_taps.buf.data() : nullptr;
}

void fg_ctx_set_verify_survival(fg_ctx * c, const float * surv, int n) {
    if (!c) return;
    if (!surv || n <= 0) {
        c->lane_drop_armed = 0;
        return;
    }
    const int k = std::min<int>(n, FG_GRAPH_SLOTS);
    for (int i = 0; i < k; ++i) c->lane_surv[i] = surv[i];
    for (int i = k; i < FG_GRAPH_SLOTS; ++i) c->lane_surv[i] = 0.0f;
    c->lane_drop_armed = 1;
}

int fg_ctx_active_lanes(const fg_ctx * c) {
    return c ? c->active_lanes.load(std::memory_order_relaxed) : 0;
}

int32_t * fg_ctx_active_lanes_ptr(fg_ctx * c) {
    static_assert(sizeof(std::atomic<int>) == sizeof(int32_t), "atomic<int> must be 32-bit");
    return c ? (int32_t *) &c->active_lanes : nullptr;
}

const float * fg_ctx_lane_surv_ptr(const fg_ctx * c) {
    return c ? c->lane_surv : nullptr;
}

const uint8_t * fg_ctx_lane_drop_enabled_ptr(const fg_ctx * c) {
    return c ? &c->lane_drop_enabled : nullptr;
}
} // extern "C"

// T2: MTP speculative decoding (verify / commit, the head graph, restricted draft output, self-test)
#include "flash_mtp.inc"
