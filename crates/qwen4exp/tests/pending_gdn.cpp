// Built by tools/tsunami4/replay_traffic.py.
#ifdef FG_PENDING_GRAPH
#include "flash_graph.cpp"

// No Rust QSA accelerator in the standalone graph. Use the normal CPU fallback.
extern "C" bool fg_qsa_exact_enabled() { return false; }

#include <sys/wait.h>
int main() {
#include "model.inc"
    // Fork the same provisional graph at every cut. Keep the parent
    // single-threaded and bound concurrent copy-on-write state.
    const int nth = 1;
    omp_set_num_threads(nth);
    fg_mtp_set_verify_cache(1);
    auto a = fg_ctx_new(m, N_CTX), b = fg_ctx_new(m, N_CTX);
    fg_options opts{};
    opts.rs_view = 1;
    opts.executor = 1;
    int32_t tok[17], par[17], path[17];
    for (int i = 0; i < 17; ++i) {
        tok[i] = i + 1;
        par[i] = i == 2 ? 0 : i - 1;
        path[i] = i ? i + 1 : 0;
    }
    std::vector<float> la(17 * N_VOCAB), lb(la.size()), ha(17 * HC_DIM), hb(ha.size());
    for (auto c : {a, b}) {
        fg_ctx_set_options(c, &opts);
        if (fg_decode(c, tok, 2, nth, la.data(), nullptr)) return 1;
    }
    auto verify = [&](int n, bool tree) {
        for (auto c : {a, b}) {
            setenv("OXE_GDN_DELTA_REPLAY", c == b ? "defer" : "1", 1);
            auto lg = c == b ? lb.data() : la.data(), h = c == b ? hb.data() : ha.data();
            const int rc = tree ? fg_verify_tree(c, tok, par, n, nth, lg, h) : fg_verify(c, tok, n, nth, lg, h);
            if (rc) {
                fprintf(stderr, "verify failed %d\n", rc);
                exit(2);
            }
        }
        if (memcmp(la.data(), lb.data(), n * N_VOCAB * 4) || memcmp(ha.data(), hb.data(), n * HC_DIM * 4)) exit(3);
        for (int i = 0; i < n * N_VOCAB; ++i)
            if (!std::isfinite(la[i])) exit(4);
    };
    verify(17, true);
    fprintf(stderr, "17-row verify matched, testing all cuts\n");
    auto cut = [&](int k) {
        for (auto c : {a, b}) {
            if (k == 0) {
                if (fg_commit(c, 0) != -2) return 5;
                c->toks.resize(c->pend.p0);
                c->pend.active = false;
            } else if (fg_commit_tree(c, path, k)) return 6;
            if (c->deferred.pending() != (c == b && k > 0)) return 7;
        }
        const bool tree = k % 2;
        verify(3, tree);
        for (auto c : {a, b}) {
            if (tree ? fg_commit_tree(c, path, 2) : fg_commit(c, 2)) return 8;
            if (k % 3 == 1 && fg_rewind(c, 1)) return 9;
        }
        std::vector<char> x(fg_ctx_recurrent_bytes(a)), y(x.size());
        fg_ctx_save_recurrent(a, x.data());
        fg_ctx_save_recurrent(b, y.data());
        if (x != y) return 10;
        if (fg_ctx_restore_recurrent(b, y.data(), b->toks.size())) return 11;
        verify(1, false);
        fprintf(stderr, "0 ULP: keep=%d, recurrent bytes=%zu, continuation hidden=%ld logits=%ld\n",
                k, x.size(), 4 * HC_DIM, 4 * N_VOCAB);
        return 0;
    };
    int active = 0, result = 0;
    for (int k = 0; k <= 16 || active; ) {
        if (k <= 16 && active < 3 && !result) {
            const pid_t child = fork();
            if (child == 0) _exit(cut(k));
            if (child < 0) result = 12;
            else { ++k; ++active; }
        } else if (active) {
            int status;
            if (wait(&status) < 0) return 13;
            --active;
            if (!WIFEXITED(status)) result = 14;
            else if (WEXITSTATUS(status)) result = WEXITSTATUS(status);
        } else break;
    }
    fg_ctx_free(a);
    fg_ctx_free(b);
    fg_model_free(m);
    return result;
}
extern "C" bool fg_qsa_shared_scores(const uint16_t *, size_t, const void * const *, bool, float * const *, size_t,
                                     FgQsaEnvelope *, size_t) {
    return false;
}
#else
// Exercise the production slabs, transactions and serializer without ggml.
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_max_threads() { return 1; }
static void omp_set_num_threads(int) {}
#endif
#ifdef __aarch64__
#include <arm_neon.h>
#include <sys/auxv.h>
#include <asm/hwcap.h>
#else
// Native CI adapter for the small subset of NEON in the production slab.
using float32x4_t = float __attribute__((vector_size(16)));
static float32x4_t vdupq_n_f32(float a) { return float32x4_t{a, a, a, a}; }
static float32x4_t vld1q_f32(const float * p) {
    float32x4_t a;
    std::memcpy(&a, p, 16);
    return a;
}
static void vst1q_f32(float * p, float32x4_t a) { std::memcpy(p, &a, 16); }
static void vst1q_lane_f32(float * p, float32x4_t a, int i) { *p = a[i]; }
static float vgetq_lane_f32(float32x4_t a, int i) { return a[i]; }
static float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { return a + b; }
static float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { return a * b; }
static float vaddvq_f32(float32x4_t a) { return (a[0] + a[1]) + (a[2] + a[3]); }
static float32x4_t vfmaq_f32(float32x4_t a, float32x4_t b, float32x4_t c) {
    for (int i = 0; i < 4; ++i)
        a[i] = std::fma(b[i], c[i], a[i]);
    return a;
}
#endif

constexpr int L = FULL ? 30 : 2, H = FULL ? 32 : 2, K = H / 2, D = 128, N_LAYER = 40;
#ifdef COUNT_READS
// Count only loads whose address lies inside one of the two dense banks.
// Keep instrumentation out of timed builds. Workers update private slots.
#ifndef _OPENMP
static int omp_get_thread_num() { return 0; }
#endif
static uintptr_t start[2];
static size_t counts[16];
static void count_read(const float * p, size_t bytes) {
    const auto addr = reinterpret_cast<uintptr_t>(p);
    if (addr - start[0] < L * H * D * D * sizeof(float) || addr - start[1] < L * H * D * D * sizeof(float))
        counts[omp_get_thread_num()] += bytes;
}
static float32x4_t counted_load(const float * p) {
    count_read(p, 16);
    return vld1q_f32(p);
}
#define vld1q_f32 counted_load
#endif
#define FG_PENDING_NATIVE
#include "kernels.inc"
constexpr int E = H * D * D;
using Floats = std::vector<float>;
static void equal(const Floats & a, const Floats & b) {
    assert(a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)));
}
static float sample(unsigned i) {
    i = (i ^ (i >> 16)) * 0x7feb352du;
    i = (i ^ (i >> 15)) * 0x846ca68bu;
    return (int(i >> 16) - 32768) * 0x1p-19f;
}

struct Tensor {
    float * data;
    size_t bytes;
};
static size_t ggml_nbytes(const Tensor * t) { return t->bytes; }
struct Model {
    struct {
        int value_heads = H;
    } shape;
} model;
struct fg_ctx {
#include "fields.inc"
    Model * m = &model;
    mutable GdnPending deferred;
    int gdn_bank = 0;
    Floats bank[2], hidden, conv, inputs;
    std::vector<int> toks;
    Tensor state[L], history[L], ple{}, *p_l = &ple;
    Tensor *s_l[N_LAYER]{}, *r_l[N_LAYER]{}, *ik_tail[N_LAYER]{};
    bool fresh = false, rs_dirty = false, kv_paged = false;
    struct {
        int (*truncate_to)(uint32_t, void *);
        void * userdata;
    } kv_pager{};
    float * gdn_bank_ptr(int il, int b) const { return const_cast<float *>(bank[b].data()) + (il - il / 4) * E; }

    explicit fg_ctx(bool enable) : bank{Floats(L * E), Floats(L * E)}, conv(L * 3 + 1), inputs(L * 28) {
        if (enable) assert(deferred.reserve(true));
        for (int i = 0; i < L * E; ++i)
            bank[0][i] = i % 751 ? sample(i) : -0.0f;
        ple = {&conv.back(), sizeof(float)};
        for (int l = 0; l < L; ++l) {
            int il = l + l / 3;
            pend.gdn_layers.push_back(il);
            state[l] = {gdn_bank_ptr(il, 0), E * sizeof(float)};
            history[l] = {conv.data() + l * 3, 3 * sizeof(float)};
            s_l[il] = &state[l];
            r_l[il] = &history[l];
            pend.conv.push_back({history[l].data, inputs.data() + l * 28, 3, 1});
            auto & pq = pend_qkv[il];
            pq.H_k = K;
            pq.H_v = H;
            pq.S_v = D;
            pq.k.resize(25 * K * D);
            pq.v.resize(25 * H * D);
            pq.g.resize(25 * H);
            pq.b.resize(25 * H);
        }
    }

    Floats save() {
        Floats bytes(fg_ctx_recurrent_bytes(this) / sizeof(float));
        fg_ctx_save_recurrent(this, bytes.data());
        return bytes;
    }
    void restore(const Floats & bytes, int pos) { assert(!fg_ctx_restore_recurrent(this, bytes.data(), pos)); }
    void verify(int seed, int n, bool tree, int limit = L * H);
    Floats logits() const;
    friend size_t fg_ctx_recurrent_bytes(const fg_ctx *);
    friend void fg_ctx_save_recurrent(const fg_ctx *, void *);
    friend int fg_ctx_restore_recurrent(fg_ctx *, const void *, uint32_t);
};
static void fg_compact_qsa_kv_path(fg_ctx *, uint32_t, const int32_t *, int) {}
static void fg_apply_pend_slot(fg_ctx *, int) { std::abort(); }
int fg_commit_tree(fg_ctx *, const int32_t *, int);
#include "transactions.inc"

void fg_ctx::verify(int seed, int n, bool tree, int limit) {
    if (n == 1) deferred.finish();
    pend.n = pend.active_n = n;
    pend.active = pend.two_bank = pend.rewind_ok = true;
    pend.p0 = toks.size();
    pend.tree_mode = tree;
    // Primary is 0 -> 1. The other chain is 0 -> 2 -> 3 ... -> 16.
    pend.tree_primary_leaf = tree ? 1 : n - 1;
    int32_t parent[25], slots[25];
    Floats query(n * D), key(n * D), val(n * D);
    for (int i = 0; i < n * D; ++i) {
        query[i] = sample(seed * 8192 + i);
        key[i] = sample(seed * 8192 + i + 2500);
        val[i] = sample(seed * 8192 + i + 5000);
    }
    for (int t = 0; t < n; ++t) {
        parent[t] = t == 2 ? 0 : t - 1;
        slots[t] = (t == 1 || t == n - 1) ? -1 : t;
        pend.tree_toks[t] = seed * 100 + t;
        toks.push_back(pend.tree_toks[t]);
    }
    hidden.resize(L * H * n * D);
    for (int l = 0; l < L; ++l) {
        int il = pend.gdn_layers[l];
        pend.layer_n[il] = pend_qkv[il].T = n;
        std::memcpy(&inputs[l * 28], &conv[l * 3], 3 * sizeof(float));
        for (int i = 0; i < n; ++i)
            inputs[l * 28 + 3 + i] = sample(seed * 1000 + l * 28 + i);
    }
#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < limit; ++idx) {
        const int l = idx / H, h = idx % H, il = pend.gdn_layers[l];
        auto & pq = pend_qkv[il];
        const float *q[25], *k[25], *v[25];
        float *out[25], g[25], beta[25];
        for (int t = 0; t < n; ++t) {
            q[t] = &query[t * D];
            k[t] = &key[((t + h % K + l) % n) * D];
            v[t] = &val[((t + h) % n) * D];
            g[t] = -std::abs(sample(seed * 10000 + idx * 17 + t));
            beta[t] = 0.5f + sample(idx * 17 + t);
            out[t] = &hidden[(idx * n + t) * D];
            if (h < K) std::memcpy(&pq.k[(t * K + h) * D], k[t], D * sizeof(float));
            pq.b[t * H + h] = GDN_DELTA_TAG;
        }
        GdnJournal journal{pq.v.data() + h * D, pq.g.data() + h, H};
        float * src = gdn_bank_ptr(il, gdn_bank) + h * D * D;
        float * dst = gdn_bank_ptr(il, gdn_bank ^ 1) + h * D * D;
        auto run = [&](const GdnPending::Path * path) {
            if (tree) fg_gdn_steps_x4_tree(dst, src, q, k, v, g, beta, out, parent, slots, 1, n, D, journal, path);
            else fg_gdn_steps_x4_linear(dst, src, q, k, v, g, beta, out, n, D, journal, path);
        };
        if (deferred.pending()) {
            auto path = deferred.head(il, h);
            run(&path);
            *path.done = true;
        } else run(nullptr);
    }
    deferred.finish();
    if (limit != L * H) {
        toks.resize(pend.p0);
        pend.active = false;
    }
}

// A fixed dense readout of every head at the final layer. These are
// fixture logits, not a claim about a particular checkpoint or tokenizer.
Floats fg_ctx::logits() const {
    Floats result(pend.n * 32);
    for (int t = 0; t < pend.n; ++t)
        for (int j = 0; j < 32; ++j)
            for (int i = 0; i < H * D; ++i) {
                float x = hidden[(((L - 1) * H + i / D) * pend.n + t) * D + i % D];
                result[t * 32 + j] = std::fma(sample(j * H * D + i), x, result[t * 32 + j]);
            }
    return result;
}

static void check_round(fg_ctx & a, fg_ctx & b, int seed, int n, bool tree, int keep) {
    a.verify(seed, n, tree);
    b.verify(seed, n, tree);
    equal(a.hidden, b.hidden);
    equal(a.logits(), b.logits());
    assert(a.gdn_bank == b.gdn_bank);
    equal(a.bank[0], b.bank[0]);
    equal(a.bank[1], b.bank[1]);
    if (!keep) {
        // Zero acceptance discards speculative output. fg_commit forbids 0.
        for (auto c : {&a, &b}) {
            assert(fg_commit(c, 0) == -2);
            c->toks.resize(c->pend.p0);
            c->pend.active = false;
        }
        return;
    }
    int32_t path[25]{};
    for (int i = 1; i < keep; ++i)
        path[i] = i + 1;
    for (auto c : {&a, &b}) {
        int rc = tree ? fg_commit_tree(c, path, keep) : fg_commit(c, keep);
        assert(!rc);
    }
    assert(b.deferred.pending() == (tree || keep < n));
    equal(a.conv, b.conv);
    assert(a.toks == b.toks);
}

static void parity() {
    fg_ctx a(false), b(true);
    int seed = 1;
    for (bool tree : {false, true}) {
        for (int keep = 0; keep <= 24; ++keep) {
            check_round(a, b, seed++, tree ? 25 : 24, tree, keep);
            check_round(a, b, seed++, 3, !tree, 2);
            equal(a.save(), b.save());
            check_round(a, b, seed++, tree ? 25 : 24, tree, keep);
            if (keep > 1) {
                assert(!fg_rewind(&a, keep - 1) && !fg_rewind(&b, keep - 1));
                equal(a.conv, b.conv);
            }
            auto snap = b.save();
            equal(a.save(), snap);
            const int pos = a.toks.size();
            check_round(a, b, seed++, 4, false, 3);
            a.restore(snap, pos);
            b.restore(snap, pos);
            check_round(a, b, seed++, 4, true, 2);
            a.verify(seed, 4, false, H + 1);
            b.verify(seed++, 4, false, H + 1);
            equal(a.save(), b.save());
        }
    }
    for (int i = 0; i < 1000; ++i)
        check_round(a, b, seed++, 4, i % 2, 1 + i % 3);
    check_round(a, b, seed++, 1, false, 1);
    equal(a.save(), b.save());
    std::puts("0 ULP: depths 0..24 linear/tree, both banks, hidden, fixture logits, conv, rewind, restore, "
              "cancellation, 1000 partial commits");
}

static void full(int pairs) {
    fg_ctx a(false), b(true);
    if (!pairs) {
        check_round(a, b, 1, 5, false, 4);
        check_round(a, b, 2, 5, true, 4);
        check_round(a, b, 3, 2, false, 2);
        equal(a.save(), b.save());
#ifdef FULL_SWEEP
        // Also exercise all 960 heads at every depth on the native host.
        for (int m = 0; m <= 16; ++m) {
            check_round(a, b, 10 + m, 16, false, m);
            check_round(a, b, 30 + m, 17, true, m);
            check_round(a, b, 50 + m, 3, false, 2);
            if (m % 2) assert(!fg_rewind(&a, 1) && !fg_rewind(&b, 1));
            auto snap = b.save();
            equal(a.save(), snap);
            a.restore(snap, a.toks.size());
            b.restore(snap, b.toks.size());
        }
        std::puts("30 layers x 32 heads, every depth 0..16: 0 ULP");
#endif
    } else {
        // Each sample begins from an identical committed state. Time the
        // correction and next verify together, including journal capture.
        double ms[2]{};
        for (int r = 0; r <= pairs; ++r) {
            for (int j = 0; j < 2; ++j) {
                int mode = (j + r) % 2;
                auto & c = mode ? b : a;
                c.verify(2 * r + 1, 8, false);
                auto start = std::chrono::steady_clock::now();
                assert(!fg_commit(&c, 4));
                assert(c.deferred.pending() == bool(mode));
                c.verify(2 * r + 2, 8, true);
                auto end = std::chrono::steady_clock::now();
                if (r) ms[mode] += std::chrono::duration<double, std::milli>(end - start).count();
                int32_t path[] = {0, 1};
                assert(!fg_commit_tree(&c, path, 2) && !c.deferred.pending());
            }
            equal(a.hidden, b.hidden);
            equal(a.bank[0], b.bank[0]);
            equal(a.bank[1], b.bank[1]);
        }
        std::printf("%d pairs, mean ms eager %.3f deferred %.3f\n", pairs, ms[0] / pairs, ms[1] / pairs);
    }
    constexpr size_t bytes = L * E * sizeof(float);
#ifdef COUNT_READS
    for (auto c : {&a, &b}) {
        c->verify(4, 5, false);
        for (int i = 0; i < 2; ++i)
            start[i] = reinterpret_cast<uintptr_t>(c->bank[i].data());
        for (auto & count : counts)
            count = 0;
        assert(!fg_commit(c, 4));
        c->verify(5, 2, true);
        size_t total = 0;
        for (auto count : counts)
            total += count;
        assert(total == (c == &a ? 2 * bytes : bytes));
        std::printf("Counted %s bank loads: %zu B\n", c == &a ? "eager" : "deferred", total);
    }
    equal(a.hidden, b.hidden);
    equal(a.bank[0], b.bank[0]);
    equal(a.bank[1], b.bank[1]);
#endif
    std::printf("%dx%d heads, logical dense reads per eligible pair: eager %zu B, deferred %zu B, saved %zu B.\n", L, H,
                2 * bytes, bytes, bytes);
}

int main(int argc, char ** argv) {
    assert(argc == 3);
    using Production = PendingGdn<>;
    assert(Production::eligible(nullptr, 30, 32, true));
    assert(Production::eligible("auto", 30, 32, true));
    assert(Production::eligible("defer", 30, 32, true));
    assert(!Production::eligible("1", 30, 32, true));
    assert(!Production::eligible("off", 30, 32, true));
    assert(!Production::eligible(nullptr, 30, 32, false));
    assert(!Production::eligible(nullptr, 29, 32, true));
    assert(!Production::eligible(nullptr, 30, 16, true));
#ifdef __aarch64__
    assert(getauxval(AT_HWCAP) & HWCAP_ASIMDDP);
    assert(getauxval(AT_HWCAP2) & HWCAP2_I8MM);
#endif
    omp_set_num_threads(FULL ? std::atoi(argv[2]) : 1);
    if (FULL) full(std::atoi(argv[1]));
    else parity();
    return 0;
}
#endif
