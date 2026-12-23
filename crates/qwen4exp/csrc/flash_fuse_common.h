// S-c fused decode phases: shared helpers (included by flash_graph.cpp before the flash_fuse_*.inc files).
// A fused phase is ONE ggml custom node (ggml_custom_4d, GGML_N_TASKS_MAX): ggml calls it on every graph thread with
// (ith, nth); the phase splits each step over all threads and synchronises dependent steps with FuseBarrier.
// Numerics rules (results/m3/sc-ggml-numerics.md): matvec rows = production from_float + vec_dot per (row, column);
// elementwise = the op's per-element formula (libm expf / log1pf where ggml uses libm, ggml's exported vec helpers
// for silu / swiglu with chunk bounds on multiples of 4); reductions (rms_norm, soft_max, l2_norm, sum_rows) one
// thread per row in ggml's order. Every phase must be bitwise equal to the ggml subgraph it replaces (model-free test).
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#if defined(__linux__)
#include <sched.h>
#endif

extern "C" void ggml_vec_silu_f32(const int n, float * y, const float * x);
extern "C" void ggml_vec_swiglu_f32(const int n, float * y, const float * x, const float * g);

// spin barrier for the threads of one custom-op call (all nth threads call the op; generation counter)
// FD-1 tracing (fg_ctx_set_trace): total spin time inside fused-phase barriers, summed over threads, in ns
inline std::atomic<bool> & fuse_trace_on() { static std::atomic<bool> v{false}; return v; }
inline std::atomic<uint64_t> & fuse_spin_ns() { static std::atomic<uint64_t> v{0}; return v; }
inline std::atomic<uint64_t> & fuse_waits() { static std::atomic<uint64_t> v{0}; return v; }

#if defined(__linux__) && defined(__aarch64__)
// The executor establishes the same policy on every worker for one pool job.
// No CPU sampling in wait(): migration must never change a group's quorum.
static thread_local bool fuse_three_way = false;
extern "C" int fg_set_fuse_three_way(int enabled) {
    const bool previous = fuse_three_way;
    fuse_three_way = enabled != 0;
    return previous;
}
#endif

struct FuseBarrier {
    // 2-level hierarchical spin barrier tuned for 12-core Snapdragon X Elite (3 x 4-core Oryon clusters):
    //   - nth <= 4: single flat atomic counter.
    //   - nth >  4: groups of up to 4 reduce on a dedicated 64 B cache-line slot,
    //               only cluster leaders arrive at the global counter, then one release store wakes all.
    static constexpr int CLUSTER_SZ = 4;
    static constexpr int MAX_CLUSTERS = 8; // up to 32 threads hierarchically; falls back to flat above

    struct alignas(64) ClusterSlot {
        std::atomic<int> arrived{0};
    };

    ClusterSlot clusters[MAX_CLUSTERS];
    // count and gen on separate 128-byte lines (aliasing sweep: arrivals' RMW on count must not bounce the line the
    // waiters spin on)
    alignas(128) std::atomic<int> count{0};
    alignas(128) std::atomic<uint32_t> gen{0};
    alignas(128) std::atomic<int64_t> work_next{0}; // dynamic work-stealing counter (reset after barrier)
    const void * packed_router = nullptr; // borrowed from the model for T=1
    int64_t param = 0; // optional per-node geometry parameter (e.g. active experts for P5 router)
    const bool * tree_active = nullptr;           // non-null on P3 GDN verify nodes; true iff tree verify is running
    const int32_t (*tree_conv_tap)[4] = nullptr;  // [t][0..3] indices into [st0, st1, st2, qkv_0..qkv_{nt-1}]
    const std::atomic<int> * active_lanes = nullptr; // non-null on verify nodes: mid-verify lane dropping cap
    void * tap_ctx = nullptr;                     // non-null on tapped post-FFN hc_combine nodes (fg_ctx *)
    int tap_slot = -1;                            // 0..n_taps-1 into fg_ctx::dflash_taps
    int64_t tap_tok_off = 0;                      // token offset within ubatch for microbatch tapping

    int layer_idx = -1;                           // transformer layer index (for layer-adaptive MoE pruning)

    static inline void spin_pause(uint32_t & spins) {
#if defined(__aarch64__)
        __asm__ __volatile__("isb" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
        __asm__ __volatile__("pause");
#endif
        if ((++spins & 65535u) == 0u) {
#if defined(__linux__)
            sched_yield();
#else
            std::this_thread::yield();
#endif
        }
    }

    void wait(int ith, int nth) {
        if (nth <= 1) return;
        const bool tr = fuse_trace_on().load(std::memory_order_relaxed);
        const auto t0 = tr ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (nth <= CLUSTER_SZ || ith < 0 || ith >= nth || nth > CLUSTER_SZ * MAX_CLUSTERS) {
            wait_flat(nth);
        } else {
            wait_hier(ith, nth);
        }
        if (tr) {
            fuse_spin_ns().fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                                     std::memory_order_relaxed);
            fuse_waits().fetch_add(1, std::memory_order_relaxed);
        }
    }

    void wait(int nth) {
        wait(-1, nth);
    }

    void wait_flat(int nth) {
        const uint32_t g = gen.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            count.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
        } else {
            uint32_t spins = 0;
            while (gen.load(std::memory_order_acquire) == g) {
                spin_pause(spins);
            }
        }
    }

    void wait_hier(int ith, int nth) {
        const uint32_t g = gen.load(std::memory_order_acquire);
        int c = ith / CLUSTER_SZ;
        int c_size = std::min(CLUSTER_SZ, nth - c * CLUSTER_SZ);
        int n_clusters = (nth + CLUSTER_SZ - 1) / CLUSTER_SZ;
#if defined(__linux__) && defined(__aarch64__)
        if (nth >= 8 && nth <= 12 && fuse_three_way) {
            // The active prefix visits three distinct L2s in rotation. The
            // first nth % 3 groups each contain one extra worker.
            c = ith % 3;
            c_size = (nth + 2 - c) / 3;
            n_clusters = 3;
        }
#endif

        bool is_leader = (c_size == 1);
        if (!is_leader) {
            if (clusters[c].arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == c_size) {
                // Reset local cluster slot BEFORE arriving at the global counter: all other threads in
                // this cluster are still spinning on `gen == g`, so no thread can enter `g + 1` yet.
                clusters[c].arrived.store(0, std::memory_order_relaxed);
                is_leader = true;
            }
        }
        if (is_leader) {
            if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == n_clusters) {
                count.store(0, std::memory_order_relaxed);
                gen.fetch_add(1, std::memory_order_release);
                return;
            }
        }
        uint32_t spins = 0;
        while (gen.load(std::memory_order_acquire) == g) {
            spin_pause(spins);
        }
    }
};

// [lo, hi) of n items for thread ith of nth, bounds rounded to multiples of `align` (the last thread takes the tail)
static inline void fuse_split(int64_t n, int ith, int nth, int64_t align, int64_t & lo, int64_t & hi) {
    const int64_t units = (n + align - 1) / align;
    const int64_t u0 = units * ith / nth, u1 = units * (ith + 1) / nth;
    lo = std::min(n, u0 * align);
    hi = std::min(n, u1 * align);
}
