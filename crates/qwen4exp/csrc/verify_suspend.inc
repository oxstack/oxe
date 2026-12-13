// B2, linear strict verify only. Embed exactly once per context. The caller
// serializes operations, joins the executor before each transition and aborts
// before checkpoint, fork, mode switch, rewind or ordinary fallback.
//
// Graph adapter contract (nonthrowing):
//   open drains PendingGdn, disables defer, reserves private provisional KV,
//   and saves the sampler/position frontier. Failure leaves no transaction.
//   dry_routes supplies the eight actual expert IDs for one lane without
//   advancing recurrence. Neither it nor resident may pin or prefetch.
//   residual(i) points into contiguous FP32 [width,2048] input scratch.
//   layer(l, first, end) consumes original lane numbers and appends to the
//   existing per-layer verify journal, conv history, KV and hidden taps.
//   A resumed upper layer starts with its lead cursor and causal mask.
//   head_and_walk runs the original strict target walk into private scratch,
//   returning the committable prefix length. Set match only on a verified
//   edge to input[end] with no stop or budget limit. No speculative sampler draw
//   may be consumed again on resume. publish(k) commits only the first k
//   steps, including their sampler cursor. discard restores the open frontier.
//   Both operations join outstanding work and discard all unused scratch.
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

template <class Graph> class VerifySuspend {
    static constexpr int Layers = 40, Width = 16, Dim = 2048;
    enum class Phase { idle, split, lead, ready };
    Graph & graph;
    Phase phase = Phase::idle;
    uint64_t generation = 0;
    std::unique_ptr<float[]> saved;
    int n = 0, cut = 0, depth = 0, verified = 0;

    bool owns(uint64_t id) const { return phase != Phase::idle && generation == id; }

    // Probe only until the first miss. A shared cold expert demanded by
    // the lead cannot be avoided by parking its later occurrences.
    int first_cold(int layer) {
        uint64_t seen[4] = {};
        for (int i = 0; i < n; ++i) {
            int ids[8];
            if (!graph.dry_routes(layer, i, ids)) return -1;
            for (int e : ids) {
                if (e < 0 || e >= 256) return -1;
                auto & word = seen[e / 64];
                const uint64_t bit = uint64_t(1) << (e % 64);
                if (!(word & bit) && !graph.resident(layer, e)) return i;
                word |= bit;
            }
        }
        return n;
    }

    bool layers(int first, int end) {
        for (int l = depth; l < Layers; ++l)
            if (!graph.layer(l, first, end)) return false;
        return true;
    }

    bool walk(int first, int end) {
        bool match = false;
        verified = graph.head_and_walk(first, end, match);
        if (verified < first || verified > end) return false;
        phase = match && verified == end && end < n ? Phase::lead : Phase::ready;
        return true;
    }

    void reset() {
        graph.discard();
        phase = Phase::idle;
    }

  public:
    explicit VerifySuspend(Graph & g) : graph(g) {}
    VerifySuspend(const VerifySuspend &) = delete;
    VerifySuspend & operator=(const VerifySuspend &) = delete;
    ~VerifySuspend() {
        if (phase != Phase::idle) reset();
    }

    // Zero means fall back. Production pilot would use (16,8) only after
    // validating both kernel widths. Other splits are for differential tests.
    uint64_t begin(int width, int split) {
        if (phase != Phase::idle || width < 2 || width > Width || split < 1 || split >= width ||
            generation == UINT64_MAX)
            return 0;
        if (!saved) saved.reset(new (std::nothrow) float[(Width - 1) * Dim]);
        if (!saved || !graph.open(width, split)) return 0;
        ++generation;
        n = width;
        cut = split;
        phase = Phase::split;
        for (depth = 0; depth < Layers; ++depth) {
            const int cold = first_cold(depth);
            if (cold < 0 || cold > n) {
                reset();
                return 0;
            }
            if (cold >= cut && cold < n) {
                std::memcpy(saved.get(), graph.residual(cut), (n - cut) * Dim * sizeof(float));
                return generation;
            }
            if (!graph.layer(depth, 0, n)) {
                reset();
                return 0;
            }
        }
        cut = n; // No suffix-only miss. One ordinary full-width head.
        return generation;
    }

    bool finish_lead(uint64_t id) {
        if (!owns(id) || phase != Phase::split) return false;
        if (layers(0, cut) && walk(0, cut)) return true;
        reset();
        return false;
    }

    bool needs_resume(uint64_t id) const { return owns(id) && phase == Phase::lead; }

    bool resume(uint64_t id) {
        if (!needs_resume(id)) return false;
        std::memcpy(graph.residual(cut), saved.get(), (n - cut) * Dim * sizeof(float));
        if (layers(cut, n) && walk(cut, n)) return true;
        reset();
        return false;
    }

    int available(uint64_t id) const { return owns(id) && phase == Phase::ready ? verified : -1; }

    bool commit(uint64_t id, int k) {
        if (k < 0 || k > available(id)) return false;
        if (k == 0)
            reset();
        else {
            if (!graph.publish(k)) {
                reset();
                return false;
            }
            phase = Phase::idle;
        }
        return true;
    }

    bool abort(uint64_t id) {
        if (!owns(id)) return false;
        reset();
        return true;
    }
};
