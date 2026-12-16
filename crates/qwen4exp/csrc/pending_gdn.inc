// One owner per context. On successful defer, flip gdn_bank and commit
// convolution history and tokens as usual.
// The previous bank stays intact for rewind until the next verify starts.
// At that point each worker owns a disjoint head. It reads the previous
// bank, publishes the committed rows to the current bank, and reuses the
// previous bank for primary output. No cancellation points inside a head.
// After joining workers, finish() also drains heads skipped on cancellation.
// Call finish before raw access, fork, checkpoint, restore, mode changes,
// rewind or any decode other than the next compatible multi-row verify.
#include <cstring>
#include <memory>
#include <new>

template<int Layers = 30, int Heads = 32, int Keys = 16>
class PendingGdn {
    static constexpr int D = 128, Max = FG_GRAPH_SLOTS;
    static_assert(Layers > 0 && Layers <= 30 && Heads > 0 && Heads <= 32 &&
                  Keys > 0 && Keys <= 16 && Heads % Keys == 0);
    struct Step {
        float k[Keys][D], delta[Heads][D], decay[Heads];
    };
    // Capacity is fixed at context creation. Only accepted columns are touched.
    int capacity = 0;
    std::unique_ptr<Step[]> arena;
    Step * layer(int l) { return arena.get() + l * capacity; }
    struct Bank {
        float * base;
        float * committed;
        bool done[Heads];
    } banks[Layers] = {};
    int depth = 0;

public:
    // The smaller view is built once per head, outside the row loop.
    struct Path {
        const float * k[Max], * delta[Max];
        float decay[Max];

        const float * base;
        float * committed;
        int m;
        bool * done;

        Path(const Step * steps, int h, int depth, Bank & b)
            : base(b.base + h * D * D), committed(b.committed + h * D * D),
              m(depth), done(&b.done[h]) {
            for (int t = 0; t < m; ++t) {
                k[t] = steps[t].k[h % Keys];
                delta[t] = steps[t].delta[h];
                decay[t] = steps[t].decay[h];
            }
        }

        void seed(float (*slab)[128], int row) const {
#if defined(__ARM_NEON) || defined(FG_PENDING_NATIVE)
#ifdef FG_WAVE3
            if (m > 0 && fg_wave3_enabled()) {
                fg_w3_replay(committed + row * D, base + row * D, k, delta, decay, m, row, slab[0]);
                return;
            }
#endif
            for (int col = 0; col < D; col += 16) {
                float32x4_t x[4][4];
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        x[i][j] = vld1q_f32(base + (row + i) * D + col + 4 * j);
                for (int t = 0; t < m; ++t) {
                    const auto g = vdupq_n_f32(decay[t]);
                    for (int j = 0; j < 4; ++j) {
                        const auto key = vld1q_f32(k[t] + col + 4 * j);
                        for (int i = 0; i < 4; ++i) {
                            // Keep the separately rounded decay multiply.
                            x[i][j] = vfmaq_f32(vmulq_f32(x[i][j], g), key,
                                                vdupq_n_f32(delta[t][row + i]));
                        }
                    }
                }
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        const int off = i * D + col + 4 * j;
                        vst1q_f32(committed + row * D + off, x[i][j]);
                        vst1q_f32(slab[i] + col + 4 * j, x[i][j]);
                    }
                }
            }
#endif
        }
    };

    static bool eligible(const char * mode, int64_t layers, int64_t heads, bool replay) {
        return replay && layers == Layers && heads == Heads &&
               (!mode || std::strcmp(mode, "auto") == 0 || std::strcmp(mode, "defer") == 0);
    }

    // Allocate once with the second bank. On allocation failure retain eager replay.
    bool reserve(bool wide = false) {
        if (!arena) {
            capacity = wide ? Max : 16;
            arena.reset(new (std::nothrow) Step[Layers * capacity]);
        }
        return bool(arena);
    }
    bool pending() const { return depth != 0; }

    // Layer ordinals follow pend.gdn_layers. Reject mixed drop/format rounds
    // as a unit so the existing free primary-bank swaps are preserved.
    template<class Context>
    bool defer(Context & c, const int32_t * path, int m) {
        const auto & p = c.pend;
        if (!arena || pending() || !p.two_bank || m <= 0 || m > capacity ||
            p.gdn_layers.size() != Layers || (path && path[0] != 0)) return false;
        for (int r = 1; path && r < m; ++r)
            if (path[r] <= path[r - 1]) return false;
        const int last = path ? path[m - 1] : m - 1;
        if (path && last == p.tree_primary_leaf) return false;
        for (int l = 0; l < Layers; ++l) {
            const int il = p.gdn_layers[l];
            if (il != l + l / 3) return false;
            const auto & q = c.pend_qkv[il];
            if (q.T <= last || q.T > FG_GRAPH_SLOTS || q.T != p.layer_n[il] ||
                (!path && q.T == m) || q.H_k != Keys || q.H_v != Heads || q.S_v != D ||
                q.k.size() < size_t(q.T) * Keys * D || q.v.size() < size_t(q.T) * Heads * D ||
                q.b.size() < size_t(q.T) * Heads || q.g.size() < size_t(q.T) * Heads)
                return false;
            for (int r = 0; r < m; ++r)
                if (q.b[(path ? path[r] : r) * Heads] != GDN_DELTA_TAG) return false;
            auto & b = banks[l];
            b = {c.gdn_bank_ptr(il, c.gdn_bank), c.gdn_bank_ptr(il, c.gdn_bank ^ 1), {}};
            if (!b.base || !b.committed || b.base == b.committed) return false;
        }
        // Preserve the original buffers for rewind. The next verify is
        // free to overwrite them immediately, including on a different path.
        const int workers = std::min(16, std::max(1, omp_get_max_threads()));
#pragma omp parallel for schedule(static) num_threads(workers) if(Layers >= 16)
        for (int l = 0; l < Layers; ++l) {
            const auto & q = c.pend_qkv[p.gdn_layers[l]];
            for (int r = 0; r < m; ++r) {
                const int t = path ? path[r] : r;
                auto & s = layer(l)[r];
                std::memcpy(s.k, q.k.data() + t * Keys * D, sizeof s.k);
                std::memcpy(s.delta, q.v.data() + t * Heads * D, sizeof s.delta);
                std::memcpy(s.decay, q.g.data() + t * Heads, sizeof s.decay);
            }
        }
        depth = m;
        return true;
    }

    void finish() {
        if (!pending()) return;
        // In the common case all heads are durable. Avoid launching a
        // second worker team just to clear the pending generation.
        int first = 0;
        while (first < Layers * Heads && banks[first / Heads].done[first % Heads]) ++first;
        if (first < Layers * Heads) {
            const int workers = std::min(16, std::max(1, omp_get_max_threads()));
#pragma omp parallel for schedule(static) num_threads(workers) if(Layers >= 16)
            for (int i = first; i < Layers * Heads; ++i) {
                auto & b = banks[i / Heads];
                if (b.done[i % Heads]) continue;
                const Path a(layer(i / Heads), i % Heads, depth, b);
                fg_gdn_delta_replay(a.committed, a.base, a.k, a.delta, a.decay, depth, D);
            }
        }
        depth = 0;
    }

    // The caller owns [il,h] until the executor joins. Layer ordinals
    // omit every fourth (attention) layer. No shared read-modify-write.
    Path head(int il, int h) {
        const int l = il - il / 4;
        return Path(layer(l), h, depth, banks[l]);
    }
};
