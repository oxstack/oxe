// Standalone B2 transaction differential test, fixture v1. No model weights.
// g++ -std=c++17 -O2 -ffp-contract=off verify_suspend.cpp -o /tmp/b2
// Cross: add -static -march=armv8.6-a+i8mm+dotprod, run qemu-aarch64 -cpu max.
#ifdef NDEBUG
#error "B2 differential checks require assertions"
#endif
#ifdef B2_GDN
#include "adapter.inc"
#endif
#include "../csrc/verify_suspend.inc"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#ifdef __aarch64__
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif

namespace {
using Row = std::array<float, 5>;
struct State {
    float conv[3]{}, matrix[2][2]{}, kv[4]{};
};
#ifdef B2_SAMPLER
struct Cursor {
    uint64_t rng = 7283 ^ UINT64_C(0x9E3779B97F4A7C15);
    int32_t token = 2;
    uint32_t counts[5]{};
};
struct Logits {
    float values[5];
};
static_assert(sizeof(Cursor) == 32 && sizeof(Logits) == 20);
extern "C" Cursor b2_draw(Cursor, Logits, bool, int32_t);
#else
struct Cursor {
    uint32_t seed = 7283;
    int token = 2;
};
#endif
struct Snapshot {
    State layer[40];
    Cursor cursor;
    int pos = 11;
};

template <class T> void same(const T & a, const T & b) { assert(std::memcmp(&a, &b, sizeof(T)) == 0); }

// Reduced causal fixture: gated delta update, rolling convolution and
// attention cache. Time is the inner loop in verify, outer in scalar decode.
float step(State & s, float x, int l, int pos) {
    if (l % 4 == 3) {
        const int slot = pos % 4;
        float value = s.kv[(slot + 3) % 4];
        s.kv[slot] = x;
        return .75f * x + .125f * value;
    }
    const float k[] = {.25f + .1f * x, .125f + s.conv[0] * .25f};
    const float v[] = {x, s.conv[1] - s.conv[2]};
    s.conv[2] = s.conv[1];
    s.conv[1] = s.conv[0];
    s.conv[0] = x;
    for (int i = 0; i < 2; ++i) {
        auto & a = s.matrix[i];
        const float delta = .5f * (v[i] - .875f * (a[0] * k[0] + a[1] * k[1]));
        for (int j = 0; j < 2; ++j)
            a[j] = std::fma(k[j], delta, .875f * a[j]);
    }
    return .9375f * x + .125f * (s.matrix[0][0] + s.matrix[1][1]) + .001f;
}

Row logits(float x, int pos) { return {x, .1f - x, -.0f, .01f * (pos % 17), .06f}; }

// -2 selects the ordinary scalar sampler. -1 is a verified bonus row.
void draw(Cursor & c, const Row & row, bool sample, int proposal = -2) {
#ifdef B2_SAMPLER
    Logits logits;
    std::copy(row.begin(), row.end(), logits.values);
    c = b2_draw(c, logits, sample, proposal);
#else
    (void)proposal;
    if (!sample) {
        c.token = int(std::max_element(row.begin(), row.end()) - row.begin());
        return;
    }
    // Direct target draw, no q-based accept/reject in this fixture.
    c.seed = 1664525u * c.seed + 1013904223u;
    double total = 0;
    for (float v : row)
        total += std::exp(double(v));
    double u = total * c.seed * 0x1p-32;
    for (int i = 0; i < 5; ++i)
        if ((u -= std::exp(double(row[i]))) <= 0) {
            c.token = i;
            return;
        }
    assert(false);
#endif
}

Row scalar(Snapshot & s, bool sample) {
    float x = .25f * s.cursor.token;
    for (int l = 0; l < 40; ++l)
        x = step(s.layer[l], x, l, s.pos);
    auto row = logits(x, s.pos++);
    draw(s.cursor, row, sample);
    return row;
}

struct Fixture {
    Snapshot live, before;
    // Small fixture snapshots stand in for graph-owned provisional journals.
    State journal[40][16];
    int count[40], input[16];
    Cursor rng[16];
    Row rows[16];
    float slab[16 * 2048];
    int miss, lane, width, reads, fail = -1;
    bool sample, active = false;

    bool open(int n, int) {
        assert(!active);
        if (fail == 0) return false;
        before = live;
        active = true;
        reads = 0;
        width = n;
        std::fill_n(count, 40, 0);
        for (int i = 0; i < n; ++i)
            std::fill_n(residual(i), 2048, .25f * input[i]);
        return true;
    }
    float * residual(int i) { return slab + 2048 * i; }
    bool dry_routes(int, int i, int (&ids)[8]) const {
        // Multiple lanes can share both hot and cold IDs.
        for (int j = 0; j < 8; ++j)
            ids[j] = (i + j) % 13;
        if (i >= lane) ids[7] = fail == 5 ? 256 : 255;
        return fail != 1;
    }
    bool resident(int l, int e) const { return l != miss || e != 255; }
    bool layer(int l, int start, int end) {
        assert(active && count[l] == start);
        if (l == miss && start <= lane && lane < end) ++reads;
        for (int i = start; i < end; ++i) {
            auto & state = journal[l][i];
            state = i ? journal[l][i - 1] : before.layer[l];
            auto x = residual(i);
            assert(x[2047] == .25f * input[i]);
            x[0] = step(state, x[0], l, before.pos + i);
            ++count[l];
        }
        return !(l == miss && fail == (start ? 3 : 2));
    }
    int head_and_walk(int start, int end, bool & match) {
        for (int l = 0; l < 40; ++l)
            assert(count[l] >= end);
        // The head is allowed to reuse all inactive residual scratch.
        std::fill(slab + end * 2048, slab + width * 2048, -111.f);
        for (int i = start; i < end; ++i) {
            rng[i] = i ? rng[i - 1] : before.cursor;
            assert(rng[i].token == input[i]);
            rows[i] = logits(residual(i)[0], before.pos + i);
            draw(rng[i], rows[i], sample, i + 1 < width ? input[i + 1] : -1);
            if (i + 1 < width && rng[i].token != input[i + 1]) return i + 1;
        }
        match = end < width;
        return end;
    }
    void rewind(int k) {
        live = before;
        if (!k) return;
        live.pos += k;
        live.cursor = rng[k - 1];
        for (int l = 0; l < 40; ++l)
            live.layer[l] = journal[l][k - 1];
    }
    bool publish(int k) {
        rewind(k);
        if (fail == 4) return false;
        active = false;
        return true;
    }
    void discard() {
        assert(active);
        live = before;
        active = false;
    }
};

void check(bool sample) {
    auto owner = std::make_unique<Fixture>();
    auto & f = *owner;
    f.sample = sample;
    VerifySuspend<Fixture> tx(f);
    Snapshot ref[81];
    Row out[80];
    for (int i = 0; i < 80; ++i) {
        ref[i + 1] = ref[i];
        out[i] = scalar(ref[i + 1], sample);
    }
    auto prepare = [&] {
        f.live = ref[0];
        for (int i = 0; i < 16; ++i)
            f.input[i] = ref[i].cursor.token;
    };
    assert(!tx.begin(17, 8) && !tx.begin(2, 2) && !tx.begin(1, 0));
    uint64_t last = 0;
    int cases = 0;
    for (int n = 2; n <= 16; ++n)
        for (int split = 1; split < n; ++split)
            for (int d = 0; d < 40; ++d) {
                f.miss = d;
                f.lane = split + d % (n - split);
                for (int stop = 1; stop <= n; ++stop) {
                    prepare();
                    if (stop < n) f.input[stop] ^= 1;
                    auto id = tx.begin(n, split);
                    assert(id && !tx.begin(n, split) && !tx.abort(last));
                    assert(!tx.resume(id) && !tx.commit(id, 0));
                    assert(tx.finish_lead(id) && !tx.finish_lead(id));
                    assert(f.reads == 0 && tx.needs_resume(id) == (stop > split));
                    if (stop > split) assert(tx.resume(id) && f.reads == 1);
                    assert(tx.available(id) == stop && !tx.commit(id, stop + 1));
                    same(f.live, ref[0]);
                    for (int i = 0; i < stop; ++i) {
                        same(f.rows[i], out[i]);
                        same(f.rng[i], ref[i + 1].cursor);
                    }
                    assert(tx.commit(id, stop) && !tx.abort(id));
                    same(f.live, ref[stop]);
                    const int k = (d + split) % (stop + 1);
                    f.rewind(k);
                    same(f.live, ref[k]);
                    last = id;
                    ++cases;
                }
                for (int boundary = 0; boundary <= 2; ++boundary) {
                    prepare();
                    auto id = tx.begin(n, split);
                    if (boundary >= 1) assert(tx.finish_lead(id));
                    if (boundary == 2) assert(tx.resume(id));
                    assert(tx.abort(id) && !tx.resume(id));
                    same(f.live, ref[0]);
                }
            }
    // All partial publications and 64 future complete target rows, including
    // fully resident (-1), mandatory cold lead and mixed suffix positions.
    for (int d = -1; d < 40; ++d)
        for (int k = 0; k <= 16; ++k) {
            prepare();
            f.miss = d;
            f.lane = k % 16;
            auto id = tx.begin(16, 8);
            assert(tx.finish_lead(id));
            if (tx.needs_resume(id)) assert(tx.resume(id));
            assert(f.reads == (d >= 0) && tx.commit(id, k));
            same(f.live, ref[k]);
            auto checkpoint = f.live;
            for (int j = 0; j < 64; ++j) {
                same(scalar(f.live, sample), out[k + j]);
                same(f.live, ref[k + j + 1]);
            }
            f.live = checkpoint;
            auto other = ref[k];
            same(scalar(f.live, !sample), scalar(other, !sample));
        }
    for (int failure = 0; failure <= 5; ++failure) {
        prepare();
        f.miss = 27;
        f.lane = 9;
        f.fail = failure;
        auto id = tx.begin(16, 8);
        if (id && tx.finish_lead(id) && tx.resume(id)) assert(!tx.commit(id, 16));
        assert(!f.active);
        same(f.live, ref[0]);
        same(scalar(f.live, sample), out[0]);
    }
    std::printf("v1 %s: %d split/depth/stop cases, 697 continuations matched\n",
                sample ? "seeded" : "greedy", cases);
}
} // namespace

#ifdef B2_GDN
// Two recurrent layers straddle the cold boundary. Use the same deterministic
// inputs as pending_gdn.cpp's uninterrupted verify, including rotated K/V.
struct GdnTransaction {
    fg_ctx ctx{true};
    GdnPending parked;
    Floats slab = Floats(16 * 2048);
    Floats query = Floats(16 * D), key = query, value = query;
    int seed = 1, stop = 16;

    bool open(int n, int) {
        ctx.deferred.finish();
        // Temporarily detach the reserved journal so fg_commit cannot defer
        // a partial replay across the transaction boundary.
        std::swap(ctx.deferred, parked);
        auto & p = ctx.pend;
        p.active = p.two_bank = p.rewind_ok = true;
        p.n = p.active_n = n;
        p.p0 = ctx.toks.size();
        for (int t = 0; t < n; ++t) ctx.toks.push_back(seed * 100 + t);
        ctx.hidden.assign(L * H * n * D, 0);
        for (int i = 0; i < n * D; ++i) {
            query[i] = sample(seed * 8192 + i);
            key[i] = sample(seed * 8192 + i + 2500);
            value[i] = sample(seed * 8192 + i + 5000);
        }
        for (int il : p.gdn_layers) {
            p.layer_n[il] = 0;
            ctx.pend_qkv[il].T = 0;
            std::copy_n(&ctx.conv[il * 3], 3, &ctx.inputs[il * 20]);
        }
        return true;
    }
    bool dry_routes(int, int i, int (&ids)[8]) const {
        for (int j = 0; j < 8; ++j) ids[j] = i * 8 + j;
        return true;
    }
    bool resident(int il, int e) const { return il != 1 || e < 64; }
    float * residual(int i) { return slab.data() + 2048 * i; }
    bool layer(int il, int first, int end) {
        if (il >= L) return true;
        const int n = ctx.pend.n;
        for (int t = first; t < end; ++t)
            ctx.inputs[il * 20 + 3 + t] = sample(seed * 1000 + il * 20 + t);
        return append_suspended_gdn(ctx, il, first, end,
            [&](int h, int t, const float *& q, const float *& k, const float *& v,
                float & g, float & beta, float *& out) {
                const int idx = il * H + h;
                q = &query[t * D];
                k = &key[((t + h % K + il) % n) * D];
                v = &value[((t + h) % n) * D];
                g = -std::abs(sample(seed * 10000 + idx * 17 + t));
                beta = .5f + sample(idx * 17 + t);
                out = &ctx.hidden[(idx * n + t) * D];
                return true;
            });
    }
    int head_and_walk(int, int end, bool & match) {
        match = stop > end;
        return std::min(end, stop);
    }
    bool publish(int k) {
        if (fg_commit(&ctx, k)) return false;
        assert(!ctx.deferred.pending());
        std::swap(ctx.deferred, parked);
        return true;
    }
    void discard() {
        ctx.toks.resize(ctx.pend.p0);
        ctx.pend.active = false;
        std::swap(ctx.deferred, parked);
    }
};

static void check_transactions() {
    static_assert(L == 2 && H == 2 && K == 1);
    GdnTransaction graph;
    auto & c = graph.ctx;
    VerifySuspend<GdnTransaction> tx(graph);
    fg_ctx full(true); // compare against ordinary verification with defer enabled
    auto compare = [&] {
        assert(c.toks == full.toks);
        equal(c.conv, full.conv);
        equal(c.save(), full.save());
        assert(!c.deferred.pending());
    };
    // Refuse malformed key geometry, out-of-sync layer cursors and a
    // truncated journal after the lower layer has already mutated scratch.
    for (int failure = 0; failure < 3; ++failure) {
        auto id = tx.begin(16, 8);
        assert(id && tx.finish_lead(id) && tx.needs_resume(id));
        auto & j = c.pend_qkv[1];
        if (failure == 0) j.H_k = 0;
        if (failure == 1) --j.T;
        if (failure == 2) j.v.resize(8 * H * D);
        assert(!tx.resume(id) && !tx.commit(id, 8) && !c.pend.active);
        j.H_k = K;
        j.v.resize(17 * H * D);
        compare();
    }
    for (int keep = 0; keep <= 16; ++keep) {
        // Trigger real deferred work immediately before entering the pilot.
        for (auto * owner : {&c, &full}) {
            owner->verify(50 + keep, 4, false);
            assert(!fg_commit(owner, 2) && owner->deferred.pending());
        }
        graph.seed = keep + 1;
        graph.stop = keep <= 8 ? 8 : 16;
        for (int boundary = 0; boundary < 2; ++boundary) {
            auto id = tx.begin(16, 8);
            if (boundary) assert(tx.finish_lead(id));
            assert(tx.abort(id));
            compare();
        }
        full.verify(graph.seed, 16, false);
        auto id = tx.begin(16, 8);
        assert(tx.finish_lead(id));
        assert(c.pend.layer_n[0] == 16 && c.pend.layer_n[1] == 8);
        if (tx.needs_resume(id)) assert(tx.resume(id));
        assert(tx.available(id) == graph.stop);
        auto left = c.logits(), right = full.logits();
        assert(!std::memcmp(left.data(), right.data(), graph.stop * 32 * sizeof(float)));
        assert(tx.commit(id, keep));
        if (keep) assert(fg_commit(&full, keep) == 0);
        else {
            full.toks.resize(full.pend.p0);
            full.pend.active = false;
        }
        compare();
        if (keep > 1) {
            assert(!fg_rewind(&c, keep / 2) && !fg_rewind(&full, keep / 2));
            compare();
        }
        // Exercise actual serializer/restore and the next ordinary verify.
        auto image = c.save();
        c.restore(image, int(c.toks.size()));
        for (int i = 0; i < 4; ++i) {
            c.verify(100 + 4 * keep + i, 16, false);
            full.verify(100 + 4 * keep + i, 16, false);
            equal(c.hidden, full.hidden);
            equal(c.logits(), full.logits());
            assert(!fg_commit(&c, 16) && !fg_commit(&full, 16));
            compare();
        }
    }
    std::puts("production commit/rewind: 17 frontiers, cancellation, checkpoint and 64 future rows matched");
}

static void check_gdn() {
    struct Buffer {
        float bank[D * D], hidden[16][D], delta[16][D], decay[16];
    };
    auto ref = std::make_unique<Buffer>();
    auto split = std::make_unique<Buffer>();
    auto base = std::make_unique<float[]>(D * D);
    auto replay = std::make_unique<float[]>(D * D);
    auto states = std::make_unique<float[]>(16 * D * D);
    float inputs[3][16][D], g[16], b[16];
    const float *q[16], *k[16], *v[16], *delta[16];
    for (int i = 0; i < D * D; ++i) base[i] = (i % 97 - 48) * 0x1p-10f;
    for (int t = 0; t < 16; ++t) {
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < D; ++i)
                inputs[j][t][i] = ((j * 123 + t * 29 + i * 7) % 101 - 50) * 0x1p-10f;
        q[t] = inputs[0][t];
        k[t] = inputs[1][t];
        v[t] = inputs[2][t];
        delta[t] = split->delta[t];
        g[t] = -.01f * (1 + t);
        b[t] = .25f + .01f * t;
    }
    auto run = [&](Buffer & dst, int first, int count) {
        float * out[16];
        for (int i = 0; i < count; ++i) out[i] = dst.hidden[first + i];
        GdnJournal journal{dst.delta[first], dst.decay + first, 1};
        fg_gdn_steps_x4_linear(dst.bank, first ? dst.bank : base.get(), q + first, k + first,
                               v + first, g + first, b + first, out, count, D, journal);
    };
    const auto bytes = sizeof(ref->bank);
    for (int i = 0; i < 16; ++i) {
        run(*ref, i, 1);
        std::memcpy(states.get() + i * D * D, ref->bank, bytes);
    }
    for (int n = 2; n <= 16; ++n) {
        for (int cut = 1; cut < n; ++cut) {
            std::memset(split.get(), 0, sizeof(Buffer));
            run(*split, 0, cut);
            assert(!std::memcmp(states.get() + (cut - 1) * D * D, split->bank, bytes));
            run(*split, cut, n - cut);
            assert(!std::memcmp(states.get() + (n - 1) * D * D, split->bank, bytes));
            assert(!std::memcmp(ref->hidden, split->hidden, n * D * sizeof(float)));
            assert(!std::memcmp(ref->delta, split->delta, n * D * sizeof(float)));
            assert(!std::memcmp(ref->decay, split->decay, n * sizeof(float)));
            for (int m = 1; m <= n; ++m) {
                fg_gdn_delta_replay(replay.get(), base.get(), k, delta, split->decay, m, D);
                assert(!std::memcmp(states.get() + (m - 1) * D * D, replay.get(), bytes));
            }
        }
    }
    std::puts("production GDN: 120 splits and 1360 journal replays matched");
}
#endif

#ifdef B2_IO
#include <chrono>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int slot_bytes = 1769472;

// Linux O_DIRECT fixture. Each slot has a unique aligned extent. Blocking
// reads make the measured interval fully exposed. There are no background
// workers, no synthetic sleep and no inference timing claims.
struct DiskFixture : Fixture {
    int fd, misses, issued;
    void * page;
    Clock::time_point begin_time;
    int64_t queue[8][2];

    int64_t ns() const {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin_time).count();
    }

    bool dry_routes(int, int i, int (&ids)[8]) const {
        // Same 24/48/56 union and lane ordering as adaptive_controls.
        const int t = i + 8 - lane;
        const int base = t < 8 ? (t % 3) * 8 : t < 12 ? (t - 5) * 8 : 8 + (t % 2) * 8;
        for (int j = 0; j < 8; ++j) ids[j] = base + j;
        return true;
    }
    bool resident(int l, int e) const {
        return l != miss || e < 24 || e >= 24 + misses;
    }
    bool layer(int l, int first, int end) {
        if (l == miss) {
            for (int i = first; i < end; ++i) {
                int ids[8];
                dry_routes(l, i, ids);
                for (int e : ids) {
                    if (resident(l, e)) continue;
                    assert(issued < misses);
                    queue[issued][0] = ns();
                    if (pread(fd, page, slot_bytes, off_t(e - 24) * slot_bytes) != slot_bytes) {
                        std::perror("B2 direct read");
                        std::exit(1);
                    }
                    queue[issued++][1] = ns();
                }
            }
        }
        return Fixture::layer(l, first, end);
    }
};

int disk_test(const char * path) {
    auto storage = std::make_unique<DiskFixture>();
    auto & f = *storage;
    f.fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (f.fd < 0) {
        std::perror("B2 open");
        return 1;
    }
    if (posix_memalign(&f.page, 4096, slot_bytes)) return 1;
    std::memset(f.page, 0, slot_bytes);
    VerifySuspend<DiskFixture> tx(f);
    int trial, misses, kept, arm;
    while (std::scanf("%d%d%d%d", &trial, &misses, &kept, &arm) == 4) {
        assert(trial >= 0 && trial < 30 && misses >= 1 && misses <= 8);
        assert((kept == 8 || kept == 16) && arm >= 0 && arm < 3);
        f.live = Snapshot{};
        f.live.pos += trial;
        f.sample = true;
        f.lane = 8;
        f.miss = 32;
        f.misses = misses;
        f.issued = 0;
        Snapshot expected = f.live;
        const int accepted = trial % 2 ? 16 : 8;
        for (int i = 0; i < accepted; ++i) {
            f.input[i] = expected.cursor.token;
            scalar(expected, true);
        }
        if (accepted == 8) std::fill_n(f.input + 8, 8, expected.cursor.token ^ 1);
        f.begin_time = Clock::now();
        if (arm == 2) {
            auto id = tx.begin(16, 8);
            assert(tx.finish_lead(id) && !f.issued);
            if (tx.needs_resume(id)) assert(tx.resume(id));
            assert(tx.available(id) == accepted && tx.commit(id, accepted));
        } else {
            // The adaptive arm has already evaluated all lower layers
            // before the cold decision. Recompute them on a surviving tail.
            const int width = arm == 1 ? kept : 16;
            assert(f.open(16, 8));
            for (int l = 0; l < 40; ++l) assert(f.layer(l, 0, l < f.miss ? 16 : width));
            bool match = false;
            int k = f.head_and_walk(0, width, match);
            assert(f.publish(k));
            if (match) {
                assert(k == 8);
                std::copy_n(f.input + 8, 8, f.input);
                f.lane = 0;
                assert(f.open(8, 8));
                for (int l = 0; l < 40; ++l) assert(f.layer(l, 0, 8));
                assert(f.head_and_walk(0, 8, match) == 8 && f.publish(8));
            }
        }
        const auto wall = f.ns();
        same(expected, f.live);
        assert(f.issued == ((accepted == 16 || arm == 0 || (arm == 1 && kept == 16)) ? misses : 0));
        std::printf("%lld", (long long)wall);
        for (int i = 0; i < f.issued; ++i)
            std::printf(" %lld %lld", (long long)f.queue[i][0], (long long)f.queue[i][1]);
        std::puts("");
    }
    std::free(f.page);
    close(f.fd);
    return 0;
}
} // namespace
#endif

#ifdef B2_IO
int main(int argc, char ** argv) {
    return argc == 2 ? disk_test(argv[1]) : 1;
}
#else
int main() {
#ifdef __aarch64__
    assert(getauxval(AT_HWCAP) & HWCAP_ASIMDDP);
    assert(getauxval(AT_HWCAP2) & HWCAP2_I8MM);
#endif
#ifdef B2_GDN
    check_gdn();
    check_transactions();
#else
    check(false);
    check(true);
#endif
}
#endif
