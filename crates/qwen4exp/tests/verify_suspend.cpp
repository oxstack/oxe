// Standalone B2 transaction differential test, fixture v1. No model weights.
// g++ -std=c++17 -O2 -ffp-contract=off verify_suspend.cpp -o /tmp/b2
// Cross: add -static -march=armv8.6-a+i8mm+dotprod, run qemu-aarch64 -cpu max.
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
struct Cursor {
    uint32_t seed = 7283;
    int token = 2;
};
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

void draw(Cursor & c, const Row & row, bool sample) {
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
            draw(rng[i], rows[i], sample);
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
// Exercise the production slab with a single upper-layer head. Resume
// in place in the alternate bank, retaining the original for rewind.
#include "adapter.inc"
#include "kernels.inc"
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

int main() {
#ifdef __aarch64__
    assert(getauxval(AT_HWCAP) & HWCAP_ASIMDDP);
    assert(getauxval(AT_HWCAP2) & HWCAP2_I8MM);
#endif
#ifdef B2_GDN
    check_gdn();
#else
    check(false);
    check(true);
#endif
}
