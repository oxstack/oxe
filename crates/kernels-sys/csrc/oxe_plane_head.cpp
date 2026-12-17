#include "oxe_plane_head.h"
#include "../../qwen4exp/csrc/q5_screen.inc"
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

using namespace plane_head;
struct OxePlane {
    Head w;
    size_t bytes;
    const uint8_t *q5 = nullptr;
    // One active batch per immutable mapping. A concurrent different
    // batch simply uses local thresholds. No keys survive the last user.
    mutable std::mutex lock;
    mutable int users = 0, lanes = 0, rank = 0;
    mutable Activation keys[max_lanes][8];
    mutable Threshold floors[max_lanes];
};

namespace {
class Batch {
    const OxePlane *owner = nullptr;

  public:
    void join(const OxePlane *head, const Activation (*x)[8], Lane *lanes, int n, int k) {
        std::lock_guard<std::mutex> guard(head->lock);
        const size_t bytes = sizeof(*x) * n;
        if (!head->users) {
            head->lanes = n;
            head->rank = k;
            std::memcpy(head->keys, x, bytes);
            for (int i = 0; i < n; ++i) head->floors[i].reset();
        } else if (head->rank != k || head->lanes != n || std::memcmp(head->keys, x, bytes)) {
            return;
        }
        ++head->users;
        owner = head;
        for (int i = 0; i < n; ++i) lanes[i].shared = &head->floors[i];
    }
    ~Batch() {
        if (!owner) return;
        std::lock_guard<std::mutex> guard(owner->lock);
        if (!--owner->users) std::memset(owner->keys, 0, sizeof(*owner->keys) * owner->lanes);
    }
};
} // namespace

#if defined(__linux__) && defined(O_TMPFILE)
// Invert make_block_q6_Kx8 in bounded tiles. Write both streams directly
// to an unnamed disk file. The kernel can evict clean pages even when the
// engine has no swap. No writable mmap (ENOSPC must never deliver SIGBUS).
static bool convert(int fd, const uint8_t *src, int rows) {
    constexpr int tile = 64;
    struct Tile { High hi[tile * 8]; Low lo[tile * 8]; };
    std::unique_ptr<Tile> t(new (std::nothrow) Tile);
    if (!t) return false;
    for (int row = 0; row < rows; row += tile) {
        for (int r = 0; r < tile; ++r) {
            for (int b = 0; b < 8; ++b) {
                const int lane = r % 8;
                const auto *p = src + ((row + r) / 8 * 8 + b) * 1680;
                uint8_t raw[210];
                std::memcpy(raw + 208, p + lane * 2, 2);
                for (int g = 0; g < 16; ++g) raw[192 + g] = p[16 + g * 8 + lane];
                for (int g = 0; g < 24; ++g)
                    std::memcpy(raw + g * 8, p + 144 + g * 64 + lane * 8, 8);
                transpose<false>(raw, t->hi[r * 8 + b], t->lo[r * 8 + b], nullptr);
            }
        }
        if (pwrite(fd, t->hi, sizeof(t->hi), row * 8 * sizeof(High)) != sizeof(t->hi) ||
            pwrite(fd, t->lo, sizeof(t->lo), rows * 8 * sizeof(High) + row * 8 * sizeof(Low)) != sizeof(t->lo))
            return false;
    }
    return true;
}
#endif

OxePlane *oxe_plane_open(const void *packed, size_t bytes, int rows) {
#if defined(__linux__) && defined(O_TMPFILE)
    if (!packed || (rows != 130560 && rows != 248320) || !supported())
        return nullptr;
    if (bytes == size_t(rows) * q5_panel) {
        const char *mode = std::getenv("OXE_PLANE_HEAD");
        if (!mode || std::strcmp(mode, "verify")) return nullptr;
        return new (std::nothrow) OxePlane{{nullptr, nullptr, rows, 8}, bytes,
                                         static_cast<const uint8_t *>(packed)};
    }
    if (bytes != size_t(rows) * 1680) return nullptr;
    const char *home = std::getenv("HOME");
    if (!home) return nullptr;
    int fd = open(home, O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return nullptr;
    struct statfs fs{};
    void *data = MAP_FAILED;
    if (!fstatfs(fd, &fs) && fs.f_type != 0x01021994 /* tmpfs */ &&
        convert(fd, static_cast<const uint8_t *>(packed), rows) && !fdatasync(fd))
        data = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (data == MAP_FAILED) return nullptr;
    auto *hi = static_cast<const High *>(data);
    auto *lo = reinterpret_cast<const Low *>(hi + rows * 8);
    auto *head = new (std::nothrow) OxePlane{{hi, lo, rows, 8}, bytes};
    if (!head) munmap(data, bytes);
    return head;
#else
    return nullptr;
#endif
}

void oxe_plane_close(OxePlane *head) {
#ifdef __linux__
    if (head && !head->q5) munmap(const_cast<High *>(head->w.high), head->bytes);
#endif
    delete head;
}

static bool topk(bool global, const OxePlane *head, int begin, int end, const void *const *acts,
                    int nl, int k, OxeHit *hits, OxeHit *watch, const int *parents, int nw) {
    if (!head || !acts || !hits || nl < 1 || nl > max_lanes || k < 1 || k > 256 ||
        nw < 0 || nw > 32 || (nw && (!parents || !watch))) return false;
    struct Work {
        Scratch scratch;
        Activation x[max_lanes][8];
        Lane lanes[max_lanes];
        Hit best[max_lanes][256], requested[32];
    };
    thread_local std::unique_ptr<Work> work(new (std::nothrow) Work);
    if (!work) return false;
    int next = 0, index[32];
    for (int i = 0; i < nl; ++i) {
        if (!acts[i]) return false;
        std::memcpy(work->x[i], acts[i], sizeof(work->x[i]));
        auto &lane = work->lanes[i];
        lane = {work->x[i], work->best[i], work->requested + next};
        for (int j = 0; j < nw; ++j) {
            if (parents[j] != i) continue;
            work->requested[next] = {0, watch[j].id};
            index[j] = next++;
            ++lane.count;
        }
    }
    if (next != nw) return false;
    Batch batch;
    Traffic traffic;
    static const bool v2 = [] {
        const char *v = std::getenv("OXE_PLANE_V2");
        return v && !std::strcmp(v, "1");
    }();
    if (head->q5) {
        Q5Traffic q5;
        if (k != 2 || !select_q5(head->q5, head->w.rows, begin, end, work->lanes, nl, q5))
            return false;
    } else {
        if (global && (k == 2 || (v2 && (k == 8 || k == 16 || k == 32 || k == 64))))
            batch.join(head, work->x, work->lanes, nl, k);
        if (global && k == 2 && !v2) {
            // Each lane refines its own survivors. Taking the union across
            // lanes would load and score many unrelated residuals.
            for (int i = 0; i < nl; ++i)
                if (!plane_head::select(head->w, begin, end, work->lanes + i, 1, k, work->scratch, traffic))
                    return false;
        } else if (!plane_head::select(head->w, begin, end, work->lanes, nl, k, work->scratch, traffic)) {
            return false;
        }
    }
    for (int i = 0; i < nl; ++i)
        for (int j = 0; j < k; ++j) {
            auto h = work->best[i][j];
            hits[i * k + j] = {h.score, h.id};
        }
    for (int j = 0; j < nw; ++j) watch[j].score = work->requested[index[j]].score;
    return true;
}

bool oxe_plane_topk(const OxePlane *head, int begin, int end, const void *const *acts,
                    int nl, int k, OxeHit *hits, OxeHit *watch, const int *parents, int nw) {
    return topk(false, head, begin, end, acts, nl, k, hits, watch, parents, nw);
}

bool oxe_plane_topk_global(const OxePlane *head, int begin, int end, const void *const *acts,
                    int nl, int k, OxeHit *hits, OxeHit *watch, const int *parents, int nw) {
    return topk(true, head, begin, end, acts, nl, k, hits, watch, parents, nw);
}
