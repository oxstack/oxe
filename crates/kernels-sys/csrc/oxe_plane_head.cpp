#include "oxe_plane_head.h"
#include "../../qwen4exp/csrc/plane_head.inc"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#ifdef __linux__
#include <cerrno>
#include <pthread.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

using namespace plane_head;
struct OxePlane {
    Head w;
    size_t bytes;
    const uint8_t *original = nullptr; // borrowed until close for three-bit refinement
    // One active batch per immutable mapping. A concurrent different
    // batch simply uses local thresholds. No keys survive the last user.
    mutable std::mutex lock;
    mutable int users = 0, lanes = 0, rank = 0;
    mutable Activation keys[max_lanes][8];
    struct alignas(128) Floor : Threshold {};
    mutable Floor floors[max_lanes];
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
#ifdef KERNELS_SYS_PLANE3
#include "oxe_plane3.inc"
#endif
// Invert make_block_q6_Kx8 in bounded tiles. Write both streams directly
// to anonymous memory or an unnamed disk file. Never write through a
// file mapping (ENOSPC must not deliver SIGBUS).
struct Conversion {
    int fd;
    void *memory;
    const uint8_t *src;
    int rows;
    std::atomic<int> next{0};
    std::atomic<bool> failed{false};
};
static bool pwrite_all(int fd, const void *buf, size_t n, off_t off) {
    const auto *p = static_cast<const uint8_t *>(buf);
    size_t done = 0;
    while (done < n) {
        const ssize_t w = pwrite(fd, p + done, n - done, off + static_cast<off_t>(done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

static bool convert_tiles(Conversion &job) {
    const int fd = job.fd, rows = job.rows;
    void *memory = job.memory;
    const uint8_t *src = job.src;
    constexpr int tile = 64;
    if (rows <= 0 || rows % tile != 0) return false;
    struct Tile { High hi[tile * 8]; Low lo[tile * 8]; };
    std::unique_ptr<Tile> t(new (std::nothrow) Tile);
    if (!t) return false;
    while (!job.failed.load(std::memory_order_relaxed)) {
        const int row = job.next.fetch_add(tile, std::memory_order_relaxed);
        if (row >= rows) break;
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
        if (memory) {
            auto *hi = static_cast<High *>(memory);
            auto *lo = reinterpret_cast<Low *>(hi + static_cast<size_t>(rows) * 8);
            std::memcpy(hi + static_cast<size_t>(row) * 8, t->hi, sizeof(t->hi));
            std::memcpy(lo + static_cast<size_t>(row) * 8, t->lo, sizeof(t->lo));
        } else {
            const off_t hi_off = static_cast<off_t>(row) * 8 * static_cast<off_t>(sizeof(High));
            const off_t lo_off = static_cast<off_t>(rows) * 8 * static_cast<off_t>(sizeof(High)) +
                                 static_cast<off_t>(row) * 8 * static_cast<off_t>(sizeof(Low));
            if (!pwrite_all(fd, t->hi, sizeof(t->hi), hi_off) ||
                !pwrite_all(fd, t->lo, sizeof(t->lo), lo_off))
                return false;
        }
    }
    return true;
}

static void *convert_worker(void *arg) {
    auto &job = *static_cast<Conversion *>(arg);
    if (!convert_tiles(job)) job.failed.store(true);
    return nullptr;
}

static bool convert(int fd, void *memory, const uint8_t *src, int rows) {
    if (rows <= 0 || rows % 64 != 0) return false;
    Conversion job{fd, memory, src, rows};
    pthread_t workers[7];
    int n = 0;
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    while (n < 7 && n + 1 < cpus && rows >= (n + 2) * 512) {
        if (pthread_create(&workers[n], nullptr, convert_worker, &job)) break;
        ++n;
    }
    convert_worker(&job);
    while (n) pthread_join(workers[--n], nullptr);
    return !job.failed.load();
}

static void *file_plane(const void *packed, size_t bytes, int rows) {
    const char *home = std::getenv("HOME");
    if (!home) return MAP_FAILED;
    int fd = open(home, O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return MAP_FAILED;
    struct statfs fs{};
    void *data = MAP_FAILED;
    if (!fstatfs(fd, &fs) && fs.f_type != 0x01021994 /* tmpfs */ &&
        convert(fd, nullptr, static_cast<const uint8_t *>(packed), rows) && !fdatasync(fd))
        data = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    return data;
}

// Anonymous pages cannot be evicted without swap. Reserve headroom for
// decode and respect the process's cgroup v2 limit when present.
static bool room_for_plane(size_t bytes) {
    const size_t need = bytes + (512u << 20);
    auto *mem = std::fopen("/proc/meminfo", "r");
    if (!mem) return false;
    char line[4096];
    size_t available = 0;
    while (std::fgets(line, sizeof line, mem))
        if (std::sscanf(line, "MemAvailable: %zu", &available) == 1) break;
    std::fclose(mem);
    if (available < need / 1024) return false;
    auto *cg = std::fopen("/proc/self/cgroup", "r");
    if (!cg) return false;
    bool room = true;
    while (std::fgets(line, sizeof line, cg)) {
        if (std::strncmp(line, "0::/", 4)) continue;
        line[std::strcspn(line, "\n")] = 0;
        char path[4200];
        for (;;) {
            auto read_count = [&](const char *name, size_t &value) {
                std::snprintf(path, sizeof path, "/sys/fs/cgroup%s/%s", line+3, name);
                auto *f = std::fopen(path, "r");
                if (!f) return false;
                const bool ok = std::fscanf(f, "%zu", &value) == 1;
                std::fclose(f);
                return ok;
            };
            size_t limit, used;
            if (read_count("memory.max", limit) &&
                (!read_count("memory.current", used) || limit < need || used > limit - need)) {
                room = false;
                break;
            }
            auto *slash = std::strrchr(line+3, '/');
            if (!slash) break;
            *slash = 0;
        }
        break;
    }
    std::fclose(cg);
    return room;
}

static void *anonymous_plane(const uint8_t *packed, size_t bytes, int rows, int advice = MADV_HUGEPAGE) {
    // The two whitelisted sizes are page multiples even on 64 KiB kernels
    // after rounding. Keep only the aligned subrange, read-only after fill.
    constexpr size_t align = 2u << 20;
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || align % page || !room_for_plane(bytes)) return MAP_FAILED;
    const size_t len = (bytes + page - 1) / page * page;
    void *raw = mmap(nullptr, len + align, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return MAP_FAILED;
    const size_t prefix = -reinterpret_cast<uintptr_t>(raw) & (align - 1);
    auto *data = static_cast<uint8_t *>(raw) + prefix;
    if (prefix) munmap(raw, prefix);
    munmap(data + len, align - prefix);
    if (madvise(data, len, advice) || !convert(-1, data, packed, rows) ||
        mprotect(data, len, PROT_READ)) {
        munmap(data, len);
        return MAP_FAILED;
    }
    return data;
}
#endif

OxePlane *oxe_plane_open(const void *packed, size_t bytes, int rows) {
#if defined(__linux__) && defined(O_TMPFILE)
    if (!packed || (rows != 130560 && rows != 248320) || bytes != size_t(rows) * 1680 || !supported())
        return nullptr;
#ifdef KERNELS_SYS_PLANE3
    const char *three = std::getenv("OXE_PLANE_HEAD_3BIT");
    if (rows == 130560 && three && !std::strcmp(three, "on")) {
        const size_t len = size_t(rows) * (768 + sizeof(Meta3));
        if (!room_for_plane(len)) return nullptr;
        void *buf = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (buf == MAP_FAILED) return nullptr;
        auto src = static_cast<const uint8_t *>(packed);
        if (convert3(static_cast<uint8_t *>(buf), src, rows) && !mprotect(buf, len, PROT_READ)) {
            auto *head = new (std::nothrow) OxePlane{{static_cast<const High *>(buf), nullptr, rows, 8}, len, src};
            if (head) return head;
        }
        munmap(buf, len);
        return nullptr;
    }
#endif
    const char *mode = std::getenv("OXE_PLANE_HEAD_THP");
    void *data = MAP_FAILED;
    if (!mode || std::strcmp(mode, "off") != 0)
        data = anonymous_plane(static_cast<const uint8_t *>(packed), bytes, rows);
    if (data == MAP_FAILED) data = file_plane(packed, bytes, rows);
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
    if (head) munmap(const_cast<High *>(head->w.high), head->bytes);
#endif
    delete head;
}

static bool topk(bool global, const OxePlane *head, int begin, int end, const void *const *acts,
                    int nl, int k, OxeHit *hits, OxeHit *watch, const int *parents, int nw, int seed = -1) {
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
    if (global && (k == 2 || (v2 && (k == 8 || k == 16 || k == 32 || k == 64))))
        batch.join(head, work->x, work->lanes, nl, k);
#if defined(KERNELS_SYS_PLANE3) && defined(__linux__) && defined(O_TMPFILE)
    if (head->original) {
        if (k != 2) return false;
        for (int i = 0; i < nl; ++i)
            if (!select3(head, begin, end, work->lanes[i], global ? seed : -1)) return false;
    } else
#endif
    if (global && k == 2 && !v2) {
        // Each lane refines its own survivors. Taking the union across
        // lanes would load and score many unrelated residuals.
        for (int i = 0; i < nl; ++i)
            if (!plane_head::select(head->w, begin, end, work->lanes + i, 1, k, work->scratch, traffic))
                return false;
    } else if (!plane_head::select(head->w, begin, end, work->lanes, nl, k, work->scratch, traffic)) {
        return false;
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
    if (nl <= 16)
        return topk(false, head, begin, end, acts, nl, k, hits, watch, parents, nw);
    if (nl > 32 || !acts || !hits || k < 1 || k > 256 || nw < 0 || nw > 32 ||
        (nw && (!parents || !watch))) return false;
    // Keep both halves on the 16-lane assembly scan. A watched child
    // belongs to its parent's panel even when child order is interleaved.
    for (int j = 0; j < nw; ++j)
        if (parents[j] < 0 || parents[j] >= nl) return false;
    for (int first = 0; first < nl; first += 16) {
        const int width = std::min(16, nl - first);
        int local[32], index[32], count = 0;
        OxeHit selected[32];
        for (int j = 0; j < nw; ++j) {
            if (parents[j] < first || parents[j] >= first + width) continue;
            local[count] = parents[j] - first;
            index[count] = j;
            selected[count++] = watch[j];
        }
        if (!topk(false, head, begin, end, acts + first, width, k, hits + first * k,
                  selected, local, count)) return false;
        for (int j = 0; j < count; ++j) watch[index[j]].score = selected[j].score;
    }
    return true;
}

bool oxe_plane_topk_global(const OxePlane *head, int begin, int end, const void *const *acts,
                    int nl, int k, OxeHit *hits, OxeHit *watch, const int *parents, int nw) {
    return topk(true, head, begin, end, acts, nl, k, hits, watch, parents, nw);
}

bool oxe_plane_top2_seeded(const OxePlane *head, int begin, int end, const void *const *acts,
                            OxeHit *hits, OxeHit *watch, const int *parents, int nw, int seed) {
    return topk(true, head, begin, end, acts, 1, 2, hits, watch, parents, nw, seed);
}
