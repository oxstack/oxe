#pragma once
// Linux only. Keep tensor addresses stable for cached graphs. Replace only
// complete pages inside a dedicated mapping, never pages of a malloc arena.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

struct CohortPages {
    struct Span { size_t offset, size; };
    struct Prefix {
        int fd = memfd_create("oxe-qsa", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        size_t tokens = 0, bytes = 0;
        // A partial join can only lower admission credit for this image.
        mutable std::atomic<size_t> common{0};
        std::vector<Span> spans;
        ~Prefix() { if (fd >= 0) close(fd); }
    };
    std::shared_ptr<const Prefix> prefix;
    char * base = nullptr;
    size_t size = 0;
    bool attempted = false;
    bool needs_reset = false;

    CohortPages() = default;
    CohortPages(const CohortPages &) = delete;
    ~CohortPages() { if (base) munmap(base, size); }

    bool allocate(size_t n) {
        void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        base = static_cast<char *>(p);
        size = n;
        return true;
    }

    // mremap moves a fully formed mapping. On failure the original pages
    // stay live. MAP_PRIVATE makes even an in-prefix rewind lane-local.
    bool replace(Span s, int fd, bool preserve = false) {
        if (s.offset > size || s.size > size - s.offset) return false;
        const int flags = MAP_PRIVATE | (fd < 0 ? MAP_ANONYMOUS : 0);
        void * p = mmap(nullptr, s.size, PROT_READ | PROT_WRITE, flags, fd, fd < 0 ? 0 : s.offset);
        if (p == MAP_FAILED) return false;
        if (preserve) std::memcpy(p, base + s.offset, s.size);
        if (mremap(p, s.size, s.size, MREMAP_MAYMOVE | MREMAP_FIXED, base + s.offset) != MAP_FAILED) return true;
        munmap(p, s.size);
        return false;
    }

    // Called under the CPU batch lock while all lanes are append-only.
    size_t credit() const {
        if (!prefix) return 0;
        const size_t owners = prefix.use_count();
        const size_t n = prefix->common.load(std::memory_order_relaxed);
        return n - (n / owners + (n % owners != 0));
    }

    // A rewind can keep live rows in the same page as the next write.
    // Copy one bounded span at a time, preserving cached tensor addresses.
    // Failed remaps remain MAP_PRIVATE, but never count as shared again.
    void before_write(size_t first_token) {
        if (!prefix || first_token >= prefix->tokens) return;
        auto old = std::move(prefix);
        attempted = false;
        for (auto s : old->spans) {
            if (!replace(s, -1, true)) needs_reset = true;
        }
    }

    bool clear() {
        attempted = false;
        if (prefix) {
            for (auto s : prefix->spans) {
                if (!replace(s, -1)) needs_reset = true;
            }
            prefix.reset();
        }
        // DONTNEED on a leftover file mapping would resurrect old KV.
        if (needs_reset) needs_reset = !replace({0, size}, -1);
        return !needs_reset;
    }

    // Append one tensor at a time to bound transient RAM. A failed write
    // leaves this tensor private. Only mapped, sealed data is advertised.
    static bool append(Prefix & p, CohortPages & a, CohortPages & b,
                       size_t offset, size_t length, size_t page) {
        if (offset > a.size || length > a.size - offset || a.size != b.size || !page) return false;
        const size_t skip = (page - offset % page) % page;
        if (length <= skip) return true;
        const size_t end = offset + length;
        for (size_t i = offset + skip; end - i >= page;) {
            const size_t n = std::min((end - i) / page, size_t(256)) * page;
            if (pwrite(p.fd, a.base + i, n, i) != ssize_t(n)) return false;
            const Span s{i, n};
            if (!a.replace(s, p.fd)) return false;
            p.spans.push_back(s);
            if (!b.replace(s, p.fd)) return false;
            p.bytes += n;
            i += n;
        }
        return true;
    }

    size_t join(const std::shared_ptr<const Prefix> & p) {
        if (!p || prefix) return 0;
        attempted = true;
        size_t bytes = 0;
        for (auto s : p->spans) {
            if (s.offset > size || s.size > size - s.offset) break;
            void * src = mmap(nullptr, s.size, PROT_READ, MAP_PRIVATE, p->fd, s.offset);
            if (src == MAP_FAILED) break;
            bool equal = !std::memcmp(src, base + s.offset, s.size);
            munmap(src, s.size);
            if (!equal || !replace(s, p->fd)) break;
            bytes += s.size;
        }
        if (bytes) {
            p->common.store(std::min(bytes, p->common.load()));
            prefix = p;
        }
        return bytes;
    }
};
