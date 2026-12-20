// g++ -std=c++17 -O2 tests/cohort_pages.cpp -o /var/tmp/cohort-pages
#include "../csrc/cohort_pages.h"
#include <cassert>

int main() {
    const size_t page = sysconf(_SC_PAGESIZE);
    const size_t length = 512 * page;
    CohortPages a, b, c, d;
    for (auto * lane : {&a, &b, &c, &d}) {
        assert(lane->allocate(length));
        std::memset(lane->base, 7, length);
    }
    auto p = std::make_shared<CohortPages::Prefix>();
    assert(!CohortPages::append(*p, a, b, page, length, page));
    assert(CohortPages::append(*p, a, b, 1, length - 2, page));
    assert(p->bytes == length - 2 * page);
    assert(fcntl(p->fd, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) == 0);
    p->tokens = 512;
    p->common.store(p->bytes);
    a.prefix = b.prefix = p;
    assert(c.join(p) == p->bytes);
    d.base[page] = 6;
    assert(d.join(p) == 0);
    d.base[page] = 7;
    assert(d.join(p) == p->bytes);
    for (auto * lane : {&a, &b, &c, &d}) {
        assert(!std::memcmp(a.base, lane->base, length));
    }
    const auto bytes = p->bytes;
    p.reset();
    assert(a.credit() + b.credit() + c.credit() + d.credit() == bytes * 3);
    a.before_write(512);
    assert(a.credit() == bytes * 3 / 4);
    a.before_write(511);
    assert(!a.prefix && !a.credit() && !a.attempted);
    assert(!std::memcmp(a.base, b.base, length));
    a.base[page] = 3;
    b.base[length - 1] = 4;
    assert(a.base[length - 1] == 7 && b.base[page] == 7);
    assert(b.clear());
    assert(!b.credit());
    assert(b.base[page] == 0 && a.base[page] == 3);
    assert(c.base[page] == 7 && d.base[page] == 7);

    // Two owners remain. Rewind one, then restore the other from row 0.
    // Both must lose credit before even the first private write.
    assert(c.credit() + d.credit() == bytes);
    std::weak_ptr<const CohortPages::Prefix> image = c.prefix;
    c.before_write(256);
    assert(!c.prefix && !c.credit() && !d.credit());
    assert(!std::memcmp(c.base, d.base, length));
    std::memset(c.base + page, 8, bytes);
    assert(!a.join(c.prefix));
    assert(!c.join(d.prefix)); // rewritten bytes differ from the sealed image
    assert(!c.prefix && !d.credit());
    d.before_write(0);
    assert(image.expired() && !d.prefix && !d.credit());
    for (size_t i = 0; i < length; ++i) assert(d.base[i] == 7);
    std::memset(d.base + page, 9, bytes);
    assert(!a.join(d.prefix));
    assert(!c.credit() && !d.credit());
    for (size_t i = page; i < length - page; ++i) {
        assert(c.base[i] == 8 && d.base[i] == 9);
    }
    assert(c.base[0] == 7 && d.base[length - 1] == 7);
}
