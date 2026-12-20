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
    a.base[page] = 3;
    b.base[length - 1] = 4;
    assert(a.base[length - 1] == 7 && b.base[page] == 7);
    b.clear();
    assert(!b.credit());
    assert(b.base[page] == 0 && a.base[page] == 3);
    assert(c.base[page] == 7 && d.base[page] == 7);
}
