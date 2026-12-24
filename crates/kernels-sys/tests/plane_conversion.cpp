#include "oxe_plane_head.cpp"
#include <cassert>
#include <chrono>
#include <vector>
int main() {
    static_assert(sizeof(OxePlane::Floor) == 128);
    const int rows = 8192;
    const size_t len = rows * 1680;
    std::vector<uint8_t> src(len);
    for (size_t i = 0; i < len; i++)
        src[i] = i * 79 + i / 11;
    auto *a = aligned_alloc(128, len), *b = aligned_alloc(128, len);
    assert(a && b);
    using Clock = std::chrono::steady_clock;
    for (int i = 0; i < 4; i++) {
        Conversion job{-1, a, src.data(), rows};
        auto start = Clock::now();
        assert(convert_tiles(job));
        auto mid = Clock::now();
        assert(convert(-1, b, src.data(), rows));
        auto end = Clock::now();
        assert(!memcmp(a, b, len));
        printf("%g %g ms\n", std::chrono::duration<double, std::milli>(mid - start).count(),
               std::chrono::duration<double, std::milli>(end - mid).count());
    }
    FILE *f = tmpfile();
    assert(f);
    assert(convert(fileno(f), nullptr, src.data(), rows));
    assert(pread(fileno(f), b, len, 0) == len);
    assert(!memcmp(a, b, len));
    fclose(f);
    free(a);
    free(b);
}
