// Linux standalone test. Build with c++ -O2 -std=c++17 -march=native.
#include <cassert>
#include <cerrno>
#include <vector>
#include <sys/mman.h>
#include "../csrc/oxe_plane_head.cpp"

int main() {
    constexpr int rows = 2048;
    constexpr size_t bytes = rows * 1680;
    std::vector<uint8_t> src(bytes);
    for (size_t i = 0; i < bytes; ++i) src[i] = uint8_t(i * 31 + i / 19);
    auto *disk = file_plane(src.data(), bytes, rows);
    assert(disk != MAP_FAILED);
    auto *data = anonymous_plane(src.data(), bytes, rows);
    if (data == MAP_FAILED) {
        // Exercise allocation and close even on kernels compiled without THP.
        assert(errno == EINVAL || errno == ENOSYS);
        data = anonymous_plane(src.data(), bytes, rows, MADV_NORMAL);
        std::puts("MADV_HUGEPAGE unavailable, tested aligned allocation with MADV_NORMAL");
    }
    assert(data != MAP_FAILED && reinterpret_cast<uintptr_t>(data) % (2 << 20) == 0);
    assert(std::memcmp(data, disk, bytes) == 0);
    assert(munmap(disk, bytes) == 0);
    auto *hi = static_cast<High *>(data);
    auto *lo = reinterpret_cast<Low *>(hi + rows * 8);
    oxe_plane_close(new OxePlane{{hi, lo, rows, 8}, bytes});
    unsigned char vec;
    assert(mincore(data, 1, &vec) == -1 && errno == ENOMEM);
}
