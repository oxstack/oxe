#define KERNELS_SYS_PLANE_ASM
#include "../../crates/qwen4exp/csrc/plane_head.inc"

extern "C" {
using Interval = decltype(plane_head::oxe_plane_interval);
Interval lab_pldl1keep, lab_pldl1strm, lab_pldl2keep;
}

static void plane(const char *file) {
    using namespace plane_head;
    constexpr int rows = 4096, blocks = 8;
    static High high[rows*blocks];
    static Low low[rows*blocks];
    static uint8_t raw[rows*blocks*210];
    FILE *f = fopen(file, "rb");
    if (!f || fread(raw, 1, sizeof(raw), f) != sizeof(raw)) exit(2);
    fclose(f);
    Head h;
    if (!pack(h, raw, sizeof(raw), rows, blocks, high, low, rows*blocks)) exit(2);
    Activation x[blocks]{};
    Scratch::Bounds sums[blocks]{};
    int parts[4][blocks];
    Endpoints endpoints[4];
    Interval *fn[] = {oxe_plane_interval, lab_pldl1keep, lab_pldl1strm, lab_pldl2keep};
    auto run = [&](int v, int r) {
        endpoints[v] = fn[v](high+(r%rows)*blocks, blocks, x, sums, parts[v]);
    };
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            x[b].d = (int(rng()%65536)-32768) / 1048576.f;
            for (int g = 0; g < 16; ++g) {
                int sum = 0, mag = 0;
                for (int i = 0; i < 16; ++i) {
                    int a = int(rng()%256)-128;
                    x[b].qs[g*16+i] = a;
                    sum += a;
                    mag += std::abs(a);
                }
                sums[b].center[g] = 3*sum;
                sums[b].radius[g] = 3*mag;
                x[b].bsums[g] = sum;
            }
        }
        for (int v = 0; v < 4; ++v) {
            run(v, r);
            if (memcmp(parts[0], parts[v], sizeof(parts[0])) ||
                memcmp(endpoints, endpoints+v, sizeof(Endpoints))) {
                fprintf(stderr, "interval mismatch %d %d\n", r, v);
                exit(1);
            }
        }
    }
    bench("plane", 4, rows*4, blocks, 146+260+64+4, run);
}
