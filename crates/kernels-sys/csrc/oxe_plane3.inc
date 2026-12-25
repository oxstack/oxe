// Linux MiniCPM5 experiment. The code stream and metadata are separate so
// the mapping's page alignment carries through to every 768-byte row.
struct Meta3 {
    float alpha, residual, epsilon;
};
static_assert(sizeof(Meta3) == 12);
extern "C" double oxe_plane3_upper(const uint8_t *, const Activation *, const Meta3 *, double);
#ifdef __linux__
extern "C" double oxe_plane3_upper_keep(const uint8_t *, const Activation *, const Meta3 *, double);
static bool oxe_plane3_oryon() {
    static const bool oryon = [] {
        if (FILE *f = std::fopen("/proc/cpuinfo", "r")) {
            char line[128];
            bool ok = false;
            while (std::fgets(line, sizeof(line), f)) {
                if (std::strstr(line, "CPU implementer") && std::strstr(line, "0x51")) {
                    ok = true;
                    break;
                }
            }
            std::fclose(f);
            return ok;
        }
        return false;
    }();
    return oryon;
}
#endif
extern "C" void oxe_w12_q6(int, float *, const void *, const void *, int);

static float up_norm(double squared) {
    // 2048 non-negative double additions. Include conversion and sqrt.
    return std::nextafter(float(std::sqrt(squared) * (1 + 0x1p-36)), INFINITY);
}

static bool convert3(uint8_t *codes, const uint8_t *src, int rows) {
    auto meta = reinterpret_cast<Meta3 *>(codes + rows * 768);
    std::unique_ptr<float[]> weights(new (std::nothrow) float[2048]);
    if (!weights)
        return false;
    for (int row = 0; row < rows; ++row) {
        double norm = 0;
        const int lane = row % 8;
        for (int b = 0; b < 8; ++b) {
            const auto p = src + (row / 8 * 8 + b) * 1680;
            __fp16 half;
            std::memcpy(&half, p + lane * 2, 2);
            if (!std::isfinite(float(half)))
                return false;
            auto byte = [&](int i) { return p[144 + i / 8 * 64 + lane * 8 + i % 8]; };
            for (int j = 0; j < 256; ++j) {
                const int lo = byte(j / 128 * 64 + j % 64) >> (j / 64 % 2 * 4);
                const int hi = byte(128 + j / 128 * 32 + j % 32) >> (j / 32 % 4 * 2);
                const int q = (lo & 15) + 16 * (hi & 3) - 32;
                const float w = float(half) * (q * int8_t(p[16 + j / 16 * 8 + lane]));
                weights[b * 256 + j] = w;
                norm += double(w) * w;
            }
        }
        // Clip outliers to use all eight codes. Clipping is charged to
        // the measured residual just like rounding.
        const float alpha = float(0.6 * std::sqrt(norm / 2048));
        double error = 0;
        for (int j = 0; j < 2048; j += 128) {
            for (int i = 0; i < 16; ++i) {
                int q[8];
                for (int g = 0; g < 8; ++g) {
                    const double w = weights[j + 16 * g + i];
                    const int c = alpha ? std::clamp(int(std::nearbyint(w / alpha)), -4, 3) : 0;
                    const double r = w - c * double(alpha);
                    error += r * r;
                    q[g] = c + 4;
                }
                codes[i] = q[0] | q[1] << 3 | (q[6] & 3) << 6;
                codes[16 + i] = q[2] | q[3] << 3 | (q[7] & 3) << 6;
                codes[32 + i] = q[4] | q[5] << 3 | (q[6] & 4) << 4 | (q[7] & 4) << 5;
            }
            codes += 48;
        }
        // Each weight is exact (11 + 13 significant bits). For a block,
        // rounding I, d_w*d_x, their product and <=8 FP32 additions gives
        // gamma_11 < 2^-20 times sum |w_j*x_j| <= ||w|| ||x||.
        // 2^-16 also covers the FP64 screen and norm errors. Store the
        // coefficient only, since epsilon must scale with the query norm.
        meta[row] = {alpha, up_norm(error), up_norm(norm) * 0x1p-16f};
    }
    return true;
}

// Refine at the smallest contiguous unit of the original interleave.
// A seed panel supplies two distinct witnesses, even for a tied winner.
static bool select3(const OxePlane *head, int begin, int end, Lane &lane, int seed,
                    int *survivors = nullptr) {
    if (!supported() || begin < 0 || end > head->w.rows || begin >= end || end - begin < 2)
        return false;
    for (int i = 0; i < lane.count; ++i)
        if (lane.requested[i].id < begin || lane.requested[i].id >= end)
            return false;
    double norm = 0;
    for (int b = 0; b < 8; ++b) {
        const auto &x = lane.x[b];
        const double d = std::abs(double(x.d));
        // Nonzero half scales are >=2^-24. Keep every nonzero block
        // product normal and even the largest possible sum finite.
        if (!std::isfinite(d) || d > 0x1p60 || (d && d < 0x1p-80))
            return false;
        int sq = 0;
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int j = 0; j < 16; ++j) {
                int a = x.qs[16 * g + j];
                sum += a;
                sq += a * a;
            }
            if (d && sum != x.bsums[g])
                return false;
        }
        norm += sq * d * d;
    }
    const double length = up_norm(norm);
    const auto codes = reinterpret_cast<const uint8_t *>(head->w.high);
    const auto meta = reinterpret_cast<const Meta3 *>(codes + head->w.rows * 768);
    std::fill_n(lane.best, 2, Hit{-INFINITY, -1});
    float scores[8], floor = -INFINITY;
    auto exact = [&](int panel) { oxe_w12_q6(2048, scores, head->original + panel * 1680, lane.x, 8); };
    if (seed >= 0 && seed < head->w.rows) {
        exact(seed & ~7);
        Hit top[2] = {{-INFINITY, -1}, {-INFINITY, -1}};
        for (int j = 0; j < 8; ++j)
            insert(top, 2, {scores[j], j});
        floor = top[1].score;
    }
#ifdef __linux__
    const auto upper_fn = oxe_plane3_oryon() ? oxe_plane3_upper_keep : oxe_plane3_upper;
#else
    const auto upper_fn = oxe_plane3_upper;
#endif
    for (int p = begin & ~7; p < end; p += 8) {
        bool loaded = false;
        if (lane.shared)
            floor = lane.shared->exchange_max(std::max(floor, lane.best[1].score));
        for (int id = std::max(p, begin); id < std::min(p + 8, end); ++id) {
            const double u = upper_fn(codes + id * 768, lane.x, meta + id, length);
            bool watched = false;
            for (int j = 0; j < lane.count; ++j)
                watched |= lane.requested[j].id == id;
            if (!watched && std::nextafter(u, INFINITY) < std::max(floor, lane.best[1].score))
                continue;
            if (survivors)
                ++*survivors;
            if (!loaded)
                exact(p);
            loaded = true;
            const float score = scores[id - p];
            insert(lane.best, 2, {score, id});
            for (int j = 0; j < lane.count; ++j)
                if (lane.requested[j].id == id)
                    lane.requested[j].score = score;
        }
    }
    return true;
}
