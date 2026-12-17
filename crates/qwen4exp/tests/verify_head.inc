// Included by plane_head.cpp. Independent GGUF Q5_K decode and x8 interleave.
// On ARM also check the interleave and every score against vendored ggml.
static int scale5(const uint8_t *s, int g, int m) {
    if (g < 4)
        return s[g + 4 * m] & 63;
    return ((s[g + 4] >> (4 * m)) & 15) | ((s[g - 4 + 4 * m] >> 6) << 4);
}
static void write5(uint8_t *s, int g, int m, int v) {
    if (g < 4)
        s[g + 4 * m] |= v;
    else {
        s[g + 4] |= (v & 15) << (4 * m);
        s[g - 4 + 4 * m] |= (v >> 4) << 6;
    }
}
static vector<uint8_t> pack5(const vector<uint8_t> &raw, int n) {
    vector<uint8_t> packed(raw.size());
    for (int id = 0; id < n; ++id)
        for (int b = 0; b < 8; ++b) {
            auto *p = raw.data() + (id * 8 + b) * 176;
            auto *w = packed.data() + (id / 8 * 8 + b) * 1408;
            int r = id % 8;
            for (int i = 0; i < 4; ++i)
                w[16 * (i / 2) + 2 * r + i % 2] = p[i];
            for (int g = 0; g < 8; ++g)
                for (int m = 0; m < 2; ++m)
                    write5(w + 32 + 12 * g, r, m, scale5(p + 4, g, m));
            for (int i = 0; i < 160; ++i)
                w[128 + i / 8 * 64 + r * 8 + i % 8] = p[16 + i];
        }
#ifdef __aarch64__
    vector<uint8_t> actual(raw.size());
    CHECK(!oxe_repack_q5_K_8x8(raw.data(), actual.data(), n, 2048));
    CHECK(actual == packed);
#endif
    return packed;
}
static float reference5(const uint8_t *p, const Activation *x) {
    float y = 0;
    for (int b = 0; b < 8; ++b, p += 176) {
        _Float16 scales[2];
        std::memcpy(scales, p, 4);
        int bias = 0;
        for (int g = 0; g < 8; ++g) {
            int dot = 0;
            for (int j = 0; j < 32; ++j) {
                int q = ((p[48 + 32 * (g / 2) + j] >> (4 * (g % 2))) & 15) + 16 * ((p[16 + j] >> g) & 1);
                dot += q * x[b].qs[32 * g + j];
                bias += scale5(p + 4, g, 1) * x[b].qs[32 * g + j];
            }
            y = std::fma(float(scales[0]) * x[b].d, float(scale5(p + 4, g, 0) * dot), y);
            if (g % 2) {
                y = q5_bias(y, float(scales[1]) * x[b].d, bias);
                bias = 0;
            }
        }
    }
    return y;
}

// Optional replay uses the Qwen3-0.6B capture described in plane_survival.py.
// Left pad its 1024 columns with zeros for the 2048-column Q5_K path.
// Requantize each 256-value block symmetrically with codes 0..30.
static void requant5(const uint8_t *src, uint8_t *dst) {
    float values[256], peak = 0;
    _Float16 d;
    std::memcpy(&d, src + 208, 2);
    for (int j = 0; j < 256; ++j) {
        int lo = (src[j / 128 * 64 + j % 64] >> (4 * (j / 64 % 2))) & 15;
        int hi = (src[128 + j / 128 * 32 + j % 32] >> (2 * (j / 32 % 4))) & 3;
        values[j] = float(d) * int8_t(src[192 + j / 16]) * (lo + 16 * hi - 32);
        peak = std::max(peak, std::abs(values[j]));
    }
    _Float16 step5 = _Float16(peak / 15);
    std::memcpy(dst, &step5, 2);
    std::memcpy(dst + 2, &step5, 2);
    for (int g = 0; g < 8; ++g) {
        write5(dst + 4, g, 0, 1);
        write5(dst + 4, g, 1, 15);
        for (int j = 0; j < 32; ++j) {
            int v =
                step5 ? std::clamp(15 + int(std::nearbyint(values[g * 32 + j] / float(step5))), 0, 30) : 15;
            dst[16 + j] |= (v >> 4) << g;
            dst[48 + g / 2 * 32 + j] |= (v & 15) << (4 * (g % 2));
        }
    }
}

static void verify_heads(const char *model = nullptr, const char *hidden = nullptr) {
    std::mt19937 rng(910);
    const int n = model ? 4096 : 256;
    const int nb = model ? 4 : 8;
    std::ifstream weights, activations;
    if (model) {
        weights.open(model, std::ios::binary);
        weights.seekg(5956288);
        activations.open(hidden, std::ios::binary);
    }
    auto scratch = std::make_unique<Scratch>();
    for (int mode = 0; mode < (model ? 1 : 3); ++mode) {
        Fixture f(n, nb);
        vector<uint8_t> raw(n * 8 * 176);
        if (model) {
            CHECK(weights.read((char *)f.raw.data(), f.raw.size()));
            for (int id = 0; id < n; ++id)
                for (int b = 0; b < 4; ++b)
                    requant5(f.raw.data() + (id * 4 + b) * 210, raw.data() + (id * 8 + 4 + b) * 176);
        } else {
            for (auto &v : raw)
                v = rng();
            for (auto &v : f.raw)
                v = rng();
            for (int i = 0; i < n * 8; ++i) {
                const int e = mode == 1 && i / 8 % 37 == 0 ? 8 : 0;
                for (int j : {1, 3})
                    raw[i * 176 + j] = 0x18 + e + rng() % 5;
                f.raw[i * 210 + 209] = 0x18 + e + rng() % 5;
            }
            if (mode == 2) {
                std::fill(raw.begin(), raw.end(), 0);
                std::fill(f.raw.begin(), f.raw.end(), 0);
            }
        }
        f.prepare();
        auto packed = pack5(raw, n);
        Q5Traffic q5;
        uint64_t skipped6 = 0, total = 0;
        for (int nl = 1; nl <= 8; ++nl) {
            vector<Activation> x(nl * 8);
            vector<Lane> lanes(nl);
            vector<Hit> hits(2 * nl), watch(nl);
            for (int l = 0; l < nl; ++l) {
                for (int b = 8 - nb; b < 8; ++b) {
                    auto &a = x[l * 8 + b];
                    if (model) {
                        float data[256];
                        CHECK(activations.read((char *)data, sizeof(data)));
                        a = quant(data);
                    } else {
                        for (auto &v : a.qs)
                            v = int8_t(rng());
                        a.d = (rng() % 2 ? 1 : -1) * float(1 + rng() % 127) / 4096;
                        sums(a);
                    }
                }
                watch[l] = {NAN, int(rng() % n)};
                lanes[l] = {x.data() + 8 * l, hits.data() + 2 * l, &watch[l], 1};
            }
            CHECK(!select_q5(packed.data(), n, 1, n, lanes.data(), nl, q5));
            const float saved = x[7].d;
            x[7].d = INFINITY;
            CHECK(!select_q5(packed.data(), n, 0, n, lanes.data(), nl, q5));
            x[7].d = saved;
            CHECK(select_q5(packed.data(), n, 0, n, lanes.data(), nl, q5));
#ifdef __aarch64__
            vector<float> wide(n * nl);
            vector<float *> outputs(nl);
            vector<const void *> inputs(nl);
            for (int l = 0; l < nl; ++l) {
                outputs[l] = wide.data() + l * n;
                inputs[l] = lanes[l].x;
            }
            CHECK(oxe_vl_gemv(5, 2048, outputs.data(), packed.data(), inputs.data(), nl, n));
#endif
            for (int l = 0; l < nl; ++l) {
                auto &lane = lanes[l];
                vector<float> scores(n);
                for (int i = 0; i < n; ++i)
                    scores[i] = reference5(raw.data() + i * 1408, lane.x);
#ifdef __aarch64__
                vector<float> actual(n);
                ggml_gemv_q5_K_8x8_q8_K(2048, actual.data(), 0, packed.data(), lane.x, 1, n);
                CHECK(!std::memcmp(actual.data(), scores.data(), n * 4));
                CHECK(!std::memcmp(outputs[l], scores.data(), n * 4));
#endif
                verify(scores.data(), n, lane.best, 2);
                CHECK(same(scores[watch[l].id], watch[l].score));
                lane.x += 8 - nb;
                f.exhaustive(lane.x, scores.data(), 0, n);
                Traffic traffic;
                CHECK(plane_head::select(f.w, 0, n, &lane, 1, 2, *scratch, traffic));
                verify(scores.data(), n, lane.best, 2);
                CHECK(same(scores[watch[l].id], watch[l].score));
                skipped6 += (traffic.high_blocks - traffic.low_blocks) / nb;
                total += n;
            }
        }
        const auto skipped5 = q5.skipped_tails;
        printf("Q5 final superblock low bits skipped %llu/%llu (%.4f%%)\n",
               (unsigned long long)q5.skipped_blocks, (unsigned long long)total,
               100. * q5.skipped_blocks / total);
        printf("%s T=1..8 rows=%llu skipped Q5 tail=%llu (%.4f%%) Q6 residual=%llu (%.4f%%)\n",
               model       ? "replay"
               : mode == 0 ? "uniform"
               : mode == 1 ? "heavy"
                           : "ties",
               (unsigned long long)total, (unsigned long long)skipped5, 100. * skipped5 / total,
               (unsigned long long)skipped6, 100. * skipped6 / total);
        if (mode != 2)
            CHECK(q5.skipped_blocks && skipped5 && skipped6);
        else
            CHECK(!skipped5 && !skipped6);
    }
}
