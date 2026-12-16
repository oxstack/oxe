extern "C" Rows lab_q2k;
static void q2k(FILE *rows) {
    using plane_head::Activation;
    static Activation act[8];
    static uint8_t w[4096][8][84];
    for (auto &row : w)
        for (auto &block : row) {
            for (auto &byte : block) byte = rng();
            for (int j : {81,83}) block[j] = 0x18 + rng()%32;
        }
    for (int i = 3072; i < 4096; ++i) requant(rows, nullptr, w[i][0]);
    const auto *a = reinterpret_cast<const uint8_t *>(act);
    float out[3][256];
    Rows *fn[] = {gcc_rows, clang_rows, lab_q2k};
    auto run = [&](int v, int j) {
        float *y = out[v];
        fn[v](10, 2048, w[(j%16)*256][0], 256, &a, &y, 1);
    };
    for (int i = 0; i < 64; ++i) {
        for (auto &b : act) {
            b.d = (int(rng()%65536)-32768)/1048576.f;
            memset(b.bsums, 0, sizeof(b.bsums));
            for (int j = 0; j < 256; ++j) {
                b.qs[j] = int(rng()%256)-128;
                b.bsums[j/16] += b.qs[j];
            }
        }
        for (int v = 0; v < 3; ++v) {
            run(v, i);
            if (memcmp(out[v], out[0], sizeof(out[0]))) {
                fprintf(stderr, "Q2_K mismatch at trial %d variant %d\n", i, v);
                exit(1);
            }
        }
    }
    bench("q2k", 3, 128, 256*8, 84+292, run);
}
