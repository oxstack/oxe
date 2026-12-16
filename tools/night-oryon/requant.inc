// Derive Q2 test rows from real Q8_0 tensor values. These are lab fixtures,
// not checkpoint calibration. 64 Q8_0 blocks yield one 2048-element row.
static void requant(FILE *f, uint8_t *q20, uint8_t *q2k) {
    float values[2048];
    for (int b = 0; b < 64; ++b) {
        __fp16 d;
        int8_t q[32];
        if (fread(&d, 2, 1, f) != 1 || fread(q, 1, 32, f) != 32) exit(2);
        for (int i = 0; i < 32; ++i) values[32*b+i] = float(d)*q[i];
    }
    if (q20) {
        memset(q20, 0, 576);
        for (int b = 0; b < 32; ++b, q20 += 18) {
            auto *v = values + 64*b;
            float d = 0;
            for (int j = 0; j < 64; ++j) d = std::max(d, std::abs(v[j]));
            __fp16 h = d;
            memcpy(q20, &h, 2);
            for (int j = 0; j < 64; ++j) {
                int c = d ? int(std::round(v[j]/d))+1 : 1;
                q20[2+j/4] |= c << (2*(j%4));
            }
        }
    }
    if (q2k) {
        memset(q2k, 0, 672);
        for (int b = 0; b < 8; ++b, q2k += 84) {
            auto *v = values + 256*b;
            float d = 0;
            for (int j = 0; j < 256; ++j) d = std::max(d, std::abs(v[j]));
            __fp16 scales[2] = {__fp16(d/1.5f), __fp16(d)};
            memcpy(q2k+80, scales, 4);
            memset(q2k, 0x11, 16);
            for (int j = 0; j < 256; ++j) {
                int c = d ? int(std::round(1.5f*(v[j]/d+1))) : 0;
                q2k[16+32*(j/128)+j%32] |= c << (2*((j/32)%4));
            }
        }
    }
}
