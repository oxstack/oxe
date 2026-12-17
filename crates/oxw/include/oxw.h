// OXW1 scalar reference for Metal and portable C++17 (including AArch64).
// Use strict math, disable contraction. Caller supplies a full validated tile.
#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define OXW_PTR device const uchar *
inline float oxw_half(OXW_PTR p) {
    return float(as_type<half>(ushort(p[0] | (ushort(p[1]) << 8))));
}
constant int oxw_iq[16] =
#else
#include <cmath>
#define OXW_PTR const unsigned char *
inline float oxw_half(OXW_PTR p) {
    int h = p[0] + 256 * p[1], e = (h >> 10) & 31, m = h & 1023;
    float v =
        e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m + (e ? 1024 : 0)), e ? e - 25 : -24);
    return h & 32768 ? -v : v;
}
inline constexpr int oxw_iq[16] =
#endif
    {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline float oxw_value(OXW_PTR p, int layout, int r, int i) {
    if (layout >= 4) {
        int q = p[64 * (i / 8) + 8 * r + i % 8];
        if (layout == 5)
            return oxw_half(p + 512 + 2 * r) * (q == 255 ? -1 : q);
        int s = p[2048 + 16 * r + i / 16];
        return oxw_half(p + 2176 + 4 * r) * (s & 15) * q - oxw_half(p + 2178 + 4 * r) * (s >> 4);
    }
    int j = i / 32, x = i % 32, lane = 16 * r + i % 16;
    if (layout == 3) {
        int q = (p[128 * j + lane] >> (4 * (x / 16))) & 15;
        return oxw_half(p + 1088 + 2 * r) * (int(p[1024 + 8 * j + r]) - 32) * oxw_iq[q];
    }
    int col = 128 * (x / 16) + lane;
    int q = (p[256 * (j / 2) + col] >> (4 * (j % 2))) & 15;
    if (layout == 2)
        q += 16 * ((p[1024 + col] >> j) & 1);
    int b = layout == 2 ? 1280 : 1024;
    return oxw_half(p + b + 128 + 4 * r) * p[b + 8 * j + r] * q -
           oxw_half(p + b + 130 + 4 * r) * p[b + 64 + 8 * j + r];
}
#undef OXW_PTR
