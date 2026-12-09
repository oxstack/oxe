// pf_expert_iq3s: 8-token SMMLA tiles for IQ3_S R4 expert matrices (gate/up/down).
//
// Exactness: ggml_vec_dot_iq3_s_q8_K / gemv_iq3_s_r4 / gemm4_iq3_s_r4 compute per (row, token):
//   per 256-block: sumi = sum_{ib=0..7} dot32(signed_grid, q8) * (1 + 2 * nibble_scale)   (exact int32)
//                  sumf = fma(f32(sumi), f32(d_w) * d_x, sumf)                             (one fmadd per block)
// = pf_tile8x4_two with nsub = 8, sub_steps = 4, fused = 1. Bitwise equal to ggml_vec_dot_iq3_s_q8_K.
// Compiled with -ffp-contract=off; the one fma is explicit in pf_tile8x4_two.
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "expert-r4.h"
#include "pf_kernels.h"

#include <arm_neon.h>
#include <string.h>

// one group of 4 IQ3_S R4 rows (nb block_iq3_s_r4) -> wc [ne00 / 8 steps][4 rows][8], wsc [nb][8][4], wd [nb][4]
static void pf_iq3s_r4_decode(const block_iq3_s_r4 * b, int64_t nb, int8_t * wc, int16_t * wsc, float * wd) {
    const uint32_t * grid = iq3s_grid;
    for (int64_t i = 0; i < nb; ++i) {
        vst1q_f32(wd + i * 4, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b[i].d))));
        for (int p = 0; p < 4; ++p) {
            for (int r = 0; r < 4; ++r) {
                const int sc = b[i].scales[4 * p + r];
                wsc[(i * 8 + 2 * p) * 4 + r]     = (int16_t) (1 + 2 * (sc & 15));
                wsc[(i * 8 + 2 * p + 1) * 4 + r] = (int16_t) (1 + 2 * (sc >> 4));
            }
        }
        for (int ib = 0; ib < 8; ++ib) {
            const block_iq3_s_r4_sub * s = &b[i].sub[ib];
            for (int r = 0; r < 4; ++r) {
                const uint8_t * qr = s->qs + 8 * r;
                const uint32_t qh = s->qh[r];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i0 = (uint32_t) qr[2 * l]     | (((qh >> (2 * l))     & 1u) << 8);
                    const uint32_t i1 = (uint32_t) qr[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8);
                    const uint64_t g64 = (uint64_t) grid[i0] | ((uint64_t) grid[i1] << 32);
                    const uint8x8_t g = vcreate_u8(g64);
                    const uint8x8_t m = vtst_u8(vdup_n_u8(s->sg[4 * r + l]), vcreate_u8(0x8040201008040201ull));
                    vst1_u8((uint8_t *) wc + ((size_t) (i * 32 + ib * 4 + l) * 32 + r * 8), vsub_u8(veor_u8(g, m), m));
                }
            }
        }
    }
}

size_t pf_expert_iq3s_scratch(int64_t ne00, int64_t nrows) {
    const size_t g = (size_t) nrows / 4, nb = (size_t) ne00 / QK_K;
    return g * ((size_t) ne00 * 4 + nb * 8 * 4 * sizeof(int16_t) + nb * 4 * sizeof(float)) + 64;
}

void pf_expert_iq3s_rows(int64_t ne00, const void * vx, int64_t nrows, const int8_t * xc, const float * xd, int64_t ngroups,
                         float * const * s, void * scratch) {
    const int64_t nb = ne00 / QK_K, ng = nrows / 4;
    float * wd = (float *) scratch;
    int16_t * wsc = (int16_t *) (wd + (size_t) ng * nb * 4);
    int8_t * wc = (int8_t *) (wsc + (size_t) ng * nb * 8 * 4);
    for (int64_t x = 0; x < ng; ++x) {
        pf_iq3s_r4_decode((const block_iq3_s_r4 *) vx + x * nb, nb, wc + (size_t) x * ne00 * 4, wsc + (size_t) x * nb * 32, wd + (size_t) x * nb * 4);
    }
    for (int64_t g = 0; g < ngroups; ++g) {
        const int8_t * gx = xc + (size_t) g * ne00 * 8;
        const float * gd = xd + (size_t) g * nb * 8;
        float * const * gs = s + g * 8;
        for (int64_t x = 0; x < ng; ++x) {
            float tile[32];
            pf_tile8x4_two(gx, wc + (size_t) x * ne00 * 4, wsc + (size_t) x * nb * 32, (size_t) nb, 8, 4, gd, wd + (size_t) x * nb * 4, tile, 4, 1);
            for (int t = 0; t < 8; ++t) {
                if (gs[t]) vst1q_f32(gs[t] + 4 * x, vld1q_f32(tile + 4 * t));
            }
        }
    }
}
