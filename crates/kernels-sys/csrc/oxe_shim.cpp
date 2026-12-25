// Hand-written shim (not upstream). Includes the vendored C++ subset in this translation
// unit so the static make_block_* interleavers can be wrapped with row loops identical to
// ggml's repack_<t>_to_<t>_8_bl (minus the ggml_tensor plumbing), and adds small helpers
// used by the M0 timing runner.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#ifdef M1_PACKED_TILES
// Retain the packed GEMV-order folds. dotprod.h supplies both matrix
// intrinsics using SDOT, without enabling the ISA extension in Clang.
#define __ARM_FEATURE_MATMUL_INT8 1
#endif
#include "repack_subset.cpp"

// NR rows interleaved, blocks of QK values, interleave block IB bytes.
template <typename SRC, typename DST, DST (*MAKE)(SRC *, unsigned int), int NR, int QK, int IB>
static int oxe_repack_rows(const void * src_v, void * dst_v, int64_t nrows, int64_t k) {
    if (!src_v || !dst_v || nrows <= 0 || k <= 0 || nrows % NR != 0 || k % QK != 0) {
        return -1;
    }
    static_assert(sizeof(DST) == NR * sizeof(SRC));
    const auto * src = static_cast<const unsigned char *>(src_v);
    auto * dst = static_cast<unsigned char *>(dst_v);
    const int64_t nblocks = k / QK;
    if (uint64_t(nrows) > PTRDIFF_MAX / sizeof(SRC) / uint64_t(nblocks)) return -1;
    SRC tmp[NR];
    // same loop as repack_q4_K_to_q4_K_8_bl / repack_q6_K_to_q6_K_8_bl / repack_q3_K_to_q3_K_8_bl /
    // repack_q5_K_to_q5_K_8_bl (NR 8, IB 8) and repack_q8_0_to_q8_0_4_bl (NR 4, IB 8)
    for (int64_t b = 0; b < nrows; b += NR) {
        for (int64_t x = 0; x < nblocks; x++) {
            for (int i = 0; i < NR; i++) {
                std::memcpy(&tmp[i], src + (x + i * nblocks) * sizeof(SRC), sizeof(SRC));
            }
            const DST block = MAKE(tmp, IB);
            std::memcpy(dst, &block, sizeof block);
            dst += sizeof block;
        }
        src += NR * nblocks * sizeof(SRC);
    }
    return 0;
}

extern "C" {

#if defined(KERNELS_SYS_WAVE4_KV) && !defined(NO_ASM_KERNELS)
void oxe_w4_q8k(const float *, void *, int64_t);
void oxe_w4_q80(const float *, void *, int64_t);
void oxe_w4_q40(const float *, void *, int64_t);
#endif

void oxe_ref_quantize_mat_q8_K_4x8(const float *, void *, int64_t);
void oxe_quantize_mat_q8_K_4x8(const float * x, void * y, int64_t k) {
#if defined(KERNELS_SYS_WAVE4_KV) && !defined(NO_ASM_KERNELS)
    static_assert(sizeof(block_q8_Kx4) == 1168);
    oxe_w4_q8k(x, y, k);
#else
    oxe_ref_quantize_mat_q8_K_4x8(x, y, k);
#endif
}

void oxe_quantize_mat_q8_0_4x8(const float * x, void * y, int64_t k) {
#if defined(KERNELS_SYS_WAVE4_KV) && !defined(NO_ASM_KERNELS)
    static_assert(sizeof(block_q8_0x4) == 136);
    oxe_w4_q80(x, y, k);
#else
    ggml_quantize_mat_q8_0_4x8(x, y, k);
#endif
}

// Four half scales then two groups of four 8-byte nibble strings.
// Round the product before adding the bias (no contraction).
void oxe_quantize_mat_q4_0_4x8(const float * x, uint8_t * y, int64_t k) {
#if defined(KERNELS_SYS_WAVE4_KV) && !defined(NO_ASM_KERNELS)
    oxe_w4_q40(x, y, k);
#else
    for (int64_t b = 0; b < k; b += 32, y += 72) {
        for (int r = 0; r < 4; ++r) {
            const float * p = x + r * k + b;
            float peak = 0;
            for (int j = 0; j < 32; ++j)
                if (fabsf(p[j]) > fabsf(peak)) peak = p[j];
            const float d = peak / -8.f;
            const __fp16 h = (__fp16) d;
            memcpy(y + 2*r, &h, 2);
            const float inv = d ? 1.f / d : 0.f;
            auto code = [inv](float v) {
                volatile float product = v * inv;
                return (uint8_t) fminf(15.f, fmaxf(0.f, product + 8.5f));
            };
            for (int j = 0; j < 16; ++j)
                y[8 + 32*(j/8) + 8*r + j%8] = code(p[j]) | (code(p[j+16]) << 4);
        }
    }
#endif
}

size_t oxe_sizeof_block_q8_K(void) { return sizeof(block_q8_K); }
size_t oxe_sizeof_block_q3_K(void) { return sizeof(block_q3_K); }
size_t oxe_sizeof_block_q4_K(void) { return sizeof(block_q4_K); }
size_t oxe_sizeof_block_q6_K(void) { return sizeof(block_q6_K); }
size_t oxe_sizeof_block_q3_Kx8(void) { return sizeof(block_q3_Kx8); }
size_t oxe_sizeof_block_q4_Kx8(void) { return sizeof(block_q4_Kx8); }
size_t oxe_sizeof_block_q6_Kx8(void) { return sizeof(block_q6_Kx8); }
size_t oxe_sizeof_block_q5_K(void) { return sizeof(block_q5_K); }
size_t oxe_sizeof_block_q5_Kx8(void) { return sizeof(block_q5_Kx8); }
size_t oxe_sizeof_block_q8_0(void) { return sizeof(block_q8_0); }
size_t oxe_sizeof_block_q8_0x4(void) { return sizeof(block_q8_0x4); }

int oxe_repack_q4_K_8x8(const void * src, void * dst, int64_t nrows, int64_t k) {
    return oxe_repack_rows<block_q4_K, block_q4_Kx8, make_block_q4_Kx8, 8, QK_K, 8>(src, dst, nrows, k);
}
int oxe_repack_q6_K_8x8(const void * src, void * dst, int64_t nrows, int64_t k) {
    return oxe_repack_rows<block_q6_K, block_q6_Kx8, make_block_q6_Kx8, 8, QK_K, 8>(src, dst, nrows, k);
}
int oxe_repack_q5_K_8x8(const void * src, void * dst, int64_t nrows, int64_t k) {
    return oxe_repack_rows<block_q5_K, block_q5_Kx8, make_block_q5_Kx8, 8, QK_K, 8>(src, dst, nrows, k);
}
int oxe_repack_q8_0_4x8(const void * src, void * dst, int64_t nrows, int64_t k) {
    return oxe_repack_rows<block_q8_0, block_q8_0x4, make_block_q8_0x4, 4, QK8_0, 8>(src, dst, nrows, k);
}
int oxe_repack_q3_K_8x8(const void * src, void * dst, int64_t nrows, int64_t k) {
    return oxe_repack_rows<block_q3_K, block_q3_Kx8, make_block_q3_Kx8, 8, QK_K, 8>(src, dst, nrows, k);
}

#if defined(KERNELS_SYS_WAVE2) && !defined(NO_ASM_KERNELS)
static_assert(sizeof(block_q8_K) == 292 && sizeof(block_q8_0) == 34);
extern void oxe_w2_rms_q8k(const float *, const float *, void *, int64_t, float *, float);
extern void oxe_w2_q8k(const float *, void *, int64_t);
#endif
void oxe_quantize_row_q8_K(const float * x, void * y, int64_t k) {
#if defined(KERNELS_SYS_WAVE2) && !defined(NO_ASM_KERNELS)
    oxe_w2_q8k(x, y, k);
#elif defined(__ARM_NEON)
    block_q8_K * out = (block_q8_K *) y;
    const int64_t nb = k / QK_K;
    const int32x4_t v127 = vdupq_n_s32(127);
    for (int64_t i = 0; i < nb; ++i) {
        const float * xb = x + i * QK_K;
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = m0, m2 = m0, m3 = m0;
        for (int j = 0; j < QK_K; j += 16) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xb + j +  0)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xb + j +  4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xb + j +  8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xb + j + 12)));
        }
        const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        if (amax == 0.0f) {
            out[i].d = 0.0f;
            memset(out[i].qs, 0, QK_K);
            memset(out[i].bsums, 0, sizeof(out[i].bsums));
            continue;
        }
        // Match quantize_row_q8_K_ref's exact sign (first element achieving amax).
        float max = amax;
        const float32x4_t vamax = vdupq_n_f32(amax);
        for (int j = 0; j < QK_K; j += 4) {
            const float32x4_t v = vld1q_f32(xb + j);
            if (vmaxvq_u32(vceqq_f32(vabsq_f32(v), vamax)) != 0u) {
                for (int l = 0; l < 4; ++l) {
                    if (fabsf(xb[j + l]) == amax) { max = xb[j + l]; goto found_max; }
                }
            }
        }
    found_max:;
        const float iscale = -127.0f / max;
        const float32x4_t vis = vdupq_n_f32(iscale);
        const float32x4_t vmagic = vdupq_n_f32(12582912.0f);
        const int32x4_t vmask = vdupq_n_s32(0x007fffff);
        const int32x4_t vbias = vdupq_n_s32(0x00400000);
        // Bit-for-bit identical to GCC -ffp-contract=fast `nearest_int(iscale * x[j])`:
        // single-rounding FMA `iscale * x[j] + 12582912.0f` followed by mantissa extraction.
        for (int j = 0; j < QK_K; j += 16) {
            const int32x4_t q0 = vminq_s32(vsubq_s32(vandq_s32(vreinterpretq_s32_f32(vfmaq_f32(vmagic, vld1q_f32(xb + j +  0), vis)), vmask), vbias), v127);
            const int32x4_t q1 = vminq_s32(vsubq_s32(vandq_s32(vreinterpretq_s32_f32(vfmaq_f32(vmagic, vld1q_f32(xb + j +  4), vis)), vmask), vbias), v127);
            const int32x4_t q2 = vminq_s32(vsubq_s32(vandq_s32(vreinterpretq_s32_f32(vfmaq_f32(vmagic, vld1q_f32(xb + j +  8), vis)), vmask), vbias), v127);
            const int32x4_t q3 = vminq_s32(vsubq_s32(vandq_s32(vreinterpretq_s32_f32(vfmaq_f32(vmagic, vld1q_f32(xb + j + 12), vis)), vmask), vbias), v127);
            const int8x16_t q16 = vcombine_s8(
                vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3))));
            vst1q_s8(out[i].qs + j, q16);
            out[i].bsums[j / 16] = (int16_t) vaddlvq_s8(q16);
        }
        out[i].d = 1.0f / iscale;
    }
#else
    quantize_row_q8_K_ref(x, (block_q8_K *) y, k);
#endif
}

// One caller-owned 256-float tile regardless of hidden width. k is a positive
// multiple of QK_K. The fallback uses the original RMS reduction and quantizer.
void oxe_rms_q8k(const float * x, const float * w, void * y, int64_t k, float * tile, float eps) {
#if defined(KERNELS_SYS_WAVE2) && !defined(NO_ASM_KERNELS)
    oxe_w2_rms_q8k(x, w, y, k, tile, eps);
#else
    double sum = 0;
    for (int64_t i = 0; i < k; ++i) sum += (double)(x[i] * x[i]);
    const float mean = sum / k;
    const float scale = 1.f / sqrtf(mean + eps);
    for (int64_t i = 0; i < k; i += QK_K) {
        for (int j = 0; j < QK_K; ++j) tile[j] = x[i+j] * scale * w[i+j];
        oxe_quantize_row_q8_K(tile, (block_q8_K *) y + i / QK_K, QK_K);
    }
#endif
}

// f32 -> f16 row conversion (KV cache writes).
void oxe_f32_to_f16(const float * x, uint16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vcombine_f16(vcvt_f16_f32(vld1q_f32(x + i)), vcvt_f16_f32(vld1q_f32(x + i + 4)));
        vst1q_u16(y + i, vreinterpretq_u16_f16(h));
    }
    for (; i < n; i++) {
        y[i] = oxe_fp32_to_fp16(x[i]);
    }
}

} // extern "C"

// ---- M3.2 batched prefill helpers (hand-written glue around the vendored templates)
extern "C" {

// ggml_repack_interleave_q8_rows_x4<8, Q8_K>: 4 from_float q8_K rows -> one block_q8_Kx4 tile
// (repack.cpp forward_mul_mat_id, gemm path).
void oxe_interleave_q8_K_rows_x4(const void * const rows[4], void * out, int64_t n_per_row) {
    ggml_repack_interleave_q8_rows_x4<8, GGML_TYPE_Q8_K>(rows, out, n_per_row);
}
// ggml_repack_interleave_q8_rows_x4<8, Q8_0> (the q8_0_4x8 trait has INTER_SIZE 8).
void oxe_interleave_q8_0_rows_x4(const void * const rows[4], void * out, int64_t n_per_row) {
    ggml_repack_interleave_q8_rows_x4<8, GGML_TYPE_Q8_0>(rows, out, n_per_row);
}
size_t oxe_sizeof_block_q8_Kx4(void) { return sizeof(block_q8_Kx4); }

} // extern "C"

// ---- moe-prefill: multi-token SMMLA tiles (bitwise equal to the vendored gemm kernels)
#include "oxe_pf_tiles.inc"

#if defined(__linux__) && defined(__aarch64__)
// cpu0 can be either cluster. Ignore MIDR variant and revision and keep the
// normal i8mm policy if the kernel does not expose the identification file.
static unsigned long oxe_linux_part() {
    static const unsigned long id = [] {
        auto *file = std::fopen("/sys/devices/system/cpu/cpu0/regs/identification/midr_el1", "r");
        if (!file) return 0UL;
        unsigned long midr = 0;
        const int read = std::fscanf(file, "%lx", &midr);
        std::fclose(file);
        return read == 1 ? midr & 0xff00fff0UL : 0UL;
    }();
    return id;
}
extern "C" bool oxe_snapdragon() { return (oxe_linux_part() >> 24) == 0x51; }
extern "C" bool oxe_m2_linux() {
    const auto part = oxe_linux_part();
    return part == 0x61000320 || part == 0x61000330;
}
#else
extern "C" bool oxe_snapdragon() { return false; }
#endif

// ---- verify-lane GEMVs (OD-6b): weights read and unpacked once for 2-4 lanes, bitwise the GEMV per lane
#include "oxe_vl.inc"

#ifdef M1_PACKED_TILES
// Preserve the Wave 6 shape contract while using the SDOT lane kernels.
extern "C" bool oxe_w6_q4k(int n, float *const *s, const void *w, const void *const *a, int m, int nc) {
    if (!oxe_w6_split_quant() || n <= 0 || n % 512 || n > 2048 || nc <= 0 || nc % 8 || (m != 1 && m != 4)) return false;
    return oxe_vl_gemv(4, n, s, w, a, m, nc);
}
extern "C" bool oxe_w6_q80(int n, float *const *s, const void *w, const void *const *a, int m, int nc) {
    if (n <= 0 || n % 64 || n > 2048 || nc <= 0 || nc % 4 || (m != 1 && m != 4)) return false;
    return oxe_vl_gemv(80, n, s, w, a, m, nc);
}
#endif

#ifdef M1_WAVE10
// The fused assembly leaf assumes I8MM even for narrow panels. Reuse the
// ordinary lane kernels and the same final gate/quantization for each 256 rows.
extern "C" void oxe_w10_lanes(int type, const void *gate, const void *up, const void *const *a,
                              float *const *g, float *const *u, void *const *dst, int m, int blocks) {
    const OxeGateUp gu{blocks, up, u, dst};
    const size_t stride = 32 * 8 * (type == 4 ? sizeof(block_q4_Kx8) : sizeof(block_q6_Kx8));
    for (int i = 0; i < blocks; ++i) {
        oxe_vl_gemv(type, 2048, g, static_cast<const uint8_t *>(gate) + i * stride, a, m, 256);
        oxe_vl_gemv(type, 2048, u, static_cast<const uint8_t *>(up) + i * stride, a, m, 256);
        oxe_gu_finish(gu, i, g, m);
    }
}
#endif
