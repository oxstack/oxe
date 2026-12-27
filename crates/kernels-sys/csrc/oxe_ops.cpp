// Hand-written (not upstream): the f32/f16 ops of the qwen35moe decode graph, ported from
// llama.cpp ggml-cpu at the pinned commit (see vendor/ggml-subset/PROVENANCE.md) for ONE token.
//
// Exactness rules (M1):
// - Vector helpers are ggml's own (`vec.h` / `vec.cpp`, vendored verbatim and compiled with the
//   same flags as llama.cpp's ggml-cpu: -O3 -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme).
// - Scalar loops keep the upstream expression shape, because GCC contracts a*b+c into FMA
//   (-ffp-contract=fast is the GNU default) and the result depends on the expression tree.
// - Every function names the upstream function it mirrors.
#include "ggml-cpu/vec.h"

#include <algorithm>
#include <cmath>
#include <cstring>

extern "C" {

#if defined(KERNELS_SYS_WAVE2) && !defined(NO_ASM_KERNELS)
#define KERNELS_SYS_WAVE2_ENABLED
void oxe_w2_sigmoid_f32(const float *, float *, int64_t);
void oxe_w2_half_row(const float *, ggml_fp16_t *, int64_t);
void oxe_w2_rms(const float *, const float *, float *, int64_t, float);
void oxe_w2_rope(float *, float *, const float *, int);
void oxe_w2_silu(const float *, const float *, float *, int);
using F16Steps = void(const __fp16 *const *, const __fp16 *const *, float16x8_t *, int64_t, int64_t, int);
F16Steps oxe_w4_f16_1, oxe_w4_f16_2;
using HalfPair = void(int, const ggml_fp16_t *, int64_t, int, const ggml_fp16_t *, int64_t, float *, int64_t);
HalfPair oxe_w4_half2;
// GCC contracts vsub(vmul(x, scale), max) in the production build.
// Clang rounds the product first except with the Darwin ops contraction flag. Select here so mixed CC/CXX builds
// follow the compiler that builds the intrinsics fallback.
using ChunkWeights = float(const float *, ggml_fp16_t *, int, float, float);
ChunkWeights oxe_w4_weights, oxe_w4_weights_split;
#if defined(__clang__) && !defined(__APPLE__)
static constexpr auto chunk_weights = oxe_w4_weights_split;
#else
static constexpr auto chunk_weights = oxe_w4_weights;
#endif
double oxe_w2_soft_exp(const float *, float *, int, float);
int oxe_w2_top1(const float *, int);
using QkTile = void(int, const uint8_t *, int64_t, const uint8_t *, int64_t, float *, int64_t, int64_t);
QkTile oxe_w2_qk1, oxe_w2_qk2, oxe_w2_qk3, oxe_w2_qk4;
using PvTile = void(int, const uint8_t *, int64_t, const float *, int64_t, float *, int64_t, int);
PvTile oxe_w2_pv4, oxe_w2_pv8;
#endif

#if defined(KERNELS_SYS_WAVE4_KV) && !defined(NO_ASM_KERNELS)
#define OXE_W4_KV
void oxe_w4_merge(int, const float *, int64_t, const float *, const float *, float *, int, float);
void oxe_w4_chunk4(const float *, int64_t, ggml_fp16_t *, int64_t, int, float *, float *, float);
void oxe_w4_probs(const uint16_t *, int64_t, float *, int64_t, int);
void oxe_w4_half4(int, const ggml_fp16_t *, int64_t, int, const ggml_fp16_t *, int64_t, float *, int64_t);
HalfPair oxe_w4_wide1, oxe_w4_wide2, oxe_w4_wide3;
void oxe_w4_wide4(int, const ggml_fp16_t *, int64_t, int, const ggml_fp16_t *, int64_t, float *, int64_t);
void oxe_w4_qk8(int64_t, const uint8_t *, int64_t, const void *, const float *, float *, int64_t);
void oxe_w4_pv4(int, const uint8_t *, int64_t, const float *, int64_t, float *, int64_t);
void oxe_w4_pv8(int, const uint8_t *, int64_t, const float *, int64_t, float *, int64_t);
#endif

// ggml_compute_forward_rms_norm_f32 (one row), unfused: y = x * scale
void oxe_rms_norm_f32(const float * x, float * y, int64_t ne00, float eps) {
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if (ne00 > 0) return oxe_w2_rms(x, nullptr, y, ne00, eps);
#endif
    ggml_float sum = 0.0;
    for (int64_t i00 = 0; i00 < ne00; i00++) {
        sum += (ggml_float)(x[i00] * x[i00]);
    }
    const float mean  = sum/ne00;
    const float scale = 1.0f/sqrtf(mean + eps);
    memcpy(y, x, ne00 * sizeof(float));
    ggml_vec_scale_f32(ne00, y, scale);
}

// ggml_compute_forward_rms_norm_f32 fused with GGML_OP_MUL (ggml_cpu_try_fuse_ops):
// y = x * scale * w. Numerically identical to rms_norm then mul (two roundings either way).
void oxe_rms_norm_mul_f32(const float * x, const float * w, float * y, int64_t ne00, float eps) {
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if (ne00 > 0) return oxe_w2_rms(x, w, y, ne00, eps);
#endif
    ggml_float sum = 0.0;
    for (int64_t i00 = 0; i00 < ne00; i00++) {
        sum += (ggml_float)(x[i00] * x[i00]);
    }
    const float mean  = sum/ne00;
    const float scale = 1.0f/sqrtf(mean + eps);
    for (int64_t i00 = 0; i00 < ne00; i00++) {
        y[i00] = x[i00] * scale * w[i00];
    }
}

// build_gdn_l2_norm: ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrtf(n)), in place on one row.
void oxe_gdn_l2_norm_f32(float * x, int64_t ne00, float eps) {
    const float n = ne00;
    oxe_rms_norm_f32(x, x, ne00, eps/n);
    ggml_vec_scale_f32(ne00, x, 1.0f/sqrtf(n));  // ggml_compute_forward_scale_f32, b == 0
}

void oxe_vec_scale_f32(int n, float * y, float v) { ggml_vec_scale_f32(n, y, v); }

float oxe_vec_dot_f32(int n, const float * x, const float * y) {
    float s = 0.0f;
    ggml_vec_dot_f32(n, &s, 0, x, 0, y, 0, 1);
    return s;
}

// 4-row tiled F32 GEMV: out[r] = dot(w + r*n, x) for r in [0, nrows).
// Reads x once per 4 weight rows and mirrors ggml_vec_dot_f32's exact 4-accumulator NEON
// FMA + reduction + leftover order, so every output float is bit-identical to oxe_vec_dot_f32.
void oxe_gemv_f32_4r(int n, int nrows, const float * w, const float * x, float * out) {
#if defined(GGML_SIMD) && defined(__ARM_NEON) && !defined(__ARM_FEATURE_SVE)
    const int np = (n & ~(GGML_F32_STEP - 1));
    int r = 0;
    for (; r + 4 <= nrows; r += 4) {
        const float * w0 = w + (int64_t) (r + 0) * n;
        const float * w1 = w + (int64_t) (r + 1) * n;
        const float * w2 = w + (int64_t) (r + 2) * n;
        const float * w3 = w + (int64_t) (r + 3) * n;
        GGML_F32_VEC s0[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
        GGML_F32_VEC s1[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
        GGML_F32_VEC s2[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
        GGML_F32_VEC s3[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
        for (int i = 0; i < np; i += GGML_F32_STEP) {
            for (int j = 0; j < GGML_F32_ARR; j++) {
                const GGML_F32_VEC xv = GGML_F32_VEC_LOAD(x + i + j * GGML_F32_EPR);
                s0[j] = GGML_F32_VEC_FMA(s0[j], GGML_F32_VEC_LOAD(w0 + i + j * GGML_F32_EPR), xv);
                s1[j] = GGML_F32_VEC_FMA(s1[j], GGML_F32_VEC_LOAD(w1 + i + j * GGML_F32_EPR), xv);
                s2[j] = GGML_F32_VEC_FMA(s2[j], GGML_F32_VEC_LOAD(w2 + i + j * GGML_F32_EPR), xv);
                s3[j] = GGML_F32_VEC_FMA(s3[j], GGML_F32_VEC_LOAD(w3 + i + j * GGML_F32_EPR), xv);
            }
        }
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        GGML_F32_VEC_REDUCE(f0, s0);
        GGML_F32_VEC_REDUCE(f1, s1);
        GGML_F32_VEC_REDUCE(f2, s2);
        GGML_F32_VEC_REDUCE(f3, s3);
        for (int i = np; i < n; ++i) {
            const float xi = x[i];
            f0 += w0[i] * xi;
            f1 += w1[i] * xi;
            f2 += w2[i] * xi;
            f3 += w3[i] * xi;
        }
        out[r + 0] = f0;
        out[r + 1] = f1;
        out[r + 2] = f2;
        out[r + 3] = f3;
    }
    for (; r < nrows; r++) {
        float s = 0.0f;
        ggml_vec_dot_f32(n, &s, 0, w + (int64_t) r * n, 0, x, 0, 1);
        out[r] = s;
    }
#else
    for (int r = 0; r < nrows; r++) {
        float s = 0.0f;
        ggml_vec_dot_f32(n, &s, 0, w + (int64_t) r * n, 0, x, 0, 1);
        out[r] = s;
    }
#endif
}

float oxe_vec_dot_f16(int n, const ggml_fp16_t * x, const ggml_fp16_t * y) {
    float s = 0.0f;
    ggml_vec_dot_f16(n, &s, 0, (ggml_fp16_t *) x, 0, (ggml_fp16_t *) y, 0, 1);
    return s;
}

// Fast BF16 x BF16 -> F32 dot product using ARMv8.6-A NEON vbfdotq_f32 (used by DSpark Markov rerank).
float oxe_vec_dot_bf16_bf16(int n, const uint16_t * x, const uint16_t * y) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        bfloat16x8_t a0 = vld1q_bf16(reinterpret_cast<const bfloat16_t *>(x + i));
        bfloat16x8_t b0 = vld1q_bf16(reinterpret_cast<const bfloat16_t *>(y + i));
        bfloat16x8_t a1 = vld1q_bf16(reinterpret_cast<const bfloat16_t *>(x + i + 8));
        bfloat16x8_t b1 = vld1q_bf16(reinterpret_cast<const bfloat16_t *>(y + i + 8));
        acc0 = vbfdotq_f32(acc0, a0, b0);
        acc1 = vbfdotq_f32(acc1, a1, b1);
    }
    for (; i + 8 <= n; i += 8) {
        bfloat16x8_t a0 = vld1q_bf16(reinterpret_cast<const bfloat16_t *>(x + i));
        bfloat16x8_t b0 = vld1q_bf16(reinterpret_cast<const bfloat16_t *>(y + i));
        acc0 = vbfdotq_f32(acc0, a0, b0);
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) {
        uint32_t ua = static_cast<uint32_t>(x[i]) << 16;
        uint32_t ub = static_cast<uint32_t>(y[i]) << 16;
        float fa, fb;
        memcpy(&fa, &ua, 4);
        memcpy(&fb, &ub, 4);
        s += fa * fb;
    }
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        uint32_t ua = static_cast<uint32_t>(x[i]) << 16;
        uint32_t ub = static_cast<uint32_t>(y[i]) << 16;
        float fa, fb;
        memcpy(&fa, &ua, 4);
        memcpy(&fb, &ub, 4);
        s += fa * fb;
    }
    return s;
#endif
}

// Fast BF16 x F32 -> F32 dot product using NEON shift-widen + FMA.
float oxe_vec_dot_bf16_f32(int n, const uint16_t * x, const float * y) {
#if defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t xb = vld1q_u16(x + i);
        float32x4_t xf0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(xb), 16));
        float32x4_t xf1 = vreinterpretq_f32_u32(vshll_high_n_u16(xb, 16));
        acc0 = vfmaq_f32(acc0, xf0, vld1q_f32(y + i));
        acc1 = vfmaq_f32(acc1, xf1, vld1q_f32(y + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) {
        uint32_t ua = static_cast<uint32_t>(x[i]) << 16;
        float fa;
        memcpy(&fa, &ua, 4);
        s += fa * y[i];
    }
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        uint32_t ua = static_cast<uint32_t>(x[i]) << 16;
        float fa;
        memcpy(&fa, &ua, 4);
        s += fa * y[i];
    }
    return s;
#endif
}

// ggml_cpu_fp32_to_fp16 (from_float of GGML_TYPE_F16; also the f32 -> f16 KV-cache copy)
void oxe_fp32_to_fp16_row(const float * x, ggml_fp16_t * y, int64_t n) {
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if (n > 0) oxe_w2_half_row(x, y, n);
#else
    for (int64_t i = 0; i < n; i++) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
#endif
}

void oxe_silu_f32(int n, float * y, const float * x) {
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if (n >= 4) {
        oxe_w2_silu(x, nullptr, y, n / 4);
        if (n % 4 == 0) return;
        y += n & ~3;
        x += n & ~3;
        n &= 3;
    }
#endif
    ggml_vec_silu_f32(n, y, x);
}

// ggml_swiglu_split(a = gate, b = up): y = silu(gate) * up
void oxe_swiglu_f32(int n, float * y, const float * gate, const float * up) {
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if (n >= 4) {
        oxe_w2_silu(gate, up, y, n / 4);
        if (n % 4 == 0) return;
        y += n & ~3;
        gate += n & ~3;
        up += n & ~3;
        n &= 3;
    }
#endif
    ggml_vec_swiglu_f32(n, y, gate, up);
}

// unary-ops.cpp op_sigmoid / op_softplus / op_exp, elementwise
void oxe_sigmoid_f32(int64_t n, float * y, const float * x) {
#if defined(KERNELS_SYS_WAVE2_ENABLED) && defined(__GLIBC__)
    // The 32-way exp reduction matches the glibc expf rounding contract.
    if (n >= 8) {
        oxe_w2_sigmoid_f32(x, y, n / 8);
        x += n & ~INT64_C(7);
        y += n & ~INT64_C(7);
        n &= 7;
    }
#endif
    for (int64_t i = 0; i < n; i++) {
        y[i] = 1.f / (1.f + expf(-x[i]));
    }
}
void oxe_softplus_f32(int64_t n, float * y, const float * x) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = (x[i] > 20.0f) ? x[i] : log1pf(expf(x[i]));
    }
}
float oxe_expf(float x) { return expf(x); }

// ggml_vec_sum_f32 (ggml_sum_rows on one row)
float oxe_vec_sum_f32(int n, const float * x) {
    float s = 0.0f;
    ggml_vec_sum_f32(n, &s, x);
    return s;
}

// ggml_compute_forward_soft_max_f32 for one row: dp = softmax(sp * scale + mask)
// (max_bias = 0 so slope = 1; no sinks). wp is scratch of ne00 floats. mask may be NULL.
void oxe_soft_max_f32(int ne00, float * dp, const float * sp, float scale, const float * mp_f32, float * wp) {
    const float slope = 1.0f;
    ggml_vec_cpy_f32  (ne00, wp, sp);
    ggml_vec_scale_f32(ne00, wp, scale);
    if (mp_f32) {
        for (int i = 0; i < ne00; ++i) {
            wp[i] += slope*mp_f32[i];
        }
    }
    float max = -INFINITY;
    ggml_vec_max_f32(ne00, &max, wp);
#ifdef KERNELS_SYS_WAVE2_ENABLED
    ggml_float sum = ne00 >= 4 ? oxe_w2_soft_exp(wp, dp, ne00 / 4, max) : 0.0;
    for (int i = ne00 & ~3; i < ne00; ++i) {
        dp[i] = expf(wp[i] - max);
        sum += (ggml_float) dp[i];
    }
#else
    ggml_float sum = ggml_vec_soft_max_f32(ne00, dp, wp, max);
#endif
    sum = 1.0/sum;
    ggml_vec_scale_f32(ne00, dp, sum);
}

// Greedy LM head uses the first maximum. Unlike argsort it never needs a sort.
int oxe_argmax_first(const float * x, int n) {
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if (n >= 16) {
        const int winner = oxe_w2_top1(x, n);
        if (winner >= 0) return winner;
    }
#endif
    int best = 0;
    float value = -INFINITY;
    for (int i = 0; i < n; ++i) {
        if (x[i] > value) { value = x[i]; best = i; }
    }
    return best;
}

static void exact_top_order(const float *x, int n, int k, int32_t *out, int32_t *scratch) {
    // Preserve upstream tie order. NaNs sort last so the comparator
    // remains a strict weak ordering even on non-finite input.
    for (int j = 0; j < n; j++) scratch[j] = j;
    std::sort(scratch, scratch + n, [x](int32_t a, int32_t b) {
        return x[a] > x[b] || (std::isnan(x[b]) && !std::isnan(x[a]));
    });
    for (int j = 0; j < k; j++) {
        out[j] = scratch[j];
    }
}

// ggml_argsort_top_k(x, k) on one row: std::sort of all indices by x descending, first k.
// Fast path: if the k+1 largest values are pairwise distinct and distinct from every other
// value, std::sort's order of the first k is the strict descending order, so a selection
// gives the identical result. Otherwise run the exact upstream std::sort.
void oxe_argsort_top_k_f32(const float * x, int n, int k, int32_t * out, int32_t * scratch) {
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if (k == 1 && n >= 16) {
        const int winner = oxe_w2_top1(x, n);
        if (winner >= 0) {
            out[0] = winner;
            return;
        }
    }
#endif
    // selection of the top k+1 (k small): insertion into a sorted prefix
    const int kk = std::min(n, k + 1);
    int m = 0;
    for (int i = 0; i < n; i++) {
        const float v = x[i];
        if (m == kk && !(v > x[scratch[m - 1]])) {
            continue;
        }
        int j = (m < kk) ? m++ : kk - 1;
        while (j > 0 && v > x[scratch[j - 1]]) {
            scratch[j] = scratch[j - 1];
            j--;
        }
        scratch[j] = i;
    }
    bool ties = false;
    for (int j = 1; j < m; j++) {
        ties |= !(x[scratch[j - 1]] > x[scratch[j]]);
    }
    if (m == kk && kk == k + 1) {
        // the (k+1)-th value must not tie with any value outside the selection either
        const float t = x[scratch[k]];
        int eq = 0;
        for (int i = 0; i < n; i++) {
            eq += (x[i] == t);
            ties |= std::isnan(x[i]);
        }
        ties |= eq != 1;
    }
    if (!ties) {
        for (int j = 0; j < k; j++) {
            out[j] = scratch[j];
        }
        return;
    }
    exact_top_order(x, n, k, out, scratch);
}

#if defined(KERNELS_SYS_WAVE2_ENABLED) && defined(__linux__)
// Preserve libm expf rounding even at saturation. Each of ten 16-expert
// groups keeps a maximum. Only the winning group needs updating.
void oxe_sigmoid_top16(const float *x, const float *bias, float *prob, int32_t *ids) {
    float scores[160], work[160], peaks[12];
    const auto one = vdupq_n_f32(1.f);
    const auto peak = [](const float *v) {
        return vmaxvq_f32(vmaxq_f32(vmaxq_f32(vld1q_f32(v), vld1q_f32(v+4)),
                                     vmaxq_f32(vld1q_f32(v+8), vld1q_f32(v+12))));
    };
    for (int i = 0; i < 160; i += 4) {
        const float32x4_t e = {expf(-x[i]), expf(-x[i+1]), expf(-x[i+2]), expf(-x[i+3])};
        const auto p = vdivq_f32(one, vaddq_f32(one, e));
        const auto s = bias ? vaddq_f32(p, vld1q_f32(bias+i)) : p;
        vst1q_f32(prob+i, p);
        vst1q_f32(scores+i, s);
        vst1q_f32(work+i, s);
    }
    for (int i = 0; i < 10; ++i) peaks[i] = peak(work + 16*i);
    peaks[10] = peaks[11] = -INFINITY;
    float previous = INFINITY;
    for (int j = 0; j <= 16; ++j) {
        const float best = vmaxvq_f32(vmaxq_f32(vld1q_f32(peaks),
            vmaxq_f32(vld1q_f32(peaks+4), vld1q_f32(peaks+8))));
        if (!(best < previous) || best == -INFINITY) {
            // Equal winners (including the cutoff) need the same permutation
            // as the full reference sort. Never rescore the logits.
            int32_t order[160];
            exact_top_order(scores, 160, 16, ids, order);
            return;
        }
        if (j == 16) break;
        int group = 0;
        while (peaks[group] != best) ++group;
        int index = group * 16;
        while (work[index] != best) ++index;
        ids[j] = index;
        work[index] = -INFINITY;
        peaks[group] = peak(work + 16*group);
        previous = best;
    }
}
#endif

// ggml_compute_forward_ssm_conv_f32 for one token and channels [0, nr): conv state rows are
// (nc - 1) floats per channel (the conv window minus the new column), x_new the new column.
// Writes the conv output and shifts the state (build_conv_state_store keeps the last nc-1).
//
// The rounding is made explicit instead of leaving it to the compiler: llama.cpp's build of
//     for (i0 = 0; i0 < nc; ++i0) sumf += s[i0 + i1*ncs] * c[i0 + i1*nc];
// is vectorised by GCC 16 into blocks of 4 (fmul v.4s, then four in-order scalar fadd, no
// fusion) with an fmadd tail for nc % 4 (verified by disassembling ops.cpp.o of the oracle).
void oxe_ssm_conv_step_f32(float * state, const float * x_new, const float * c, int nr, int nc, float * out) {
    float s[16];
    for (int i1 = 0; i1 < nr; ++i1) {
        float * st = state + i1*(nc - 1);
        for (int i0 = 0; i0 < nc - 1; ++i0) {
            s[i0] = st[i0];
        }
        s[nc - 1] = x_new[i1];
        const float * ci = c + i1*nc;
        float sumf = 0.0f;
        int i0 = 0;
        for (; i0 + 4 <= nc; i0 += 4) {
            const float32x4_t p = vmulq_f32(vld1q_f32(s + i0), vld1q_f32(ci + i0));
            sumf = sumf + vgetq_lane_f32(p, 0);
            sumf = sumf + vgetq_lane_f32(p, 1);
            sumf = sumf + vgetq_lane_f32(p, 2);
            sumf = sumf + vgetq_lane_f32(p, 3);
        }
        for (; i0 < nc; ++i0) {
            sumf = fmaf(s[i0], ci[i0], sumf);
        }
        out[i1] = sumf;
        for (int k = 0; k < nc - 1; ++k) {
            st[k] = s[k + 1];
        }
    }
}

// ggml_compute_forward_gated_delta_net_one_chunk, K = 1, one token, one value head, GDA
// (scalar gate). State is stored transposed (s[j*S_v + i] = S[i][j]) and updated in place.
// q, k are the (l2-normalised) key-head vectors, v the value-head vector, g the log-gate,
// beta the sigmoid beta. delta is scratch of S_v floats; attn receives S_v floats.
void oxe_gated_delta_net_step_f32(float * s_out, const float * q_d, const float * k_d, const float * v_d,
                                  float g, float beta_val, int64_t S_v, float * delta, float * attn_data) {
    const float scale = 1.0f / sqrtf((float) S_v);
    ggml_vec_scale_f32(S_v * S_v, s_out, expf(g));
    for (int64_t j = 0; j < S_v; ++j) {
        float sum = 0.0f;
        ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
        delta[j] = (v_d[j] - sum) * beta_val;
    }
    for (int64_t j = 0; j < S_v; ++j) {
        ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
    }
    for (int64_t j = 0; j < S_v; ++j) {
        float sum = 0.0f;
        ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
        attn_data[j] = sum * scale;
    }
}

// OD-6b: oxe_gated_delta_net_step_f32 reading the state from s_in and writing the updated state to
// s_out (a verify lane continues from the previous lane's slot; this saves the separate copy of
// the state). ggml_vec_scale_f32 is one IEEE multiply per element (vector body and leftovers
// alike), so s_out = s_in * e^g here gives the bits of "copy, then scale in place"; the rest is the
// reference on s_out. s_in == s_out is allowed. Unit test gdn_step_from_bitwise.
void oxe_gated_delta_net_step_f32_from(float * s_out, const float * s_in, const float * q_d, const float * k_d, const float * v_d,
                                       float g, float beta_val, int64_t S_v, float * delta, float * attn_data) {
    const float scale = 1.0f / sqrtf((float) S_v);
    const float eg    = expf(g);
    for (int64_t i = 0; i < S_v * S_v; ++i) {
        s_out[i] = s_in[i] * eg;
    }
    for (int64_t j = 0; j < S_v; ++j) {
        float sum = 0.0f;
        ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
        delta[j] = (v_d[j] - sum) * beta_val;
    }
    for (int64_t j = 0; j < S_v; ++j) {
        ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
    }
    for (int64_t j = 0; j < S_v; ++j) {
        float sum = 0.0f;
        ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
        attn_data[j] = sum * scale;
    }
}

// moe-prefill: the same step with the four passes over the state fused into two and 4 state rows
// interleaved. Per element and per row it performs exactly the operations of
// oxe_gated_delta_net_step_f32 on this build (GGML_SIMD, NEON, GGML_F32_STEP 16, GGML_F32_ARR 4):
//   s = s * e^g                      ggml_vec_scale_f32:  GGML_F32_VEC_MUL per element
//   sum_j = dot(s_j, k)              ggml_vec_dot_f32:    accumulator a takes elements [i + 4a, i + 4a + 4)
//                                    of every 16-element step i, GGML_F32_VEC_FMA(sum, s, k), then
//                                    GGML_F32_VEC_REDUCE and the float store
//   delta_j = (v_j - sum_j) * beta
//   s_j = s_j + k * delta_j          ggml_vec_mad_f32:    GGML_F32_VEC_FMA(s, k, delta) per element
//   attn_j = dot(s_j, q) * scale     ggml_vec_dot_f32 as above
// Row j's delta depends on row j only, so rows are independent: the reference's "all rows scaled,
// then all dots, then all updates, then all dots" and this "row group by row group" order give
// the same bits (unit test pf_gdn_step_x4_bitwise). Needs S_v % 16 == 0 (no leftover path).
// OD-6b: `_from` reads the old state from s_in (pass A loads s_in, stores s_out; s_in == s_out is the
// in-place step), bit for bit the in-place step on a copy.
void oxe_gated_delta_net_step_f32_x4_from(float * s_out, const float * s_in, const float * q_d, const float * k_d, const float * v_d,
                                          float g, float beta_val, int64_t S_v, float * delta, float * attn_data) {
#if defined(GGML_SIMD) && defined(__ARM_NEON) && !defined(__ARM_FEATURE_SVE)
    if (S_v % GGML_F32_STEP != 0 || GGML_F32_ARR != 4 || GGML_F32_EPR != 4) {
        oxe_gated_delta_net_step_f32_from(s_out, s_in, q_d, k_d, v_d, g, beta_val, S_v, delta, attn_data);
        return;
    }
    const float        scale = 1.0f / sqrtf((float) S_v);
    const GGML_F32_VEC vg    = GGML_F32_VEC_SET1(expf(g));
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8) && defined(__AARCH64EL__) && !defined(NO_ASM_KERNELS)
#include "oxe_gdn_asm.inc"
#else
    const int          n     = (int) S_v;
    for (int64_t j0 = 0; j0 < S_v; j0 += 4) {
        const int nr = (int) ((S_v - j0) < 4 ? (S_v - j0) : 4);
        float *       row[4];
        const float * rin[4];
        for (int r = 0; r < 4; r++) {
            row[r] = s_out + (j0 + (r < nr ? r : nr - 1)) * S_v;  // unused slots alias the last row (never written)
            rin[r] = s_in + (j0 + (r < nr ? r : nr - 1)) * S_v;
        }
        // pass A: scale + dot with k
        GGML_F32_VEC sum[4][GGML_F32_ARR];
        for (int r = 0; r < 4; r++) {
            for (int a = 0; a < GGML_F32_ARR; a++) {
                sum[r][a] = GGML_F32_VEC_ZERO;
            }
        }
        for (int i = 0; i < n; i += GGML_F32_STEP) {
            for (int a = 0; a < GGML_F32_ARR; a++) {
                const GGML_F32_VEC kv = GGML_F32_VEC_LOAD(k_d + i + a * GGML_F32_EPR);
                for (int r = 0; r < nr; r++) {
                    GGML_F32_VEC ay = GGML_F32_VEC_LOAD(rin[r] + i + a * GGML_F32_EPR);
                    ay = GGML_F32_VEC_MUL(ay, vg);
                    GGML_F32_VEC_STORE(row[r] + i + a * GGML_F32_EPR, ay);
                    sum[r][a] = GGML_F32_VEC_FMA(sum[r][a], ay, kv);
                }
            }
        }
        GGML_F32_VEC vd[4];
        for (int r = 0; r < nr; r++) {
            float sumf = 0.0f;
            GGML_F32_VEC_REDUCE(sumf, sum[r]);
            float s1 = sumf;
            delta[j0 + r] = (v_d[j0 + r] - s1) * beta_val;
            vd[r]         = GGML_F32_VEC_SET1(delta[j0 + r]);
        }
        // pass B: rank-1 update + dot with q
        for (int r = 0; r < 4; r++) {
            for (int a = 0; a < GGML_F32_ARR; a++) {
                sum[r][a] = GGML_F32_VEC_ZERO;
            }
        }
        for (int i = 0; i < n; i += GGML_F32_STEP) {
            for (int a = 0; a < GGML_F32_ARR; a++) {
                const GGML_F32_VEC kv = GGML_F32_VEC_LOAD(k_d + i + a * GGML_F32_EPR);
                const GGML_F32_VEC qv = GGML_F32_VEC_LOAD(q_d + i + a * GGML_F32_EPR);
                for (int r = 0; r < nr; r++) {
                    GGML_F32_VEC ay = GGML_F32_VEC_LOAD(row[r] + i + a * GGML_F32_EPR);
                    ay = GGML_F32_VEC_FMA(ay, kv, vd[r]);
                    GGML_F32_VEC_STORE(row[r] + i + a * GGML_F32_EPR, ay);
                    sum[r][a] = GGML_F32_VEC_FMA(sum[r][a], ay, qv);
                }
            }
        }
        for (int r = 0; r < nr; r++) {
            float sumf = 0.0f;
            GGML_F32_VEC_REDUCE(sumf, sum[r]);
            float s2 = sumf;
            attn_data[j0 + r] = s2 * scale;
        }
    }
#endif
#else
    oxe_gated_delta_net_step_f32_from(s_out, s_in, q_d, k_d, v_d, g, beta_val, S_v, delta, attn_data);
#endif
}

void oxe_gated_delta_net_step_f32_x4(float * s_out, const float * q_d, const float * k_d, const float * v_d,
                                     float g, float beta_val, int64_t S_v, float * delta, float * attn_data) {
    oxe_gated_delta_net_step_f32_x4_from(s_out, s_out, q_d, k_d, v_d, g, beta_val, S_v, delta, attn_data);
}

// ---- RoPE (ops.cpp rope_yarn_ramp / rope_yarn / ggml_mrope_cache_init / rotate_pairs,
//      ggml.c ggml_rope_yarn_corr_dim(s))

static float oxe_rope_yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * logf(n_ctx_orig / (n_rot * 2 * (float)M_PI)) / (2 * logf(base));
}

static void oxe_rope_yarn_corr_dims(int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow,
                                    bool truncate, float dims[2]) {
    float start = oxe_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base);
    float end   = oxe_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base);
    if (truncate) {
        start = floorf(start);
        end   = ceilf(end);
    }
    dims[0] = MAX(0, start);
    dims[1] = MIN(n_dims - 1, end);
}

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / MAX(0.001f, high - low);
    return 1 - MIN(1, MAX(0, y));
}

static void rope_yarn(float theta_extrap, float freq_scale, float corr_dims[2], int64_t i0, float ext_factor, float mscale,
                      float * cos_theta, float * sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *cos_theta = cosf(theta) * mscale;
    *sin_theta = sinf(theta) * mscale;
}

// ggml_mrope_cache_init for a text token at position p (positions [p, p, p, 0]); fills
// cache[0..ne0) (pairs cos, sin). freq_factors = NULL, forward (sin_sign = 1).
void oxe_mrope_cache_init(int64_t p, const int32_t * sections_in, int is_imrope, int n_dims, int64_t ne0,
                          float freq_base, float freq_scale, float ext_factor, float attn_factor,
                          float beta_fast, float beta_slow, int n_ctx_orig, int truncate, float * cache) {
    int sections[4] = { sections_in[0], sections_in[1], sections_in[2], sections_in[3] };
    const float theta_scale = powf(freq_base, -2.0f/n_dims);
    float corr_dims[2];
    oxe_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate != 0, corr_dims);
    const float sin_sign = 1.0f;
    const float * freq_factors = NULL;
    const float mscale = attn_factor;
    const bool indep_sects = false;  // is_vision

    float theta_base_t = p, theta_base_h = p, theta_base_w = p, theta_base_e = 0;
    float theta_t = theta_base_t;
    float theta_h = theta_base_h;
    float theta_w = theta_base_w;
    float theta_e = theta_base_e;
    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    int sec_w = sections[1] + sections[0];
    int sec_e = sections[2] + sec_w;
    (void) sec_e;
    (void) indep_sects;

    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;
        int sector = (i0 / 2) % sect_dims;
        float theta = theta_t;
        if (is_imrope) {
            if (sector % 3 == 1 && sector < 3 * sections[1]) {
                theta = theta_h;
            } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
                theta = theta_w;
            } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
                theta = theta_t;
            } else {
                theta = theta_e;
            }
        } else {
            if (sector >= sections[0] && sector < sec_w) {
                theta = theta_h;
            } else if (sector >= sec_w && sector < sec_w + sections[2]) {
                theta = theta_w;
            } else if (sector >= sec_w + sections[2]) {
                theta = theta_e;
            }
        }
        rope_yarn(theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]);
        cache[i0 + 1] *= sin_sign;
        theta_t *= theta_scale;
        theta_w *= theta_scale;
        theta_h *= theta_scale;
        theta_e *= theta_scale;
    }
}

// rotate_pairs<float>(n_dims, n_dims/2, cache, src, dst) in place (NEOX / MROPE / IMROPE);
// the channels past n_dims are left untouched (upstream copies them unchanged).
void oxe_rope_neox_inplace(float * x, int n_dims, const float * cache) {
    const int64_t n_offset = n_dims/2;
    int64_t start = 0;
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if (n_dims >= 8 && n_dims % 2 == 0) {
        oxe_w2_rope(x, x + n_offset, cache, n_dims / 8);
        start = n_dims & ~7;
    }
#else
    // Match the production oxe_w2_rope contraction on full vectors. GCC
    // versions disagree about which product to fuse in a scalar a*b-c*d.
    if (n_dims >= 8 && n_dims % 2 == 0) {
        for (; start + 8 <= n_dims; start += 8) {
            float * lo = x + start/2;
            float * hi = lo + n_offset;
            const auto cs = vld2q_f32(cache + start);
            const auto a = vld1q_f32(lo), b = vld1q_f32(hi);
            vst1q_f32(lo, vfmsq_f32(vmulq_f32(a, cs.val[0]), cs.val[1], b));
            vst1q_f32(hi, vfmaq_f32(vmulq_f32(b, cs.val[0]), a, cs.val[1]));
        }
    }
#endif
    for (int64_t i0 = start; i0 < n_dims; i0 += 2) {
        const int64_t ic = i0/2;
        const float cos_theta = cache[i0 + 0];
        const float sin_theta = cache[i0 + 1];
        float * src = x + ic;
        const float x0 = src[0];
        const float x1 = src[n_offset];
        src[0]        = x0*cos_theta - x1*sin_theta;
        src[n_offset] = x0*sin_theta + x1*cos_theta;
    }
}

// One attention head, FA off, single query (llm_graph_context::build_attn_mha, v_trans):
//   kq = mul_mat(K f16, q -> f16)  (ggml_vec_dot_f16 per cached row)
//   kq = soft_max_ext(kq, mask, scale)      over n_kv (llama.cpp pads n_kv to 256; mask -inf)
//   out = mul_mat(V^T f16, kq -> f16)       (ggml_vec_dot_f16 per head dim, over n_kv)
// K rows: k + p*k_stride (head_dim halves) for p < pos_last; the row of pos_last is k_last (the
// caller's own copy of what is being written to the cache). V^T rows: vt + d*v_stride (n_kv
// halves, zero past the valid positions). Positions > pos_last are masked. q16: head_dim halves
// of scratch, kq/mask/wp: n_kv floats each, p16: n_kv halves.
// Optional indices of the three strongest earlier keys, sampled while
// converting the probability row. No second scan of scores or KV.
static inline void store_probs(const float * prob, ggml_fp16_t * dst, int n, int pos, int * peaks) {
    if (!peaks) {
        for (int i = 0; i < n; ++i) dst[i] = GGML_CPU_FP32_TO_FP16(prob[i]);
        return;
    }
    float best[3] = {};
    for (int i = 0; i < n; ++i) {
        const float v = prob[i];
        dst[i] = GGML_CPU_FP32_TO_FP16(v);
        if (i >= pos || !(v > best[2])) continue;
        int j = 2;
        while (j && v > best[j-1]) {
            best[j] = best[j-1];
            peaks[j] = peaks[j-1];
            --j;
        }
        best[j] = v;
        peaks[j] = i;
    }
}

void oxe_attn_head_f16_peaks(const float * q, const ggml_fp16_t * k, int64_t k_stride, const ggml_fp16_t * k_last,
                       const ggml_fp16_t * vt, int64_t v_stride,
                       int n_kv, int pos_last, int head_dim, float scale, ggml_fp16_t * q16, float * kq, float * mask,
                       float * wp, ggml_fp16_t * p16, float * out, int window, float cap, int * peaks) {
    for (int i = 0; i < head_dim; i++) {
        q16[i] = GGML_CPU_FP32_TO_FP16(q[i]);
    }
    for (int p = 0; p < n_kv; p++) {
        if (p <= pos_last && (!window || pos_last - p < window)) {
            float s = 0.0f;
            const ggml_fp16_t * kr = p == pos_last ? k_last : k + p * k_stride;
            ggml_vec_dot_f16(head_dim, &s, 0, (ggml_fp16_t *) kr, 0, q16, 0, 1);
            kq[p] = s;
            mask[p] = 0.0f;
        } else {
            kq[p] = 0.0f;
            mask[p] = -INFINITY;
        }
    }
    if (cap > 0.0f) {
        for (int p = 0; p <= pos_last; ++p) {
            kq[p] = cap * tanhf(kq[p] * scale / cap);
        }
        scale = 1.0f;
    }
    oxe_soft_max_f32(n_kv, kq, kq, scale, mask, wp);
    store_probs(kq, p16, n_kv, pos_last, peaks);
    for (int d = 0; d < head_dim; d++) {
        float s = 0.0f;
        ggml_vec_dot_f16(n_kv, &s, 0, (ggml_fp16_t *) (vt + d * v_stride), 0, p16, 0, 1);
        out[d] = s;
    }
}

void oxe_attn_head_f16(const float * q, const ggml_fp16_t * k, int64_t k_stride, const ggml_fp16_t * k_last,
                       const ggml_fp16_t * vt, int64_t v_stride,
                       int n_kv, int pos_last, int head_dim, float scale, ggml_fp16_t * q16, float * kq, float * mask,
                       float * wp, ggml_fp16_t * p16, float * out, int window, float cap) {
    oxe_attn_head_f16_peaks(q, k, k_stride, k_last, vt, v_stride, n_kv, pos_last, head_dim, scale, q16, kq, mask, wp, p16, out, window, cap, nullptr);
}

// ---------------------------------------------------------------------------------------------
// M3-ATTN: long-context attention building blocks, bit-identical to the per-element path above
// (ggml_vec_dot_f16 per K row / V^T row, ggml_compute_forward_soft_max_f32 over n_kv).
//
// oxe_dot_f16_tile computes a block of independent ggml_vec_dot_f16 results. Each output is
// produced by exactly the operations ggml_vec_dot_f16 performs for it on this build (NEON with
// FP16 vector arithmetic: four float16x8 accumulators, accumulator j takes elements
// [i + 8j, i + 8j + 8) of every 32-element step i in increasing i, vfmaq_f16; then
// GGML_F16x8_REDUCE and the (float) store). Only the interleaving of independent outputs and of
// independent accumulators differs, which cannot change any rounding.
//
// Tail rule (`n_full`): the caller may stop the dot at n < n_full when every element y[n..n_full)
// is +0 (masked softmax probabilities). For such a step the reference performs
// acc = fma(acc, x, +0) = acc + (x * +0): this leaves every non-zero lane unchanged and every +0
// lane +0 (+0 + ±0 = +0 under round-to-nearest); only a lane holding -0 can change (to +0 when
// x >= +0). So after step n we check for -0 lanes and, if there is one, run the remaining steps
// exactly as the reference would (with y = +0). The result equals the full-length dot bit for
// bit whenever x[n..n_full) is finite (it always is: those are V cache entries).
// ---------------------------------------------------------------------------------------------
}  // extern "C"

#include <arm_neon.h>

namespace {

constexpr int OXE_DT_BLK  = 256;  // positions per block (8 steps of 32): rows stay in L1 across j
constexpr int OXE_DT_MAXC = 64;   // columns per chunk (accumulator state 4 x 64 x 4 x 16 B)

// GGML_F16x8_REDUCE with GGML_F16_ARR = 4, then ggml_vec_dot_f16's double sumf and float store.
static inline float oxe_f16_reduce(float16x8_t a0, float16x8_t a1, float16x8_t a2, float16x8_t a3) {
    a0 = vaddq_f16(a0, a2);
    a1 = vaddq_f16(a1, a3);
    a0 = vaddq_f16(a0, a1);
    const float32x4_t t0 = vcvt_f32_f16(vget_low_f16(a0));
    const float32x4_t t1 = vcvt_f32_f16(vget_high_f16(a0));
    const ggml_float sumf = (ggml_float) vaddvq_f32(vaddq_f32(t0, t1));
    return (float) sumf;
}

// Steps [i0, i1) (multiples of 32) of R x C dots; st[r*rs + c*4 + j] holds accumulator j of (r, c).
template <int R, int C>
static inline void oxe_tile_steps(int i0, int i1, const __fp16 * const * xr, const __fp16 * const * yc,
                                  float16x8_t * st, int rs) {
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if constexpr (R == 4 && C <= 2) {
        if (i1 > i0 && (i1 - i0) % 32 == 0) {
            auto tile = C == 1 ? oxe_w4_f16_1 : oxe_w4_f16_2;
            return tile(xr, yc, st, int64_t(rs) * 16, int64_t(i0) * 2, (i1 - i0) / 32);
        }
    }
#endif
    for (int j = 0; j < 4; j++) {
        float16x8_t a[R][C];
        for (int r = 0; r < R; r++) {
            for (int c = 0; c < C; c++) {
                a[r][c] = st[r * rs + c * 4 + j];
            }
        }
        for (int i = i0 + 8 * j; i < i1; i += 32) {
            float16x8_t xv[R];
            float16x8_t yv[C];
            for (int r = 0; r < R; r++) {
                xv[r] = vld1q_f16(xr[r] + i);
            }
            for (int c = 0; c < C; c++) {
                yv[c] = vld1q_f16(yc[c] + i);
            }
            for (int r = 0; r < R; r++) {
                for (int c = 0; c < C; c++) {
                    a[r][c] = vfmaq_f16(a[r][c], xv[r], yv[c]);
                }
            }
        }
        for (int r = 0; r < R; r++) {
            for (int c = 0; c < C; c++) {
                st[r * rs + c * 4 + j] = a[r][c];
            }
        }
    }
}

template <int R>
static inline void oxe_tile_steps_c(int nc, int i0, int i1, const __fp16 * const * xr, const __fp16 * const * yc,
                                    float16x8_t * st, int rs) {
    switch (nc) {
        case 1: oxe_tile_steps<R, 1>(i0, i1, xr, yc, st, rs); break;
        case 2: oxe_tile_steps<R, 2>(i0, i1, xr, yc, st, rs); break;
        case 3: oxe_tile_steps<R, 3>(i0, i1, xr, yc, st, rs); break;
        default: oxe_tile_steps<R, 4>(i0, i1, xr, yc, st, rs); break;
    }
}

static inline bool oxe_has_neg_zero(const float16x8_t * a) {
    const uint16x8_t nz = vdupq_n_u16(0x8000);
    uint16x8_t m = vceqq_u16(vreinterpretq_u16_f16(a[0]), nz);
    m = vorrq_u16(m, vceqq_u16(vreinterpretq_u16_f16(a[1]), nz));
    m = vorrq_u16(m, vceqq_u16(vreinterpretq_u16_f16(a[2]), nz));
    m = vorrq_u16(m, vceqq_u16(vreinterpretq_u16_f16(a[3]), nz));
    return vmaxvq_u16(m) != 0;
}

// F32-accumulated FP16 dot product for architectures without QK-norm (e.g. minicpm5_moe), where
// K[j] * Q[j] can exceed FP16 max (65504) while K[j] and Q[j] individually fit in FP16.
// Both the scalar helper and the tiled kernel process 8 elements per step into a single float32x4
// accumulator (low 4 then high 4) followed by vaddvq_f32, so single-head and tiled paths are
// bit-identical for n % 8 == 0.
static inline float oxe_vec_dot_f16_f32(int n, const ggml_fp16_t * x, const ggml_fp16_t * y) {
    const __fp16 * xp = (const __fp16 *) x;
    const __fp16 * yp = (const __fp16 *) y;
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        const float16x8_t xv = vld1q_f16(xp + i);
        const float16x8_t yv = vld1q_f16(yp + i);
        acc = vfmaq_f32(acc, vcvt_f32_f16(vget_low_f16(xv)),  vcvt_f32_f16(vget_low_f16(yv)));
        acc = vfmaq_f32(acc, vcvt_f32_f16(vget_high_f16(xv)), vcvt_f32_f16(vget_high_f16(yv)));
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; i++) {
        sum = fmaf((float) xp[i], (float) yp[i], sum);
    }
    return sum;
}

template <int R, int C>
static inline void oxe_tile_f32(int n, const __fp16 * const * xr, const __fp16 * const * yc,
                                float * out, int64_t ox, int64_t oy) {
    float32x4_t a[R][C];
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (int r = 0; r < R; r++) {
        for (int c = 0; c < C; c++) {
            a[r][c] = zero;
        }
    }
    for (int i = 0; i < n; i += 8) {
        float32x4_t xlo[R], xhi[R];
        float32x4_t ylo[C], yhi[C];
        for (int r = 0; r < R; r++) {
            const float16x8_t xv = vld1q_f16(xr[r] + i);
            xlo[r] = vcvt_f32_f16(vget_low_f16(xv));
            xhi[r] = vcvt_f32_f16(vget_high_f16(xv));
        }
        for (int c = 0; c < C; c++) {
            const float16x8_t yv = vld1q_f16(yc[c] + i);
            ylo[c] = vcvt_f32_f16(vget_low_f16(yv));
            yhi[c] = vcvt_f32_f16(vget_high_f16(yv));
        }
        for (int r = 0; r < R; r++) {
            for (int c = 0; c < C; c++) {
                a[r][c] = vfmaq_f32(a[r][c], xlo[r], ylo[c]);
                a[r][c] = vfmaq_f32(a[r][c], xhi[r], yhi[c]);
            }
        }
    }
    for (int r = 0; r < R; r++) {
        for (int c = 0; c < C; c++) {
            out[(int64_t) r * ox + (int64_t) c * oy] = vaddvq_f32(a[r][c]);
        }
    }
}

template <int R>
static inline void oxe_tile_f32_c(int nc, int n, const __fp16 * const * xr, const __fp16 * const * yc,
                                  float * out, int64_t ox, int64_t oy) {
    switch (nc) {
        case 1: oxe_tile_f32<R, 1>(n, xr, yc, out, ox, oy); break;
        case 2: oxe_tile_f32<R, 2>(n, xr, yc, out, ox, oy); break;
        case 3: oxe_tile_f32<R, 3>(n, xr, yc, out, ox, oy); break;
        default: oxe_tile_f32<R, 4>(n, xr, yc, out, ox, oy); break;
    }
}

}  // namespace

extern "C" {

// Same as oxe_attn_head_f16, but accumulates KQ dot products in f32 so un-normalized K/Q
// products > FP16 max (65504) do not overflow to +-inf.
void oxe_attn_head_f16_f32_peaks(const float * q, const ggml_fp16_t * k, int64_t k_stride, const ggml_fp16_t * k_last,
                           const ggml_fp16_t * vt, int64_t v_stride,
                           int n_kv, int pos_last, int head_dim, float scale, ggml_fp16_t * q16, float * kq, float * mask,
                           float * wp, ggml_fp16_t * p16, float * out, int window, float cap, int * peaks) {
    for (int i = 0; i < head_dim; i++) {
        q16[i] = GGML_CPU_FP32_TO_FP16(q[i]);
    }
    for (int p = 0; p < n_kv; p++) {
        if (p <= pos_last && (!window || pos_last - p < window)) {
            const ggml_fp16_t * kr = p == pos_last ? k_last : k + p * k_stride;
            kq[p] = oxe_vec_dot_f16_f32(head_dim, kr, q16);
            mask[p] = 0.0f;
        } else {
            kq[p] = 0.0f;
            mask[p] = -INFINITY;
        }
    }
    if (cap > 0.0f) {
        for (int p = 0; p <= pos_last; ++p) {
            kq[p] = cap * tanhf(kq[p] * scale / cap);
        }
        scale = 1.0f;
    }
    oxe_soft_max_f32(n_kv, kq, kq, scale, mask, wp);
    store_probs(kq, p16, n_kv, pos_last, peaks);
    for (int d = 0; d < head_dim; d++) {
        float s = 0.0f;
        ggml_vec_dot_f16(n_kv, &s, 0, (ggml_fp16_t *) (vt + d * v_stride), 0, p16, 0, 1);
        out[d] = s;
    }
}

void oxe_attn_head_f16_f32(const float * q, const ggml_fp16_t * k, int64_t k_stride, const ggml_fp16_t * k_last,
                           const ggml_fp16_t * vt, int64_t v_stride,
                           int n_kv, int pos_last, int head_dim, float scale, ggml_fp16_t * q16, float * kq, float * mask,
                           float * wp, ggml_fp16_t * p16, float * out, int window, float cap) {
    oxe_attn_head_f16_f32_peaks(q, k, k_stride, k_last, vt, v_stride, n_kv, pos_last, head_dim, scale, q16, kq, mask, wp, p16, out, window, cap, nullptr);
}

// Same interface as oxe_dot_f16_tile, accumulating in f32 (for KQ scores without QK-norm).
void oxe_dot_f16_tile_f32(int n, const ggml_fp16_t * x, int64_t xs, int nx, const ggml_fp16_t * y, int64_t ys, int ny,
                          float * out, int64_t ox, int64_t oy, const int * n_full) {
    (void) n_full;
#ifdef OXE_W4_KV
    if (n > 0 && n % 8 == 0 && nx > 0 && ny > 0 && ox == 1) {
        int c = 0;
        for (; c <= ny - 4; c += 4)
            oxe_w4_wide4(n, x, xs, nx, y + c * ys, ys, out + c * oy, oy);
        if (c < ny) {
            const auto tail = ny - c == 3 ? oxe_w4_wide3 : ny - c == 2 ? oxe_w4_wide2 : oxe_w4_wide1;
            tail(n, x, xs, nx, y + c * ys, ys, out + c * oy, oy);
        }
        return;
    }
#endif
    if (n % 8 != 0) {
        for (int r = 0; r < nx; r++) {
            for (int c = 0; c < ny; c++) {
                out[(int64_t) r * ox + (int64_t) c * oy] =
                    oxe_vec_dot_f16_f32(n, x + (int64_t) r * xs, y + (int64_t) c * ys);
            }
        }
        return;
    }
    for (int r0 = 0; r0 < nx; r0 += 4) {
        const int nr = std::min(4, nx - r0);
        const __fp16 * xr[4];
        for (int r = 0; r < nr; r++) {
            xr[r] = (const __fp16 *) (x + (int64_t) (r0 + r) * xs);
        }
        for (int c0 = 0; c0 < ny; c0 += 4) {
            const int nc = std::min(4, ny - c0);
            const __fp16 * yc[4];
            for (int c = 0; c < nc; c++) {
                yc[c] = (const __fp16 *) (y + (int64_t) (c0 + c) * ys);
            }
            float * o = out + (int64_t) r0 * ox + (int64_t) c0 * oy;
            switch (nr) {
                case 1: oxe_tile_f32_c<1>(nc, n, xr, yc, o, ox, oy); break;
                case 2: oxe_tile_f32_c<2>(nc, n, xr, yc, o, ox, oy); break;
                case 3: oxe_tile_f32_c<3>(nc, n, xr, yc, o, ox, oy); break;
                default: oxe_tile_f32_c<4>(nc, n, xr, yc, o, ox, oy); break;
            }
        }
    }
}

// out[r*ox + c*oy] = ggml_vec_dot_f16(n, x + r*xs, y + c*ys) for r < nx, c < ny, bit for bit.
// n_full (optional, per column, multiples of 32, >= n): the reference length when y[c] is +0
// beyond n (see the tail rule above); x rows must be readable up to max(n_full).
void oxe_dot_f16_tile(int n, const ggml_fp16_t * x, int64_t xs, int nx, const ggml_fp16_t * y, int64_t ys, int ny,
                      float * out, int64_t ox, int64_t oy, const int * n_full) {
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if (ox == 1 && nx > 0 && n > 0 && n % 32 == 0 && ny >= 2) {
        int c = 0;
#ifdef OXE_W4_KV
        if (!n_full) {
            for (; c <= ny - 4; c += 4)
                oxe_w4_half4(n, x, xs, nx, y + c*ys, ys, out + c*oy, oy);
        }
#endif
        if (!n_full && nx % 2 == 0) {
            for (; c <= ny - 2; c += 2)
                oxe_w4_half2(n, x, xs, nx, y + c*ys, ys, out + c*oy, oy);
        }
        if (c == ny) return;
        y += c * ys;
        out += c * oy;
        if (n_full) n_full += c;
        ny -= c;
    }
#endif
    if (n % 32 != 0) {
        // ggml's scalar leftover path; not used by the engine (n is a multiple of 32 there)
        for (int r = 0; r < nx; r++) {
            for (int c = 0; c < ny; c++) {
                float s = 0.0f;
                ggml_vec_dot_f16(n, &s, 0, (ggml_fp16_t *) (x + r * xs), 0, (ggml_fp16_t *) (y + c * ys), 0, 1);
                out[r * ox + c * oy] = s;
            }
        }
        return;
    }
    float16x8_t st[4 * OXE_DT_MAXC * 4];
    const __fp16 * yc[OXE_DT_MAXC];
    const float16x8_t zero = vdupq_n_f16(0.0f);
    for (int c0 = 0; c0 < ny; c0 += OXE_DT_MAXC) {
        const int nc = std::min(OXE_DT_MAXC, ny - c0);
        const int rs = nc * 4;
        for (int c = 0; c < nc; c++) {
            yc[c] = (const __fp16 *) (y + (int64_t) (c0 + c) * ys);
        }
        for (int r0 = 0; r0 < nx; r0 += 4) {
            const int nr = std::min(4, nx - r0);
            const __fp16 * xr[4];
            for (int r = 0; r < nr; r++) {
                xr[r] = (const __fp16 *) (x + (int64_t) (r0 + r) * xs);
            }
            for (int i = 0; i < nr * rs; i++) {
                st[i] = zero;
            }
            for (int b = 0; b < n; b += OXE_DT_BLK) {
                const int b1 = std::min(n, b + OXE_DT_BLK);
                for (int c = 0; c < nc; c += 4) {
                    const int ncc = std::min(4, nc - c);
                    switch (nr) {
                        case 1: oxe_tile_steps_c<1>(ncc, b, b1, xr, yc + c, st + c * 4, rs); break;
                        case 2: oxe_tile_steps_c<2>(ncc, b, b1, xr, yc + c, st + c * 4, rs); break;
                        case 3: oxe_tile_steps_c<3>(ncc, b, b1, xr, yc + c, st + c * 4, rs); break;
                        default: oxe_tile_steps_c<4>(ncc, b, b1, xr, yc + c, st + c * 4, rs); break;
                    }
                }
            }
            for (int r = 0; r < nr; r++) {
                for (int c = 0; c < nc; c++) {
                    float16x8_t * a = st + r * rs + c * 4;
#ifdef KERNELS_SYS_WAVE2_ENABLED
                    // With round-to-nearest, flipping a -0 lane to +0 can
                    // only affect a reduction whose result was itself -0.
                    const float dot = oxe_f16_reduce(a[0], a[1], a[2], a[3]);
                    uint32_t bits;
                    memcpy(&bits, &dot, sizeof(bits));
                    if (!n_full || n_full[c0 + c] <= n || bits != 0x80000000u) {
                        out[(int64_t) (r0 + r) * ox + (int64_t) (c0 + c) * oy] = dot;
                        continue;
                    }
#endif
                    if (n_full && n_full[c0 + c] > n && oxe_has_neg_zero(a)) {
                        for (int j = 0; j < 4; j++) {
                            for (int i = n + 8 * j; i < n_full[c0 + c]; i += 32) {
                                a[j] = vfmaq_f16(a[j], vld1q_f16(xr[r] + i), zero);
                            }
                        }
                    }
                    out[(int64_t) (r0 + r) * ox + (int64_t) (c0 + c) * oy] = oxe_f16_reduce(a[0], a[1], a[2], a[3]);
                }
            }
        }
    }
}

// moe-prefill: oxe_dot_f16_tile with the loops blocked by POSITION for long dots (the V^T . p
// product of the prefill attention at a long prefix: n = prefix length, nx = 256 V^T rows,
// ny = 32 probability columns). oxe_dot_f16_tile runs the whole length n for 4 rows at a time,
// so the ny columns (ny * n * 2 bytes, 448 KB at a 7K prefix) are re-read from L2 for every row
// group. Here a block of `pb` positions of all columns (ny * pb * 2 bytes, L1-sized) is used by
// all nx rows before moving on; the accumulators of all (row, column) pairs live in `st`
// (nx * ny * 64 bytes, caller scratch) between blocks. Every accumulator sees exactly the same
// sequence of vfmaq_f16 as in oxe_dot_f16_tile (same j, increasing i), so the result is bitwise
// the same (unit test pf_dot_f16_tile_pb_bitwise). n % 32 == 0, pb % 32 == 0, ny <= 64.
void oxe_dot_f16_tile_pb(int n, const ggml_fp16_t * x, int64_t xs, int nx, const ggml_fp16_t * y, int64_t ys, int ny,
                         float * out, int64_t ox, int64_t oy, const int * n_full, int pb, void * st_v) {
    if (n % 32 != 0 || pb <= 0 || pb % 32 != 0 || ny > OXE_DT_MAXC || st_v == nullptr) {
        oxe_dot_f16_tile(n, x, xs, nx, y, ys, ny, out, ox, oy, n_full);
        return;
    }
    float16x8_t * st = (float16x8_t *) st_v;  // [row][col][4]
    const int rs = ny * 4;
    const float16x8_t zero = vdupq_n_f16(0.0f);
    const __fp16 * yc[OXE_DT_MAXC];
    for (int c = 0; c < ny; c++) {
        yc[c] = (const __fp16 *) (y + (int64_t) c * ys);
    }
    for (int i = 0; i < nx * rs; i++) {
        st[i] = zero;
    }
    for (int b = 0; b < n; b += pb) {
        const int b1 = std::min(n, b + pb);
        for (int r0 = 0; r0 < nx; r0 += 4) {
            const int nr = std::min(4, nx - r0);
            const __fp16 * xr[4];
            for (int r = 0; r < nr; r++) {
                xr[r] = (const __fp16 *) (x + (int64_t) (r0 + r) * xs);
            }
            float16x8_t * sr = st + (int64_t) r0 * rs;
            // inner blocks of OXE_DT_BLK positions keep the 4 x rows in L1 across the j passes
            for (int bb = b; bb < b1; bb += OXE_DT_BLK) {
                const int bb1 = std::min(b1, bb + OXE_DT_BLK);
                for (int c = 0; c < ny; c += 4) {
                    const int ncc = std::min(4, ny - c);
                    switch (nr) {
                        case 1: oxe_tile_steps_c<1>(ncc, bb, bb1, xr, yc + c, sr + c * 4, rs); break;
                        case 2: oxe_tile_steps_c<2>(ncc, bb, bb1, xr, yc + c, sr + c * 4, rs); break;
                        case 3: oxe_tile_steps_c<3>(ncc, bb, bb1, xr, yc + c, sr + c * 4, rs); break;
                        default: oxe_tile_steps_c<4>(ncc, bb, bb1, xr, yc + c, sr + c * 4, rs); break;
                    }
                }
            }
        }
    }
    for (int r = 0; r < nx; r++) {
        const __fp16 * xr = (const __fp16 *) (x + (int64_t) r * xs);
        for (int c = 0; c < ny; c++) {
            float16x8_t * a = st + (int64_t) r * rs + c * 4;
            if (n_full && n_full[c] > n && oxe_has_neg_zero(a)) {
                for (int j = 0; j < 4; j++) {
                    for (int i = n + 8 * j; i < n_full[c]; i += 32) {
                        a[j] = vfmaq_f16(a[j], vld1q_f16(xr + i), zero);
                    }
                }
            }
            out[(int64_t) r * ox + (int64_t) c * oy] = oxe_f16_reduce(a[0], a[1], a[2], a[3]);
        }
    }
}

// Zero-copy split-prefix / tree-tail accumulation (bit-identical to oxe_dot_f16_tile):
// 1) `oxe_dot_f16_tile_init_acc` zeroes `st_v` ([nx][ny][4] float16x8_t) and accumulates the
//    shared contiguous prefix [0, n) (n % 32 == 0, may be 0) once across all `ny` columns.
// 2) `oxe_dot_f16_tile_finish_acc` continues each lane's column slice over its <= 64-element tail
//    [p_blk, len_ln), applies the exact `-0` tail rule up to `n_full_rem`, and reduces to `out`.
void oxe_dot_f16_tile_init_acc(int n, const ggml_fp16_t * x, int64_t xs, int nx,
                               const ggml_fp16_t * y, int64_t ys, int ny,
                               int pb, void * st_v) {
    float16x8_t * st = (float16x8_t *) st_v;
    const int rs = ny * 4;
    const float16x8_t zero = vdupq_n_f16(0.0f);
    for (int i = 0; i < nx * rs; i++) {
        st[i] = zero;
    }
    if (n <= 0 || nx <= 0 || ny <= 0 || n % 32 != 0) {
        return;
    }
    const int step_pb = (pb > 0 && pb % 32 == 0) ? pb : n;
    for (int b = 0; b < n; b += step_pb) {
        const int b1 = std::min(n, b + step_pb);
        for (int r0 = 0; r0 < nx; r0 += 4) {
            const int nr = std::min(4, nx - r0);
            const __fp16 * xr[4];
            for (int r = 0; r < nr; r++) {
                xr[r] = (const __fp16 *) (x + (int64_t) (r0 + r) * xs);
            }
            float16x8_t * sr = st + (int64_t) r0 * rs;
            for (int bb = b; bb < b1; bb += OXE_DT_BLK) {
                const int bb1 = std::min(b1, bb + OXE_DT_BLK);
                for (int c = 0; c < ny; c += 4) {
                    const int ncc = std::min(4, ny - c);
                    const __fp16 * yc[4];
                    for (int cc = 0; cc < ncc; cc++) {
                        yc[cc] = (const __fp16 *) (y + (int64_t) (c + cc) * ys);
                    }
                    switch (nr) {
                        case 1: oxe_tile_steps_c<1>(ncc, bb, bb1, xr, yc, sr + c * 4, rs); break;
                        case 2: oxe_tile_steps_c<2>(ncc, bb, bb1, xr, yc, sr + c * 4, rs); break;
                        case 3: oxe_tile_steps_c<3>(ncc, bb, bb1, xr, yc, sr + c * 4, rs); break;
                        default: oxe_tile_steps_c<4>(ncc, bb, bb1, xr, yc, sr + c * 4, rs); break;
                    }
                }
            }
        }
    }
}

void oxe_dot_f16_tile_finish_acc(int tail_n, const ggml_fp16_t * x, int64_t xs, int nx,
                                 const ggml_fp16_t * y, int64_t ys, int ny,
                                 void * st_v, int st_rs,
                                 int n_full_rem, int tail_zero_x,
                                 float * out, int64_t ox, int64_t oy) {
    float16x8_t * st = (float16x8_t *) st_v;
    const float16x8_t zero = vdupq_n_f16(0.0f);
    if (tail_n > 0 && tail_n % 32 == 0) {
        for (int r0 = 0; r0 < nx; r0 += 4) {
            const int nr = std::min(4, nx - r0);
            const __fp16 * xr[4];
            for (int r = 0; r < nr; r++) {
                xr[r] = (const __fp16 *) (x + (int64_t) (r0 + r) * xs);
            }
            float16x8_t * sr = st + (int64_t) r0 * st_rs;
            for (int bb = 0; bb < tail_n; bb += OXE_DT_BLK) {
                const int bb1 = std::min(tail_n, bb + OXE_DT_BLK);
                for (int c = 0; c < ny; c += 4) {
                    const int ncc = std::min(4, ny - c);
                    const __fp16 * yc[4];
                    for (int cc = 0; cc < ncc; cc++) {
                        yc[cc] = (const __fp16 *) (y + (int64_t) (c + cc) * ys);
                    }
                    switch (nr) {
                        case 1: oxe_tile_steps_c<1>(ncc, bb, bb1, xr, yc, sr + c * 4, st_rs); break;
                        case 2: oxe_tile_steps_c<2>(ncc, bb, bb1, xr, yc, sr + c * 4, st_rs); break;
                        case 3: oxe_tile_steps_c<3>(ncc, bb, bb1, xr, yc, sr + c * 4, st_rs); break;
                        default: oxe_tile_steps_c<4>(ncc, bb, bb1, xr, yc, sr + c * 4, st_rs); break;
                    }
                }
            }
        }
    }
    for (int r = 0; r < nx; r++) {
        const __fp16 * xr = (const __fp16 *) (x + (int64_t) r * xs);
        for (int c = 0; c < ny; c++) {
            float16x8_t * a = st + (int64_t) r * st_rs + c * 4;
            if (n_full_rem > tail_n && oxe_has_neg_zero(a)) {
                if (tail_zero_x) {
                    for (int j = 0; j < 4; j++) {
                        a[j] = vfmaq_f16(a[j], zero, zero);
                    }
                } else {
                    for (int j = 0; j < 4; j++) {
                        for (int i = tail_n + 8 * j; i < n_full_rem; i += 32) {
                            a[j] = vfmaq_f16(a[j], vld1q_f16(xr + i), zero);
                        }
                    }
                }
            }
            out[(int64_t) r * ox + (int64_t) c * oy] = oxe_f16_reduce(a[0], a[1], a[2], a[3]);
        }
    }
}

// One row of oxe_soft_max_f32 over n_kv (llama.cpp's FA-off soft_max_ext with the causal mask:
// kq[i] for i <= pos, -inf beyond), evaluated on the first n4 = round_up(pos + 1, 4) entries only:
// the remaining groups of four are exp(-inf) = +0 (ggml_v_expf returns s1*s1 = 2^-250 -> +0)
// and add +0.0 to the double sum, so max, sum and every probability are unchanged. Writes the f16
// probabilities to p16[0, n_out) (+0 beyond pos). kq is read on [0, pos]; wp/dp scratch >= n4.
void oxe_attn_softmax_row_f16_peaks(const float * kq, int pos, int n_kv, float scale, float * wp, float * dp,
                              ggml_fp16_t * p16, int n_out, int * peaks) {
    const float slope = 1.0f;
    const int n4 = std::min(n_kv, (pos + 4) & ~3);
    for (int i = 0; i < n4; i++) {
        wp[i] = i <= pos ? kq[i] : 0.0f;
    }
    ggml_vec_scale_f32(n4, wp, scale);
    for (int i = 0; i < n4; i++) {
        const float m = i <= pos ? 0.0f : -INFINITY;
        wp[i] += slope*m;
    }
    float max = -INFINITY;
    ggml_vec_max_f32(n4, &max, wp);
    ggml_float sum = ggml_vec_soft_max_f32(n4, dp, wp, max);
    sum = 1.0/sum;
    ggml_vec_scale_f32(n4, dp, sum);
    const int nw = std::min(n4, n_out);
    store_probs(dp, p16, nw, pos, peaks);
    for (int i = nw; i < n_out; i++) {
        p16[i] = 0;
    }
}

void oxe_attn_softmax_row_f16(const float * kq, int pos, int n_kv, float scale, float * wp, float * dp,
                              ggml_fp16_t * p16, int n_out) {
    oxe_attn_softmax_row_f16_peaks(kq, pos, n_kv, scale, wp, dp, p16, n_out, nullptr);
}


#ifdef __linux__
// Same 4-position exponent groups and ordered double sum as the normal
// tiled attention row. Merge the max with scaling and the half store with
// normalization. The last group must never read masked scores.
void oxe_m2_softmax_row_f16(const float * kq, int pos, int n_kv, float scale, float * wp, float * dp,
                           ggml_fp16_t * p16, int n_out) {
    const int n4 = std::min(n_kv, (pos + 4) & ~3);
    const int valid = std::min(pos + 1, n4);
    const auto zero = vdupq_n_f32(0.0f);
    auto best = vdupq_n_f32(-INFINITY);
    int i = 0;
    for (; i + 4 <= valid; i += 4) {
        const auto v = vaddq_f32(vmulq_n_f32(vld1q_f32(kq + i), scale), zero);
        vst1q_f32(wp + i, v);
        best = vmaxq_f32(best, v);
    }
    float peak = vmaxvq_f32(best);
    for (; i < valid; ++i) {
        wp[i] = kq[i] * scale + 0.0f;
        peak = std::isnan(wp[i]) ? wp[i] : std::max(peak, wp[i]);
    }
    for (; i < n4; ++i) wp[i] = -INFINITY;
    if (!std::isfinite(peak)) ggml_vec_max_f32(n4, &peak, wp);
    const float inv = (float) (1.0 / ggml_vec_soft_max_f32(n4, dp, wp, peak));
    const int end = std::min(n4, n_out);
    i = 0;
    for (; i + 4 <= end; i += 4) {
        const auto half = vcvt_f16_f32(vmulq_n_f32(vld1q_f32(dp + i), inv));
        vst1_u16(p16 + i, vreinterpret_u16_f16(half));
    }
    for (; i < end; ++i) p16[i] = GGML_CPU_FP32_TO_FP16(dp[i] * inv);
    std::fill(p16 + end, p16 + n_out, 0);
}
#endif

// ---------------------------------------------------------------------------------------------
// O-70: fused single-pass decode / verify attention (flash-decoding style). NOT bitwise to the
// ggml FA-off path above: the scores are the same bits (oxe_dot_f16_tile per K row), but the
// softmax is taken per position chunk against the chunk's own max, the f16 weights are
// exp(x - m_chunk) (not normalised), V^T . p accumulates in f16 over ONE chunk only (the ggml
// path accumulates over all n_kv positions in f16), and the chunks are combined in f32 with the
// usual rescale exp(m_chunk - M). Fixed chunk boundaries and a chunk-ordered merge make the result
// independent of the thread count.
// ---------------------------------------------------------------------------------------------

#ifdef OXE_W4_KV
static bool oxe_contracts_scores() {
    // The assembly uses a single rounding for scale*x - max. Check the
    // compiler's NEON contraction policy once, including custom CXXFLAGS.
    // (1 + 2^-23)^2 - (1 + 2^-22) is 2^-46 fused and zero unfused.
    static const bool fused = [] {
        volatile float input = 0x1.000002p0f;
        const float32x4_t x = vdupq_n_f32(input);
        const float32x4_t m = vdupq_n_f32(0x1.000004p0f);
        return vgetq_lane_f32(vsubq_f32(vmulq_n_f32(x, input), m), 0) != 0.0f;
    }();
    return fused;
}

void oxe_pv_q8_fast(int, const uint8_t *, int64_t, int, int, const uint16_t *, int64_t, int, float *, float *);
void oxe_w6_weights32(const float *, int64_t, ggml_fp16_t *, int, float *, float *, float);
void oxe_w6_half32(const ggml_fp16_t *, int64_t, int64_t, const ggml_fp16_t *, float *);
void oxe_w6_half256(const ggml_fp16_t *, int64_t, int64_t, const ggml_fp16_t *, float *);
using W6Pv = void(const uint8_t *, int64_t, const float *, float *, int64_t, int64_t, int);
W6Pv oxe_w6_pv_16, oxe_w6_pv_4, oxe_w6_pv_8;
void oxe_w6_merge(int, const float *, int64_t, const float *, const float *, float *, int, float);

// Same buffer contracts as fchunk. Only a complete cached chunk may
// enter here. The caller handles masks, tails and local V separately.
bool oxe_w6_attention(const float *s, int64_t ss, int nc, const int *valid, float scale,
                      const void *v, int64_t vs, int hd, ggml_fp16_t *p, float *pf,
                      float *out, float *ml, bool q8, int len) {
    if ((len != 32 && len != 256) || (hd != 128 && hd != 256) || (nc != 4 && nc != 8 && nc != 16) ||
        !oxe_contracts_scores()) return false;
    for (int c = 0; c < nc; ++c) if (valid[c] < len) return false;
    if (len == 32) oxe_w6_weights32(s, ss, p, nc, ml, ml + nc, scale);
    else {
        for (int c = 0; c < nc; c += 4)
            oxe_w4_chunk4(s + c*ss, ss, p + c*len, len, len, ml + c, ml + nc + c, scale);
    }
    // The sparse reference skips positions with zero mass in all heads.
    // Preserve that behavior even for nonfinite V scales.
    if (q8) {
        uint16x8_t least = vdupq_n_u16(0xffff);
        for (int j = 0; j < len; j += 8) {
            uint16x8_t any = vdupq_n_u16(0);
            for (int c = 0; c < nc; ++c) any = vorrq_u16(any, vld1q_u16(p + len*c+j));
            least = vminq_u16(least, any);
        }
        if (!vminvq_u16(least)) {
            oxe_pv_q8_fast(hd, (const uint8_t *)v, vs, 0, len, p, len, nc, out, pf);
            return true;
        }
    }
    const int heads = q8 ? nc : 4;
    for (int c = 0; c < nc; c += heads) {
        if (!q8) {
            if (len == 32) oxe_w6_half32((const ggml_fp16_t *)v, vs, hd, p + len*c, out + c*hd);
            else oxe_w6_half256((const ggml_fp16_t *)v, vs, hd, p + len*c, out + c*hd);
        } else {
            for (int j = 0; j < heads; j += 4)
                oxe_w4_probs(p + len*(c+j), len, pf+j, heads, len);
            const auto pv = heads == 16 ? oxe_w6_pv_16 : heads == 8 ? oxe_w6_pv_8 : oxe_w6_pv_4;
            for (int d = 0; d < hd; d += 64/heads)
                pv((const uint8_t *)v + (d/32)*34, vs, pf, out + c*hd + d, hd, 2 + d%32, len);
        }
    }
    return true;
}
#endif

// Both KV formats use the same half-rounded probabilities and ordered sum.
void oxe_chunk_weights(const float * s, int64_t ss, int ncol, const int * nvalid,
                       int len, float scale, ggml_fp16_t * p16, float * ml) {
    int c0 = 0;
#ifdef OXE_W4_KV
    if (oxe_contracts_scores() && ncol >= 4 && len > 0 && len % 4 == 0) {
        for (; c0 < (ncol & ~3); c0 += 4) {
            if (nvalid[c0] < len || nvalid[c0 + 1] < len || nvalid[c0 + 2] < len || nvalid[c0 + 3] < len)
                break;
            oxe_w4_chunk4(s + c0 * ss, ss, p16 + (int64_t) c0 * len, len, len, ml + c0, ml + ncol + c0, scale);
        }
    }
#endif
    for (int c = c0; c < ncol; c++) {
        const float * x = s + (int64_t) c * ss;
        ggml_fp16_t * p = p16 + (int64_t) c * len;
        const int nv = std::min(std::max(nvalid[c], 0), len);
        float m = -INFINITY;
        float l = 0.0f;
        int i = 0;
        if (nv > 0) {
            // 2-pass fused softmax (bit-identical to scale + max + soft_max + f16 convert, zero stores to s):
            // Pass 1: read-only scaled max over [0, nv).
            float32x4_t vmax0 = vdupq_n_f32(-INFINITY);
            float32x4_t vmax1 = vdupq_n_f32(-INFINITY);
            int j = 0;
            for (; j + 7 < nv; j += 8) {
                vmax0 = vmaxq_f32(vmax0, vmulq_n_f32(vld1q_f32(x + j + 0), scale));
                vmax1 = vmaxq_f32(vmax1, vmulq_n_f32(vld1q_f32(x + j + 4), scale));
            }
            float32x4_t vmax = vmaxq_f32(vmax0, vmax1);
            for (; j + 3 < nv; j += 4) {
                vmax = vmaxq_f32(vmax, vmulq_n_f32(vld1q_f32(x + j), scale));
            }
            m = vmaxvq_f32(vmax);
            for (; j < nv; j++) {
                const float v = x[j] * scale;
                if (v > m) {
                    m = v;
                }
            }
            // Pass 2: exp(scale*x - m) -> f16 weights + exact f32 sum of those f16 weights.
#ifdef KERNELS_SYS_WAVE2_ENABLED
            i = nv & ~3;
            if (i) l = chunk_weights(x, p, i / 4, scale, m);
#else
            const float32x4_t vm = vdupq_n_f32(m);
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (; i + 3 < nv; i += 4) {
                const float32x4_t val = ggml_v_expf(vsubq_f32(vmulq_n_f32(vld1q_f32(x + i), scale), vm));
                const float16x4_t h = vcvt_f16_f32(val);
                vst1_f16((__fp16 *) (p + i), h);
                acc = vaddq_f32(acc, vcvt_f32_f16(h));
            }
            l = vaddvq_f32(acc);
#endif
            for (; i < nv; i++) {
                const __fp16 h = (__fp16) expf(x[i] * scale - m);
                memcpy(p + i, &h, 2);
                l += (float) h;
            }
        }
        for (; i < len; i++) {
            p[i] = 0;
        }
        ml[c] = m;
        ml[ncol + c] = l;
    }
}

// One (KV head, position chunk) work item. s: unscaled scores [col][ss] (f32; overwritten).
// nvalid[c]: column c's valid prefix of the chunk (0..len; masked positions are not read).
// len % 32 == 0: V^T rows vt + d*v_stride are read on [0, len) (finite beyond the valid prefix;
// those weights are +0). len_full (>= len, % 32 == 0): the dot length the result must equal
// (oxe_dot_f16_tile's tail rule; V^T rows readable and finite up to it): the full chunk, so a
// column's partial does not depend on how far the run's last lane reaches (batch invariance).
// p16: ncol*len halves of scratch. Writes the partial
// out[c*hd + d] = sum_p f16(exp(scale*s[c][p] - m_c)) * V[p][d] (f16 accumulation, one chunk),
// m[c] = max_p scale*s[c][p] (-inf when nvalid[c] == 0) and l[c] = sum_p f16(...) in f32 (0 then):
// ml[c] = m, ml[ncol + c] = l.
void oxe_attn_fchunk_f16(float * s, int64_t ss, int ncol, const int * nvalid, int len, int len_full, float scale,
                         const ggml_fp16_t * vt, int64_t v_stride, int hd, ggml_fp16_t * p16, float * out,
                         float * ml) {
#ifdef OXE_W4_KV
    if (len == len_full && (len == 32 || len == 256) &&
        oxe_w6_attention(s, ss, ncol, nvalid, scale, vt, v_stride, hd, p16, nullptr, out, ml, false, len)) return;
#endif
    oxe_chunk_weights(s, ss, ncol, nvalid, len, scale, p16, ml);
    int nf[256];
    const bool tail = len_full > len && ncol <= 256;
    for (int c = 0; tail && c < ncol; c++) {
        nf[c] = len_full;
    }
    oxe_dot_f16_tile(len, vt, v_stride, hd, p16, len, ncol, out, 1, hd, tail ? nf : nullptr);
}

// Merge of one column's chunk partials for dims [d0, d1): with M = max over chunks of m,
// w_ch = exp(m_ch - M) (0 for an empty chunk, l_ch == 0), L = sum w_ch * l_ch (chunk order),
// out[d] = (sum_ch w_ch * part[ch*ps + d]) * (1/L) * gate[d] (fma chain in chunk order).
// m / l of chunk ch at m[ch*mls] / l[ch*mls]. w: round_up(nch, 4) floats of scratch. The result
// of every d depends only on the chunk data, not on [d0, d1) (vector and scalar steps are both one
// fma), nor on trailing empty chunks (weight-0 chunks are skipped; every exp is the vector one).
void oxe_attn_fmerge_f32(int nch, const float * part, int64_t ps, const float * m, const float * l, int64_t mls,
                         int d0, int d1, const float * gate, float * out, float * w) {
    float mx = -INFINITY;
    for (int c = 0; c < nch; c++) {
        if (l[c * mls] > 0.0f) {
            mx = std::max(mx, m[c * mls]);
        }
    }
    const int nc4 = (nch + 3) & ~3;
    for (int c = 0; c < nc4; c++) {
        w[c] = c < nch && l[c * mls] > 0.0f ? m[c * mls] : mx;
    }
    const float32x4_t vmx = vdupq_n_f32(mx);
    for (int c = 0; c < nc4; c += 4) {
        vst1q_f32(w + c, ggml_v_expf(vsubq_f32(vld1q_f32(w + c), vmx)));  // w = exp(m - M)
    }
    float lsum = 0.0f;
    for (int c = 0; c < nch; c++) {
        if (!(l[c * mls] > 0.0f)) {
            w[c] = 0.0f;
        }
        if (w[c] != 0.0f) {
            lsum = fmaf(w[c], l[c * mls], lsum);
        }
    }
    const float inv = 1.0f / lsum;
    int d = d0;
#ifdef OXE_W4_KV
    if (nch > 0 && d0 >= 0 && d1 > d0 && d1 - d0 >= 16) {
        const int count = (d1 - d0) & ~15;
        oxe_w6_merge(nch, part + d, ps, w, gate + d, out + d, count, inv);
        d += count;
    }
#endif
    for (; d < d1 && (d & 3); d++) {
        float acc = 0.0f;
        for (int c = 0; c < nch; c++) {
            if (w[c] != 0.0f) {
                acc = fmaf(w[c], part[c * ps + d], acc);
            }
        }
        out[d] = (acc * inv) * gate[d];
    }
    for (; d + 3 < d1; d += 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int c = 0; c < nch; c++) {
            if (w[c] != 0.0f) {
                acc = vfmaq_n_f32(acc, vld1q_f32(part + c * ps + d), w[c]);
            }
        }
        vst1q_f32(out + d, vmulq_f32(vmulq_n_f32(acc, inv), vld1q_f32(gate + d)));
    }
    for (; d < d1; d++) {
        float acc = 0.0f;
        for (int c = 0; c < nch; c++) {
            if (w[c] != 0.0f) {
                acc = fmaf(w[c], part[c * ps + d], acc);
            }
        }
        out[d] = (acc * inv) * gate[d];
    }
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------
// O-13: int8 (Q8_0) KV cache kernels. A Q8_0 block is 34 bytes: f16 scale d, then 32 int8 q.
// ---------------------------------------------------------------------------------------------

namespace {

static inline float oxe_q8_d(const uint8_t * b) {
    __fp16 h;
    memcpy(&h, b, 2);
    return (float) h;
}

}  // namespace

#if defined(KERNELS_SYS_WAVE2_ENABLED) && defined(__ARM_FEATURE_MATMUL_INT8)
#include "oxe_qk8_asm.inc"
#endif

extern "C" {

#ifdef KERNELS_SYS_WAVE2_ENABLED
// SMMLA produces four scores per key. Transpose once for contiguous
// position stores, including the partial query group.
static inline void oxe_store_scores(float *o, int64_t stride, int cols,
                                    float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) {
    const auto ab = vtrnq_f32(a, b), cd = vtrnq_f32(c, d);
    vst1q_f32(o, vcombine_f32(vget_low_f32(ab.val[0]), vget_low_f32(cd.val[0])));
    if (cols > 1) vst1q_f32(o + stride, vcombine_f32(vget_low_f32(ab.val[1]), vget_low_f32(cd.val[1])));
    if (cols > 2) vst1q_f32(o + 2*stride, vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0])));
    if (cols > 3) vst1q_f32(o + 3*stride, vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1])));
}
#endif

// Scores of Q8_0 rows against Q8_0 columns: out[r*ox + c*oy] = ggml_vec_dot_q8_0_q8_0_generic(n,
// x + r*xs, y + c*ys) bit for bit: per block the exact int32 sum of 32 products (sdot), then
// sumf = fma(float(sumi), dx*dy, sumf) in block order (the generic loop as GCC contracts it).
// Blocking: 4 rows x 4 columns; query Q8_0 blocks and f16->f32 scales are hoisted ONCE out of
// the r0 position loop into 16B-aligned L1 tiles (for nb <= 16, ny <= 64); each row's 4 dots
// are 2 sdot each, folded to one int32x4 by pairwise adds and accumulated into one float32x4.
// Tails reuse the last row / column (computed, not stored). n % 32 == 0.
// Hoisted 4x4 Q8_0 tile dot helper (noinline so small nx < 8 calls pay zero stack setup):
// stages up to 64 (col-group, block) slots in 9 KiB L1 stack (64 cols at hd=128, 32 cols at hd=256),
// streams x rows with non-temporal PRFM PLDL1STRM, and handles arbitrary ny in chunks.
static void __attribute__((noinline)) oxe_dot_q8_tile_hoist(int nb, const uint8_t * x, int64_t xs, int nx,
                                                            const uint8_t * y, int64_t ys, int ny,
                                                            float * out, int64_t ox, int64_t oy) {
    const int32x4_t zi = vdupq_n_s32(0);
    constexpr int MAX_SLOTS = 64;  // 9 KiB stack: 16 cg x 4 blk (hd<=128) or 8 cg x 8 blk (hd<=256)
    const int cg_step = MAX_SLOTS / nb;
    const int ncg = (ny + 3) / 4;
    alignas(64) float  y_dy[MAX_SLOTS][4];
    alignas(64) int8_t y_qs[MAX_SLOTS][4][32];
    for (int cg_base = 0; cg_base < ncg; cg_base += cg_step) {
        const int cg_cnt = std::min(cg_step, ncg - cg_base);
        for (int cg = 0; cg < cg_cnt; cg++) {
            const int c0 = (cg_base + cg) * 4;
            const int nc = std::min(4, ny - c0);
            const uint8_t * yc[4];
            for (int c = 0; c < 4; c++) {
                yc[c] = y + (int64_t) (c0 + std::min(c, nc - 1)) * ys;
            }
            for (int ib = 0; ib < nb; ib++) {
                const int slot = cg * nb + ib;
                for (int c = 0; c < 4; c++) {
                    const uint8_t * b = yc[c] + ib * 34;
                    y_dy[slot][c] = oxe_q8_d(b);
                    vst1q_s8(y_qs[slot][c],      vld1q_s8((const int8_t *) (b + 2)));
                    vst1q_s8(y_qs[slot][c] + 16, vld1q_s8((const int8_t *) (b + 18)));
                }
            }
        }
        const int64_t row_bytes = (int64_t) nb * 34;
        const bool contig_x = (xs == row_bytes);
        // Prologue: stream the first upcoming 4-row tile into L1D ahead of LPDDR5X latency.
        if (4 < nx) {
            const int pf_nr = std::min(4, nx - 4);
            if (contig_x) {
                const uint8_t * pb = x + (int64_t) 4 * xs;
                const int64_t bytes = (int64_t) pf_nr * row_bytes;
                for (int64_t off = 0; off < bytes; off += 64) {
                    __builtin_prefetch(pb + off, 0, 0);
                }
            } else {
                for (int r = 0; r < pf_nr; r++) {
                    const uint8_t * pr = x + (int64_t) (4 + r) * xs;
                    __builtin_prefetch(pr, 0, 0);
                    if (row_bytes > 64)  __builtin_prefetch(pr + 64, 0, 0);
                    if (row_bytes > 128) __builtin_prefetch(pr + 128, 0, 0);
                }
            }
        }
        for (int r0 = 0; r0 < nx; r0 += 4) {
            const int nr = std::min(4, nx - r0);
            const uint8_t * xr[4];
            for (int r = 0; r < 4; r++) {
                xr[r] = x + (int64_t) (r0 + std::min(r, nr - 1)) * xs;
            }
            // 3-cache-line streaming prefetch 8 rows ahead (~1.1 KiB at hd=128, hides LPDDR5X latency).
            if (r0 + 8 < nx) {
                const int pf_nr = std::min(4, nx - (r0 + 8));
                if (contig_x) {
                    const uint8_t * pb = x + (int64_t) (r0 + 8) * xs;
                    const int64_t bytes = (int64_t) pf_nr * row_bytes;
                    for (int64_t off = 0; off < bytes; off += 64) {
                        __builtin_prefetch(pb + off, 0, 0);
                    }
                } else {
                    for (int r = 0; r < pf_nr; r++) {
                        const uint8_t * pr = x + (int64_t) (r0 + 8 + r) * xs;
                        __builtin_prefetch(pr, 0, 0);
                        if (row_bytes > 64)  __builtin_prefetch(pr + 64, 0, 0);
                        if (row_bytes > 128) __builtin_prefetch(pr + 128, 0, 0);
                    }
                }
            }
            for (int cg = 0; cg < cg_cnt; cg++) {
                const int c0 = (cg_base + cg) * 4;
                const int nc = std::min(4, ny - c0);
                float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
                for (int ib = 0; ib < nb; ib++) {
                    const int slot = cg * nb + ib;
                    const float32x4_t dyv = vld1q_f32(y_dy[slot]);
                    const int8x16_t ya0 = vld1q_s8(y_qs[slot][0]),      yb0 = vld1q_s8(y_qs[slot][0] + 16);
                    const int8x16_t ya1 = vld1q_s8(y_qs[slot][1]),      yb1 = vld1q_s8(y_qs[slot][1] + 16);
                    const int8x16_t ya2 = vld1q_s8(y_qs[slot][2]),      yb2 = vld1q_s8(y_qs[slot][2] + 16);
                    const int8x16_t ya3 = vld1q_s8(y_qs[slot][3]),      yb3 = vld1q_s8(y_qs[slot][3] + 16);
                    for (int r = 0; r < 4; r++) {
                        const uint8_t * b = xr[r] + ib * 34;
                        const float dx = oxe_q8_d(b);
                        const int8x16_t xa = vld1q_s8((const int8_t *) (b + 2));
                        const int8x16_t xb = vld1q_s8((const int8_t *) (b + 18));
                        const int32x4_t s0 = vdotq_s32(vdotq_s32(zi, xa, ya0), xb, yb0);
                        const int32x4_t s1 = vdotq_s32(vdotq_s32(zi, xa, ya1), xb, yb1);
                        const int32x4_t s2 = vdotq_s32(vdotq_s32(zi, xa, ya2), xb, yb2);
                        const int32x4_t s3 = vdotq_s32(vdotq_s32(zi, xa, ya3), xb, yb3);
                        const int32x4_t si = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                        acc[r] = vfmaq_f32(acc[r], vcvtq_f32_s32(si), vmulq_n_f32(dyv, dx));
                    }
                }
                for (int r = 0; r < nr; r++) {
                    float a[4];
                    vst1q_f32(a, acc[r]);
                    for (int c = 0; c < nc; c++) {
                        out[(int64_t) (r0 + r) * ox + (int64_t) (c0 + c) * oy] = a[c];
                    }
                }
            }
        }
    }
}

// ARMv8.6 i8mm (SMMLA) hoisted 4x8 Q8_0 tile dot helper:
// Bit-identical (0-ULP exact) to oxe_dot_q8_tile_hoist / ggml_vec_dot_q8_0_q8_0_generic:
// per Q8_0 block (32 int8 elements), vmmlaq_s32 computes the exact int32 dot product of 2 rows x 2 cols
// over 8 elements per instruction (4 SMMLA per 2x2 block), then accumulates fma(float(sumi), dx*dy, acc)
// in exact block order. Processes 4 rows x 8 cols (2 row-pairs x 4 col-pairs) in 22 NEON registers
// with zero spills, hoisting y in SMMLA pair layout once outside the r0 loop (9 KiB L1 stack).
static void __attribute__((noinline)) oxe_dot_q8_tile_hoist_smmla(int nb, const uint8_t * x, int64_t xs, int nx,
                                                                  const uint8_t * y, int64_t ys, int ny,
                                                                  float * out, int64_t ox, int64_t oy) {
    const int32x4_t zi = vdupq_n_s32(0);
    const float32x4_t zf = vdupq_n_f32(0.0f);
    constexpr int MAX_SLOTS = 64;  // 9 KiB stack: 16 cg x 4 blk (hd<=128) or 8 cg x 8 blk (hd<=256)
    int cg_step = MAX_SLOTS / nb;
    if (cg_step >= 2) {
        cg_step &= ~1;  // keep even so cg pairs stay aligned for 4x8 SMMLA tiles
    }
    const int ncg = (ny + 3) / 4;
    alignas(64) float  y_dy[MAX_SLOTS][4];
    alignas(64) int8_t y_qs[MAX_SLOTS][2][4][16];  // [slot][col-pair 0..1][k-chunk 0..3][16 bytes]
    for (int cg_base = 0; cg_base < ncg; cg_base += cg_step) {
        const int cg_cnt = std::min(cg_step, ncg - cg_base);
        for (int cg = 0; cg < cg_cnt; cg++) {
            const int c0 = (cg_base + cg) * 4;
            const int nc = std::min(4, ny - c0);
            const uint8_t * yc[4];
            for (int c = 0; c < 4; c++) {
                yc[c] = y + (int64_t) (c0 + std::min(c, nc - 1)) * ys;
            }
            for (int ib = 0; ib < nb; ib++) {
                const int slot = cg * nb + ib;
                for (int c = 0; c < 4; c++) {
                    y_dy[slot][c] = oxe_q8_d(yc[c] + ib * 34);
                }
                for (int p = 0; p < 2; p++) {
                    const uint8_t * b0 = yc[2 * p + 0] + ib * 34;
                    const uint8_t * b1 = yc[2 * p + 1] + ib * 34;
                    const int8x16_t a0 = vld1q_s8((const int8_t *) (b0 + 2));
                    const int8x16_t a1 = vld1q_s8((const int8_t *) (b1 + 2));
                    const int8x16_t c0v = vld1q_s8((const int8_t *) (b0 + 18));
                    const int8x16_t c1v = vld1q_s8((const int8_t *) (b1 + 18));
                    vst1q_s8(y_qs[slot][p][0], vcombine_s8(vget_low_s8(a0),  vget_low_s8(a1)));
                    vst1q_s8(y_qs[slot][p][1], vcombine_s8(vget_high_s8(a0), vget_high_s8(a1)));
                    vst1q_s8(y_qs[slot][p][2], vcombine_s8(vget_low_s8(c0v), vget_low_s8(c1v)));
                    vst1q_s8(y_qs[slot][p][3], vcombine_s8(vget_high_s8(c0v), vget_high_s8(c1v)));
                }
            }
        }
        const int64_t row_bytes = (int64_t) nb * 34;
        const bool contig_x = (xs == row_bytes);
        if (4 < nx) {
            const int pf_nr = std::min(4, nx - 4);
            if (contig_x) {
                const uint8_t * pb = x + (int64_t) 4 * xs;
                const int64_t bytes = (int64_t) pf_nr * row_bytes;
                for (int64_t off = 0; off < bytes; off += 64) {
                    __builtin_prefetch(pb + off, 0, 0);
                }
            } else {
                for (int r = 0; r < pf_nr; r++) {
                    const uint8_t * pr = x + (int64_t) (4 + r) * xs;
                    __builtin_prefetch(pr, 0, 0);
                    if (row_bytes > 64)  __builtin_prefetch(pr + 64, 0, 0);
                    if (row_bytes > 128) __builtin_prefetch(pr + 128, 0, 0);
                }
            }
        }
        for (int r0 = 0; r0 < nx; r0 += 4) {
            const int nr = std::min(4, nx - r0);
            const uint8_t * xr[4];
            for (int r = 0; r < 4; r++) {
                xr[r] = x + (int64_t) (r0 + std::min(r, nr - 1)) * xs;
            }
            if (r0 + 8 < nx) {
                const int pf_nr = std::min(4, nx - (r0 + 8));
                if (contig_x) {
                    const uint8_t * pb = x + (int64_t) (r0 + 8) * xs;
                    const int64_t bytes = (int64_t) pf_nr * row_bytes;
                    for (int64_t off = 0; off < bytes; off += 64) {
                        __builtin_prefetch(pb + off, 0, 0);
                    }
                } else {
                    for (int r = 0; r < pf_nr; r++) {
                        const uint8_t * pr = x + (int64_t) (r0 + 8 + r) * xs;
                        __builtin_prefetch(pr, 0, 0);
                        if (row_bytes > 64)  __builtin_prefetch(pr + 64, 0, 0);
                        if (row_bytes > 128) __builtin_prefetch(pr + 128, 0, 0);
                    }
                }
            }
#if defined(OXE_W4_KV) && defined(__ARM_FEATURE_MATMUL_INT8)
            if (nr == 4 && ox == 1 && cg_cnt % 2 == 0 && cg_base + cg_cnt <= ny / 4) {
                for (int cg = 0; cg < cg_cnt; cg += 2) {
                    oxe_w4_qk8(nb, xr[0], xs, y_qs[cg * nb], y_dy[cg * nb],
                               out + r0 + (cg_base + cg) * 4 * oy, oy);
                }
                continue;
            }
#endif
            // When cg_cnt > 2 (ny >= 12: verify batches T=4..32), pack the 4 x rows ONCE outside
            // the cg loop (1.1 KiB in L1D) so every column tile reuses pre-packed SMMLA x operands.
            if (cg_cnt > 2) {
                alignas(64) int8_t x01_buf[8][4][16];
                alignas(64) int8_t x23_buf[8][4][16];
                alignas(16) float  x_dx[8][4];
                for (int ib = 0; ib < nb; ib++) {
                    const uint8_t * bx0 = xr[0] + ib * 34;
                    const uint8_t * bx1 = xr[1] + ib * 34;
                    const uint8_t * bx2 = xr[2] + ib * 34;
                    const uint8_t * bx3 = xr[3] + ib * 34;
                    x_dx[ib][0] = oxe_q8_d(bx0);
                    x_dx[ib][1] = oxe_q8_d(bx1);
                    x_dx[ib][2] = oxe_q8_d(bx2);
                    x_dx[ib][3] = oxe_q8_d(bx3);
                    const int8x16_t xa0 = vld1q_s8((const int8_t *) (bx0 + 2));
                    const int8x16_t xb0 = vld1q_s8((const int8_t *) (bx0 + 18));
                    const int8x16_t xa1 = vld1q_s8((const int8_t *) (bx1 + 2));
                    const int8x16_t xb1 = vld1q_s8((const int8_t *) (bx1 + 18));
                    const int8x16_t xa2 = vld1q_s8((const int8_t *) (bx2 + 2));
                    const int8x16_t xb2 = vld1q_s8((const int8_t *) (bx2 + 18));
                    const int8x16_t xa3 = vld1q_s8((const int8_t *) (bx3 + 2));
                    const int8x16_t xb3 = vld1q_s8((const int8_t *) (bx3 + 18));
                    vst1q_s8(x01_buf[ib][0], vcombine_s8(vget_low_s8(xa0),  vget_low_s8(xa1)));
                    vst1q_s8(x01_buf[ib][1], vcombine_s8(vget_high_s8(xa0), vget_high_s8(xa1)));
                    vst1q_s8(x01_buf[ib][2], vcombine_s8(vget_low_s8(xb0),  vget_low_s8(xb1)));
                    vst1q_s8(x01_buf[ib][3], vcombine_s8(vget_high_s8(xb0), vget_high_s8(xb1)));
                    vst1q_s8(x23_buf[ib][0], vcombine_s8(vget_low_s8(xa2),  vget_low_s8(xa3)));
                    vst1q_s8(x23_buf[ib][1], vcombine_s8(vget_high_s8(xa2), vget_high_s8(xa3)));
                    vst1q_s8(x23_buf[ib][2], vcombine_s8(vget_low_s8(xb2),  vget_low_s8(xb3)));
                    vst1q_s8(x23_buf[ib][3], vcombine_s8(vget_high_s8(xb2), vget_high_s8(xb3)));
                }
                int cg = 0;
                for (; cg + 1 < cg_cnt; cg += 2) {
                    const int c0 = (cg_base + cg) * 4;
                    const int nc0 = std::min(4, ny - c0);
                    const int nc1 = std::min(4, ny - (c0 + 4));
                    float32x4_t acc00 = zf, acc01 = zf;
                    float32x4_t acc10 = zf, acc11 = zf;
                    float32x4_t acc20 = zf, acc21 = zf;
                    float32x4_t acc30 = zf, acc31 = zf;
#if defined(KERNELS_SYS_WAVE2_ENABLED) && defined(__ARM_FEATURE_MATMUL_INT8)
                    oxe_qk8<true>(nb, x01_buf, x23_buf, x_dx, nullptr,
                        y_qs[cg * nb], y_qs[(cg + 1) * nb], y_dy[cg * nb], y_dy[(cg + 1) * nb],
                        acc00, acc01, acc10, acc11, acc20, acc21, acc30, acc31);
#else
                    for (int ib = 0; ib < nb; ib++) {
                        const int slot0 = cg * nb + ib;
                        const int slot1 = (cg + 1) * nb + ib;
                        int32x4_t m00 = zi, m01 = zi, m02 = zi, m03 = zi;
                        int32x4_t m10 = zi, m11 = zi, m12 = zi, m13 = zi;
                        for (int k = 0; k < 4; k++) {
                            const int8x16_t x01 = vld1q_s8(x01_buf[ib][k]);
                            const int8x16_t x23 = vld1q_s8(x23_buf[ib][k]);
                            const int8x16_t y0 = vld1q_s8(y_qs[slot0][0][k]);
                            const int8x16_t y1 = vld1q_s8(y_qs[slot0][1][k]);
                            const int8x16_t y2 = vld1q_s8(y_qs[slot1][0][k]);
                            const int8x16_t y3 = vld1q_s8(y_qs[slot1][1][k]);
                            m00 = vmmlaq_s32(m00, x01, y0);
                            m01 = vmmlaq_s32(m01, x01, y1);
                            m02 = vmmlaq_s32(m02, x01, y2);
                            m03 = vmmlaq_s32(m03, x01, y3);
                            m10 = vmmlaq_s32(m10, x23, y0);
                            m11 = vmmlaq_s32(m11, x23, y1);
                            m12 = vmmlaq_s32(m12, x23, y2);
                            m13 = vmmlaq_s32(m13, x23, y3);
                        }
                        const float32x4_t dy0 = vld1q_f32(y_dy[slot0]);
                        const float32x4_t dy1 = vld1q_f32(y_dy[slot1]);
                        acc00 = vfmaq_f32(acc00, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m00),  vget_low_s32(m01))),  vmulq_n_f32(dy0, x_dx[ib][0]));
                        acc01 = vfmaq_f32(acc01, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m02),  vget_low_s32(m03))),  vmulq_n_f32(dy1, x_dx[ib][0]));
                        acc10 = vfmaq_f32(acc10, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m00), vget_high_s32(m01))), vmulq_n_f32(dy0, x_dx[ib][1]));
                        acc11 = vfmaq_f32(acc11, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m02), vget_high_s32(m03))), vmulq_n_f32(dy1, x_dx[ib][1]));
                        acc20 = vfmaq_f32(acc20, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m10),  vget_low_s32(m11))),  vmulq_n_f32(dy0, x_dx[ib][2]));
                        acc21 = vfmaq_f32(acc21, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m12),  vget_low_s32(m13))),  vmulq_n_f32(dy1, x_dx[ib][2]));
                        acc30 = vfmaq_f32(acc30, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m10), vget_high_s32(m11))), vmulq_n_f32(dy0, x_dx[ib][3]));
                        acc31 = vfmaq_f32(acc31, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m12), vget_high_s32(m13))), vmulq_n_f32(dy1, x_dx[ib][3]));
                    }
#endif
#ifdef KERNELS_SYS_WAVE2_ENABLED
                    if (nr == 4 && ox == 1) {
                        float *o = out + r0 + c0 * oy;
                        oxe_store_scores(o, oy, nc0, acc00, acc10, acc20, acc30);
                        oxe_store_scores(o + 4*oy, oy, nc1, acc01, acc11, acc21, acc31);
                    } else
#endif
                    {
                        const float32x4_t ra0[4] = {acc00, acc10, acc20, acc30};
                        const float32x4_t ra1[4] = {acc01, acc11, acc21, acc31};
                        for (int r = 0; r < nr; r++) {
                            float a0[4], a1[4];
                            vst1q_f32(a0, ra0[r]);
                            vst1q_f32(a1, ra1[r]);
                            for (int c = 0; c < nc0; c++) {
                                out[(int64_t) (r0 + r) * ox + (int64_t) (c0 + c) * oy] = a0[c];
                            }
                            for (int c = 0; c < nc1; c++) {
                                out[(int64_t) (r0 + r) * ox + (int64_t) (c0 + 4 + c) * oy] = a1[c];
                            }
                        }
                    }
                }
                if (cg < cg_cnt) {
                    const int c0 = (cg_base + cg) * 4;
                    const int nc = std::min(4, ny - c0);
                    float32x4_t acc0 = zf, acc1 = zf, acc2 = zf, acc3 = zf;
                    for (int ib = 0; ib < nb; ib++) {
                        const int slot = cg * nb + ib;
                        int32x4_t m00 = zi, m01 = zi, m10 = zi, m11 = zi;
                        for (int k = 0; k < 4; k++) {
                            const int8x16_t x01 = vld1q_s8(x01_buf[ib][k]);
                            const int8x16_t x23 = vld1q_s8(x23_buf[ib][k]);
                            const int8x16_t y0 = vld1q_s8(y_qs[slot][0][k]);
                            const int8x16_t y1 = vld1q_s8(y_qs[slot][1][k]);
                            m00 = vmmlaq_s32(m00, x01, y0);
                            m01 = vmmlaq_s32(m01, x01, y1);
                            m10 = vmmlaq_s32(m10, x23, y0);
                            m11 = vmmlaq_s32(m11, x23, y1);
                        }
                        const float32x4_t dy0 = vld1q_f32(y_dy[slot]);
                        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m00),  vget_low_s32(m01))),  vmulq_n_f32(dy0, x_dx[ib][0]));
                        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m00), vget_high_s32(m01))), vmulq_n_f32(dy0, x_dx[ib][1]));
                        acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m10),  vget_low_s32(m11))),  vmulq_n_f32(dy0, x_dx[ib][2]));
                        acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m10), vget_high_s32(m11))), vmulq_n_f32(dy0, x_dx[ib][3]));
                    }
#ifdef KERNELS_SYS_WAVE2_ENABLED
                    if (nr == 4 && ox == 1) {
                        float *o = out + r0 + c0 * oy;
                        oxe_store_scores(o, oy, nc, acc0, acc1, acc2, acc3);
                    } else
#endif
                    {
                        const float32x4_t ra[4] = {acc0, acc1, acc2, acc3};
                        for (int r = 0; r < nr; r++) {
                            float a[4];
                            vst1q_f32(a, ra[r]);
                            for (int c = 0; c < nc; c++) {
                                out[(int64_t) (r0 + r) * ox + (int64_t) (c0 + c) * oy] = a[c];
                            }
                        }
                    }
                }
                continue;
            }
            int cg = 0;
            for (; cg + 1 < cg_cnt; cg += 2) {
                const int c0 = (cg_base + cg) * 4;
                const int nc0 = std::min(4, ny - c0);
                const int nc1 = std::min(4, ny - (c0 + 4));
                float32x4_t acc00 = zf, acc01 = zf;
                float32x4_t acc10 = zf, acc11 = zf;
                float32x4_t acc20 = zf, acc21 = zf;
                float32x4_t acc30 = zf, acc31 = zf;
#if defined(KERNELS_SYS_WAVE2_ENABLED) && defined(__ARM_FEATURE_MATMUL_INT8)
                oxe_qk8<false>(nb, xr[0], xr[1], xr[2], xr[3],
                    y_qs[cg * nb], y_qs[(cg + 1) * nb], y_dy[cg * nb], y_dy[(cg + 1) * nb],
                    acc00, acc01, acc10, acc11, acc20, acc21, acc30, acc31);
#else
                for (int ib = 0; ib < nb; ib++) {
                    const int slot0 = cg * nb + ib;
                    const int slot1 = (cg + 1) * nb + ib;
                    const uint8_t * bx0 = xr[0] + ib * 34;
                    const uint8_t * bx1 = xr[1] + ib * 34;
                    const uint8_t * bx2 = xr[2] + ib * 34;
                    const uint8_t * bx3 = xr[3] + ib * 34;
                    const float dx0 = oxe_q8_d(bx0);
                    const float dx1 = oxe_q8_d(bx1);
                    const float dx2 = oxe_q8_d(bx2);
                    const float dx3 = oxe_q8_d(bx3);
                    const int8x16_t xa0 = vld1q_s8((const int8_t *) (bx0 + 2));
                    const int8x16_t xb0 = vld1q_s8((const int8_t *) (bx0 + 18));
                    const int8x16_t xa1 = vld1q_s8((const int8_t *) (bx1 + 2));
                    const int8x16_t xb1 = vld1q_s8((const int8_t *) (bx1 + 18));
                    const int8x16_t xa2 = vld1q_s8((const int8_t *) (bx2 + 2));
                    const int8x16_t xb2 = vld1q_s8((const int8_t *) (bx2 + 18));
                    const int8x16_t xa3 = vld1q_s8((const int8_t *) (bx3 + 2));
                    const int8x16_t xb3 = vld1q_s8((const int8_t *) (bx3 + 18));
                    const int8x16_t x01[4] = {
                        vcombine_s8(vget_low_s8(xa0),  vget_low_s8(xa1)),
                        vcombine_s8(vget_high_s8(xa0), vget_high_s8(xa1)),
                        vcombine_s8(vget_low_s8(xb0),  vget_low_s8(xb1)),
                        vcombine_s8(vget_high_s8(xb0), vget_high_s8(xb1)),
                    };
                    const int8x16_t x23[4] = {
                        vcombine_s8(vget_low_s8(xa2),  vget_low_s8(xa3)),
                        vcombine_s8(vget_high_s8(xa2), vget_high_s8(xa3)),
                        vcombine_s8(vget_low_s8(xb2),  vget_low_s8(xb3)),
                        vcombine_s8(vget_high_s8(xb2), vget_high_s8(xb3)),
                    };
                    int32x4_t m00 = zi, m01 = zi, m02 = zi, m03 = zi;
                    int32x4_t m10 = zi, m11 = zi, m12 = zi, m13 = zi;
                    for (int k = 0; k < 4; k++) {
                        const int8x16_t y0 = vld1q_s8(y_qs[slot0][0][k]);
                        const int8x16_t y1 = vld1q_s8(y_qs[slot0][1][k]);
                        const int8x16_t y2 = vld1q_s8(y_qs[slot1][0][k]);
                        const int8x16_t y3 = vld1q_s8(y_qs[slot1][1][k]);
                        m00 = vmmlaq_s32(m00, x01[k], y0);
                        m01 = vmmlaq_s32(m01, x01[k], y1);
                        m02 = vmmlaq_s32(m02, x01[k], y2);
                        m03 = vmmlaq_s32(m03, x01[k], y3);
                        m10 = vmmlaq_s32(m10, x23[k], y0);
                        m11 = vmmlaq_s32(m11, x23[k], y1);
                        m12 = vmmlaq_s32(m12, x23[k], y2);
                        m13 = vmmlaq_s32(m13, x23[k], y3);
                    }
                    const float32x4_t dy0 = vld1q_f32(y_dy[slot0]);
                    const float32x4_t dy1 = vld1q_f32(y_dy[slot1]);
                    acc00 = vfmaq_f32(acc00, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m00),  vget_low_s32(m01))),  vmulq_n_f32(dy0, dx0));
                    acc01 = vfmaq_f32(acc01, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m02),  vget_low_s32(m03))),  vmulq_n_f32(dy1, dx0));
                    acc10 = vfmaq_f32(acc10, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m00), vget_high_s32(m01))), vmulq_n_f32(dy0, dx1));
                    acc11 = vfmaq_f32(acc11, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m02), vget_high_s32(m03))), vmulq_n_f32(dy1, dx1));
                    acc20 = vfmaq_f32(acc20, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m10),  vget_low_s32(m11))),  vmulq_n_f32(dy0, dx2));
                    acc21 = vfmaq_f32(acc21, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m12),  vget_low_s32(m13))),  vmulq_n_f32(dy1, dx2));
                    acc30 = vfmaq_f32(acc30, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m10), vget_high_s32(m11))), vmulq_n_f32(dy0, dx3));
                    acc31 = vfmaq_f32(acc31, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m12), vget_high_s32(m13))), vmulq_n_f32(dy1, dx3));
                }
#endif
#ifdef KERNELS_SYS_WAVE2_ENABLED
                if (nr == 4 && ox == 1) {
                    float *o = out + r0 + c0 * oy;
                    oxe_store_scores(o, oy, nc0, acc00, acc10, acc20, acc30);
                    oxe_store_scores(o + 4*oy, oy, nc1, acc01, acc11, acc21, acc31);
                } else
#endif
                {
                    const float32x4_t ra0[4] = {acc00, acc10, acc20, acc30};
                    const float32x4_t ra1[4] = {acc01, acc11, acc21, acc31};
                    for (int r = 0; r < nr; r++) {
                        float a0[4], a1[4];
                        vst1q_f32(a0, ra0[r]);
                        vst1q_f32(a1, ra1[r]);
                        for (int c = 0; c < nc0; c++) {
                            out[(int64_t) (r0 + r) * ox + (int64_t) (c0 + c) * oy] = a0[c];
                        }
                        for (int c = 0; c < nc1; c++) {
                            out[(int64_t) (r0 + r) * ox + (int64_t) (c0 + 4 + c) * oy] = a1[c];
                        }
                    }
                }
            }
            if (cg < cg_cnt) {
                const int c0 = (cg_base + cg) * 4;
                const int nc = std::min(4, ny - c0);
                float32x4_t acc0 = zf, acc1 = zf, acc2 = zf, acc3 = zf;
                for (int ib = 0; ib < nb; ib++) {
                    const int slot = cg * nb + ib;
                    const uint8_t * bx0 = xr[0] + ib * 34;
                    const uint8_t * bx1 = xr[1] + ib * 34;
                    const uint8_t * bx2 = xr[2] + ib * 34;
                    const uint8_t * bx3 = xr[3] + ib * 34;
                    const float dx0 = oxe_q8_d(bx0);
                    const float dx1 = oxe_q8_d(bx1);
                    const float dx2 = oxe_q8_d(bx2);
                    const float dx3 = oxe_q8_d(bx3);
                    const int8x16_t xa0 = vld1q_s8((const int8_t *) (bx0 + 2));
                    const int8x16_t xb0 = vld1q_s8((const int8_t *) (bx0 + 18));
                    const int8x16_t xa1 = vld1q_s8((const int8_t *) (bx1 + 2));
                    const int8x16_t xb1 = vld1q_s8((const int8_t *) (bx1 + 18));
                    const int8x16_t xa2 = vld1q_s8((const int8_t *) (bx2 + 2));
                    const int8x16_t xb2 = vld1q_s8((const int8_t *) (bx2 + 18));
                    const int8x16_t xa3 = vld1q_s8((const int8_t *) (bx3 + 2));
                    const int8x16_t xb3 = vld1q_s8((const int8_t *) (bx3 + 18));
                    const int8x16_t x01[4] = {
                        vcombine_s8(vget_low_s8(xa0),  vget_low_s8(xa1)),
                        vcombine_s8(vget_high_s8(xa0), vget_high_s8(xa1)),
                        vcombine_s8(vget_low_s8(xb0),  vget_low_s8(xb1)),
                        vcombine_s8(vget_high_s8(xb0), vget_high_s8(xb1)),
                    };
                    const int8x16_t x23[4] = {
                        vcombine_s8(vget_low_s8(xa2),  vget_low_s8(xa3)),
                        vcombine_s8(vget_high_s8(xa2), vget_high_s8(xa3)),
                        vcombine_s8(vget_low_s8(xb2),  vget_low_s8(xb3)),
                        vcombine_s8(vget_high_s8(xb2), vget_high_s8(xb3)),
                    };
                    int32x4_t m00 = zi, m01 = zi, m10 = zi, m11 = zi;
                    for (int k = 0; k < 4; k++) {
                        const int8x16_t y0 = vld1q_s8(y_qs[slot][0][k]);
                        const int8x16_t y1 = vld1q_s8(y_qs[slot][1][k]);
                        m00 = vmmlaq_s32(m00, x01[k], y0);
                        m01 = vmmlaq_s32(m01, x01[k], y1);
                        m10 = vmmlaq_s32(m10, x23[k], y0);
                        m11 = vmmlaq_s32(m11, x23[k], y1);
                    }
                    const float32x4_t dy0 = vld1q_f32(y_dy[slot]);
                    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m00),  vget_low_s32(m01))),  vmulq_n_f32(dy0, dx0));
                    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m00), vget_high_s32(m01))), vmulq_n_f32(dy0, dx1));
                    acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vcombine_s32(vget_low_s32(m10),  vget_low_s32(m11))),  vmulq_n_f32(dy0, dx2));
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vcombine_s32(vget_high_s32(m10), vget_high_s32(m11))), vmulq_n_f32(dy0, dx3));
                }
#ifdef KERNELS_SYS_WAVE2_ENABLED
                if (nr == 4 && ox == 1) {
                    float *o = out + r0 + c0 * oy;
                    oxe_store_scores(o, oy, nc, acc0, acc1, acc2, acc3);
                } else
#endif
                {
                    const float32x4_t ra[4] = {acc0, acc1, acc2, acc3};
                    for (int r = 0; r < nr; r++) {
                        float a[4];
                        vst1q_f32(a, ra[r]);
                        for (int c = 0; c < nc; c++) {
                            out[(int64_t) (r0 + r) * ox + (int64_t) (c0 + c) * oy] = a[c];
                        }
                    }
                }
            }
        }
    }
}

void oxe_dot_q8_tile(int n, const uint8_t * x, int64_t xs, int nx, const uint8_t * y, int64_t ys, int ny,
                     float * out, int64_t ox, int64_t oy) {
    const int nb = n / 32;
    if (nb >= 1 && nb <= 8 && nx >= 8 && ny >= 8) {
        oxe_dot_q8_tile_hoist_smmla(nb, x, xs, nx, y, ys, ny, out, ox, oy);
        return;
    }
#ifdef KERNELS_SYS_WAVE2_ENABLED
    // Keep the wider SMMLA prefill path above. Decode has few query columns.
    if (nb > 0 && nx >= 4 && ny >= 1 && ny <= 7) {
        static QkTile * const tiles[] = {oxe_w2_qk1, oxe_w2_qk2, oxe_w2_qk3, oxe_w2_qk4};
        const int rows = nx & ~3;
        for (int c = 0; c < ny; c += 4) {
            const auto tile = tiles[std::min(4, ny - c) - 1];
            for (int r = 0; r < rows; r += 4) {
                tile(nb, x + r * xs, xs, y + c * ys, ys, out + r * ox + c * oy, ox, oy);
            }
        }
        if (rows == nx) return;
        x += rows * xs;
        out += rows * ox;
        nx -= rows;
    }
#endif
    if ((nb >= 1 && nb <= 4 && nx >= 8) || (nb > 4 && nb <= 8 && nx >= 64)) {
        oxe_dot_q8_tile_hoist(nb, x, xs, nx, y, ys, ny, out, ox, oy);
        return;
    }
    const int32x4_t zi = vdupq_n_s32(0);
    for (int r0 = 0; r0 < nx; r0 += 4) {
        const int nr = std::min(4, nx - r0);
        const uint8_t * xr[4];
        for (int r = 0; r < 4; r++) {
            xr[r] = x + (int64_t) (r0 + std::min(r, nr - 1)) * xs;
        }
        for (int c0 = 0; c0 < ny; c0 += 4) {
            const int nc = std::min(4, ny - c0);
            const uint8_t * yc[4];
            for (int c = 0; c < 4; c++) {
                yc[c] = y + (int64_t) (c0 + std::min(c, nc - 1)) * ys;
            }
            float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (int ib = 0; ib < nb; ib++) {
                int8x16_t ya[4], yb[4];
                float dy[4];
                for (int c = 0; c < 4; c++) {
                    const uint8_t * b = yc[c] + ib * 34;
                    dy[c] = oxe_q8_d(b);
                    ya[c] = vld1q_s8((const int8_t *) (b + 2));
                    yb[c] = vld1q_s8((const int8_t *) (b + 18));
                }
                const float32x4_t dyv = vld1q_f32(dy);
                for (int r = 0; r < 4; r++) {
                    const uint8_t * b = xr[r] + ib * 34;
                    const float dx = oxe_q8_d(b);
                    const int8x16_t xa = vld1q_s8((const int8_t *) (b + 2));
                    const int8x16_t xb = vld1q_s8((const int8_t *) (b + 18));
                    const int32x4_t s0 = vdotq_s32(vdotq_s32(zi, xa, ya[0]), xb, yb[0]);
                    const int32x4_t s1 = vdotq_s32(vdotq_s32(zi, xa, ya[1]), xb, yb[1]);
                    const int32x4_t s2 = vdotq_s32(vdotq_s32(zi, xa, ya[2]), xb, yb[2]);
                    const int32x4_t s3 = vdotq_s32(vdotq_s32(zi, xa, ya[3]), xb, yb[3]);
                    const int32x4_t si = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                    // dx*dy as the generic loop rounds it (multiplication commutes exactly)
                    acc[r] = vfmaq_f32(acc[r], vcvtq_f32_s32(si), vmulq_n_f32(dyv, dx));
                }
            }
            for (int r = 0; r < nr; r++) {
                float a[4];
                vst1q_f32(a, acc[r]);
                for (int c = 0; c < nc; c++) {
                    out[(int64_t) (r0 + r) * ox + (int64_t) (c0 + c) * oy] = a[c];
                }
            }
        }
    }
}

// Outputs over Q8_0 V rows (one per position): out[c*hd + d] = sum over p in [p0, p1), in
// increasing p, of fma(deq(V[p])[d], prob[c][p], acc) starting from +0, with deq = q * d in f32
// (ggml dequantize_row_q8_0, exact) and prob the f16 probability (exact in f32).
// V rows: v + p*vs; probabilities: prob + c*ps + p (f16). pscr: scratch of
// (p1 - p0) * round_up(ncol, 4) floats (the chunk's probabilities, [p][c], zero padded).
// Blocking: 16 dims (one half block: 16 int8 -> 4 float32x4) x 4 columns = 16 accumulator
// registers held over all positions of the chunk; per position the half block is loaded and
// dequantised once per column group and FMA'd into the 4 columns by lane (vfmaq_laneq_f32).
// The chunk's rows (callers use <= 256 positions, 70 KB at hd 256) stay in L1 across the passes.
void oxe_pv_q8(int hd, const uint8_t * v, int64_t vs, int p0, int p1, const uint16_t * prob, int64_t ps, int ncol,
               float * out, float * pscr) {
    const int np = p1 - p0;
    const int nc4 = (ncol + 3) & ~3;
    for (int p = 0; p < np; p++) {
        for (int c = 0; c < nc4; c++) {
            if (c < ncol) {
                __fp16 h;
                memcpy(&h, prob + (int64_t) c * ps + p0 + p, 2);
                pscr[p * nc4 + c] = (float) h;
            } else {
                pscr[p * nc4 + c] = 0.0f;
            }
        }
    }
    for (int dc = 0; dc < hd; dc += 16) {
        const int blk = dc / 32;
        const int half = (dc % 32) / 16;
        for (int c0 = 0; c0 < nc4; c0 += 4) {
            float32x4_t a0[4], a1[4], a2[4], a3[4];  // [column][dims 4k..4k+3]
            for (int k = 0; k < 4; k++) {
                a0[k] = vdupq_n_f32(0.0f);
                a1[k] = vdupq_n_f32(0.0f);
                a2[k] = vdupq_n_f32(0.0f);
                a3[k] = vdupq_n_f32(0.0f);
            }
            for (int p = 0; p < np; p++) {
                const uint8_t * b = v + (int64_t) (p0 + p) * vs + blk * 34;
                const float d = oxe_q8_d(b);
                const int8x16_t q = vld1q_s8((const int8_t *) (b + 2 + 16 * half));
                const int16x8_t lo = vmovl_s8(vget_low_s8(q));
                const int16x8_t hi = vmovl_s8(vget_high_s8(q));
                float32x4_t f[4];
                f[0] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), d);
                f[1] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), d);
                f[2] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), d);
                f[3] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), d);
                const float32x4_t pv = vld1q_f32(pscr + p * nc4 + c0);
                for (int k = 0; k < 4; k++) {
                    a0[k] = vfmaq_laneq_f32(a0[k], f[k], pv, 0);
                    a1[k] = vfmaq_laneq_f32(a1[k], f[k], pv, 1);
                    a2[k] = vfmaq_laneq_f32(a2[k], f[k], pv, 2);
                    a3[k] = vfmaq_laneq_f32(a3[k], f[k], pv, 3);
                }
            }
            float32x4_t * a[4] = {a0, a1, a2, a3};
            for (int c = 0; c < 4 && c0 + c < ncol; c++) {
                for (int k = 0; k < 4; k++) {
                    vst1q_f32(out + (int64_t) (c0 + c) * hd + dc + 4 * k, a[c][k]);
                }
            }
        }
    }
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------
// OD-4d: faster V . p over Q8_0 V rows. oxe_pv_q8 above is the reference; oxe_pv_q8_fast is bit
// identical to it; oxe_pv_q8_int is the lossy integer path (KLD gated).
// ---------------------------------------------------------------------------------------------

// the same block of the next chunk's row (a thread's chunks are consecutive), into L2
#define OXE_PV_PREFETCH(a) __builtin_prefetch((a), 0, 2)

namespace {

// 8 int8 -> 2 x float32x4, exact: tbl puts each byte in the top byte of an int32 lane (q << 24),
// scvtf with 24 fractional bits gives float(q).
static const uint8_t oxe_q8_tbl[32] = {255, 255, 255, 0, 255, 255, 255, 1, 255, 255, 255, 2, 255, 255, 255, 3,
                                       255, 255, 255, 4, 255, 255, 255, 5, 255, 255, 255, 6, 255, 255, 255, 7};

#if defined(KERNELS_SYS_APPLE_LINUX) && defined(OXE_W4_KV)
extern "C" bool oxe_m2_linux();

// Pack eight query columns and eight V channels into consecutive FP32
// rows. Each accumulator visits positions from first to last, as in PV8.
static inline void m2_pv8(int np, const float * v, const float * prob, float * out, int stride) {
    float32x4_t lo[8] = {}, hi[8] = {};
    for (int p = 0; p < np; ++p) {
        const auto x = vld1q_f32(v + p * 8);
        const auto y = vld1q_f32(v + p * 8 + 4);
        for (int c = 0; c < 8; c += 4) {
            const auto w = vld1q_f32(prob + p * 8 + c);
            lo[c] = vfmaq_laneq_f32(lo[c], x, w, 0);
            hi[c] = vfmaq_laneq_f32(hi[c], y, w, 0);
            lo[c + 1] = vfmaq_laneq_f32(lo[c + 1], x, w, 1);
            hi[c + 1] = vfmaq_laneq_f32(hi[c + 1], y, w, 1);
            lo[c + 2] = vfmaq_laneq_f32(lo[c + 2], x, w, 2);
            hi[c + 2] = vfmaq_laneq_f32(hi[c + 2], y, w, 2);
            lo[c + 3] = vfmaq_laneq_f32(lo[c + 3], x, w, 3);
            hi[c + 3] = vfmaq_laneq_f32(hi[c + 3], y, w, 3);
        }
    }
    for (int c = 0; c < 8; ++c) {
        vst1q_f32(out + c * stride, lo[c]);
        vst1q_f32(out + c * stride + 4, hi[c]);
    }
}

// Nanbeige uses 8 queries x 6 heads. Unpack each group of 32 V channels
// once for all six tiles. As in oxe_pv_q8, int8 times a half scale fits
// exactly in FP32. Keep the same ordered FMA chain per output.
// Reuse both halves of the existing scratch. Each holds np * 48 floats,
// enough for the probabilities and np * 32 dequantized values respectively.
static void m2_pv48(const uint8_t * v, int64_t vs, int np, const uint16_t * prob,
                    int64_t ps, float * out, float * pf, float * packed) {
    constexpr int ncol = 48, hd = 128;
    for (int c = 0; c < ncol; c += 8) {
        oxe_w4_probs(prob + c * ps, ps, pf + c * np, 8, np);
        oxe_w4_probs(prob + (c + 4) * ps, ps, pf + c * np + 4, 8, np);
    }
    for (int blk = 0; blk < hd / 32; ++blk) {
        for (int p = 0; p < np; ++p) {
            const auto * b = v + p * vs + blk * 34;
            const auto scale = oxe_q8_d(b);
            for (int sub = 0; sub < 32; sub += 8) {
                const auto q = vmovl_s8(vld1_s8(reinterpret_cast<const int8_t *>(b + 2 + sub)));
                const auto lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q)));
                const auto hi = vcvtq_f32_s32(vmovl_high_s16(q));
                vst1q_f32(packed + sub * np + p * 8, vmulq_n_f32(lo, scale));
                vst1q_f32(packed + sub * np + p * 8 + 4, vmulq_n_f32(hi, scale));
            }
        }
        for (int sub = 0; sub < 32; sub += 8) {
            for (int c = 0; c < ncol; c += 8) {
                m2_pv8(np, packed + sub * np, pf + c * np, out + c * hd + blk * 32 + sub, hd);
            }
        }
    }
}
#endif

// One tile of the fp32 V . p: 8 dims x 8 columns, 16 accumulators (named: an accumulator array
// is stored back to the stack every position by GCC) over the chunk's positions; w = the block's
// weights [p][wst] (d * prob, exact in f32). Stores the first nst columns.
static inline void oxe_pv_q8_fp_tile8(int np, const uint8_t * b, int64_t vs, const float * w, int64_t wst, float * out,
                                      int64_t os, int nst) {
#ifdef OXE_W4_KV
    if (np > 0 && nst == 8) return oxe_w4_pv8(np, b, vs, w, wst, out, os);
#endif
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if (np > 0 && nst > 0) return oxe_w2_pv8(np, b, vs, w, wst, out, os, nst);
#endif
    const uint8x16_t t0 = vld1q_u8(oxe_q8_tbl), t1 = vld1q_u8(oxe_q8_tbl + 16);
    const float32x4_t z = vdupq_n_f32(0.0f);
    float32x4_t a00 = z, a01 = z, a10 = z, a11 = z, a20 = z, a21 = z, a30 = z, a31 = z;
    float32x4_t a40 = z, a41 = z, a50 = z, a51 = z, a60 = z, a61 = z, a70 = z, a71 = z;
    for (int p = 0; p < np; p++) {
        const uint8x16_t q = vcombine_u8(vld1_u8(b + (int64_t) p * vs), vdup_n_u8(0));
        const float32x4_t f0 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(q, t0)), 24);
        const float32x4_t f1 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(q, t1)), 24);
        const float32x4_t w0 = vld1q_f32(w + (int64_t) p * wst), w1 = vld1q_f32(w + (int64_t) p * wst + 4);
        a00 = vfmaq_laneq_f32(a00, f0, w0, 0);
        a01 = vfmaq_laneq_f32(a01, f1, w0, 0);
        a10 = vfmaq_laneq_f32(a10, f0, w0, 1);
        a11 = vfmaq_laneq_f32(a11, f1, w0, 1);
        a20 = vfmaq_laneq_f32(a20, f0, w0, 2);
        a21 = vfmaq_laneq_f32(a21, f1, w0, 2);
        a30 = vfmaq_laneq_f32(a30, f0, w0, 3);
        a31 = vfmaq_laneq_f32(a31, f1, w0, 3);
        a40 = vfmaq_laneq_f32(a40, f0, w1, 0);
        a41 = vfmaq_laneq_f32(a41, f1, w1, 0);
        a50 = vfmaq_laneq_f32(a50, f0, w1, 1);
        a51 = vfmaq_laneq_f32(a51, f1, w1, 1);
        a60 = vfmaq_laneq_f32(a60, f0, w1, 2);
        a61 = vfmaq_laneq_f32(a61, f1, w1, 2);
        a70 = vfmaq_laneq_f32(a70, f0, w1, 3);
        a71 = vfmaq_laneq_f32(a71, f1, w1, 3);
    }
    const float32x4_t r[16] = {a00, a01, a10, a11, a20, a21, a30, a31, a40, a41, a50, a51, a60, a61, a70, a71};
    for (int c = 0; c < nst; c++) {
        vst1q_f32(out + c * os, r[2 * c]);
        vst1q_f32(out + c * os + 4, r[2 * c + 1]);
    }
}

// The same for 16 dims x 4 columns (the last column group when round_up(ncol, 4) % 8 == 4).
static inline void oxe_pv_q8_fp_tile4(int np, const uint8_t * b, int64_t vs, const float * w, int64_t wst, float * out,
                                      int64_t os, int nst) {
#ifdef OXE_W4_KV
    if (np > 0 && nst == 4) return oxe_w4_pv4(np, b, vs, w, wst, out, os);
#endif
#ifdef KERNELS_SYS_WAVE2_ENABLED
    if (np > 0 && nst > 0) return oxe_w2_pv4(np, b, vs, w, wst, out, os, nst);
#endif
    const uint8x16_t t0 = vld1q_u8(oxe_q8_tbl), t1 = vld1q_u8(oxe_q8_tbl + 16);
    const float32x4_t z = vdupq_n_f32(0.0f);
    float32x4_t a00 = z, a01 = z, a02 = z, a03 = z, a10 = z, a11 = z, a12 = z, a13 = z;
    float32x4_t a20 = z, a21 = z, a22 = z, a23 = z, a30 = z, a31 = z, a32 = z, a33 = z;
    for (int p = 0; p < np; p++) {
        const uint8x16_t q = vld1q_u8(b + (int64_t) p * vs);
        const uint8x16_t qh = vextq_u8(q, q, 8);
        const float32x4_t f0 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(q, t0)), 24);
        const float32x4_t f1 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(q, t1)), 24);
        const float32x4_t f2 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(qh, t0)), 24);
        const float32x4_t f3 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(qh, t1)), 24);
        const float32x4_t w0 = vld1q_f32(w + (int64_t) p * wst);
        a00 = vfmaq_laneq_f32(a00, f0, w0, 0);
        a01 = vfmaq_laneq_f32(a01, f1, w0, 0);
        a02 = vfmaq_laneq_f32(a02, f2, w0, 0);
        a03 = vfmaq_laneq_f32(a03, f3, w0, 0);
        a10 = vfmaq_laneq_f32(a10, f0, w0, 1);
        a11 = vfmaq_laneq_f32(a11, f1, w0, 1);
        a12 = vfmaq_laneq_f32(a12, f2, w0, 1);
        a13 = vfmaq_laneq_f32(a13, f3, w0, 1);
        a20 = vfmaq_laneq_f32(a20, f0, w0, 2);
        a21 = vfmaq_laneq_f32(a21, f1, w0, 2);
        a22 = vfmaq_laneq_f32(a22, f2, w0, 2);
        a23 = vfmaq_laneq_f32(a23, f3, w0, 2);
        a30 = vfmaq_laneq_f32(a30, f0, w0, 3);
        a31 = vfmaq_laneq_f32(a31, f1, w0, 3);
        a32 = vfmaq_laneq_f32(a32, f2, w0, 3);
        a33 = vfmaq_laneq_f32(a33, f3, w0, 3);
    }
    const float32x4_t r[16] = {a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33};
    for (int c = 0; c < nst; c++) {
        for (int k = 0; k < 4; k++) {
            vst1q_f32(out + c * os + 4 * k, r[4 * c + k]);
        }
    }
}
// Sparse indexed variants of oxe_pv_q8_fp_tile8 / tile4: run ONLY over active positions
// `active_p[0..na)` where at least one column has non-zero f16 probability.
// When ADD is true, adds the tile result onto existing `out` (used for FP32 sink/tail pinning).
template <bool ADD = false>
static inline void oxe_pv_q8_fp_tile8_idx(int na, const int32_t * active_p, const uint8_t * b, int64_t vs,
                                          const float * w, int64_t wst, float * out, int64_t os, int nst) {
    const uint8x16_t t0 = vld1q_u8(oxe_q8_tbl), t1 = vld1q_u8(oxe_q8_tbl + 16);
    const float32x4_t z = vdupq_n_f32(0.0f);
    float32x4_t a00 = z, a01 = z, a10 = z, a11 = z, a20 = z, a21 = z, a30 = z, a31 = z;
    float32x4_t a40 = z, a41 = z, a50 = z, a51 = z, a60 = z, a61 = z, a70 = z, a71 = z;
    for (int a = 0; a < na; a++) {
        const uint8x16_t q = vcombine_u8(vld1_u8(b + (int64_t) active_p[a] * vs), vdup_n_u8(0));
        const float32x4_t f0 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(q, t0)), 24);
        const float32x4_t f1 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(q, t1)), 24);
        const float32x4_t w0 = vld1q_f32(w + (int64_t) a * wst), w1 = vld1q_f32(w + (int64_t) a * wst + 4);
        a00 = vfmaq_laneq_f32(a00, f0, w0, 0);
        a01 = vfmaq_laneq_f32(a01, f1, w0, 0);
        a10 = vfmaq_laneq_f32(a10, f0, w0, 1);
        a11 = vfmaq_laneq_f32(a11, f1, w0, 1);
        a20 = vfmaq_laneq_f32(a20, f0, w0, 2);
        a21 = vfmaq_laneq_f32(a21, f1, w0, 2);
        a30 = vfmaq_laneq_f32(a30, f0, w0, 3);
        a31 = vfmaq_laneq_f32(a31, f1, w0, 3);
        a40 = vfmaq_laneq_f32(a40, f0, w1, 0);
        a41 = vfmaq_laneq_f32(a41, f1, w1, 0);
        a50 = vfmaq_laneq_f32(a50, f0, w1, 1);
        a51 = vfmaq_laneq_f32(a51, f1, w1, 1);
        a60 = vfmaq_laneq_f32(a60, f0, w1, 2);
        a61 = vfmaq_laneq_f32(a61, f1, w1, 2);
        a70 = vfmaq_laneq_f32(a70, f0, w1, 3);
        a71 = vfmaq_laneq_f32(a71, f1, w1, 3);
    }
    const float32x4_t r[16] = {a00, a01, a10, a11, a20, a21, a30, a31, a40, a41, a50, a51, a60, a61, a70, a71};
    for (int c = 0; c < nst; c++) {
        if constexpr (ADD) {
            vst1q_f32(out + c * os,     vaddq_f32(vld1q_f32(out + c * os),     r[2 * c]));
            vst1q_f32(out + c * os + 4, vaddq_f32(vld1q_f32(out + c * os + 4), r[2 * c + 1]));
        } else {
            vst1q_f32(out + c * os, r[2 * c]);
            vst1q_f32(out + c * os + 4, r[2 * c + 1]);
        }
    }
}

template <bool ADD = false>
static inline void oxe_pv_q8_fp_tile4_idx(int na, const int32_t * active_p, const uint8_t * b, int64_t vs,
                                          const float * w, int64_t wst, float * out, int64_t os, int nst) {
    const uint8x16_t t0 = vld1q_u8(oxe_q8_tbl), t1 = vld1q_u8(oxe_q8_tbl + 16);
    const float32x4_t z = vdupq_n_f32(0.0f);
    float32x4_t a00 = z, a01 = z, a02 = z, a03 = z, a10 = z, a11 = z, a12 = z, a13 = z;
    float32x4_t a20 = z, a21 = z, a22 = z, a23 = z, a30 = z, a31 = z, a32 = z, a33 = z;
    for (int a = 0; a < na; a++) {
        const uint8x16_t q = vld1q_u8(b + (int64_t) active_p[a] * vs);
        const uint8x16_t qh = vextq_u8(q, q, 8);
        const float32x4_t f0 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(q, t0)), 24);
        const float32x4_t f1 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(q, t1)), 24);
        const float32x4_t f2 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(qh, t0)), 24);
        const float32x4_t f3 = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(qh, t1)), 24);
        const float32x4_t w0 = vld1q_f32(w + (int64_t) a * wst);
        a00 = vfmaq_laneq_f32(a00, f0, w0, 0);
        a01 = vfmaq_laneq_f32(a01, f1, w0, 0);
        a02 = vfmaq_laneq_f32(a02, f2, w0, 0);
        a03 = vfmaq_laneq_f32(a03, f3, w0, 0);
        a10 = vfmaq_laneq_f32(a10, f0, w0, 1);
        a11 = vfmaq_laneq_f32(a11, f1, w0, 1);
        a12 = vfmaq_laneq_f32(a12, f2, w0, 1);
        a13 = vfmaq_laneq_f32(a13, f3, w0, 1);
        a20 = vfmaq_laneq_f32(a20, f0, w0, 2);
        a21 = vfmaq_laneq_f32(a21, f1, w0, 2);
        a22 = vfmaq_laneq_f32(a22, f2, w0, 2);
        a23 = vfmaq_laneq_f32(a23, f3, w0, 2);
        a30 = vfmaq_laneq_f32(a30, f0, w0, 3);
        a31 = vfmaq_laneq_f32(a31, f1, w0, 3);
        a32 = vfmaq_laneq_f32(a32, f2, w0, 3);
        a33 = vfmaq_laneq_f32(a33, f3, w0, 3);
    }
    const float32x4_t r[16] = {a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33};
    for (int c = 0; c < nst; c++) {
        for (int k = 0; k < 4; k++) {
            if constexpr (ADD) {
                vst1q_f32(out + c * os + 4 * k, vaddq_f32(vld1q_f32(out + c * os + 4 * k), r[4 * c + k]));
            } else {
                vst1q_f32(out + c * os + 4 * k, r[4 * c + k]);
            }
        }
    }
}

// Exact FP32 accumulation of a batch of active pinned positions `active_p[0..na)` (offsets relative to v0 / p0),
// with constant <= 2 KiB stack usage (zero dependence on scratch size or ncol).
template <bool ADD>
static inline void oxe_pv_q8_fp_pin_batch(int hd, const uint8_t * v0, int64_t vs, int p0,
                                          const uint16_t * prob, int64_t ps, int ncol,
                                          int na, const int32_t * active_p, float * out) {
    constexpr int MAX_B = 32;
    alignas(16) float pf[MAX_B * 8];
    alignas(16) float w[MAX_B * 8];
    const int nblk = hd / 32;
    for (int c0 = 0; c0 < ncol; c0 += 8) {
        const int nc = std::min(8, ncol - c0);
        if (nc > 4) {
            for (int a = 0; a < na; a++) {
                const int p = active_p[a];
                for (int c = 0; c < nc; c++) {
                    __fp16 h;
                    memcpy(&h, prob + (int64_t) (c0 + c) * ps + p0 + p, 2);
                    pf[a * 8 + c] = (float) h;
                }
                for (int c = nc; c < 8; c++) {
                    pf[a * 8 + c] = 0.0f;
                }
            }
            for (int blk = 0; blk < nblk; blk++) {
                const uint8_t * b = v0 + blk * 34;
                for (int a = 0; a < na; a++) {
                    const float d = oxe_q8_d(b + (int64_t) active_p[a] * vs);
                    vst1q_f32(w + a * 8 + 0, vmulq_n_f32(vld1q_f32(pf + a * 8 + 0), d));
                    vst1q_f32(w + a * 8 + 4, vmulq_n_f32(vld1q_f32(pf + a * 8 + 4), d));
                }
                for (int sub = 0; sub < 4; sub++) {
                    oxe_pv_q8_fp_tile8_idx<ADD>(na, active_p, b + 2 + 8 * sub, vs, w, 8,
                                                out + (int64_t) c0 * hd + blk * 32 + sub * 8, hd, nc);
                }
            }
        } else {
            for (int a = 0; a < na; a++) {
                const int p = active_p[a];
                for (int c = 0; c < nc; c++) {
                    __fp16 h;
                    memcpy(&h, prob + (int64_t) (c0 + c) * ps + p0 + p, 2);
                    pf[a * 4 + c] = (float) h;
                }
                for (int c = nc; c < 4; c++) {
                    pf[a * 4 + c] = 0.0f;
                }
            }
            for (int blk = 0; blk < nblk; blk++) {
                const uint8_t * b = v0 + blk * 34;
                for (int a = 0; a < na; a++) {
                    const float d = oxe_q8_d(b + (int64_t) active_p[a] * vs);
                    vst1q_f32(w + a * 4, vmulq_n_f32(vld1q_f32(pf + a * 4), d));
                }
                for (int half = 0; half < 2; half++) {
                    oxe_pv_q8_fp_tile4_idx<ADD>(na, active_p, b + 2 + 16 * half, vs, w, 4,
                                                out + (int64_t) c0 * hd + blk * 32 + half * 16, hd, nc);
                }
            }
        }
    }
}

// Accumulate exact FP32 PV for pinned head [0, ph) and pinned tail [pt0, np) positions (relative to p0).
// If add_to_out is false, overwrites `out` (zeroing if no pinned position has non-zero probability).
static void oxe_pv_q8_fp_pin_ranges(int hd, const uint8_t * v0, int64_t vs, int p0,
                                    const uint16_t * prob, int64_t ps, int ncol,
                                    int ph, int pt0, int np, bool add_to_out, float * out) {
    constexpr int MAX_B = 32;
    int32_t batch[MAX_B];
    int nb_act = 0;
    bool cur_add = add_to_out;

    auto flush = [&]() {
        if (nb_act == 0) {
            return;
        }
        if (cur_add) {
            oxe_pv_q8_fp_pin_batch<true>(hd, v0, vs, p0, prob, ps, ncol, nb_act, batch, out);
        } else {
            oxe_pv_q8_fp_pin_batch<false>(hd, v0, vs, p0, prob, ps, ncol, nb_act, batch, out);
            cur_add = true;
        }
        nb_act = 0;
    };

    auto scan_range = [&](int r0, int r1) {
        for (int p = r0; p < r1; p++) {
            uint16_t any = 0;
            for (int c = 0; c < ncol; c++) {
                any |= prob[(int64_t) c * ps + p0 + p];
            }
            if (any != 0) {
                batch[nb_act++] = p;
                if (nb_act == MAX_B) {
                    flush();
                }
            }
        }
    };

    if (ph > 0) {
        scan_range(0, ph);
    }
    if (pt0 < np) {
        scan_range(pt0, np);
    }
    flush();
    if (!cur_add) {
        for (int c = 0; c < ncol; c++) {
            memset(out + (int64_t) c * hd, 0, (size_t) hd * sizeof(float));
        }
    }
}
}  // namespace

extern "C" {

// oxe_pv_q8 bit for bit, faster (the production fp32 path; oxe_pv_q8 stays as the reference).
// Same value per output: q * d is exact in f32 (8 x 11 significant bits) and so is d * prob
// (11 x 11 bits, no underflow: both are f16), so fma(q * d, prob, acc) == fma(float(q),
// d * prob, acc), the same real product rounded once.
// Exact bit-identical zero-probability position skipping: positions whose f16 probability is
// +0.0 (0x0000) across all ncol columns contribute +0.0 to every accumulator (which starts at
// +0.0f) and are skipped before touching the V cache.
// scr: 2 * (p1 - p0) * round_up(ncol, 4) floats.
void oxe_pv_q8_fast(int hd, const uint8_t * v, int64_t vs, int p0, int p1, const uint16_t * prob, int64_t ps, int ncol,
                    float * out, float * scr) {
    const int np = p1 - p0;
    const int nc4 = (ncol + 3) & ~3;
    float * pf = scr;
    float * w = scr + (int64_t) np * nc4;
    constexpr int MAX_SKIP_NP = 512;
    if (np <= MAX_SKIP_NP) {
        // Column-outer sequential NEON OR-reduction over prob (avoids double 131 KiB-strided reads).
        uint16_t any_p[MAX_SKIP_NP];
        int32_t active_p[MAX_SKIP_NP];
        memset(any_p, 0, (size_t) np * sizeof(uint16_t));
        for (int c = 0; c < ncol; c++) {
            const uint16_t * pc = prob + (int64_t) c * ps + p0;
            int p = 0;
            for (; p + 8 <= np; p += 8) {
                vst1q_u16(any_p + p, vorrq_u16(vld1q_u16(any_p + p), vld1q_u16(pc + p)));
            }
            for (; p < np; p++) {
                any_p[p] |= pc[p];
            }
        }
        // Dense chunks need no index list. Test eight positions at a time
        // and build the original ordered list only when a zero is present.
        int n_active = 0;
#ifdef KERNELS_SYS_WAVE2_ENABLED
        if (np % 8 == 0) {
            uint16x8_t least = vdupq_n_u16(0xffff);
            for (int p = 0; p < np; p += 8)
                least = vminq_u16(least, vld1q_u16(any_p + p));
            if (vminvq_u16(least)) n_active = np;
        }
#endif
        if (n_active != np) {
            for (int p = 0; p < np; p++) {
                if (any_p[p] != 0) active_p[n_active++] = p;
            }
        }
        if (n_active == 0) {
            for (int c = 0; c < ncol; c++) {
                memset(out + (int64_t) c * hd, 0, (size_t) hd * sizeof(float));
            }
            return;
        }
        const uint8_t * v0 = v + (int64_t) p0 * vs;
        if (n_active == np) {
#if defined(KERNELS_SYS_APPLE_LINUX) && defined(OXE_W4_KV)
            // Only complete four-position transposes. Sparse chunks retain
            // the indexed path below, including its zero-position elision.
            if (hd == 128 && ncol == 48 && np <= 256 && np % 4 == 0 && oxe_m2_linux()) {
                return m2_pv48(v0, vs, np, prob + p0, ps, out, pf, w);
            }
#endif
            int first = 0;
#ifdef OXE_W4_KV
            if (np % 4 == 0) {
                for (; first <= ncol - 4; first += 4)
                    oxe_w4_probs(prob + first * ps + p0, ps, pf + first, nc4, np);
            }
#endif
            for (int c = first; c < ncol; c++) {
                const uint16_t * pc = prob + (int64_t) c * ps + p0;
                int p = 0;
                for (; p + 4 <= np; p += 4) {
                    const float32x4_t f = vcvt_f32_f16(vld1_f16((const __fp16 *) (pc + p)));
                    pf[(int64_t) (p + 0) * nc4 + c] = vgetq_lane_f32(f, 0);
                    pf[(int64_t) (p + 1) * nc4 + c] = vgetq_lane_f32(f, 1);
                    pf[(int64_t) (p + 2) * nc4 + c] = vgetq_lane_f32(f, 2);
                    pf[(int64_t) (p + 3) * nc4 + c] = vgetq_lane_f32(f, 3);
                }
                for (; p < np; p++) {
                    __fp16 h;
                    memcpy(&h, pc + p, 2);
                    pf[(int64_t) p * nc4 + c] = (float) h;
                }
            }
            if (ncol < nc4) {
                for (int p = 0; p < np; p++) {
                    for (int c = ncol; c < nc4; c++) {
                        pf[(int64_t) p * nc4 + c] = 0.0f;
                    }
                }
            }
            for (int blk = 0; blk < hd / 32; blk++) {
                const uint8_t * b = v0 + blk * 34;
                int p = 0;
#ifdef KERNELS_SYS_WAVE2_ENABLED
                // Four adjacent positions share one scale conversion.
                for (; p + 4 <= np; p += 4) {
                    __fp16 scales[4];
                    for (int i = 0; i < 4; ++i)
                        memcpy(scales + i, b + (int64_t)(p + i) * vs, 2);
                    const auto d = vcvt_f32_f16(vld1_f16(scales));
                    for (int c = 0; c < nc4; c += 4) {
                        const auto j = (int64_t)p * nc4 + c;
                        vst1q_f32(w + j, vmulq_laneq_f32(vld1q_f32(pf + j), d, 0));
                        vst1q_f32(w + j + nc4, vmulq_laneq_f32(vld1q_f32(pf + j + nc4), d, 1));
                        vst1q_f32(w + j + 2LL*nc4, vmulq_laneq_f32(vld1q_f32(pf + j + 2LL*nc4), d, 2));
                        vst1q_f32(w + j + 3LL*nc4, vmulq_laneq_f32(vld1q_f32(pf + j + 3LL*nc4), d, 3));
                    }
                }
#endif
                for (; p < np; p++) {
                    if (blk == 0 && p + 4 < np) {
                        const uint8_t * pv = v0 + (int64_t) (p + 4) * vs;
                        __builtin_prefetch(pv, 0, 0);
                        if (vs > 64)  __builtin_prefetch(pv + 64, 0, 0);
                        if (vs > 128) __builtin_prefetch(pv + 128, 0, 0);
                    }
                    const float d = oxe_q8_d(b + (int64_t) p * vs);
                    for (int c = 0; c < nc4; c += 4) {
                        vst1q_f32(w + (int64_t) p * nc4 + c, vmulq_n_f32(vld1q_f32(pf + (int64_t) p * nc4 + c), d));
                    }
                }
                for (int c0 = 0; c0 + 8 <= nc4; c0 += 8) {
                    for (int sub = 0; sub < 4; sub++) {
                        oxe_pv_q8_fp_tile8(np, b + 2 + 8 * sub, vs, w + c0, nc4, out + (int64_t) c0 * hd + blk * 32 + sub * 8, hd,
                                           std::min(8, ncol - c0));
                    }
                }
                if (nc4 & 4) {
                    const int c0 = nc4 - 4;
                    for (int half = 0; half < 2; half++) {
                        oxe_pv_q8_fp_tile4(np, b + 2 + 16 * half, vs, w + c0, nc4, out + (int64_t) c0 * hd + blk * 32 + half * 16, hd,
                                           ncol - c0);
                    }
                }
            }
        } else {
            for (int c = 0; c < ncol; c++) {
                const uint16_t * pc = prob + (int64_t) c * ps + p0;
                for (int a = 0; a < n_active; a++) {
                    __fp16 h;
                    memcpy(&h, pc + active_p[a], 2);
                    pf[(int64_t) a * nc4 + c] = (float) h;
                }
            }
            if (ncol < nc4) {
                for (int a = 0; a < n_active; a++) {
                    for (int c = ncol; c < nc4; c++) {
                        pf[(int64_t) a * nc4 + c] = 0.0f;
                    }
                }
            }
            for (int blk = 0; blk < hd / 32; blk++) {
                const uint8_t * b = v0 + blk * 34;
                for (int a = 0; a < n_active; a++) {
                    if (blk == 0 && a + 4 < n_active) {
                        const uint8_t * pv = v0 + (int64_t) active_p[a + 4] * vs;
                        __builtin_prefetch(pv, 0, 0);
                        if (vs > 64)  __builtin_prefetch(pv + 64, 0, 0);
                        if (vs > 128) __builtin_prefetch(pv + 128, 0, 0);
                    }
                    const float d = oxe_q8_d(b + (int64_t) active_p[a] * vs);
                    for (int c = 0; c < nc4; c += 4) {
                        vst1q_f32(w + (int64_t) a * nc4 + c, vmulq_n_f32(vld1q_f32(pf + (int64_t) a * nc4 + c), d));
                    }
                }
                for (int c0 = 0; c0 + 8 <= nc4; c0 += 8) {
                    for (int sub = 0; sub < 4; sub++) {
                        oxe_pv_q8_fp_tile8_idx(n_active, active_p, b + 2 + 8 * sub, vs, w + c0, nc4,
                                               out + (int64_t) c0 * hd + blk * 32 + sub * 8, hd,
                                               std::min(8, ncol - c0));
                    }
                }
                if (nc4 & 4) {
                    const int c0 = nc4 - 4;
                    for (int half = 0; half < 2; half++) {
                        oxe_pv_q8_fp_tile4_idx(n_active, active_p, b + 2 + 16 * half, vs, w + c0, nc4,
                                               out + (int64_t) c0 * hd + blk * 32 + half * 16, hd,
                                               ncol - c0);
                    }
                }
            }
        }
        return;
    }
    for (int p = 0; p < np; p++) {
        for (int c = 0; c < nc4; c++) {
            if (c < ncol) {
                __fp16 h;
                memcpy(&h, prob + (int64_t) c * ps + p0 + p, 2);
                pf[p * nc4 + c] = (float) h;
            } else {
                pf[p * nc4 + c] = 0.0f;
            }
        }
    }
    const uint8_t * v0 = v + (int64_t) p0 * vs;
    for (int blk = 0; blk < hd / 32; blk++) {
        const uint8_t * b = v0 + blk * 34;
        for (int p = 0; p < np; p++) {
            const float d = oxe_q8_d(b + (int64_t) p * vs);
            for (int c = 0; c < nc4; c += 4) {
                vst1q_f32(w + p * nc4 + c, vmulq_n_f32(vld1q_f32(pf + p * nc4 + c), d));
            }
        }
        for (int c0 = 0; c0 + 8 <= nc4; c0 += 8) {
            for (int sub = 0; sub < 4; sub++) {
                oxe_pv_q8_fp_tile8(np, b + 2 + 8 * sub, vs, w + c0, nc4, out + (int64_t) c0 * hd + blk * 32 + sub * 8, hd,
                                   std::min(8, ncol - c0));
            }
        }
        if (nc4 & 4) {
            const int c0 = nc4 - 4;
            for (int half = 0; half < 2; half++) {
                oxe_pv_q8_fp_tile4(np, b + 2 + 16 * half, vs, w + c0, nc4, out + (int64_t) c0 * hd + blk * 32 + half * 16, hd,
                                   ncol - c0);
            }
        }
    }
}

// Forward declaration for oxe_attn_fchunk_q8_ex.
void oxe_pv_q8_int_pinned(int hd, const uint8_t * v, int64_t vs, int p0, int p1, const uint16_t * prob, int64_t ps,
                          int ncol, float * out, void * scr, int bits, int pin_head, int pin_tail);

// Extended single-pass Q8_0 attention chunk (matching oxe_attn_fchunk_f16): chunk-local softmax into
// f16 unnormalized weights exp(scale*s - m_chunk) + exact f32 normalizer l_chunk, followed by
// Q8_0 V . p over cached rows [0, n_cached) and local rows [local_off, local_off + n_local).
// pv_bits: 0 = lossless FP32 (oxe_pv_q8_fast, bit-identical to oxe_attn_fchunk_q8),
//         16 = i8mm USMMLA 16-bit weights with optional sink/tail FP32 pinning,
//          8 = i8mm USMMLA  8-bit weights with optional sink/tail FP32 pinning.
// pin_head / pin_tail: leading / trailing positions in [0, n_cached) pinned to exact FP32.
void oxe_attn_fchunk_q8_ex(float * s, int64_t ss, int ncol, const int * nvalid, int len, float scale,
                           const uint8_t * v_cached, int n_cached,
                           const uint8_t * const * v_local, int local_off, int n_local,
                           int64_t vs, int hd, ggml_fp16_t * p16, void * pv_scr,
                           float * out, float * ml, int pv_bits, int pin_head, int pin_tail) {
#ifdef OXE_W4_KV
    if (pv_bits == 0 && ncol == 4 && (len == 32 || len == 256) && n_cached == len && n_local == 0 &&
        oxe_w6_attention(s, ss, ncol, nvalid, scale, v_cached, vs, hd, p16, (float *)pv_scr, out, ml, true, len)) return;
#endif
    oxe_chunk_weights(s, ss, ncol, nvalid, len, scale, p16, ml);
    if (n_cached > 0) {
        if (pv_bits == 16 || pv_bits == 8) {
            oxe_pv_q8_int_pinned(hd, v_cached, vs, 0, n_cached, p16, len, ncol, out, pv_scr, pv_bits, pin_head,
                                 pin_tail);
        } else {
            oxe_pv_q8_fast(hd, v_cached, vs, 0, n_cached, p16, len, ncol, out, (float *) pv_scr);
        }
    } else {
        for (int c = 0; c < ncol; c++) {
            memset(out + (int64_t) c * hd, 0, (size_t) hd * sizeof(float));
        }
    }
    for (int i = 0; i < n_local; i++) {
        const int lp = local_off + i;
        const uint8_t * vr = v_local[i];
        for (int c = 0; c < ncol; c++) {
            const uint16_t pb = p16[(int64_t) c * len + lp];
            if (pb == 0) {
                continue;
            }
            __fp16 ph;
            memcpy(&ph, &pb, 2);
            const float pf = (float) ph;
            float * oc = out + (int64_t) c * hd;
            for (int blk = 0; blk < hd / 32; blk++) {
                const uint8_t * b = vr + blk * 34;
                const float w = oxe_q8_d(b) * pf;
                const int8x16_t q0 = vld1q_s8((const int8_t *) (b + 2));
                const int8x16_t q1 = vld1q_s8((const int8_t *) (b + 18));
                const int16x8_t q0l = vmovl_s8(vget_low_s8(q0));
                const int16x8_t q0h = vmovl_s8(vget_high_s8(q0));
                const int16x8_t q1l = vmovl_s8(vget_low_s8(q1));
                const int16x8_t q1h = vmovl_s8(vget_high_s8(q1));
                float * ob = oc + blk * 32;
                vst1q_f32(ob +  0, vfmaq_n_f32(vld1q_f32(ob +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0l))),  w));
                vst1q_f32(ob +  4, vfmaq_n_f32(vld1q_f32(ob +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0l))), w));
                vst1q_f32(ob +  8, vfmaq_n_f32(vld1q_f32(ob +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0h))),  w));
                vst1q_f32(ob + 12, vfmaq_n_f32(vld1q_f32(ob + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0h))), w));
                vst1q_f32(ob + 16, vfmaq_n_f32(vld1q_f32(ob + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1l))),  w));
                vst1q_f32(ob + 20, vfmaq_n_f32(vld1q_f32(ob + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1l))), w));
                vst1q_f32(ob + 24, vfmaq_n_f32(vld1q_f32(ob + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1h))),  w));
                vst1q_f32(ob + 28, vfmaq_n_f32(vld1q_f32(ob + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1h))), w));
            }
        }
    }
}

// Single-pass Q8_0 attention chunk (strict lossless default: oxe_pv_q8_fast).
void oxe_attn_fchunk_q8(float * s, int64_t ss, int ncol, const int * nvalid, int len, float scale,
                        const uint8_t * v_cached, int n_cached,
                        const uint8_t * const * v_local, int local_off, int n_local,
                        int64_t vs, int hd, ggml_fp16_t * p16, float * pv_scr,
                        float * out, float * ml) {
    oxe_attn_fchunk_q8_ex(s, ss, ncol, nvalid, len, scale, v_cached, n_cached, v_local, local_off, n_local, vs, hd,
                          p16, (void *) pv_scr, out, ml, 0, 0, 0);
}

}  // extern "C"

namespace {

// max of n8 (multiple of 8) non-negative f16, as float
static inline float oxe_f16_max(const __fp16 * x, int n8) {
    float16x8_t m = vdupq_n_f16(0);
    for (int i = 0; i < n8; i += 8) {
        m = vmaxq_f16(m, vld1q_f16(x + i));
    }
    return (float) vmaxvq_f16(m);
}

// x[i] = f16(float(x[i]) * s), n8 multiple of 8
static inline void oxe_f16_scale(__fp16 * x, int n8, float s) {
    for (int i = 0; i < n8; i += 8) {
        const float16x8_t h = vld1q_f16(x + i);
        const float32x4_t a = vmulq_n_f32(vcvt_f32_f16(vget_low_f16(h)), s);
        const float32x4_t b = vmulq_n_f32(vcvt_high_f32_f16(h), s);
        vst1q_f16(x + i, vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
    }
}

// 8 rows x 16 int8 (r[i]: 16 readable bytes) -> t[16 * k ..]: [dim 2k over the 8 rows | dim 2k+1
// over the 8 rows], k = 0..7 (the operand layout of usmmla: positions along the dot).
static inline void oxe_q8_tr8x16(const uint8_t * const r[8], int off, int8_t * t) {
    const int8x16_t r0 = vld1q_s8((const int8_t *) r[0] + off), r1 = vld1q_s8((const int8_t *) r[1] + off);
    const int8x16_t r2 = vld1q_s8((const int8_t *) r[2] + off), r3 = vld1q_s8((const int8_t *) r[3] + off);
    const int8x16_t r4 = vld1q_s8((const int8_t *) r[4] + off), r5 = vld1q_s8((const int8_t *) r[5] + off);
    const int8x16_t r6 = vld1q_s8((const int8_t *) r[6] + off), r7 = vld1q_s8((const int8_t *) r[7] + off);
    const int8x16_t a0 = vzip1q_s8(r0, r4), a1 = vzip1q_s8(r1, r5), a2 = vzip1q_s8(r2, r6), a3 = vzip1q_s8(r3, r7);
    const int8x16_t a4 = vzip2q_s8(r0, r4), a5 = vzip2q_s8(r1, r5), a6 = vzip2q_s8(r2, r6), a7 = vzip2q_s8(r3, r7);
    const int8x16_t b0 = vzip1q_s8(a0, a2), b1 = vzip2q_s8(a0, a2), b2 = vzip1q_s8(a1, a3), b3 = vzip2q_s8(a1, a3);
    const int8x16_t b4 = vzip1q_s8(a4, a6), b5 = vzip2q_s8(a4, a6), b6 = vzip1q_s8(a5, a7), b7 = vzip2q_s8(a5, a7);
    vst1q_s8(t, vzip1q_s8(b0, b2));
    vst1q_s8(t + 16, vzip2q_s8(b0, b2));
    vst1q_s8(t + 32, vzip1q_s8(b1, b3));
    vst1q_s8(t + 48, vzip2q_s8(b1, b3));
    vst1q_s8(t + 64, vzip1q_s8(b4, b6));
    vst1q_s8(t + 80, vzip2q_s8(b4, b6));
    vst1q_s8(t + 96, vzip1q_s8(b5, b7));
    vst1q_s8(t + 112, vzip2q_s8(b5, b7));
}

// One integer tile: 8 dims (t: 4 x 16 transposed bytes per group of 8 positions, groups 256
// bytes apart) x 4 weight operands (w: 4 x 16 bytes per group, groups gs apart) over ng groups:
// res[4 * k + j] = sum over groups of usmmla(w[j], t[k]). 16 named accumulators (an accumulator
// array is stored back to the stack every iteration by GCC; usmmla latency 4 cycles: 16 chains).
static inline void oxe_pv_q8_mm_tile(int ng, const int8_t * t, const uint8_t * w, int64_t gs, int32x4_t res[16]) {
    const int32x4_t z = vdupq_n_s32(0);
    int32x4_t a00 = z, a01 = z, a02 = z, a03 = z, a10 = z, a11 = z, a12 = z, a13 = z;
    int32x4_t a20 = z, a21 = z, a22 = z, a23 = z, a30 = z, a31 = z, a32 = z, a33 = z;
    for (int g = 0; g < ng; g++) {
        const int8x16_t t0 = vld1q_s8(t), t1 = vld1q_s8(t + 16), t2 = vld1q_s8(t + 32), t3 = vld1q_s8(t + 48);
        const uint8x16_t w0 = vld1q_u8(w), w1 = vld1q_u8(w + 16), w2 = vld1q_u8(w + 32), w3 = vld1q_u8(w + 48);
        t += 256;
        w += gs;
        a00 = vusmmlaq_s32(a00, w0, t0);
        a01 = vusmmlaq_s32(a01, w1, t0);
        a02 = vusmmlaq_s32(a02, w2, t0);
        a03 = vusmmlaq_s32(a03, w3, t0);
        a10 = vusmmlaq_s32(a10, w0, t1);
        a11 = vusmmlaq_s32(a11, w1, t1);
        a12 = vusmmlaq_s32(a12, w2, t1);
        a13 = vusmmlaq_s32(a13, w3, t1);
        a20 = vusmmlaq_s32(a20, w0, t2);
        a21 = vusmmlaq_s32(a21, w1, t2);
        a22 = vusmmlaq_s32(a22, w2, t2);
        a23 = vusmmlaq_s32(a23, w3, t2);
        a30 = vusmmlaq_s32(a30, w0, t3);
        a31 = vusmmlaq_s32(a31, w1, t3);
        a32 = vusmmlaq_s32(a32, w2, t3);
        a33 = vusmmlaq_s32(a33, w3, t3);
    }
    res[0] = a00; res[1] = a01; res[2] = a02; res[3] = a03; res[4] = a10; res[5] = a11; res[6] = a12; res[7] = a13;
    res[8] = a20; res[9] = a21; res[10] = a22; res[11] = a23; res[12] = a30; res[13] = a31; res[14] = a32; res[15] = a33;
}

#define OXE_PV8(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

// Quantised weights of 8 columns of one block: round(pn[c] * dn * r[c]) with r[c] = full /
// max_p(pn[c] * dn), the (block, column) maximum of the chunk as full scale (255, or 65280 for
// 16 bits). 8 bits: w[g][c][8]; 16 bits: w[g][c] = [high bytes of the 8 positions | low bytes].
// rr[c] = r[c] as applied (0: the column has no weight in this chunk).
template <int BITS>
static inline void oxe_pv_q8_weights(int ng, int np8, const __fp16 * pn, const __fp16 * dn, uint8_t * w, int64_t gs, float rr[8]) {
#define OXE_M(j) float16x8_t m##j = vdupq_n_f16(0);
    OXE_PV8(OXE_M)
#undef OXE_M
    for (int g = 0; g < ng; g++) {
        const float16x8_t d = vld1q_f16(dn + 8 * g);
#define OXE_M(j) m##j = vmaxq_f16(m##j, vmulq_f16(vld1q_f16(pn + (int64_t) j * np8 + 8 * g), d));
        OXE_PV8(OXE_M)
#undef OXE_M
    }
    float mx[8];
#define OXE_M(j) mx[j] = (float) vmaxvq_f16(m##j);
    OXE_PV8(OXE_M)
#undef OXE_M
    const float full = BITS == 16 ? 65280.0f : 255.0f;
    __fp16 r16[8];
    for (int j = 0; j < 8; j++) {
        r16[j] = (__fp16) (mx[j] > 0.0f ? std::min(full / mx[j], 60000.0f) : 0.0f);
        rr[j] = (float) r16[j];
    }
#define OXE_M(j) const float16x8_t r##j = vdupq_n_f16(r16[j]);
    OXE_PV8(OXE_M)
#undef OXE_M
    for (int g = 0; g < ng; g++) {
        const float16x8_t d = vld1q_f16(dn + 8 * g);
        if (BITS == 16) {
#define OXE_M(j)                                                                                                         \
    {                                                                                                                    \
        const uint16x8_t u = vcvtnq_u16_f16(vmulq_f16(vmulq_f16(vld1q_f16(pn + (int64_t) j * np8 + 8 * g), d), r##j));   \
        vst1q_u8(w + g * gs + 16 * j, vcombine_u8(vshrn_n_u16(u, 8), vmovn_u16(u)));                                     \
    }
            OXE_PV8(OXE_M)
#undef OXE_M
        } else {
#define OXE_M(j) \
    vst1_u8(w + g * gs + 8 * j, vqmovn_u16(vcvtnq_u16_f16(vmulq_f16(vmulq_f16(vld1q_f16(pn + (int64_t) j * np8 + 8 * g), d), r##j))));
            OXE_PV8(OXE_M)
#undef OXE_M
        }
    }
}

}  // namespace

extern "C" {

// Scratch bytes of oxe_pv_q8_int for np positions and ncol columns.
int64_t oxe_pv_q8_int_scratch(int hd, int np, int ncol) {
    const int64_t np8 = (np + 7) & ~7;
    const int64_t nc8 = (ncol + 7) & ~7;
    (void) hd;
    return nc8 * 8 + np8 * 2 * (nc8 + 1) + np8 * 32 + np8 * nc8 * 2 + 64;
}

// Integer V . p with Attention-Sink / Recency-Tail FP32 Pinning (v0.5.14 Track D, backport of v0.6.0).
// Positions [0, ph) and [pt0, np) (relative to p0, where ph = clamp(pin_head, 0, np) and
// pt0 = max(ph, np - max(pin_tail, 0))) are excluded from pmax and dmax normalization so attention-sink
// probability spikes (40-90% softmax mass) and outlier V scales never crush bulk i8/i16 dynamic range,
// and are accumulated via exact FP32 tiles while the bulk [ph, pt0) runs through i8mm USMMLA with
// exact all-zero 8-position group skipping.
// Requires prob >= 0, d >= 0, p1 - p0 <= 256 * 128, hd % 32 == 0.
// scr: oxe_pv_q8_int_scratch(hd, p1 - p0, ncol) bytes, 4-aligned.
void oxe_pv_q8_int_pinned(int hd, const uint8_t * v, int64_t vs, int p0, int p1, const uint16_t * prob, int64_t ps,
                          int ncol, float * out, void * scr, int bits, int pin_head, int pin_tail) {
    const int np = p1 - p0;
    if (np <= 0 || ncol <= 0) {
        for (int c = 0; c < ncol; c++) {
            memset(out + (int64_t) c * hd, 0, (size_t) hd * sizeof(float));
        }
        return;
    }
    const int ph = std::min(std::max(pin_head, 0), np);
    const int pt0 = std::max(ph, np - std::max(pin_tail, 0));
    const int pt = np - pt0;
    const uint8_t * v0 = v + (int64_t) p0 * vs;

    // Fast path: all positions in this chunk are pinned -> pure exact FP32.
    if (ph >= pt0) {
        oxe_pv_q8_fp_pin_ranges(hd, v0, vs, p0, prob, ps, ncol, ph, pt0, np, false, out);
        return;
    }

    const int g_start = ph / 8;
    const int g_end = (pt0 + 7) / 8;
    const int ng_bulk = g_end - g_start;
    constexpr int MAX_SKIP_NG = 512;  // covers chunks up to 4096 positions
    int32_t active_g[MAX_SKIP_NG];
    int ng_act = 0;
    const bool use_skip = (ng_bulk <= MAX_SKIP_NG);

    if (use_skip) {
        for (int g = g_start; g < g_end; g++) {
            const int base = 8 * g;
            const int lim = std::min(8, np - base);
            const bool full_bulk = (base >= ph && base + 8 <= pt0);
            uint16_t any = 0;
            if (full_bulk) {
                uint16x8_t vany = vdupq_n_u16(0);
                for (int c = 0; c < ncol; c++) {
                    vany = vorrq_u16(vany, vld1q_u16(prob + (int64_t) c * ps + p0 + base));
                }
                any = vmaxvq_u16(vany);
            } else {
                const int lo = std::max(0, ph - base);
                const int hi = std::min(lim, pt0 - base);
                for (int c = 0; c < ncol; c++) {
                    const uint16_t * pc = prob + (int64_t) c * ps + p0 + base;
                    for (int i = lo; i < hi; i++) {
                        any |= pc[i];
                    }
                }
            }
            if (any != 0) {
                active_g[ng_act++] = g;
            }
        }
        if (ng_act == 0) {
            if (ph > 0 || pt > 0) {
                oxe_pv_q8_fp_pin_ranges(hd, v0, vs, p0, prob, ps, ncol, ph, pt0, np, false, out);
            } else {
                for (int c = 0; c < ncol; c++) {
                    memset(out + (int64_t) c * hd, 0, (size_t) hd * sizeof(float));
                }
            }
            return;
        }
    } else {
        ng_act = ng_bulk;
    }

    const int np_act = ng_act * 8;
    const int nblk = hd / 32;
    const int nc8 = (ncol + 7) & ~7;
    float * pmax = (float *) scr;                              // [nc8]
    float * sc = pmax + nc8;                                   // [nc8]: one block's output scales
    __fp16 * pn = (__fp16 *) (sc + nc8);                       // [nc8][np_act]: bulk prob * 255 / pmax
    __fp16 * dn = pn + (int64_t) nc8 * np_act;                 // [np_act]: one block's bulk d / dmax
    int8_t * T = (int8_t *) (dn + np_act);                     // [ng_act][16 x 16]: one block, transposed
    uint8_t * W = (uint8_t *) T + (int64_t) np_act * 32;       // [ng_act][nc8][8 or 16]

    for (int c = 0; c < nc8; c++) {
        __fp16 * x = pn + (int64_t) c * np_act;
        if (c < ncol) {
            const uint16_t * pc = prob + (int64_t) c * ps + p0;
            for (int ga = 0; ga < ng_act; ga++) {
                const int g = use_skip ? active_g[ga] : (g_start + ga);
                const int base = 8 * g;
                __fp16 * dst = x + 8 * ga;
                if (base >= ph && base + 8 <= pt0) {
                    memcpy(dst, pc + base, 16);
                } else {
                    const int lim = std::min(8, np - base);
                    for (int i = 0; i < 8; i++) {
                        const int pos = base + i;
                        if (i < lim && pos >= ph && pos < pt0) {
                            memcpy(dst + i, pc + pos, 2);
                        } else {
                            dst[i] = (__fp16) 0.0f;
                        }
                    }
                }
            }
            pmax[c] = oxe_f16_max(x, np_act);
            oxe_f16_scale(x, np_act, pmax[c] > 0.0f ? 255.0f / pmax[c] : 0.0f);
        } else {
            memset(x, 0, (size_t) np_act * 2);
            pmax[c] = 0.0f;
        }
    }

    const int64_t pfd = (int64_t) np * vs;  // the next chunk (a thread's chunks are consecutive)
    const int pfl = (int) std::min<int64_t>(nblk, (vs + 63) / 64);
    const int wst = bits == 16 ? 16 : 8;  // weight bytes per (group, column)
    const int64_t gs = (int64_t) nc8 * wst;
    for (int blk = 0; blk < nblk; blk++) {
        // transpose the block's quants and collect its bulk scales (pinned/padding positions have dn=0, pn=0)
        for (int ga = 0; ga < ng_act; ga++) {
            const int g = use_skip ? active_g[ga] : (g_start + ga);
            const int base = 8 * g;
            const uint8_t * r[8];
            const uint8_t * b = v0 + (int64_t) base * vs + blk * 34;
            if (base + 8 <= np) {
                for (int i = 0; i < 8; i++) {
                    r[i] = b + (int64_t) i * vs;
                }
            } else {
                for (int i = 0; i < 8; i++) {
                    r[i] = b + (int64_t) std::min(i, np - 1 - base) * vs;
                }
            }
            if (base >= ph && base + 8 <= pt0) {
                for (int i = 0; i < 8; i++) {
                    memcpy(dn + 8 * ga + i, r[i], 2);
                }
            } else {
                for (int i = 0; i < 8; i++) {
                    const int pos = base + i;
                    if (pos >= ph && pos < pt0) {
                        memcpy(dn + 8 * ga + i, r[i], 2);
                    } else {
                        dn[8 * ga + i] = (__fp16) 0.0f;
                    }
                }
            }
            if (blk < pfl) {  // line blk of each row of the next chunk
                for (int i = 0; i < 8; i++) {
                    OXE_PV_PREFETCH(r[i] + pfd + 30 * blk);
                }
            }
            oxe_q8_tr8x16(r, 2, T + ga * 256);
            oxe_q8_tr8x16(r, 18, T + ga * 256 + 128);
        }
        const float dmax = oxe_f16_max(dn, np_act);
        oxe_f16_scale(dn, np_act, dmax > 0.0f ? 1.0f / dmax : 0.0f);
        const __fp16 * dx = dn;
        for (int c0 = 0; c0 < nc8; c0 += 8) {
            float rr[8];
            if (bits == 16) {
                oxe_pv_q8_weights<16>(ng_act, np_act, pn + (int64_t) c0 * np_act, dx, W + c0 * 16, gs, rr);
            } else {
                oxe_pv_q8_weights<8>(ng_act, np_act, pn + (int64_t) c0 * np_act, dx, W + c0 * 8, gs, rr);
            }
            for (int j = 0; j < 8; j++) {
                sc[c0 + j] = rr[j] > 0.0f ? (float) ((double) pmax[c0 + j] * (double) dmax / (255.0 * (double) rr[j])) : 0.0f;
            }
        }
        const int cstep = bits == 16 ? 4 : 8;
        for (int c0 = 0; c0 < ncol; c0 += cstep) {
            for (int sub = 0; sub < 4; sub++) {
                int32x4_t a[16];
                oxe_pv_q8_mm_tile(ng_act, T + sub * 64, W + (int64_t) c0 * wst, gs, a);
                float * o = out + blk * 32 + sub * 8;
                if (bits == 16) {  // a[4 * k + c]: hi*d(2k), hi*d(2k+1), lo*d(2k), lo*d(2k+1)
                    for (int c = 0; c < 4 && c0 + c < ncol; c++) {
                        for (int h = 0; h < 2; h++) {
                            const int32x4_t x = a[8 * h + c], y = a[8 * h + 4 + c];
                            const float32x4_t hi = vcvtq_f32_s32(vcombine_s32(vget_low_s32(x), vget_low_s32(y)));
                            const float32x4_t lo = vcvtq_f32_s32(vcombine_s32(vget_high_s32(x), vget_high_s32(y)));
                            vst1q_f32(o + (int64_t) (c0 + c) * hd + 4 * h, vmulq_n_f32(vfmaq_n_f32(lo, hi, 256.0f), sc[c0 + c]));
                        }
                    }
                } else {  // a[4 * k + j]: columns c0 + 2j (low half) and c0 + 2j + 1 (high half) x dims 2k, 2k+1
                    for (int c = 0; c < 8 && c0 + c < ncol; c++) {
                        for (int h = 0; h < 2; h++) {
                            const int32x4_t x = a[8 * h + c / 2], y = a[8 * h + 4 + c / 2];
                            const int32x4_t z = (c & 1) ? vcombine_s32(vget_high_s32(x), vget_high_s32(y))
                                                        : vcombine_s32(vget_low_s32(x), vget_low_s32(y));
                            vst1q_f32(o + (int64_t) (c0 + c) * hd + 4 * h, vmulq_n_f32(vcvtq_f32_s32(z), sc[c0 + c]));
                        }
                    }
                }
            }
        }
    }

    if (ph > 0 || pt > 0) {
        oxe_pv_q8_fp_pin_ranges(hd, v0, vs, p0, prob, ps, ncol, ph, pt0, np, true, out);
    }
}

// Unpinned integer V . p (backward-compatible entry point).
void oxe_pv_q8_int(int hd, const uint8_t * v, int64_t vs, int p0, int p1, const uint16_t * prob, int64_t ps, int ncol,
                   float * out, void * scr, int bits) {
    oxe_pv_q8_int_pinned(hd, v, vs, p0, p1, prob, ps, ncol, out, scr, bits, 0, 0);
}

}  // extern "C"

#if defined(KERNELS_SYS_WAVE2_ENABLED) && defined(KERNELS_SYS_WAVE5)
extern "C" {
void oxe_w5_conv(float *, const float *, const float *, float *, size_t, size_t, float);
void oxe_w4_gdn_gate(const float *, const float *, float *, size_t, const float *, float);

// Process Q/K only for the first V sharing them. The x4 register tile
// consumes V immediately. Delta never escapes the two assembly passes.
void oxe_w5_gdn(float *const *history, const float *const *input, const float *const *weights,
                float *const *mixed, size_t first, float *s_out, const float *s_in,
                int64_t S_v, float g, float beta_val, float eps,
                const float *norm, const float *z, float *attn_data) {
    for (size_t i = first; i < 3; ++i)
        oxe_w5_conv(history[i], input[i], weights[i], mixed[i], S_v, i != 2, eps);
    const float *q_d = mixed[0], *k_d = mixed[1], *v_d = mixed[2];
    const float scale = 1.f / sqrtf((float) S_v);
    const float32x4_t vg = vdupq_n_f32(expf(g));
#define GDN_PRIVATE_DELTA
#include "oxe_gdn_asm.inc"
#undef GDN_PRIVATE_DELTA
    oxe_w4_gdn_gate(attn_data, norm, attn_data, S_v, z, eps);
}
}
#endif
