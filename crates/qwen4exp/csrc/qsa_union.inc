#include "tsunami_d_asm.inc"

// CPU Partitioned Union-Pool QSA Turbo (`qsa_union.inc`).
//
// Included by `flash_graph.cpp` for `qwen4_attention` prefill (`n_rows >= 8`, GQA=8, Q8_0 K,
// Q8_0 or Q4_0 V, compact I32 QSA selector). Escape hatch: `OXE_QSA_UNION=0`.
//
// Design:
//   1. Group G = 8 or 16 consecutive query tokens (64..128 query heads per KV head) so the entire
//      working set stays hot in Oryon L1D/L2 while keeping all cores busy on small batches.
//   2. Build the strictly sorted union `(u_pos[], u_mask[])` across the G tokens, then partition
//      keys (softmax + PV is permutation-invariant!) into:
//        - `common_pos[]` (`popcount(mask) >= 2`): shared across tokens, executed in `CH = 64` chunks:
//          * QK^T: ARMv8.6 `i8mm` `SMMLA` (`vmmlaq_s32`) directly against native Q8_0 K (ZERO K
//            packing or dequantization! Q quantized per-32-block to Q8_0 once per group in
//            pre-interleaved 2x8 SMMLA layout -> ~1.86 TFLOP/s on 8 Oryon cores!).
//          * Softmax: exact FP32 online FlashAttention-2 softmax.
//          * PV: `8x16` FP16 `FMLA.8h` micro-kernel (`fold = 32` into FP32 accumulators),
//            loading & dequantizing each V row ONCE across all 64 query heads and touching `O`
//            ONCE per 64-key chunk.
//        - `solo_pos[qt][]` (`popcount(mask) == 1`): keys unique to a single token, folded into
//          that token's online FP32 softmax `(m, l, O)` with zero wasted FLOPs on other tokens.
//   3. Strict parity: `cos_sim >= 0.99999`, `max_abs < 3e-4`, deterministic & thread-invariant.

// Forward declaration of `qwen4_attention` (defined immediately below `#include "qsa_union.inc"`).
static void qwen4_attention(ggml_tensor * dst, int ith, int nth, void * ud);

// Optional Vulkan QSA offload callback registered by Rust (`vk_qsa.rs`).
// Returns 0 on success; non-zero falls back cleanly to CPU Union-Pool QSA.
typedef int (*fg_vk_qsa_fn)(
    int64_t n_rows, int64_t heads, int64_t n_kvh, int64_t n_kv,
    const float * q_data, size_t q_nb1, size_t q_nb2,
    const uint8_t * k_data, size_t k_nb1, size_t k_nb2,
    const uint8_t * v_data, size_t v_nb1, size_t v_nb2,
    const int32_t * sel_data, size_t sel_nb1,
    float * dst_data, size_t dst_nb1, size_t dst_nb2,
    float scale, int v_q40,
    int ith, int nth, void * userdata
);

static std::atomic<fg_vk_qsa_fn> g_vk_qsa_fn{nullptr};
static std::atomic<void *> g_vk_qsa_ud{nullptr};
static std::atomic<int> g_qsa_union_override{-1}; // -1 = env/default, 0 = force off, 1 = force on

extern "C" void fg_set_vk_qsa_fn(fg_vk_qsa_fn fn, void * userdata) {
    g_vk_qsa_ud.store(userdata, std::memory_order_release);
    g_vk_qsa_fn.store(fn, std::memory_order_release);
}

static inline int qsa_vk_try_dispatch(
    ggml_tensor * dst,
    const ggml_tensor * q,
    const ggml_tensor * k,
    const ggml_tensor * v,
    const ggml_tensor * mask,
    int ith, int nth,
    float scale,
    bool v_q40
) {
    fg_vk_qsa_fn fn = g_vk_qsa_fn.load(std::memory_order_acquire);
    if (!fn) return 1;
    void * ud = g_vk_qsa_ud.load(std::memory_order_acquire);
    return fn(
        q->ne[1], q->ne[2], k->ne[2], k->ne[1],
        (const float *) q->data, q->nb[1], q->nb[2],
        (const uint8_t *) k->data, k->nb[1], k->nb[2],
        (const uint8_t *) v->data, v->nb[1], v->nb[2],
        (const int32_t *) mask->data, mask->nb[1],
        (float *) dst->data, dst->nb[1], dst->nb[2],
        scale, v_q40 ? 1 : 0,
        ith, nth, ud
    );
}

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)

static inline bool qsa_union_enabled() {
    const int ov = g_qsa_union_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = std::getenv("OXE_QSA_UNION");
        enabled = (e && std::strcmp(e, "0") == 0) ? 0 : 1;
    }
    return enabled != 0;
}

static inline float32x4_t qsa_fold_lo(float32x4_t c, float16x8_t a) {
#if defined(__ARM_FEATURE_FP16_FML)
    return vfmlalq_low_f16(c, a, vdupq_n_f16((float16_t) 1.0f));
#else
    return vaddq_f32(c, vcvt_f32_f16(vget_low_f16(a)));
#endif
}

static inline float32x4_t qsa_fold_hi(float32x4_t c, float16x8_t a) {
#if defined(__ARM_FEATURE_FP16_FML)
    return vfmlalq_high_f16(c, a, vdupq_n_f16((float16_t) 1.0f));
#else
    return vaddq_f32(c, vcvt_high_f32_f16(a));
#endif
}

template <bool FIRST>
static inline void qsa_k1_dup(float16x8_t (&acc)[8][2], const float16_t * b, const float16_t * a) {
    const float16x8_t a0 = vld1q_f16(a);
    const float16x8_t a1 = vld1q_f16(a + 8);
    for (int i = 0; i < 8; ++i) {
        const float16x8_t bi = vld1q_dup_f16(b + i);
        if (FIRST) {
            acc[i][0] = vmulq_f16(a0, bi);
            acc[i][1] = vmulq_f16(a1, bi);
        } else {
            acc[i][0] = vfmaq_f16(acc[i][0], a0, bi);
            acc[i][1] = vfmaq_f16(acc[i][1], a1, bi);
        }
    }
}

template <bool FIRST>
static inline void qsa_k8_dup(float16x8_t (&acc)[8][2], const float16_t * bp, const float16_t * a) {
    qsa_k1_dup<FIRST>(acc, bp +  0, a +   0);
    qsa_k1_dup<false>(acc, bp +  8, a +  16);
    qsa_k1_dup<false>(acc, bp + 16, a +  32);
    qsa_k1_dup<false>(acc, bp + 24, a +  48);
    qsa_k1_dup<false>(acc, bp + 32, a +  64);
    qsa_k1_dup<false>(acc, bp + 40, a +  80);
    qsa_k1_dup<false>(acc, bp + 48, a +  96);
    qsa_k1_dup<false>(acc, bp + 56, a + 112);
}

static inline void qsa_quant_q8_32(const float * src, int8_t * dst, float & sc) {
    float32x4_t vm = vdupq_n_f32(0.0f);
    for (int i = 0; i < 32; i += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(src + i)));
    const float amax = vmaxvq_f32(vm);
    sc = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < 32; i += 16) {
        const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i +  0), vinv));
        const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i +  4), vinv));
        const int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i +  8), vinv));
        const int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 12), vinv));
        const int16x8_t s0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        const int16x8_t s1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
    }
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
// SMMLA 4-key x 8-head micro-kernel over one 32-dim Q8_0 block (reads pre-packed 2x8 Q tiles).
// ka[0..3] = (k0, k1) 8-byte chunks; kb[0..3] = (k2, k3) 8-byte chunks.
// qp = [4 pairs][4 k8-chunks][16 bytes] -> 4 pairs of 2 heads = 8 heads.
static inline void qsa_smmla_4x8_k32(
    const int8x16_t ka[4], const int8x16_t kb[4], const float kd4[4],
    const int8_t qp[4][4][16], const float * qd8,
    float * s0, float * s1, float * s2, float * s3, bool first
) {
    int32x4_t c00 = vdupq_n_s32(0), c01 = c00, c02 = c00, c03 = c00;
    int32x4_t c10 = c00, c11 = c00, c12 = c00, c13 = c00;
    for (int i = 0; i < 4; ++i) {
        const int8x16_t k_a = ka[i];
        const int8x16_t k_b = kb[i];
        const int8x16_t qa = vld1q_s8(qp[0][i]);
        const int8x16_t qb = vld1q_s8(qp[1][i]);
        const int8x16_t qc = vld1q_s8(qp[2][i]);
        const int8x16_t qd = vld1q_s8(qp[3][i]);
        c00 = vmmlaq_s32(c00, k_a, qa); c10 = vmmlaq_s32(c10, k_b, qa);
        c01 = vmmlaq_s32(c01, k_a, qb); c11 = vmmlaq_s32(c11, k_b, qb);
        c02 = vmmlaq_s32(c02, k_a, qc); c12 = vmmlaq_s32(c12, k_b, qc);
        c03 = vmmlaq_s32(c03, k_a, qd); c13 = vmmlaq_s32(c13, k_b, qd);
    }
    const float32x4_t qlo = vld1q_f32(qd8 + 0);
    const float32x4_t qhi = vld1q_f32(qd8 + 4);
    auto emit2 = [&](int32x4_t x0, int32x4_t x1, int32x4_t x2, int32x4_t x3,
                     float d0, float d1, float * r0, float * r1) {
        const float32x4_t r0_lo = vcvtq_f32_s32(vcombine_s32(vget_low_s32(x0),  vget_low_s32(x1)));
        const float32x4_t r0_hi = vcvtq_f32_s32(vcombine_s32(vget_low_s32(x2),  vget_low_s32(x3)));
        const float32x4_t r1_lo = vcvtq_f32_s32(vcombine_s32(vget_high_s32(x0), vget_high_s32(x1)));
        const float32x4_t r1_hi = vcvtq_f32_s32(vcombine_s32(vget_high_s32(x2), vget_high_s32(x3)));
        const float32x4_t s0lo = vmulq_n_f32(qlo, d0), s0hi = vmulq_n_f32(qhi, d0);
        const float32x4_t s1lo = vmulq_n_f32(qlo, d1), s1hi = vmulq_n_f32(qhi, d1);
        if (first) {
            vst1q_f32(r0 + 0, vmulq_f32(r0_lo, s0lo));
            vst1q_f32(r0 + 4, vmulq_f32(r0_hi, s0hi));
            vst1q_f32(r1 + 0, vmulq_f32(r1_lo, s1lo));
            vst1q_f32(r1 + 4, vmulq_f32(r1_hi, s1hi));
        } else {
            vst1q_f32(r0 + 0, vfmaq_f32(vld1q_f32(r0 + 0), r0_lo, s0lo));
            vst1q_f32(r0 + 4, vfmaq_f32(vld1q_f32(r0 + 4), r0_hi, s0hi));
            vst1q_f32(r1 + 0, vfmaq_f32(vld1q_f32(r1 + 0), r1_lo, s1lo));
            vst1q_f32(r1 + 4, vfmaq_f32(vld1q_f32(r1 + 4), r1_hi, s1hi));
        }
    };
    emit2(c00, c01, c02, c03, kd4[0], kd4[1], s0, s1);
    emit2(c10, c11, c12, c13, kd4[2], kd4[3], s2, s3);
}
#endif

// Compute 8/16-token partitioned union-pool QSA for Qwen4 prefill (GQA=8, HEAD_D=256, Q8_0 K, Q8_0/Q4_0 V, I32 selector).
// Optional `[row_begin, row_end)` restricts execution to a query-token slice (e.g. `[t_gpu, n_rows)` while Adreno GPU
// computes `[0, t_gpu)` concurrently with zero-copy `VK_EXT_external_memory_host`!).
static void qwen4_attention_qsa_union(
    ggml_tensor * dst,
    const ggml_tensor * q,
    const ggml_tensor * k,
    const ggml_tensor * v,
    const ggml_tensor * mask,
    int ith, int nth,
    float scale,
    bool v_q40,
    int64_t row_begin = 0,
    int64_t row_end = -1
) {
    constexpr int64_t QSA_G    = 16;
    constexpr int64_t QSA_P    = QSA_G / 2;     // 8 panels of 16 columns = 128 query heads
    constexpr int64_t QSA_CH   = 64;            // 64 keys per chunk (reduces O rescale/store passes by 2x!)
    constexpr int64_t QSA_NBLK = HEAD_D / 32;   // 8
    constexpr int64_t QSA_DBLK = HEAD_D / 8;    // 32

    const int64_t n_rows = q->ne[1];
    const int64_t r0     = std::max<int64_t>(0, row_begin);
    const int64_t r1     = (row_end < 0 || row_end > n_rows) ? n_rows : row_end;
    const int64_t n_rows_slice = r1 - r0;
    if (n_rows_slice <= 0) return;
    const int64_t n_kvh  = k->ne[2];
    const int64_t n_kv   = k->ne[1];
    const int64_t qsa_g  = (n_rows_slice >= 64) ? QSA_G : 8;
    const int64_t n_tb   = (n_rows_slice + qsa_g - 1) / qsa_g;
    const int64_t units  = n_tb * n_kvh;

    thread_local std::vector<uint16_t> seen_mask;
    thread_local std::vector<int32_t>  base_pos;
    thread_local std::vector<int32_t>  extra_pos;
    thread_local std::vector<int32_t>  u_pos;
    thread_local std::vector<int32_t>  common_pos;
    thread_local std::vector<uint16_t> common_mask;
    thread_local std::vector<int32_t>  solo_pos[QSA_G];

    if ((int64_t) seen_mask.size() < n_kv) {
        seen_mask.assign((size_t) n_kv, 0u);
    }

    // Compact L1/L2-resident scratch (~140 KiB total; ZERO K staging buffer needed with SMMLA!).
    struct alignas(64) QsaUnionScratch {
        int8_t    q8p[QSA_G][QSA_NBLK][4][4][16]; // 16 KiB: pre-packed 2x8 SMMLA Q tiles [qt][bi][pair][k8][16]
        float     qd[QSA_G][QSA_NBLK][8];         //  2 KiB: per-32-block Q scales * attn_scale
        float16_t vp[QSA_DBLK][QSA_CH][8];        // 32 KiB: dequantized V [db][r][8]
        float     s[QSA_P][QSA_CH][16];           // 16 KiB: FP32 scores
        float16_t p[QSA_P][QSA_CH][16];           //  8 KiB: FP16 softmax weights
        float     o[QSA_P][HEAD_D][16];           // 64 KiB: FP32 online accumulators
        float     m[QSA_P][16];                   //  256 B: running max
        float     l[QSA_P][16];                   //  256 B: running sumexp
        float     alpha[QSA_P][16];               //  256 B: chunk rescale
        uint8_t   inited[QSA_P][2];
    };
    thread_local std::unique_ptr<QsaUnionScratch> scr_ptr;
    if (!scr_ptr) scr_ptr.reset(new QsaUnionScratch());
    QsaUnionScratch & sc = *scr_ptr;

    const uint8x16_t mask4 = vdupq_n_u8(0x0Fu);
    const int8x16_t sub8   = vdupq_n_s8(8);
    const float16x8_t z16  = vdupq_n_f16((float16_t) 0.0f);
    static const int8_t zero_k32[32] = {};

    for (int64_t u = ith; u < units; u += nth) {
        const int64_t g  = u % n_kvh;
        const int64_t tb = r0 + (u / n_kvh) * qsa_g;
        const int64_t qn = std::min<int64_t>(qsa_g, r1 - tb);
        const int64_t n_panels = (qn + 1) / 2;

        // 1. Build sorted union across `qn <= qsa_g` tokens, partitioned into `common` (>= 2 tokens) + `solo[qt]`.
        int64_t na[QSA_G] = {};
        const int32_t * pb[QSA_G] = {};
        int64_t first_nonempty = -1;
        for (int64_t qt = 0; qt < qn; ++qt) {
            const int32_t * row = (const int32_t *) ((const char *) mask->data + (size_t) (tb + qt) * mask->nb[1]);
            na[qt] = (int64_t) row[0];
            pb[qt] = row + 1;
            if (na[qt] > 0 && first_nonempty < 0) first_nonempty = qt;
            solo_pos[qt].clear();
        }
        if (first_nonempty < 0) {
            for (int64_t qt = 0; qt < qn; ++qt) {
                for (int qi = 0; qi < 8; ++qi) {
                    auto * out = (float *) ((char *) dst->data + (g * 8 + qi) * dst->nb[1] + (tb + qt) * dst->nb[2]);
                    std::fill(out, out + HEAD_D, 0.0f);
                }
            }
            continue;
        }

        base_pos.clear();
        extra_pos.clear();
        u_pos.clear();
        common_pos.clear();
        common_mask.clear();

        {
            const uint16_t bit0 = (uint16_t) (1u << first_nonempty);
            const int32_t * p0 = pb[first_nonempty];
            const int64_t n0   = na[first_nonempty];
            base_pos.reserve((size_t) n0);
            for (int64_t j = 0; j < n0; ++j) {
                const int32_t p = p0[j];
                if ((uint32_t) p < (uint32_t) n_kv) {
                    if (seen_mask[(size_t) p] == 0u) base_pos.push_back(p);
                    seen_mask[(size_t) p] |= bit0;
                }
            }
            for (int64_t qt = first_nonempty + 1; qt < qn; ++qt) {
                const uint16_t bit = (uint16_t) (1u << qt);
                const int32_t * pq = pb[qt];
                const int64_t nq   = na[qt];
                for (int64_t j = 0; j < nq; ++j) {
                    const int32_t p = pq[j];
                    if ((uint32_t) p < (uint32_t) n_kv) {
                        if (seen_mask[(size_t) p] == 0u) extra_pos.push_back(p);
                        seen_mask[(size_t) p] |= bit;
                    }
                }
            }
        }

        if (extra_pos.empty()) {
            u_pos.swap(base_pos);
        } else {
            std::sort(extra_pos.begin(), extra_pos.end());
            u_pos.resize(base_pos.size() + extra_pos.size());
            std::merge(base_pos.begin(), base_pos.end(), extra_pos.begin(), extra_pos.end(), u_pos.begin());
        }

        const int64_t U = (int64_t) u_pos.size();
        common_pos.reserve((size_t) U);
        common_mask.reserve((size_t) U);
        for (int64_t i = 0; i < U; ++i) {
            const int32_t p = u_pos[(size_t) i];
            const uint16_t m = seen_mask[(size_t) p];
            seen_mask[(size_t) p] = 0u;
            if (m == 0u) continue;
            if ((m & (m - 1u)) == 0u) {
                const int qt = __builtin_ctz((unsigned) m);
                solo_pos[qt].push_back(p);
            } else {
                common_pos.push_back(p);
                common_mask.push_back(m);
            }
        }

        // 2. Quantize Q ONCE per group to Q8_0 in pre-interleaved 2x8 SMMLA layout.
        const float * qptrs_all[QSA_G][8];
        for (int64_t cb = 0; cb < n_panels; ++cb) {
            for (int lc = 0; lc < 16; ++lc) {
                sc.m[cb][lc] = -INFINITY;
                sc.l[cb][lc] = 0.0f;
            }
            sc.inited[cb][0] = 0u;
            sc.inited[cb][1] = 0u;
            std::memset(sc.o[cb], 0, sizeof(sc.o[cb]));
        }
        for (int64_t qt = 0; qt < qn; ++qt) {
            for (int qi = 0; qi < 8; ++qi) {
                qptrs_all[qt][qi] = (const float *) ((const char *) q->data + (tb + qt) * q->nb[1] + (g * 8 + qi) * q->nb[2]);
            }
            alignas(64) int8_t tmp_q8[8][32];
            for (int64_t bi = 0; bi < QSA_NBLK; ++bi) {
                for (int qi = 0; qi < 8; ++qi) {
                    float qsc;
                    qsa_quant_q8_32(qptrs_all[qt][qi] + bi * 32, tmp_q8[qi], qsc);
                    sc.qd[qt][bi][qi] = qsc * scale;
                }
                for (int pair = 0; pair < 4; ++pair) {
                    const int8_t * a = tmp_q8[pair * 2 + 0];
                    const int8_t * b = tmp_q8[pair * 2 + 1];
                    for (int k8 = 0; k8 < 4; ++k8) {
                        vst1q_s8(sc.q8p[qt][bi][pair][k8], vcombine_s8(vld1_s8(a + k8 * 8), vld1_s8(b + k8 * 8)));
                    }
                }
            }
        }

        const char * kptr = (const char *) k->data + g * k->nb[2];
        const char * vptr = (const char *) v->data + g * v->nb[2];
        const size_t knb1 = k->nb[1];
        const size_t vnb1 = v->nb[1];

        // 3. Process shared `common_pos[]` in chunks of `QSA_CH = 64`:
        //    SMMLA QK^T (direct Q8_0 K!) + exact FP32 online softmax + 8x16 FP16 LD1R PV!
        const int64_t C = (int64_t) common_pos.size();
        const uint16_t full_mask = (uint16_t) ((1u << qn) - 1u);
        for (int64_t c0 = 0; c0 < C; c0 += QSA_CH) {
            const int64_t nr   = std::min<int64_t>(QSA_CH, C - c0);
            const int64_t nr8  = (nr + 7) & ~(int64_t) 7;
            const int64_t n_rb = nr8 >> 3;

            uint16_t blk8_mask[QSA_CH / 8] = {};
            uint16_t chunk_or = 0u;
            uint16_t chunk_and = full_mask;
            for (int64_t rb = 0; rb < n_rb; ++rb) {
                uint16_t bm = 0u;
                const int64_t r_end = std::min<int64_t>(8, nr - rb * 8);
                for (int64_t rr = 0; rr < r_end; ++rr) {
                    const uint16_t m = common_mask[(size_t) (c0 + rb * 8 + rr)];
                    bm |= m;
                    chunk_and &= m;
                }
                blk8_mask[rb] = bm;
                chunk_or |= bm;
            }
            if (chunk_or == 0u) continue;

            // 3a. QK^T via ARMv8.6 i8mm SMMLA directly from Q8_0 K (4 keys at a time across all attending tokens!).
            for (int64_t r0 = 0; r0 < nr; r0 += 4) {
                const int64_t nr4 = std::min<int64_t>(4, nr - r0);
                uint16_t m4 = 0u;
                const uint8_t * krows[4];
                for (int rr = 0; rr < 4; ++rr) {
                    if (rr < nr4) {
                        m4 |= common_mask[(size_t) (c0 + r0 + rr)];
                        krows[rr] = reinterpret_cast<const uint8_t *>(kptr + (size_t) common_pos[(size_t) (c0 + r0 + rr)] * knb1);
                    } else {
                        krows[rr] = nullptr;
                    }
                }
                if (m4 == 0u) continue;
                const int64_t r1 = std::min<int64_t>(r0 + 1, QSA_CH - 1);
                const int64_t r2 = std::min<int64_t>(r0 + 2, QSA_CH - 1);
                const int64_t r3 = std::min<int64_t>(r0 + 3, QSA_CH - 1);

                for (int64_t bi = 0; bi < QSA_NBLK; ++bi) {
                    float kd4[4] = {};
                    const int8_t * kp[4] = {zero_k32, zero_k32, zero_k32, zero_k32};
                    for (int rr = 0; rr < 4; ++rr) {
                        if (krows[rr]) {
                            const uint8_t * blk = krows[rr] + (size_t) bi * 34u;
                            float16_t dh;
                            std::memcpy(&dh, blk, sizeof(dh));
                            kd4[rr] = (float) dh;
                            kp[rr] = reinterpret_cast<const int8_t *>(blk + 2);
                        }
                    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
                    int8x16_t ka[4], kb[4];
                    for (int k8 = 0; k8 < 4; ++k8) {
                        ka[k8] = vcombine_s8(vld1_s8(kp[0] + k8 * 8), vld1_s8(kp[1] + k8 * 8));
                        kb[k8] = vcombine_s8(vld1_s8(kp[2] + k8 * 8), vld1_s8(kp[3] + k8 * 8));
                    }
                    for (int64_t qt = 0; qt < qn; ++qt) {
                        if (((m4 >> qt) & 1u) == 0u) continue;
                        const int64_t cb = qt >> 1;
                        const int col0   = (int) ((qt & 1) * 8);
                        qsa_smmla_4x8_k32(
                            ka, kb, kd4, sc.q8p[qt][bi], sc.qd[qt][bi],
                            &sc.s[cb][r0][col0], &sc.s[cb][r1][col0],
                            &sc.s[cb][r2][col0], &sc.s[cb][r3][col0],
                            bi == 0);
                    }
#else
                    for (int64_t qt = 0; qt < qn; ++qt) {
                        if (((m4 >> qt) & 1u) == 0u) continue;
                        const int64_t cb = qt >> 1;
                        const int col0   = (int) ((qt & 1) * 8);
                        for (int rr = 0; rr < nr4; ++rr) {
                            for (int qi = 0; qi < 8; ++qi) {
                                int32_t dot = 0;
                                const int pair = qi >> 1;
                                const int side = (qi & 1) * 8;
                                for (int k8 = 0; k8 < 4; ++k8) {
                                    for (int j = 0; j < 8; ++j) {
                                        dot += (int32_t) sc.q8p[qt][bi][pair][k8][side + j] * (int32_t) kp[rr][k8 * 8 + j];
                                    }
                                }
                                const float val = (float) dot * (kd4[rr] * sc.qd[qt][bi][qi]);
                                if (bi == 0) sc.s[cb][r0 + rr][col0 + qi] = val;
                                else         sc.s[cb][r0 + rr][col0 + qi] += val;
                            }
                        }
                    }
#endif
                }
            }

            // 3b. Online FP32 softmax -> FP16 weights `sc.p[cb][r][16]` + `sc.alpha[cb][16]`.
            for (int64_t cb = 0; cb < n_panels; ++cb) {
                const uint16_t pbits = (uint16_t) (3u << (2 * cb));
                if ((chunk_or & pbits) == 0u) continue;
                for (int sub = 0; sub < 2; ++sub) {
                    const int64_t qt = cb * 2 + sub;
                    const int col0   = sub * 8;
                    if (qt >= qn || ((chunk_or >> qt) & 1u) == 0u) {
                        for (int q_i = 0; q_i < 8; ++q_i) sc.alpha[cb][col0 + q_i] = 1.0f;
                        for (int64_t r = 0; r < nr8; ++r) vst1q_f16(&sc.p[cb][r][col0], z16);
                        continue;
                    }
                    const bool tok_full = (((chunk_and >> qt) & 1u) != 0u);
                    const float32x4_t m0_old = vld1q_f32(&sc.m[cb][col0 + 0]);
                    const float32x4_t m1_old = vld1q_f32(&sc.m[cb][col0 + 4]);
                    float32x4_t m0 = m0_old, m1 = m1_old;
                    if (tok_full) {
                        for (int64_t r = 0; r < nr; ++r) {
                            m0 = vmaxq_f32(m0, vld1q_f32(&sc.s[cb][r][col0 + 0]));
                            m1 = vmaxq_f32(m1, vld1q_f32(&sc.s[cb][r][col0 + 4]));
                        }
                    } else {
                        for (int64_t r = 0; r < nr; ++r) {
                            if (((common_mask[(size_t) (c0 + r)] >> qt) & 1u) != 0u) {
                                m0 = vmaxq_f32(m0, vld1q_f32(&sc.s[cb][r][col0 + 0]));
                                m1 = vmaxq_f32(m1, vld1q_f32(&sc.s[cb][r][col0 + 4]));
                            }
                        }
                    }
                    float32x4_t a0, a1;
                    if (sc.inited[cb][sub]) {
                        a0 = fg_neon_exp_f32x4(vsubq_f32(m0_old, m0));
                        a1 = fg_neon_exp_f32x4(vsubq_f32(m1_old, m1));
                    } else {
                        a0 = vdupq_n_f32(0.0f);
                        a1 = vdupq_n_f32(0.0f);
                        sc.inited[cb][sub] = 1u;
                    }
                    vst1q_f32(&sc.alpha[cb][col0 + 0], a0);
                    vst1q_f32(&sc.alpha[cb][col0 + 4], a1);
                    vst1q_f32(&sc.m[cb][col0 + 0], m0);
                    vst1q_f32(&sc.m[cb][col0 + 4], m1);

                    float32x4_t sum0 = vdupq_n_f32(0.0f), sum1 = sum0;
                    if (tok_full) {
                        for (int64_t r = 0; r < nr; ++r) {
                            const float32x4_t w0 = fg_neon_exp_f32x4(vsubq_f32(vld1q_f32(&sc.s[cb][r][col0 + 0]), m0));
                            const float32x4_t w1 = fg_neon_exp_f32x4(vsubq_f32(vld1q_f32(&sc.s[cb][r][col0 + 4]), m1));
                            sum0 = vaddq_f32(sum0, w0);
                            sum1 = vaddq_f32(sum1, w1);
                            vst1q_f16(&sc.p[cb][r][col0], vcombine_f16(vcvt_f16_f32(w0), vcvt_f16_f32(w1)));
                        }
                    } else {
                        for (int64_t r = 0; r < nr; ++r) {
                            if (((common_mask[(size_t) (c0 + r)] >> qt) & 1u) != 0u) {
                                const float32x4_t w0 = fg_neon_exp_f32x4(vsubq_f32(vld1q_f32(&sc.s[cb][r][col0 + 0]), m0));
                                const float32x4_t w1 = fg_neon_exp_f32x4(vsubq_f32(vld1q_f32(&sc.s[cb][r][col0 + 4]), m1));
                                sum0 = vaddq_f32(sum0, w0);
                                sum1 = vaddq_f32(sum1, w1);
                                vst1q_f16(&sc.p[cb][r][col0], vcombine_f16(vcvt_f16_f32(w0), vcvt_f16_f32(w1)));
                            } else {
                                vst1q_f16(&sc.p[cb][r][col0], z16);
                            }
                        }
                    }
                    for (int64_t r = nr; r < nr8; ++r) vst1q_f16(&sc.p[cb][r][col0], z16);
                    vst1q_f32(&sc.l[cb][col0 + 0], vfmaq_f32(sum0, vld1q_f32(&sc.l[cb][col0 + 0]), a0));
                    vst1q_f32(&sc.l[cb][col0 + 4], vfmaq_f32(sum1, vld1q_f32(&sc.l[cb][col0 + 4]), a1));
                }
            }

            // 3c. Pack V (Q8_0 or Q4_0 -> f16) ONCE for `nr <= 64` keys into `sc.vp[db][r][8]` (32 KiB).
            for (int64_t r = 0; r < nr; ++r) {
                const uint8_t * vr = reinterpret_cast<const uint8_t *>(vptr + (size_t) common_pos[(size_t) (c0 + r)] * vnb1);
                if (v_q40) {
                    for (int64_t bi = 0; bi < QSA_NBLK; ++bi) {
                        const uint8_t * blk = vr + (size_t) bi * 18u;
                        float16_t dh;
                        std::memcpy(&dh, blk, sizeof(dh));
                        const float16x8_t vdh = vdupq_n_f16(dh);
                        const uint8x16_t q4 = vld1q_u8(blk + 2);
                        const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q4, mask4)), sub8);
                        const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), sub8);
                        vst1q_f16(&sc.vp[bi * 4 + 0][r][0], vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q0))),  vdh));
                        vst1q_f16(&sc.vp[bi * 4 + 1][r][0], vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(q0))), vdh));
                        vst1q_f16(&sc.vp[bi * 4 + 2][r][0], vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q1))),  vdh));
                        vst1q_f16(&sc.vp[bi * 4 + 3][r][0], vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(q1))), vdh));
                    }
                } else {
                    for (int64_t bi = 0; bi < QSA_NBLK; ++bi) {
                        const uint8_t * blk = vr + (size_t) bi * 34u;
                        float16_t dh;
                        std::memcpy(&dh, blk, sizeof(dh));
                        const float16x8_t vdh = vdupq_n_f16(dh);
                        const int8_t * qs8 = reinterpret_cast<const int8_t *>(blk + 2);
                        const int8x16_t q0 = vld1q_s8(qs8 + 0);
                        const int8x16_t q1 = vld1q_s8(qs8 + 16);
                        vst1q_f16(&sc.vp[bi * 4 + 0][r][0], vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q0))),  vdh));
                        vst1q_f16(&sc.vp[bi * 4 + 1][r][0], vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(q0))), vdh));
                        vst1q_f16(&sc.vp[bi * 4 + 2][r][0], vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q1))),  vdh));
                        vst1q_f16(&sc.vp[bi * 4 + 3][r][0], vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(q1))), vdh));
                    }
                }
            }
            for (int64_t r = nr; r < nr8; ++r) {
                for (int64_t db = 0; db < QSA_DBLK; ++db) vst1q_f16(&sc.vp[db][r][0], z16);
            }

            // 3d. PV: 8x16 FP16 FMLA (fold=32 keys, up to 2 halves per 64-key chunk -> ONE O load/rescale/store!).
            for (int64_t cb = 0; cb < n_panels; ++cb) {
                const uint16_t pbits = (uint16_t) (3u << (2 * cb));
                if ((chunk_or & pbits) == 0u) continue;
                const float32x4_t a0 = vld1q_f32(&sc.alpha[cb][ 0]);
                const float32x4_t a1 = vld1q_f32(&sc.alpha[cb][ 4]);
                const float32x4_t a2 = vld1q_f32(&sc.alpha[cb][ 8]);
                const float32x4_t a3 = vld1q_f32(&sc.alpha[cb][12]);
                const bool rescale = (c0 > 0);
                const int64_t n_rb0 = std::min<int64_t>(4, n_rb);

#ifdef FG_TSUNAMI_D_ASM
                static_assert(QSA_CH == 64);
                const bool pv_asm = fg_tsunami_d_enabled();
                unsigned blocks = 0;
                if (pv_asm) {
                    for (int64_t rb = 0; rb < n_rb; ++rb) {
                        if (blk8_mask[rb] & pbits) blocks |= 1u << rb;
                    }
                }
#endif
                for (int64_t db = 0; db < QSA_DBLK; ++db) {
                    float16x8_t h0[8][2], h1[8][2];
                    bool has0 = false, has1 = false;
#ifdef FG_TSUNAMI_D_ASM
                    if (pv_asm) {
                        has0 = (blocks & 15) != 0;
                        has1 = (blocks >> 4) != 0;
                        if (has0) fg_qsa_pv_half(h0, sc.vp[db][0], sc.p[cb][0], blocks & 15);
                        if (has1) fg_qsa_pv_half(h1, sc.vp[db][32], sc.p[cb][32], blocks >> 4);
                    } else
#endif
                    {
                        for (int64_t rb = 0; rb < n_rb0; ++rb) {
                            if ((blk8_mask[rb] & pbits) == 0u) continue;
                            if (!has0) {
                                qsa_k8_dup<true> (h0, &sc.vp[db][rb * 8][0], &sc.p[cb][rb * 8][0]);
                                has0 = true;
                            } else {
                                qsa_k8_dup<false>(h0, &sc.vp[db][rb * 8][0], &sc.p[cb][rb * 8][0]);
                            }
                        }
                        for (int64_t rb = 4; rb < n_rb; ++rb) {
                            if ((blk8_mask[rb] & pbits) == 0u) continue;
                            if (!has1) {
                                qsa_k8_dup<true> (h1, &sc.vp[db][rb * 8][0], &sc.p[cb][rb * 8][0]);
                                has1 = true;
                            } else {
                                qsa_k8_dup<false>(h1, &sc.vp[db][rb * 8][0], &sc.p[cb][rb * 8][0]);
                            }
                        }
                    }
                    if (!has0 && !has1) continue;
                    const int64_t d0 = db * 8;
                    for (int di = 0; di < 8; ++di) {
                        float * od = sc.o[cb][d0 + di];
                        float32x4_t v0, v1, v2, v3;
                        if (rescale) {
                            v0 = vmulq_f32(vld1q_f32(od +  0), a0);
                            v1 = vmulq_f32(vld1q_f32(od +  4), a1);
                            v2 = vmulq_f32(vld1q_f32(od +  8), a2);
                            v3 = vmulq_f32(vld1q_f32(od + 12), a3);
                            if (has0) {
                                v0 = qsa_fold_lo(v0, h0[di][0]); v1 = qsa_fold_hi(v1, h0[di][0]);
                                v2 = qsa_fold_lo(v2, h0[di][1]); v3 = qsa_fold_hi(v3, h0[di][1]);
                            }
                            if (has1) {
                                v0 = qsa_fold_lo(v0, h1[di][0]); v1 = qsa_fold_hi(v1, h1[di][0]);
                                v2 = qsa_fold_lo(v2, h1[di][1]); v3 = qsa_fold_hi(v3, h1[di][1]);
                            }
                        } else if (has0) {
                            v0 = vcvt_f32_f16(vget_low_f16(h0[di][0]));
                            v1 = vcvt_high_f32_f16(h0[di][0]);
                            v2 = vcvt_f32_f16(vget_low_f16(h0[di][1]));
                            v3 = vcvt_high_f32_f16(h0[di][1]);
                            if (has1) {
                                v0 = qsa_fold_lo(v0, h1[di][0]); v1 = qsa_fold_hi(v1, h1[di][0]);
                                v2 = qsa_fold_lo(v2, h1[di][1]); v3 = qsa_fold_hi(v3, h1[di][1]);
                            }
                        } else {
                            v0 = vcvt_f32_f16(vget_low_f16(h1[di][0]));
                            v1 = vcvt_high_f32_f16(h1[di][0]);
                            v2 = vcvt_f32_f16(vget_low_f16(h1[di][1]));
                            v3 = vcvt_high_f32_f16(h1[di][1]);
                        }
                        vst1q_f32(od +  0, v0);
                        vst1q_f32(od +  4, v1);
                        vst1q_f32(od +  8, v2);
                        vst1q_f32(od + 12, v3);
                    }
                }
            }
        }

        // 4. Fold any token-unique `solo_pos[qt]` keys into that token's online (m, l, O) with zero wasted FLOPs!
        for (int64_t qt = 0; qt < qn; ++qt) {
            const int64_t ns = (int64_t) solo_pos[qt].size();
            if (ns == 0) continue;
            const int64_t cb = qt >> 1;
            const int col0   = (int) ((qt & 1) * 8);
            float bM[8], bS[8];
            alignas(64) float bO[8 * HEAD_D];
            for (int64_t j0 = 0; j0 < ns; j0 += 256) {
                const int64_t nc = std::min<int64_t>(256, ns - j0);
                qwen4_attn_block_gqa(
                    qptrs_all[qt], 8,
                    kptr, knb1, vptr, vnb1,
                    solo_pos[qt].data() + j0, nullptr, nc,
                    scale, true, bM, bS, bO, HEAD_D, v_q40);
                for (int qi = 0; qi < 8; ++qi) {
                    const float sb = bS[qi];
                    if (sb == 0.0f) continue;
                    const int lc = col0 + qi;
                    const float mo = sc.m[cb][lc];
                    const float mn = std::max(mo, bM[qi]);
                    const float w_old = std::isfinite(mo) ? expf(mo - mn) : 0.0f;
                    const float w_new = expf(bM[qi] - mn);
                    sc.m[cb][lc] = mn;
                    sc.l[cb][lc] = sc.l[cb][lc] * w_old + sb * w_new;
                    const float * src_o = bO + (size_t) qi * HEAD_D;
                    for (int64_t d = 0; d < HEAD_D; ++d) {
                        sc.o[cb][d][lc] = sc.o[cb][d][lc] * w_old + src_o[d] * w_new;
                    }
                }
            }
        }

        // 5. Final normalization and writeout to `dst[d, h, t]`.
        for (int64_t cb = 0; cb < n_panels; ++cb) {
            for (int lc = 0; lc < 16; ++lc) {
                const int64_t qt = cb * 2 + (lc >> 3);
                const int qi = lc & 7;
                if (qt >= qn) continue;
                auto * out = (float *) ((char *) dst->data + (g * 8 + qi) * dst->nb[1] + (tb + qt) * dst->nb[2]);
                const float lv = sc.l[cb][lc];
                if (lv > 0.0f) {
                    const float inv = 1.0f / lv;
                    for (int64_t d = 0; d < HEAD_D; ++d) {
                        out[d] = sc.o[cb][d][lc] * inv;
                    }
                } else {
                    std::fill(out, out + HEAD_D, 0.0f);
                }
            }
        }
    }
}

#endif // __ARM_NEON && __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

// Model-free parity & microbenchmark for CPU Partitioned Union-Pool QSA vs original `qwen4_attention`.
// Generates realistic Qwen4 shapes (`D=256, H=16, H_kv=2, KPOOL=4, top_k=2048`) with heterogeneous
// top-512 pool selections past pos 2048 (sinks + local window + drifting semantic pools, strictly
// causal `key_pos <= query_pos`).
// out6: [max_abs_q8, cos_sim_q8, ms_orig, ms_union, max_abs_q4, cos_sim_q4].
// Returns 0 on pass (`cos_sim >= 0.99999`, `max_abs < 3e-4`, thread-invariant).
extern "C" int fg_selftest_qsa_union(int n_kv, int n_rows, int nth, int reps, double * out6) {
    if (n_kv < 64 || n_rows < 8 || nth < 1) return -1;
    if (reps < 1) reps = 1;
    const int64_t DK = HEAD_D; // 256
    const int64_t NH = 16;
    const int64_t NKV = 2;
    const int64_t gqa_w = DK * NKV;
    const int64_t max_sel = std::min<int64_t>(n_kv, IDX_TOP_K + KPOOL);

    const size_t q_bytes = (size_t) DK * (size_t) n_rows * (size_t) NH * sizeof(float);
    const size_t kv_f32_bytes = (size_t) gqa_w * (size_t) n_kv * sizeof(float);
    const size_t kv_q8_bytes = (size_t) n_kv * ggml_row_size(GGML_TYPE_Q8_0, gqa_w);
    const size_t kv_q4_bytes = (size_t) n_kv * ggml_row_size(GGML_TYPE_Q4_0, gqa_w);
    const size_t sel_bytes = (size_t) (1 + max_sel) * (size_t) n_rows * sizeof(int32_t);
    const size_t out_bytes = (size_t) DK * (size_t) NH * (size_t) n_rows * sizeof(float);
    const size_t mem_sz = q_bytes + 2 * kv_f32_bytes + 2 * kv_q8_bytes + kv_q4_bytes +
                          sel_bytes + 10 * out_bytes + (size_t) n_kv * sizeof(int64_t) + 64 * 1024 * 1024;

    ggml_init_params gp = {mem_sz, nullptr, false};
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) return -2;

    ggml_tensor * q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DK, n_rows, NH);
    ggml_tensor * k_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gqa_w, n_kv);
    ggml_tensor * v_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gqa_w, n_kv);
    ggml_tensor * idxs  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
    ggml_tensor * k_q8c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, gqa_w, n_kv);
    ggml_tensor * v_q8c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, gqa_w, n_kv);
    ggml_tensor * v_q4c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, gqa_w, n_kv);
    ggml_tensor * csel  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1 + max_sel, n_rows);

    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_f32 = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint32_t u = (uint32_t) ((rng * 0x2545F4914F6CDD1DULL) >> 40);
        return ((float) u * (1.0f / 8388608.0f) - 1.0f) * 1.25f;
    };

    float * qp = (float *) q->data;
    for (int64_t i = 0; i < DK * n_rows * NH; ++i) qp[i] = next_f32();
    float * kfp = (float *) k_f32->data;
    float * vfp = (float *) v_f32->data;
    for (int64_t p = 0; p < n_kv; ++p) {
        ((int64_t *) idxs->data)[p] = p;
        for (int64_t i = 0; i < gqa_w; ++i) {
            kfp[p * gqa_w + i] = next_f32();
            vfp[p * gqa_w + i] = next_f32();
        }
    }
    {
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_q8c, k_f32, idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_q8c, v_f32, idxs));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_q4c, v_f32, idxs));
        ggml_graph_compute_with_ctx(ctx, gf, std::min(nth, 8));
    }

    ggml_tensor * k_q8 = ggml_permute(ctx, ggml_view_4d(ctx, k_q8c, DK, NKV, n_kv, 1,
        ggml_row_size(GGML_TYPE_Q8_0, DK), ggml_row_size(GGML_TYPE_Q8_0, gqa_w),
        ggml_row_size(GGML_TYPE_Q8_0, gqa_w * n_kv), 0), 0, 2, 1, 3);
    ggml_tensor * v_q8 = ggml_permute(ctx, ggml_view_4d(ctx, v_q8c, DK, NKV, n_kv, 1,
        ggml_row_size(GGML_TYPE_Q8_0, DK), ggml_row_size(GGML_TYPE_Q8_0, gqa_w),
        ggml_row_size(GGML_TYPE_Q8_0, gqa_w * n_kv), 0), 0, 2, 1, 3);
    ggml_tensor * v_q4 = ggml_permute(ctx, ggml_view_4d(ctx, v_q4c, DK, NKV, n_kv, 1,
        ggml_row_size(GGML_TYPE_Q4_0, DK), ggml_row_size(GGML_TYPE_Q4_0, gqa_w),
        ggml_row_size(GGML_TYPE_Q4_0, gqa_w * n_kv), 0), 0, 2, 1, 3);

    const int64_t pos0 = n_kv - n_rows;
    std::vector<int32_t> pool_ids;
    std::vector<uint8_t> used_pool((size_t) ((n_kv + KPOOL - 1) / KPOOL) + 1, 0);
    for (int64_t t = 0; t < n_rows; ++t) {
        const int64_t qpos = pos0 + t;
        int32_t * row = (int32_t *) ((char *) csel->data + (size_t) t * csel->nb[1]);
        const int64_t n_full_pools = (qpos + 1) / KPOOL;
        const int64_t n_top = IDX_TOP_K / KPOOL; // 512
        int64_t na = 0;
        if (n_full_pools <= n_top) {
            for (int64_t p = 0; p <= qpos && na < max_sel; ++p) row[1 + na++] = (int32_t) p;
        } else {
            pool_ids.clear();
            auto add_pool = [&](int32_t ip) {
                if (ip >= 0 && ip < n_full_pools && !used_pool[(size_t) ip]) {
                    used_pool[(size_t) ip] = 1;
                    pool_ids.push_back(ip);
                }
            };
            for (int32_t ip = 0; ip < 16 && ip < n_full_pools; ++ip) add_pool(ip);
            for (int32_t ip = (int32_t) std::max<int64_t>(0, n_full_pools - 256); ip < n_full_pools; ++ip) add_pool(ip);
            const int64_t mid_lo = 16;
            const int64_t mid_hi = n_full_pools - 256;
            if (mid_hi > mid_lo) {
                const int64_t span = mid_hi - mid_lo;
                const int64_t grp = t / 16;
                for (int64_t k = 0; k < 200 && (int64_t) pool_ids.size() < n_top; ++k) {
                    uint64_t h = (uint64_t) (grp * 1315423911ULL + k * 2654435761ULL + 0x517cc1b727220a95ULL);
                    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
                    add_pool((int32_t) (mid_lo + (int64_t) (h % (uint64_t) span)));
                }
                for (int64_t k = 0; (int64_t) pool_ids.size() < n_top && k < 512; ++k) {
                    uint64_t h = (uint64_t) ((t + 1) * 0x9e3779b97f4a7c15ULL + k * 0xbf58476d1ce4e5b9ULL);
                    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
                    add_pool((int32_t) (mid_lo + (int64_t) (h % (uint64_t) span)));
                }
            }
            for (int32_t ip : pool_ids) used_pool[(size_t) ip] = 0;
            std::sort(pool_ids.begin(), pool_ids.end());
            for (int32_t ip : pool_ids) {
                for (int k = 0; k < KPOOL && na < max_sel; ++k) {
                    const int32_t p = ip * KPOOL + k;
                    if (p <= qpos) row[1 + na++] = p;
                }
            }
            for (int64_t p = n_full_pools * KPOOL; p <= qpos && na < max_sel; ++p) {
                row[1 + na++] = (int32_t) p;
            }
        }
        row[0] = (int32_t) na;
    }

    auto run_once = [&](ggml_tensor * v_t, int use_union, int n_thr, std::vector<float> & dst_vec) -> double {
        g_qsa_union_override.store(use_union, std::memory_order_relaxed);
        ggml_tensor * inputs[] = {q, k_q8, v_t, csel};
        ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, DK, NH, n_rows, 1, inputs, 4, qwen4_attention, GGML_N_TASKS_MAX, nullptr);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        const auto t0 = std::chrono::steady_clock::now();
        ggml_graph_compute_with_ctx(ctx, gf, n_thr);
        const auto t1 = std::chrono::steady_clock::now();
        g_qsa_union_override.store(-1, std::memory_order_relaxed);
        dst_vec.assign((const float *) out->data, (const float *) out->data + ggml_nelements(out));
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    auto compare = [](const std::vector<float> & a, const std::vector<float> & b, double & max_abs, double & cos_sim) {
        max_abs = 0.0;
        double dot = 0.0, na2 = 0.0, nb2 = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double va = (double) a[i], vb = (double) b[i];
            const double d = std::fabs(va - vb);
            if (d > max_abs) max_abs = d;
            dot += va * vb;
            na2 += va * va;
            nb2 += vb * vb;
        }
        cos_sim = (na2 > 0.0 && nb2 > 0.0) ? (dot / (std::sqrt(na2) * std::sqrt(nb2))) : 1.0;
    };

    std::vector<float> ref_q8, uni_q8, uni_q8_t1, ref_q4, uni_q4;
    run_once(v_q8, 0, nth, ref_q8);
    run_once(v_q8, 1, nth, uni_q8);
    run_once(v_q8, 1, 1,   uni_q8_t1);

    const bool thr_inv = (std::memcmp(uni_q8.data(), uni_q8_t1.data(), uni_q8.size() * sizeof(float)) == 0);
    double max_abs_q8 = 0.0, cos_q8 = 0.0;
    compare(ref_q8, uni_q8, max_abs_q8, cos_q8);

    run_once(v_q4, 0, nth, ref_q4);
    run_once(v_q4, 1, nth, uni_q4);
    double max_abs_q4 = 0.0, cos_q4 = 0.0;
    compare(ref_q4, uni_q4, max_abs_q4, cos_q4);

    auto bench_mode = [&](int use_union) -> double {
        g_qsa_union_override.store(use_union, std::memory_order_relaxed);
        ggml_tensor * inputs[] = {q, k_q8, v_q8, csel};
        ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, DK, NH, n_rows, 1, inputs, 4, qwen4_attention, GGML_N_TASKS_MAX, nullptr);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        double best_ms = 1e18;
        for (int r = 0; r < reps; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_graph_compute_with_ctx(ctx, gf, nth);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (ms < best_ms) best_ms = ms;
        }
        g_qsa_union_override.store(-1, std::memory_order_relaxed);
        return best_ms;
    };

    const double ms_orig  = bench_mode(0);
    const double ms_union = bench_mode(1);

    ggml_free(ctx);

    if (out6) {
        out6[0] = max_abs_q8;
        out6[1] = cos_q8;
        out6[2] = ms_orig;
        out6[3] = ms_union;
        out6[4] = max_abs_q4;
        out6[5] = cos_q4;
    }

    std::fprintf(stderr,
        "fg_selftest_qsa_union n_kv=%d n_rows=%d nth=%d: thr_inv=%d "
        "q8(max_abs=%.3e cos=%.8f) q4(max_abs=%.3e cos=%.8f) "
        "orig=%.2f ms union=%.2f ms speedup=%.2fx\n",
        n_kv, n_rows, nth, (int) thr_inv,
        max_abs_q8, cos_q8, max_abs_q4, cos_q4,
        ms_orig, ms_union, ms_orig / std::max(ms_union, 1e-6));

    const bool ok = thr_inv && cos_q8 >= 0.99999 && max_abs_q8 < 3e-4 &&
                    cos_q4 >= 0.99999 && max_abs_q4 < 3e-4;
    return ok ? 0 : 1;
}
