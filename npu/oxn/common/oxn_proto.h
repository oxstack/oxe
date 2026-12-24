/* SPDX-License-Identifier: MIT
 * oxn wire protocol (host <-> cDSP), hand-written. No IDL, no qaic, no SDK material.
 *
 * FastRPC remote_handle64 contract (qualcomm/fastrpc, BSD-3, inc/remote.h):
 *   method 0 open  : sc = MAKEX(0,0,2,0,0,1)
 *   method 1 close : sc = MAKEX(0,1,0,0,1,0)
 *   method 2 CMD   : sc = MAKEX(0,2,1,1,0,0) = 0x02010100
 *                    pra[0] = struct oxn_cmd (in), pra[1] = struct oxn_rsp (out)
 * One synchronous invoke per command. The DSP returns as soon as the command is
 * done: there is no dspqueue and no poll tail.
 *
 * All structs are fixed-size little-endian scalars, identical on the 64-bit host
 * and the 32-bit DSP.
 */
#ifndef OXN_PROTO_H
#define OXN_PROTO_H

#include <stdint.h>

#define OXN_SKEL_NAME   "liboxn_skel_v73.so"
#define OXN_MODULE_URI  "file:///liboxn_skel_v73.so?oxn_skel_handle_invoke&_modver=1.0"
#define OXN_SC_EMPTY    0x03000000u /* attended latency probe, no buffers */
#define OXN_SC_CMD      0x02010100u
#define OXN_METHOD_CMD  2u
#define OXN_HANDLE      0x6f786e31ull   /* 'oxn1' opaque cookie */
#define OXN_MAGIC       0x6f786e21u     /* 'oxn!' */
#define OXN_PROTO_VER   3u     /* 2: oxn status codes + v[OXN_V_DETAIL]; 3: GEMM flags/R/C, 32 slots */

enum oxn_op {
    OXN_OP_ECHO   = 1,  /* a[0] = seq                        -> v[0] = seq, v[1] = magic */
    OXN_OP_START  = 2,  /* a[0] = power mode, a[1] = vtcm request bytes (0 = all), a[2] = enum oxn_res_mode
                           -> v[0] = vtcm bytes, v[1] = hmx ok, v[2] = n hw threads, v[3] = proto ver */
    OXN_OP_STOP   = 3,  /* release VTCM/HMX, power votes, mappings */
    OXN_OP_MMAP   = 4,  /* a[0] = fd, a[1] = bytes, a[2] = slot    -> v[0] = dsp va */
    OXN_OP_MUNMAP = 5,  /* a[0] = slot */
    OXN_OP_GEMM   = 6,  /* see OXN_GEMM_* argument indices          -> OXN_GV_* */
    OXN_OP_INFO   = 7,  /* -> v[0] = vtcm bytes, v[1] = started, v[2] = mapped slots, v[3] = proto ver */
    OXN_OP_DMATEST = 8, /* DDR -> VTCM -> DDR copy through UDMA, no HMX (isolates DMA/mapping from HMX).
                           a[0] = src slot, a[1] = src off, a[2] = dst slot, a[3] = dst off,
                           a[4] = bytes, a[5] = chunk bytes (both multiples of 128, chunk <= VTCM)
                           -> v[0] = u32 word sum of everything that passed through VTCM, v[1] = chunks,
                              v[2],v[3] = pcycles DDR->VTCM (lo,hi), v[4],v[5] = pcycles VTCM->DDR (lo,hi),
                              v[6] = qtimer us for the op */
    OXN_OP_POWER   = 9, /* a[0] = power mode: re-vote inside a started session              -> v[0] = mode */
    OXN_OP_RESMODE = 10,/* a[0] = OXN_RES_HOLD | OXN_RES_PEROP: how VTCM+HMX are held       -> v[0] = mode */
    OXN_OP_PWRINFO = 11,/* reserved for a private, untracked power query (npu/oxn/local/); the tracked skel
                           returns v[7] = 0 ("not available") */
    OXN_OP_HMXCLK  = 12,/* a[0] = 1: explicit HMX clock vote at the highest corner; 0: back to the plain HMX
                           power-on vote -> v[0] = return code of the vote (data, not an op failure) */
    OXN_OP_K1     = 13, /* synthetic gathered quantized matvec; oxn_k1_check.h defines the arguments */
    OXN_OP_HC_CHAIN = 16, /* fused in-VTCM HyperConnections chain (hc_down -> scale*SiLU -> hc_up); oxn_hc_check.h */
    OXN_OP_BATCH  = 17, /* multi-op command list: a[0]=cmd_slot, a[1]=cmd_off, a[2]=count (1..64 or 1..256 with FULL_PASS), a[3]=flags */
    OXN_OP_GEMM_W8A8 = 18, /* 45 TOPS INT8xINT8 HMX GEMM; see common/oxn_w8a8.h */
    OXN_OP_ATTN   = 19, /* Wave 10 Hexagon v73 HMX FlashAttention-2; see common/oxn_attn_check.h */
    OXN_OP_Q4K_PROBE = 21, /* x,w,y slots, row tiles, column tiles, K blocks, lane count */
    OXN_OP_DOORBELL = 22, /* 16 KiB rpcmem slot */
    OXN_OP_STREAM = 24, /* dedicated rpcmem fd, first sequence */
    OXN_OP_ECHO_LOOP = 23, /* count */
    OXN_OP_ROOF   = 20, /* a[0] = bitmask 1 HMX, 2 HVX. Returns elapsed us, workers, tiles, vectors/worker.
                          * 4 VAE VTCM, 5 VAE DDR (a[1] owned slot: 128 MiB input, 256 MiB output).
                          * Both return elapsed us, workers, shift us and edge mismatch count.
                          * 6 live VAE band: input, weights, output slots, width, channels | (kind << 16). */
    OXN_OP_DSA    = 25, /* FP16 HMX DeepSeek Sparse Attention (resident <=4096, streaming <=65535); see common/oxn_dsa_check.h */
    OXN_OP_CERT_INT = 29, /* ACT, OUT, count of independent 64x32x32 integer tiles */
    /* x,w,y slots, M,K,N, 128-byte aligned weight byte offset, mode. Row-major FP32 x, BF16 w tiles per oxn_tiles.h.
     * Y [M,N] FP32 (0 ordered, host replays NaN lanes, 1 QFloat),
     * or mode 2 HMX row-major halves. Reserve 4*M*N bytes. */
    OXN_OP_BF16_GEMM = 32,
    OXN_OP_CAP_INFO = 33, /* [ABI, page 0..1] -> eight words in v[0..7] */
    OXN_OP_POWER_PROFILE = 34, /* [profile] -> DCVS and HMX vote results */
    OXN_OP_MOE_FULL_LAYER = 37, /* Y, routes, output slots and token count */
    OXN_OP_RMS_QUANT = 36, /* private batch producer, followed by tiled W8A8 */
    OXN_OP_RING_DRAIN = 35, /* [slot, epoch, first, count, cancel] */
    OXN_OP_FITQ2_MOE = 31,
    OXN_OP_FITQ2_GEMM = 30, /* see FITQ2 wire contract below */
    OXN_OP_VTCM_DRAFT = 26, /* 100%-VTCM-resident INT8 2-layer Transformer micro-drafter; see common/oxn_vtcm_draft_check.h */
    OXN_OP_NEMO_MXFP4_MOE = 27, /* Exact in-VTCM HVX E2M1->FP16 + FP16 HMX ReLU^2 MoE; see common/oxn_nemo_mxfp4_check.h */
    OXN_OP_NEMO_GDP = 28, /* In-VTCM HVX FP32/qf32 NemoChonk-Nano-95B Gated Delta Product recurrence; see common/oxn_nemo_gdp_check.h */
};

/* Capability bits reported in OXN_OP_INFO rsp.v[4] and OXN_OP_START rsp.v[6]. */
#define OXN_CAP_MOE_FFN              (1u << 0) /* OXN_OP_MOE_FFN */
#define OXN_CAP_MOE_PER_EXPERT_WSLOT (1u << 1) /* OXN_MOE_F_PER_EXPERT_WSLOT */
#define OXN_CAP_HC_CHAIN             (1u << 2) /* OXN_OP_HC_CHAIN */
#define OXN_CAP_MOE_Q6K_8X8          (1u << 3) /* OXN_MOE_Q6K_8X8 */
#define OXN_CAP_HC_PRE_GATED         (1u << 4) /* OXN_HC_F_PRE_GATED */
#define OXN_CAP_HC_SWIGLU            (1u << 5) /* OXN_HC_F_SWIGLU */
#define OXN_CAP_GEMM_NATIVE_QUANT    (1u << 6) /* OXN_GF_Q4K/Q5K/Q6K/LUT4_* + cb-outer loop */
#define OXN_CAP_BATCH                (1u << 7) /* OXN_OP_BATCH multi-op command list */
#define OXN_CAP_GEMM_W8A8            (1u << 8) /* OXN_OP_GEMM_W8A8 45 TOPS INT8 HMX */
#define OXN_CAP_HC_OUT_ACT           (1u << 9) /* OXN_HC_F_OUT_ACT + abuf[2] inter-slice overlap */
#define OXN_CAP_GEMM_SWIGLU          (1u << 10) /* OXN_GF_SWIGLU fused gate+up HVX SwiGLU epilogue */
#define OXN_CAP_MOE_GATHER_ROWS      (1u << 11) /* OXN_MOE_F_GATHER_ROWS DSP-side row gather */
#define OXN_CAP_ATTN                 (1u << 12) /* OXN_OP_ATTN HMX FlashAttention-2 */
#define OXN_CAP_ATTN_V2              (1u << 13) /* Wave 10B: ATTN_F_KV_Q8 + head_dim=256 + Bk=256 */
#define OXN_CAP_W8A8_SWIGLU          (1u << 14) /* Wave 11B: OXN_W8A8_F_SWIGLU fused gate+up HVX SwiGLU */
#define OXN_CAP_W4A8_MOE             (1u << 15) /* Wave 12: OXN_MOE_W_W4A8 coarse-scale W4A8 INT8 HMX MoE */
#define OXN_CAP_FULL_PASS            (1u << 16)
#define OXN_CAP_VTCM_FFN             (1u << 17)
#define OXN_CAP_STREAM               (1u << 18)
#define OXN_CAP_GEMM_W4A8           (1u << 19)
#define OXN_CAP_W8A8_RELU2           (1u << 20)
#define OXN_CAP_W8A8_XU8             (1u << 21)
#define OXN_CAP_DSA                  (1u << 22) /* OXN_OP_DSA VTCM-resident FP16 HMX DeepSeek Sparse Attention */
#define OXN_CAP_VTCM_DRAFT           (1u << 23) /* OXN_OP_VTCM_DRAFT 100%-VTCM INT8 micro-drafter */
#define OXN_CAP_MULTI_FFN            (1u << 24)
#define OXN_CAP_DSA_STREAM           (1u << 25) /* Tiled streaming OXN_OP_DSA for nkv > 4096 (up to 65535) */
#define OXN_CAP_NEMO_MXFP4_MOE       (1u << 26) /* OXN_OP_NEMO_MXFP4_MOE exact E2M1->FP16 HMX ReLU^2 MoE */
#define OXN_CAP_NEMO_GDP             (1u << 27) /* OXN_OP_NEMO_GDP in-VTCM HVX Gated Delta Product recurrence */
#define OXN_CAP_VTCM_DRAFT_INT4      (1u << 28) /* bit 24 is MULTI_FFN */
#define OXN_CAP_CERT_INT             (1u << 29)
#define OXN_CAP_FITQ2_GEMM           (1u << 30)
#define OXN_CAP_FITQ2_MOE            (1u << 31)
#define OXN_CAPS_ALL                 0xffffffffu

/* FITQ2_MOE: x,w,y distinct slots, experts (1..32), K (<=2048), I (<=512),
 * a[6] = 4-byte aligned w byte offset (<64 MiB); a[7] = flags: bit 0 profile,
 * bit 1 FP16 output, bit 2 resident transpose, bit 3 approximate A8 (skip half-step replay). Other arguments zero.
 * K,I multiples of 128. x starts with 32 pairs of u32:
 * real M (1..2048), gate/up/down code bytes low first, high byte zero.
 * Then per expert ceil(M/64) M64 FITQ2 panels (activation, sums, alpha;
 * padded rows zero). w concatenates per expert gate, up, down (each
 * compressed bytes then unit, row scales, output sign bits), then I input
 * sign bits for down. y concatenates unpadded M*K FP32 expert outputs.
 * FP16 mode packs halves contiguously in the same FP32-sized mapping.
 * Transpose changes only codes 3, 5 and 7, in groups of 128 columns x 16 K:
 * 4 tiles of 32 lanes. First vector packs each tile's high coarse byte per
 * lane, followed by 4 low word vectors (5) or 2 paired low halfword vectors
 * (3 and 7) and 4 additional fine vectors (7 only). Original per-16-column ring order is unchanged.
 * v[0:2] DSP us/cycles, v[2:4] exposed weight wait/HMX cycles, v[4:7] as
 * GEMM, v[7] A8 refinements, v[8:11] worker-zero gate/up/down decode cycles,
 * v[11] mid cycles. Profile replaces v[4:7] with worker-zero combine, output
 * DMA and slowest-worker refinement cycles. Intervals overlap. Each mapping
 * payload <=64 MiB. */

/* FITQ2: a[0..5] = x,w,y slots (distinct, offset zero), M,K,N.
 * a[6] = twice bits per weight (3,4,5,6,7,8,12,16); a[7] = mode:
 * 0 exact i32 twice-centred dot, 1 scaled FP32 + signed H128,
 * 2 exact plus isolated decode timing, 3 scaled QFloat + signed H128.
 * T1p5 (model ID 7, DSP 3) raw dots use offset 128. Scaled modes
 * correct to centre 126.35546875 in units of 1/256. a[8..13] reserved zero.
 * x: [K/128,M/64,4] activation.ub croutons, then [K/128,M] i32
 * sums, then (scaled only) same shape f32 alpha, f32 unit, N f32
 * row scales, N sign bits (LSB first). w: input-major packed tiles
 * or plain8 unsigned [N,K]. y: row-major [M,N]. d and c fixed by code.
 * v: elapsed us, panel pcycles, decode probe pcycles, probe stripes,
 * total GEMM stripes, workers, VTCM bytes. */

/* OXN_OP_BATCH arguments */
enum {
    OXN_BATCH_CMD_SLOT = 0,
    OXN_BATCH_CMD_OFF,
    OXN_BATCH_COUNT,
    OXN_BATCH_FLAGS,
    OXN_BATCH_NARGS
};
#define OXN_BATCH_MAX     64u
#define OXN_FULL_PASS_MAX 256u
#define OXN_BATCH_F_FULL_PASS 1u
#define OXN_BATCH_F_VTCM_FFN 2u
#define OXN_BATCH_F_MULTI_FFN 4u /* 2..32 consecutive private FFN pairs */
#define OXN_BATCH_F_KNOWN (OXN_BATCH_F_MULTI_FFN | OXN_BATCH_F_FULL_PASS | OXN_BATCH_F_VTCM_FFN)
/* Resource modes. HOLD: acquire_cached once at START, kept for the whole session (one session
 * owns the NPU). PEROP: every GEMM/DMATEST does acquire_cached -> work -> release_cached, so
 * several sessions (PDs) can take turns on the one HMX unit; VTCM content does not survive
 * between ops (none of our ops needs it to). START a[2] selects the initial mode. */
enum oxn_res_mode { OXN_RES_HOLD = 0, OXN_RES_PEROP = 1 };

/* power modes for OXN_OP_START a[0] */
enum oxn_power { OXN_PWR_NONE = 0, OXN_PWR_HIGH = 1, OXN_PWR_BURST = 2 };

/* GEMM: Y[T,O] = X[T,K] * W[O,K]^T, fp16 in, fp16 out, all three in HMX tile layout
 * (see oxn_tiles.h). T, K, O multiples of 32. */
enum {
    OXN_GEMM_X_SLOT = 0, OXN_GEMM_X_OFF, OXN_GEMM_W_SLOT, OXN_GEMM_W_OFF, OXN_GEMM_Y_SLOT, OXN_GEMM_Y_OFF,
    OXN_GEMM_T, OXN_GEMM_K, OXN_GEMM_O, OXN_GEMM_VTCM_CAP, /* 0 = use all acquired VTCM */
    OXN_GEMM_FLAGS,      /* OXN_GF_* bits, 0 = the iter-1 kernel behaviour */
    OXN_GEMM_R,          /* row tiles per block, 0 = auto (largest that fits, then balanced) */
    OXN_GEMM_C,          /* column tiles per block, 0 = auto (4) */
    OXN_GEMM_NARGS
};
/* GEMM flags (a[OXN_GEMM_FLAGS]) */
#define OXN_GF_YCOL      0x01u  /* Y tiles column-major: tile (rt, ot) at index ot*(T/32) + rt. The write-back
                                   of a block is then C contiguous 1-D DMA transfers (no stride limit, async). */
#define OXN_GF_NO_WFETCH 0x02u  /* PROBE: fetch only the first weight block and reuse it (outputs are wrong) */
#define OXN_GF_NO_YWRITE 0x04u  /* PROBE: no output write-back (Y is not written) */
#define OXN_GF_NO_HMX    0x08u  /* PROBE: skip the HMX compute (DMA streaming only; Y gets stale VTCM data) */
#define OXN_GF_W8           0x10u  /* weights are W8 records (common/oxn_w8.h), expanded to fp16 on the DSP */
#define OXN_GF_Q4K          0x20u  /* native block_q4_Kx8  (1152 B / 8 rows x 256 K), requires K % 256 == 0 */
#define OXN_GF_Q5K          0x40u  /* native block_q5_Kx8  (1408 B / 8 rows x 256 K), requires K % 256 == 0 */
#define OXN_GF_Q6K          0x80u  /* native block_q6_Kx8  (1680 B / 8 rows x 256 K), requires K % 256 == 0 */
#define OXN_GF_LUT4_IQ4_XS  0x100u /* native block_lut4_r4 IQ4_XS  (560 B / 4 rows x 256 K), K % 256 == 0 */
#define OXN_GF_LUT4_IQ3_S   0x200u /* native block_lut4_r4 IQ3_S   (560 B / 4 rows x 256 K), K % 256 == 0 */
#define OXN_GF_LUT4_IQ3_XXS 0x400u /* native block_lut4_r4 IQ3_XXS (560 B / 4 rows x 256 K), K % 256 == 0 */
#define OXN_GF_SWIGLU       0x800u /* W9-3: fused gate+up HVX SwiGLU epilogue (interleaved [g_j,u_j] -> half-width Y[T,O/2]) */
#define OXN_GF_NATIVE_MASK  (OXN_GF_Q4K | OXN_GF_Q5K | OXN_GF_Q6K | OXN_GF_LUT4_IQ4_XS | OXN_GF_LUT4_IQ3_S | OXN_GF_LUT4_IQ3_XXS)
#define OXN_GF_WFMT_MASK    (OXN_GF_W8 | OXN_GF_NATIVE_MASK)
#define OXN_GF_KNOWN        (0x1fu | OXN_GF_NATIVE_MASK | OXN_GF_SWIGLU)
#define OXN_GF_PROBES       (OXN_GF_NO_WFETCH | OXN_GF_NO_YWRITE | OXN_GF_NO_HMX)
enum {
    OXN_GV_PCYCLES = 0,  /* total UPCYCLE delta inside the DSP op (lo/hi in v[0], v[1]) */
    OXN_GV_PCYCLES_HI,
    OXN_GV_WAIT_PCYCLES, /* cycles spent waiting for DMA (lo) */
    OXN_GV_WAIT_PCYCLES_HI,
    OXN_GV_QTIMER_US,    /* HAP qtimer microseconds for the op */
    OXN_GV_STEPS,        /* number of (row block, col block) steps */
    OXN_GV_ROWBLK_TILES, /* R chosen */
    OXN_GV_COLBLK_TILES, /* C chosen */
};

#define OXN_MAX_SLOTS 32
#define OXN_DATA_SLOTS (OXN_MAX_SLOTS - 1)
#define OXN_CAP2_POWER_PROFILE 1u
#define OXN_CAP2_RING_DOORBELL 2u
#define OXN_CAP2_CAP_INFO 4u
#define OXN_CAP2_MOE_YCOL 8u
#define OXN_CAP2_RMS_QUANT 16u
#define OXN_CAP2_MOE_FULL_LAYER 32u
#define OXN_CAP2_ALL (OXN_CAP2_POWER_PROFILE | OXN_CAP2_RING_DOORBELL | OXN_CAP2_CAP_INFO | \
                      OXN_CAP2_MOE_YCOL | OXN_CAP2_RMS_QUANT | OXN_CAP2_MOE_FULL_LAYER)
#define OXN_POWER_PREFILL_BURST 1u
#define OXN_POWER_DECODE_QUIET 0u
struct oxn_cap_info {
    uint32_t abi_version, struct_bytes, cap_words[4];
    uint32_t vtcm_bytes, hvx_units, hmx_present, max_slots;
    uint32_t reserved_cmd_slots, dma_stride_limit, va_window_mib, reserved[3];
};

/* One synchronous ECHO queue per session. SQ entries become CQ entries
 * in place. Neither side accesses the other's cache lines during a turn. */
#define OXN_QUEUE_DEPTH 256u
struct oxn_entry {
    uint32_t epoch, seq, op, value, result, done, reserved[10];
};
struct oxn_queue {
    uint32_t producer, pad0[31], consumer, pad1[31];
    struct oxn_entry entries[OXN_QUEUE_DEPTH];
};

#define OXN_NARGS     14
#define OXN_NVALS     12
#define OXN_V_DETAIL  (OXN_NVALS - 1)  /* on any oxn error: the raw SDK rc or the failing value */

/* oxn status codes (NPU-1b). Every pre-op validation failure and every resource failure
 * has its own code, so a device log is self-explaining without a debugger. They are
 * returned both as rsp.status and as the invoke rc; rsp.v[OXN_V_DETAIL] carries the
 * detail. Band 0x4f580000 ('OX'): positive, disjoint from AEE (0x80000400+) and from
 * Linux errnos. AEE codes can still appear for framework-level failures (FastRPC itself).
 * Keep oxn_strerror() in oxn_check.h in sync. */
#define OXN_E_BASE        0x4f580000
enum oxn_err {
    OXN_OK                = 0,
    /* protocol */
    OXN_E_PROTO_ARGS      = OXN_E_BASE + 0x01, /* remote_arg count/size mismatch (ABI)      detail: nLen of arg 0 */
    OXN_E_PROTO_VER       = OXN_E_BASE + 0x02, /* cmd.ver != OXN_PROTO_VER                  detail: cmd.ver */
    OXN_E_BAD_OP          = OXN_E_BASE + 0x03, /* unknown op                                detail: op */
    /* session / resources (START) */
    OXN_E_ALREADY_STARTED = OXN_E_BASE + 0x10, /* START twice */
    OXN_E_NOT_STARTED     = OXN_E_BASE + 0x11, /* MMAP/GEMM before START */
    OXN_E_RES_ACQUIRE     = OXN_E_BASE + 0x12, /* HAP_compute_res_acquire returned 0        detail: requested VTCM bytes */
    OXN_E_VTCM_PTR        = OXN_E_BASE + 0x13, /* no VTCM pointer from the attr             detail: SDK rc */
    OXN_E_RES_CACHED      = OXN_E_BASE + 0x14, /* HAP_compute_res_acquire_cached failed     detail: SDK rc */
    OXN_E_HMX_PROBE       = OXN_E_BASE + 0x15, /* HMX lock probe at START failed            detail: SDK rc */
    OXN_E_DMA_ALLOC       = OXN_E_BASE + 0x16, /* DMA ring allocation failed */
    OXN_E_POWER           = OXN_E_BASE + 0x17, /* HAP_power_set failed                      detail: SDK rc */
    OXN_E_RES_NOT_HELD    = OXN_E_BASE + 0x18, /* GEMM while VTCM/HMX not held (internal state) */
    OXN_E_RES_PEROP       = OXN_E_BASE + 0x19, /* per-op acquire_cached failed (another session holds HMX?)  detail: SDK rc */
    OXN_E_MODE_ARGS       = OXN_E_BASE + 0x1a, /* bad power or resource mode                 detail: the value */
    /* mapping */
    OXN_E_MMAP_ARGS       = OXN_E_BASE + 0x20, /* bad slot / slot in use / size 0 or >1 GiB detail: slot */
    OXN_E_MMAP_FAIL       = OXN_E_BASE + 0x21, /* HAP_mmap failed                           detail: fd */
    OXN_E_MUNMAP_ARGS     = OXN_E_BASE + 0x22, /* slot not mapped                           detail: slot */
    OXN_E_MUNMAP_FAIL     = OXN_E_BASE + 0x23, /* unmap API failed; slot remains owned      detail: raw rc */
    /* GEMM pre-op validation (oxn_gemm_check, run on host and on DSP) */
    OXN_E_GEMM_DIMS       = OXN_E_BASE + 0x30, /* T/K/O zero, not %32 or >65536             detail: first bad dim */
    OXN_E_GEMM_SLOT_X     = OXN_E_BASE + 0x31, /* X slot out of range or not mapped         detail: slot */
    OXN_E_GEMM_SLOT_W     = OXN_E_BASE + 0x32,
    OXN_E_GEMM_SLOT_Y     = OXN_E_BASE + 0x33,
    OXN_E_GEMM_BOUNDS_X   = OXN_E_BASE + 0x34, /* off + bytes beyond the slot               detail: bytes needed past the end (KiB, sat.) */
    OXN_E_GEMM_BOUNDS_W   = OXN_E_BASE + 0x35,
    OXN_E_GEMM_BOUNDS_Y   = OXN_E_BASE + 0x36,
    OXN_E_GEMM_ALIGN      = OXN_E_BASE + 0x37, /* an operand offset not 128-byte aligned    detail: offset */
    OXN_E_GEMM_OVERLAP    = OXN_E_BASE + 0x38, /* Y overlaps X or W                         detail: 0 = X, 1 = W */
    OXN_E_GEMM_VTCM_CAP   = OXN_E_BASE + 0x39, /* VTCM (cap) below the R=C=1 minimum        detail: minimum bytes */
    OXN_E_GEMM_FLAGS      = OXN_E_BASE + 0x3a, /* unknown flag bit, or R/C override > 255      detail: the bad value */
    /* GEMM execution */
    OXN_E_HMX_LOCK        = OXN_E_BASE + 0x40, /* HAP_compute_res_hmx_lock failed in GEMM   detail: SDK rc */
    OXN_E_GEMM_KERNEL     = OXN_E_BASE + 0x41, /* oxn_gemm_hmx returned an error            detail: OXN_GEMM_E* (negative) */
    /* DMATEST */
    OXN_E_DMATEST_ARGS    = OXN_E_BASE + 0x50, /* bad slot/bounds/size/alignment/overlap    detail: index of the first bad a[] */
    OXN_E_DMATEST_FAIL    = OXN_E_BASE + 0x51, /* oxn_dmatest returned an error             detail: its rc (negative) */
    OXN_E_K1_ARGS         = OXN_E_BASE + 0x60, /* synthetic matvec request rejected */
    OXN_E_K1_KERNEL       = OXN_E_BASE + 0x61, /* synthetic matvec worker failed */
    OXN_E_BATCH_ARGS      = OXN_E_BASE + 0x70, /* bad batch slot/bounds/count/flags/sub-op */
    OXN_E_ATTN_ARGS       = OXN_E_BASE + 0x80, /* bad FlashAttention-2 dims/slots/bounds/align/flags */
    OXN_E_ATTN_KERNEL     = OXN_E_BASE + 0x81, /* FlashAttention-2 DSP kernel returned an error */
    OXN_E_DSA_ARGS        = OXN_E_BASE + 0x82, /* bad DSA dims/slots/bounds/align/overlap/flags */
    OXN_E_DSA_KERNEL      = OXN_E_BASE + 0x83, /* DSA DSP kernel returned an error */
    OXN_E_VDRAFT_ARGS     = OXN_E_BASE + 0x84, /* bad VTCM micro-drafter sub-op/slot/bounds/align/args */
    OXN_E_VDRAFT_KERNEL   = OXN_E_BASE + 0x85, /* micro-drafter not loaded, CRC/magic mismatch, PEROP, or kernel error */
    OXN_E_NEMO_MOE_ARGS   = OXN_E_BASE + 0x86, /* bad Nemo MXFP4 MoE dims/slots/bounds/align/flags/desc/routes */
    OXN_E_NEMO_MOE_KERNEL = OXN_E_BASE + 0x87, /* Nemo MXFP4 MoE DSP kernel returned an error */
    OXN_E_NEMO_GDP_ARGS   = OXN_E_BASE + 0x88, /* bad Nemo GDP dims/slots/bounds/align/overlap/flags/vtcm */
    OXN_E_NEMO_GDP_KERNEL = OXN_E_BASE + 0x89, /* Nemo GDP DSP kernel returned an error */
};

/* OXN_OP_ATTN (op 19) FlashAttention-2 tensor layouts & arguments:
 *   GQA = Hq / Hkv, D in {128, 256}. All DDR offsets 128-byte aligned.
 *   - Q    (q_slot, q_off):     [Hkv, Nq, GQA, D] row-major fp16 (contiguous per KV-head & token block).
 *                               Element (hkv, t, g, d) -> ((hkv*Nq + t)*GQA + g)*D + d.
 *   - Gate (q_slot, gate_off):  [Hkv, Nq, GQA, D] row-major fp16 when ATTN_F_GATED is set (else 0xFFFFFFFF).
 *                               Fused epilogue: O[t, h, d] *= sigmoid(gate[hkv, t, g, d]).
 *   - K, V (kv_slot, k_off/v_off):
 *                               When ATTN_F_KV_Q8 == 0: [Hkv, kv_stride_tok, D] row-major fp16; consecutive
 *                               KV heads are kv_head_stride_elems fp16 elements apart (>= Nkv*D, multiple of 64).
 *                               When ATTN_F_KV_Q8 != 0: [Hkv, Nkv] rows of ggml block_q8_0 ((D/32)*34 bytes/row:
 *                               136 B for D=128, 272 B for D=256); OXN_ATTN_KV_STRIDE is the head stride in
 *                               BYTES (>= Nkv * row_bytes, multiple of 128).
 *   - O    (o_slot, o_off):     When ATTN_F_OUT_HMX_TILES == 0: row-major fp16 [Nq, Hq, D].
 *                               When ATTN_F_OUT_HMX_TILES != 0: HMX fp16 activation tiles
 *                               [align_up(Nq, 32)/32][Hq*(D/32)] (zero-padded rows [Nq, T_pad)),
 *                               ready for zero-copy OXN_OP_BATCH chaining into out_proj GEMM/W8A8.
 */
enum {
    OXN_ATTN_Q_SLOT = 0,
    OXN_ATTN_Q_OFF,
    OXN_ATTN_KV_SLOT,
    OXN_ATTN_K_OFF,
    OXN_ATTN_V_OFF,
    OXN_ATTN_O_SLOT,
    OXN_ATTN_O_OFF,
    OXN_ATTN_GATE_OFF,
    OXN_ATTN_NQ_NKV,      /* (Nq & 0xffff) | ((Nkv & 0xffff) << 16) */
    OXN_ATTN_HEADS_POS0,  /* (Hq & 0xff) | ((Hkv & 0xff) << 8) | ((q_pos0 & 0xffff) << 16) */
    OXN_ATTN_KV_STRIDE,   /* fp16: kv_head_stride_elems; ATTN_F_KV_Q8: kv_head_stride_bytes */
    OXN_ATTN_SCALE_BITS,  /* f32 bits of attention scale (1.0f / sqrtf(D)) */
    OXN_ATTN_FLAGS,       /* OXN_ATTN_F_* */
    OXN_ATTN_HEAD_DIM,    /* D in {128, 256} */
    OXN_ATTN_NARGS
};
#define OXN_ATTN_F_CAUSAL        0x01u
#define OXN_ATTN_F_GATED         0x02u
#define OXN_ATTN_F_KV_Q8         0x04u /* Q8_0 K/V rows (34 B per 32 elms); KV_STRIDE in bytes (%128 == 0) */
#define OXN_ATTN_F_OUT_HMX_TILES 0x08u
#define OXN_ATTN_F_FAST_EXP      0x10u
#define OXN_ATTN_F_KNOWN         (OXN_ATTN_F_CAUSAL | OXN_ATTN_F_GATED | OXN_ATTN_F_KV_Q8 | OXN_ATTN_F_OUT_HMX_TILES | OXN_ATTN_F_FAST_EXP)
#define OXN_ATTN_GATE_NONE       0xffffffffu

/* OXN_OP_DSA (op 25) FP16 HMX DeepSeek Sparse Attention:
 *   Fixed geometry: Hq=16, Hkv=1, D=256, ih=4, d_idx=128, top_k=2048,
 *   nkv <= 4096 (resident), or nkv <= 65535 (tiled streaming with OXN_CAP_DSA_STREAM),
 *   scale = 1/sqrt(256) = 1/16, indexer scale = 1/sqrt(512). All DDR offsets 128B-aligned.
 *   - Q     (q_slot,   q_off):    [nq, 16, 256] row-major fp16
 *   - K     (kv_slot,  k_off):    [nkv, 256]    row-major fp16
 *   - V     (kv_slot,  v_off):    [nkv, 256]    row-major fp16
 *   - idx_K (kv_slot,  idxk_off): [nkv, 128]    row-major fp16
 *   - idx_Q (idx_slot, idxq_off): [nq, 4, 128]  row-major fp16
 *   - proj  (idx_slot, proj_off): [nq, 4]       row-major f32 (padded to 128 B for UDMA)
 *   - O     (o_slot,   o_off):    [nq, 16, 256] row-major fp16
 */
enum {
    OXN_DSA_Q_SLOT = 0,
    OXN_DSA_Q_OFF,
    OXN_DSA_KV_SLOT,
    OXN_DSA_K_OFF,
    OXN_DSA_V_OFF,
    OXN_DSA_IDXK_OFF,
    OXN_DSA_IDX_SLOT,
    OXN_DSA_IDXQ_OFF,
    OXN_DSA_PROJ_OFF,
    OXN_DSA_O_SLOT,
    OXN_DSA_O_OFF,
    OXN_DSA_NQ_NKV,      /* (nq & 0xffff) | ((nkv & 0xffff) << 16) */
    OXN_DSA_POS0_TOPK,   /* (q_pos0 & 0xffff) | ((top_k & 0xffff) << 16) */
    OXN_DSA_FLAGS,       /* OXN_DSA_F_* */
    OXN_DSA_NARGS
};
#define OXN_DSA_F_CAUSAL 0x01u
#define OXN_DSA_F_KNOWN  (OXN_DSA_F_CAUSAL)

/* OXN_OP_VTCM_DRAFT (op 26) 100%-VTCM-resident INT8 micro-drafter (OXVD01 payload):
 *   Sub-actions selected by a[OXN_VDRAFT_SUB]:
 *     LOAD      : UDMA 6,893,568 B OXVD01 payload (6,885,888 B weights+scales + 7,680 B norms)
 *                 into OXN_RES_HOLD VTCM, build W=512 RoPE table, zero sliding KV (kv_pos = 0),
 *                 compute/verify FNV-1a-32 CRC. Returns v[0]=crc, v[1]=payload_bytes,
 *                 v[2]=vtcm_min_bytes, v[8]=kv_pos(0), v[9]=qtimer_us, v[10]=pcycles_lo, v[11]=magic.
 *     RESET_KV  : O(1) kv_pos = 0 without reloading weights.
 *     REWIND_KV : restore evictions back to NEW_POS. Forward or expired history returns VDRAFT_ARGS.
 *     STEP      : 1..=4 sequential autoregressive draft steps in one hvx_pool_submit
 *                 (0 DDR weight bytes; reads 6,144 B target_h_fp16[3072] from SLOT+OFF).
 *                 Returns v[0..3]=draft shortlist token indices, v[4..7]=top logit f32 bits,
 *                 v[8]=updated kv_pos, v[9]=qtimer_us, v[10]=expected_crc, v[11]=magic.
 *     CRC       : recompute full FNV-1a-32 over 6,893,568 B payload in VTCM and verify
 *                 against saved expected_crc + magic + tail sentinel.
 */
enum oxn_vdraft_sub {
    OXN_VDRAFT_LOAD      = 1,
    OXN_VDRAFT_RESET_KV  = 2,
    OXN_VDRAFT_REWIND_KV = 3,
    OXN_VDRAFT_STEP      = 4,
    OXN_VDRAFT_CRC       = 5,
};

enum {
    OXN_VDRAFT_SUB          = 0,
    OXN_VDRAFT_SLOT         = 1,
    OXN_VDRAFT_OFF          = 2,
    OXN_VDRAFT_BYTES        = 3,
    OXN_VDRAFT_STEPS        = 4,
    OXN_VDRAFT_SEED_TOK     = 5,
    OXN_VDRAFT_NEW_POS      = 6,
    OXN_VDRAFT_FLAGS        = 7,
    OXN_VDRAFT_EXPECTED_CRC = 8,
    OXN_VDRAFT_NARGS        = 9,
};
#define OXN_VDRAFT_F_INT4 0x02u /* ABI 2 LOAD and STEP. Controls use the resident ABI. */
#define OXN_VDRAFT_F_CHECK_CRC 0x01u /* LOAD: fail unless computed FNV-1a-32 == EXPECTED_CRC */

/* OXN_OP_NEMO_GDP (op 28) in-VTCM HVX FP32/qf32 NemoChonk-Nano-95B Gated Delta Product (GDP):
 *   Exact per-head recurrence across T tokens (T = 1..=4096), keeping full [H, DK, DV] FP32
 *   state resident in VTCM across all T tokens with zero DRAM round-trips per step.
 *   All DDR offsets 128-byte aligned.
 *   - mixed     (MIXED_SLOT,     MIXED_OFF):     [T, H*(4*DK + 3*DV)] f32 in graph.rs scan() order:
 *                                                per token: [q(H*DK), k0(H*DK), k1(H*DK), k2(H*DK),
 *                                                            v0(H*DV), v1(H*DV), v2(H*DV)].
 *   - alpha     (AB_SLOT,        ALPHA_OFF):     [T, H] f32 post-softplus/exp decay (bounds aligned up to 128 B).
 *   - beta      (AB_SLOT,        BETA_OFF):      [T, 3*H] f32 post-sigmoid gates (bounds aligned up to 128 B).
 *   - state_in  (STATE_IN_SLOT,  STATE_IN_OFF):  [H, DK, DV] row-major f32.
 *   - state_out (STATE_OUT_SLOT, STATE_OUT_OFF): [H, DK, DV] row-major f32 (may equal state_in for in-place).
 *   - out       (OUT_SLOT,       OUT_OFF):       [H, T, DV] f32 (default) or [T, H, DV] f32 (F_OUT_THD).
 *   Note: DK % 32 == 0 (32..=256), DV % 32 == 0 (32..=128), H in 1..=64, state <= 2 MiB.
 */
enum {
    OXN_GDP_MIXED_SLOT = 0,
    OXN_GDP_MIXED_OFF,
    OXN_GDP_AB_SLOT,
    OXN_GDP_ALPHA_OFF,
    OXN_GDP_BETA_OFF,
    OXN_GDP_STATE_IN_SLOT,
    OXN_GDP_STATE_IN_OFF,
    OXN_GDP_STATE_OUT_SLOT,
    OXN_GDP_STATE_OUT_OFF,
    OXN_GDP_OUT_SLOT,
    OXN_GDP_OUT_OFF,
    OXN_GDP_T_H,           /* (T & 0xffff) | ((H & 0xffff) << 16) */
    OXN_GDP_DK_DV,         /* (DK & 0xffff) | ((DV & 0xffff) << 16) */
    OXN_GDP_FLAGS,         /* OXN_NEMO_GDP_F_* */
    OXN_GDP_NARGS
};
#define OXN_NEMO_GDP_F_OUT_THD  0x01u /* output layout [T, H, DV] instead of [H, T, DV] */
#define OXN_NEMO_GDP_F_PRE_NORM 0x02u /* keys q, k0, k1, k2 are already L2-normalized */
#define OXN_NEMO_GDP_F_KNOWN    (OXN_NEMO_GDP_F_OUT_THD | OXN_NEMO_GDP_F_PRE_NORM)
#define OXN_NEMO_GDP_MAX_T      4096u
#define OXN_NEMO_GDP_MAX_H      64u
#define OXN_NEMO_GDP_MAX_DK     256u
#define OXN_NEMO_GDP_MAX_DV     128u
#define OXN_NEMO_GDP_MAX_STATE_BYTES (2u * 1024u * 1024u)

struct oxn_cmd {
    uint32_t op;
    uint32_t ver;
    uint32_t a[OXN_NARGS];
};

/* Bits 24..31 store batch size minus one. Bit 23 selects HVX FP16. Bits 16..22 select equal 3x3,
 * halving 3x3, halving 1x1, or four folded 2x2 upsample phases. */
#define OXN_VAE_BAND_V1 0x56414504u
#define OXN_VAE_RESBLOCK_V1 0x56414505u
#define OXN_VAE_GRAPH_V1 0x56414506u
static inline int oxn_vae_layout(uint32_t width, uint32_t shape, uint32_t bytes[3]) {
    uint32_t k = shape & 65535u, half = (shape >> 23) & 1, kind = (shape >> 16) & 127, count = 1 + (shape >> 24);
    if (count > 32) return 0;
    if ((k != 128 && k != 256 && k != 512) || kind > 8 || (kind >= 4 && !half) || !width || width % 64 ||
        width > (kind >= 3 ? 131072u : 262144u) / k ||
        ((kind == 1 || kind == 2) && k == 128)) return 0;
    /* 6 interleaves folded phases. 7 emits row moments, 8 consumes a skip. */
    unsigned op = kind;
    if (kind == 6) kind = 3;
    uint32_t rows = width*k > 131072u || kind == 3 ? 4 : 8;
    uint32_t out = kind == 1 || kind == 2 ? k/2 : k;
    uint32_t phases = kind == 3 ? 4 : 1;
    uint32_t taps = kind == 3 ? 4 : kind == 2 ? 1 : 9;
    bytes[0] = count*((rows+2)*width*k + half*8*phases*out);
    if (kind >= 4)
        bytes[0] = count*((kind == 5 ? 36u : 20u)*width*k + 12*k + 128);
    if (op >= 7)
        bytes[0] = count*((op == 8 ? 36u : 20u)*width*k + 16*k + 128);
    bytes[1] = phases*(taps*k+24)*out;
    bytes[2] = count*phases*(3-half)*rows*width*out + (op >= 7 ? count*rows*8*k : 0);
    return 1;
}

#define OXN_VAE_VTCM_BYTES (8u << 20)
struct oxn_vae_vtcm {
    unsigned result, output, slot, params, extra;
    int pingpong, overlap;
};

/* Take sizes derived from an oxn_vae_layout-validated shape. */
static inline int oxn_vae_vtcm_layout(struct oxn_vae_vtcm *v, unsigned plane, unsigned weights,
                                     unsigned bias, unsigned readout, unsigned transfer,
                                     unsigned meta, int interleave, int fused) {
    v->result = 3 * plane + weights + ((bias + 2047u) & ~2047u);
    v->output = v->result + readout;
    v->slot = (transfer + 2047u) & ~2047u;
    v->params = v->output + v->slot;
    v->extra = v->params + ((meta + 2047u) & ~2047u);
    if (v->extra > OXN_VAE_VTCM_BYTES) return 0;
    /* Keep input prefetch when adding a second interleaved output slot. */
    v->pingpong = v->extra + v->slot + (interleave ? plane : 0) <= OXN_VAE_VTCM_BYTES;
    if (v->pingpong) {
        v->params += v->slot;
        v->extra += v->slot;
    }
    v->overlap = !fused && v->extra + plane <= OXN_VAE_VTCM_BYTES;
    return 1;
}

struct oxn_rsp {
    int32_t  status;   /* 0 ok, else an OXN_E_* code (or an AEE code from the framework) */
    uint32_t op;
    uint32_t v[OXN_NVALS];
    uint32_t magic;
    uint32_t pad;
};

/* Publish each payload before its sequence, on separate 64-byte lines. */
#define OXN_RING_BYTES 16384
struct oxn_mail {
    struct oxn_cmd cmd;
    volatile uint32_t req;
    uint32_t reserved[15];
    struct oxn_rsp rsp;
    volatile uint32_t ack;
    uint32_t padding[15];
};

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct oxn_mail) * 64 == OXN_RING_BYTES, "ring layout");
_Static_assert(sizeof(struct oxn_cmd) == 64, "oxn_cmd layout");
_Static_assert(sizeof(struct oxn_rsp) == 64, "oxn_rsp layout");
#endif

#endif
