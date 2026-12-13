// pf_expert_lut4: Lossless 4-bit signed-LUT transcoder (4-row pre-interleaved SMMLA layout
// `block_lut4_r4`) + ARMv8.6 i8mm/NEON multi-lane GEMV/GEMM kernels for IQ4_XS (kind=0),
// IQ3_S (kind=1), and IQ3_XXS (kind=2).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Losslessly transcode `nrows` (multiple of 4) raw GGUF rows (`ne00` cols, multiple of 256)
// into 4-row pre-interleaved `block_lut4_r4`. Returns 0 on success, -1 on invalid args.
int pf_lut4_transcode_rows(int kind, int64_t ne00, int64_t nrows, const void * src, void * dst);

// Scratch size in bytes required by `pf_expert_lut4_rows`.
size_t pf_expert_lut4_scratch(int64_t ne00, int64_t nrows);

// 8-token SMMLA tiles for transcoded `block_lut4_r4` expert matrices.
void pf_expert_lut4_rows(int kind, int64_t ne00, const void * vx, int64_t nrows,
                         const int8_t * xc, const float * xd, int64_t ngroups,
                         float * const * s, void * scratch);

// Multi-lane GEMV/GEMM for 4-row pre-interleaved `block_lut4_r4` (`nl` in 1..=16, `nrows % 4 == 0`).
void pf_expert_lut4_vl(int kind, int64_t ne00, const void * vx, int64_t nrows,
                       const void * const * vy, float * const * s, int nl);

// Paired gate+up multi-lane GEMV/GEMM sharing ONE L1D-resident `xp_buf` activation interleave
// (`nl` in 1..=16, `nrows % 4 == 0`). Bitwise identical to two `pf_expert_lut4_vl` calls.
void pf_expert_lut4_vl_gate_up(int kind, int64_t ne00,
                               const void * vx_gate, const void * vx_up,
                               int64_t nrows,
                               const void * const * vy,
                               float * const * s_gate, float * const * s_up,
                               int nl);

#ifdef __cplusplus
}
#endif
