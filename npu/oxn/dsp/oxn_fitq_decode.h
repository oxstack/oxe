/* SPDX-License-Identifier: MIT */
#pragma once
#include <stdint.h>
#include <stdatomic.h>
/* All fields start on vector boundaries; each bank begins at 2 KiB. */
struct fitq_bank {
    uint8_t compressed[32768];
    int8_t weights[32768];
    int32_t bias[8][6][32];
} __attribute__((aligned(2048)));
struct fitq_meta {
    int32_t sums[2048];
    float alpha[2048];
};
struct fitq_job {
    const int32_t *sums;
    const float *alpha;
    uint32_t decode, combine, decode_cycles, combine_cycles;
    /* 0: standalone GEMM, 1: gate/up (defer H128 to mid), 2: down. */
    uint32_t fused, packed;
    atomic_uint completed[2];
    struct fitq_bank *bank;
    uint32_t code, rows, cols, mode, first, last, repeats;
    int32_t centre_delta2;
    uint32_t *indices, *gather;
    uint8_t *out;
    int32_t *acc, *totals;
    uint16_t *half;
    float *scale;
    uint8_t *sign;
    float unit;
};
void oxn_hvx_w8a8_fitq_decode(void *, uint32_t, uint32_t);
void oxn_hvx_w8a8_fitq_combine(void *, uint32_t, uint32_t);
void oxn_hvx_w8a8_fitq_worker(void *, uint32_t, uint32_t);

struct bf16_job {
    const uint32_t *x;
    uint16_t *w, *act;
    uint32_t *out, *linear;
    unsigned rows, k, mode, panels;
};
void oxn_hvx_w8a8_bf16(void *, uint32_t, uint32_t);
void oxn_hvx_w8a8_bf16_act(void *, uint32_t, uint32_t);
void oxn_hvx_w8a8_bf16_panel(void *, uint32_t, uint32_t);
