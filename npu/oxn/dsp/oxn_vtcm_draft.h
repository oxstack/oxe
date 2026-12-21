/* SPDX-License-Identifier: MIT
 * Phase 5F.2 Hexagon v73 100%-VTCM-resident INT8 micro-drafter (OXN_OP_VTCM_DRAFT = 26).
 *
 * Caller contract: OXN_RES_HOLD session with VTCM >= 7,942,656 B (7.575 MiB),
 * DMA queue initialized for calling thread, HVX worker pool initialized,
 * arguments validated by oxn_vdraft_check().
 *
 * All T0 entry points contain zero HVX instructions. All HVX runs inside the
 * noinline pool worker (vdraft_step_worker).
 */
#ifndef OXN_VTCM_DRAFT_H
#define OXN_VTCM_DRAFT_H

#include <stdint.h>
#include "dma-queue.h"
#include "oxn_hvx_pool.h"

int oxn_vdraft_load(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                    const uint8_t * payload_ddr, uint32_t payload_bytes,
                    uint32_t expected_crc, int check_crc,
                    uint32_t * out_crc, uint32_t * out_pcycles);

int oxn_vdraft_reset_kv(uint8_t * vtcm, uint32_t vtcm_bytes, uint32_t saved_crc,
                        uint32_t * out_kv_pos);

int oxn_vdraft_rewind_kv(uint8_t * vtcm, uint32_t vtcm_bytes, uint32_t saved_crc,
                         uint32_t new_pos, uint32_t * out_kv_pos);

int oxn_vdraft_crc(uint8_t * vtcm, uint32_t vtcm_bytes, uint32_t saved_crc,
                   uint32_t * out_live_crc, uint32_t * out_kv_pos, uint32_t * out_ok);

int oxn_vdraft_step(uint8_t * vtcm, uint32_t vtcm_bytes, dma_queue * dq,
                    struct oxn_hvx_pool * pool,
                    const uint16_t * target_h_ddr,
                    uint32_t steps, uint32_t seed_tok, uint32_t saved_crc,
                    uint32_t out_toks[4], float out_logits[4],
                    uint32_t * out_kv_pos, uint32_t * out_pcycles);

int oxn_vdraft_v2(uint8_t *p, dma_queue *dq, struct oxn_hvx_pool *pool, const uint8_t *src,
                  const uint32_t *a, uint32_t crc, uint32_t *v);

#endif /* OXN_VTCM_DRAFT_H */
