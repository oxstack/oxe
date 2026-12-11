/* SPDX-License-Identifier: MIT
 * W8 -> fp16 HMX weight tile expansion on HVX (DSP only).
 * Adapted from dequantize_tiled_weight_to_fp16_task_q8_0 in ggml/src/ggml-hexagon/htp/
 * hmx-mm-kernels-tiled.h (llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors; see
 * dsp/ggml/LICENSE-ggml). Record format: common/oxn_w8.h.
 */
#ifndef OXN_W8_HVX_H
#define OXN_W8_HVX_H

#include <stddef.h>
#include <stdint.h>

#include "hvx-base.h"
#include "../common/oxn_w8.h"

/* src: ntiles W8 records (1152 B, 128-aligned). dst: ntiles fp16 tiles (2048 B, 128-aligned). */
static inline void oxn_w8_dequant_tiles(uint16_t * restrict dst, const uint8_t * restrict src, uint32_t ntiles) {
    for (uint32_t t = 0; t < ntiles; t++) {
        const uint8_t * tile_src = src + (size_t) t * OXN_W8_TILE_BYTES;
        uint16_t * dst_ptr = dst + (size_t) t * OXN_TILE_ELMS;

        /* scale j is duplicated into halfword lanes 2j and 2j+1 */
        HVX_Vector v_sc = hvx_vmem(tile_src + OXN_W8_SCALE_OFF);
        HVX_Vector v_scale = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -2));

        for (uint32_t g = 0; g < 8; g++) {
            HVX_Vector vq = hvx_vmem(tile_src + g * 128);
            HVX_VectorPair vp = Q6_Wh_vunpack_Vb(vq);
            HVX_Vector v_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(vp)), v_scale));
            HVX_Vector v_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(vp)), v_scale));
            hvx_vmem(dst_ptr + g * 128) = v_lo;
            hvx_vmem(dst_ptr + g * 128 + 64) = v_hi;
        }
    }
}

#endif /* OXN_W8_HVX_H */
