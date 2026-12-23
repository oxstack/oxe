/* SPDX-License-Identifier: MIT */
#pragma once

static inline void hvx_w8a8_unpack_3pass_4rows(HVX_Vector v0, HVX_Vector v1, HVX_Vector v2,
                                               HVX_Vector *i0, HVX_Vector *i1,
                                               HVX_Vector *i2, HVX_Vector *i3) {
    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
    const HVX_VectorPair d1  = Q6_W_vdeal_VVR(Q6_V_hi_W(p01), Q6_V_lo_W(p01), -2);
    const HVX_VectorPair d2  = Q6_W_vdeal_VVR(Q6_V_hi_W(d1),  Q6_V_lo_W(d1),  -2);
    /* d2 holds unsigned low halfwords in row order. Sign-extend only the
     * top byte, then interleave the two halves of each signed 24-bit dot.
     * No per-row word widening, shift or OR is needed. */
    const HVX_Vector v2d = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(v2));
    const HVX_VectorPair h2 = Q6_Wh_vunpack_Vb(v2d);
    const HVX_VectorPair rows01 = Q6_W_vshuff_VVR(Q6_V_lo_W(h2), Q6_V_lo_W(d2), -2);
    const HVX_VectorPair rows23 = Q6_W_vshuff_VVR(Q6_V_hi_W(h2), Q6_V_hi_W(d2), -2);
    *i0 = Q6_V_lo_W(rows01);
    *i1 = Q6_V_hi_W(rows01);
    *i2 = Q6_V_lo_W(rows23);
    *i3 = Q6_V_hi_W(rows23);
}
