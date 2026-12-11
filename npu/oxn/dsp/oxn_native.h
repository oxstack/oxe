/* SPDX-License-Identifier: MIT */
#ifndef OXN_NATIVE_H
#define OXN_NATIVE_H
#include "oxn_gemm.h"
int oxn_native_batch(uint8_t *vtcm,uint32_t cap,dma_queue*dq,const uint16_t*x,
 const uint8_t*w,uint16_t*y,uint32_t T,uint32_t K,uint32_t O,uint32_t E,uint32_t kind,
 struct oxn_gemm_stats*st);
#endif
