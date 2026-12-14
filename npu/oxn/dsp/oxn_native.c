/* SPDX-License-Identifier: MIT
 * Expert-batched native CPU-repack -> VTCM fp16 -> HMX. Timing prototype only.
 * Every projection/expert output is completed; no skipped compute or resident f16 copy.
 */
#include <stdint.h>
#include <string.h>
#include "oxn_native.h"
#include "oxn_native_hvx.h"
static uint64_t cycles(void){uint64_t c;asm volatile(" %0 = c15:14":"=r"(c));return c;}
static uint32_t au(uint32_t x){return(x+2047u)&~2047u;}
static uint64_t wait_to(dma_queue*dq,uint32_t*pop,uint32_t seq){
 uint64_t t=cycles();while(*pop<=seq){dma_queue_pop(dq);(*pop)++;}return cycles()-t;
}
/* The native timing prototype runs with the pool parked and T0 explicitly
 * holding HVX. Keep vector expansion out of the DMA/HMX driver. */
static __attribute__((noinline)) int native_dequant_worker(
    uint16_t *wb, const uint8_t *src, uint32_t count, uint32_t sk, uint32_t K, uint32_t kind) {
    const uint32_t nkt = K / 32;
    for (uint32_t c = 0; c < count; ++c) {
        for (uint32_t k = 0; k < nkt; ++k) {
            uint16_t *dst = wb + ((size_t)c * nkt + k) * 1024;
            int rc = kind == 3
                ? oxn_native_q3_tile_hvx(dst, src, (size_t)count * sk, K, count * 32, 1, 0, c * 32, k * 32)
                : oxn_native_q4_tile_hvx(dst, src, (size_t)count * sk, K, count * 32, 1, 0, c * 32, k * 32);
            if (rc) return rc;
        }
    }
    return 0;
}

int oxn_native_batch(uint8_t*vtcm,uint32_t cap,dma_queue*dq,const uint16_t*x,const uint8_t*w,
 uint16_t*y,uint32_t T,uint32_t K,uint32_t O,uint32_t E,uint32_t kind,struct oxn_gemm_stats*st){
 uint64_t begin=cycles();memset(st,0,sizeof(*st));
 if(!T||T%32||!K||K%512||!O||O%32||!E||(kind!=3&&kind!=4))return OXN_GEMM_EDIM;
 const uint32_t R=T/32,nkt=K/32,no=O/32,tk=nkt*2048,sk=4*(K/256)*oxn_native_block_bytes(kind);
 uint32_t C=no<4?no:4;
 while(C&&4096ull+R*tk+2ull*au(C*sk)+C*tk+2ull*R*C*2048>cap)C--;
 if(!C)return OXN_GEMM_EVTCM;
 uint8_t*p=vtcm;uint16_t*sc=(uint16_t*)p;p+=2048;
 uint16_t*ab=(uint16_t*)p;p+=au(R*tk);
 uint8_t*sb[2];sb[0]=p;p+=au(C*sk);sb[1]=p;p+=au(C*sk);
 uint16_t*wb=(uint16_t*)p;p+=au(C*tk);
 uint16_t*ob[2];ob[0]=(uint16_t*)p;p+=R*C*2048;ob[1]=(uint16_t*)p;p+=R*C*2048;
 st->vtcm_used=(uint32_t)(p-vtcm);if(st->vtcm_used>cap)return OXN_GEMM_EVTCM;
 volatile uint32_t*s32=(volatile uint32_t*)sc;for(unsigned i=0;i<64;i++)s32[i]=i<32?0x00003c00u:0;
 const size_t we=oxn_native_bytes(kind,K,O,1),xe=(size_t)T*K,ye=(size_t)T*O;
 uint32_t push=0,pop=0;
#define PUSH(dst,src,n) do { \
 if(!dma_queue_push(dq,dma_make_data((dst),(src)),(n),(n),(n),1)){ \
 while(pop<push){dma_queue_pop(dq);pop++;}return OXN_GEMM_EDMA;}push++;}while(0)
 for(uint32_t e=0;e<E;e++){
  PUSH(ab,x+(size_t)e*xe,R*tk);uint32_t as=push-1;
  uint32_t first=no<C?no:C;PUSH(sb[0],w+(size_t)e*we,first*sk);uint32_t ws=push-1;
  uint32_t oldout[2]={0,0};
  for(uint32_t cb=0,step=0;cb<no;cb+=C,step++){
   uint32_t count=no-cb<C?no-cb:C;
   uint32_t needed=ws;if(as>needed)needed=as;if(step>=2&&oldout[step&1]>needed)needed=oldout[step&1];
   st->wait_pcycles+=wait_to(dq,&pop,needed);
   uint64_t deq=cycles();
   if (native_dequant_worker(wb, sb[step&1], count, sk, K, kind)) {
    while(pop<push){dma_queue_pop(dq);pop++;}
    return OXN_GEMM_EDIM;
   }
   asm volatile("syncht":::"memory");st->deq_pcycles+=cycles()-deq;
   if(cb+C<no){uint32_t next=no-cb-C<C?no-cb-C:C;PUSH(sb[(step+1)&1],w+(size_t)e*we+(cb+C)*sk,next*sk);ws=push-1;}
   uint64_t h=cycles();oxn_hmx_dot_block(ob[step&1],1,R,ab,wb,sc,R,count,nkt);
   asm volatile("syncht":::"memory");st->hmx_pcycles+=cycles()-h;
   PUSH(y+(size_t)e*ye+(size_t)cb*R*1024,ob[step&1],count*R*2048);oldout[step&1]=push-1;st->steps++;
  }
  if(pop<push)st->wait_pcycles+=wait_to(dq,&pop,push-1);
 }
 st->pcycles=cycles()-begin;st->rblk=R;st->cblk=C;return 0;
#undef PUSH
}
