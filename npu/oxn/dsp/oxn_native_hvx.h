/* SPDX-License-Identifier: MIT
 * Own native packed-weight expansion prototype. Scalar coefficient preparation,
 * vector byte permutations/arithmetic; portable oracle: oxn_native_quant.h.
 * This is not yet integrated into a model or the installed skel.
 */
#ifndef OXN_NATIVE_HVX_H
#define OXN_NATIVE_HVX_H
#include "hvx-base.h"
#include "../common/oxn_native_quant.h"
#include "oxn_native_controls.h"

static inline HVX_Vector oxn_native_permute(HVX_Vector v,const uint8_t c[2][128]){
    return Q6_V_vrdelta_VV(Q6_V_vdelta_VV(v,hvx_vmem(c[0])),hvx_vmem(c[1]));
}
/* Same metadata contract as the portable tile oracle. Source pointers stay live
 * and immutable. All128B vector loads lie wholly within a native Q4 record.
 * The caller checks finite outputs before committing a complete projection. */
static inline int oxn_native_q4_tile_hvx(uint16_t*out,const uint8_t*src,size_t bytes,
        uint32_t K,uint32_t rows,uint32_t experts,uint32_t e,uint32_t row0,uint32_t k0){
    const size_t total=oxn_native_bytes(4,K,rows,experts);
    if(!out||((uintptr_t)out&127u)||!src||!total||bytes<total||e>=experts||
        row0%32||k0%32||rows<32||row0>rows-32||k0>K-32)return -1;
    const uint32_t nb=K/256;
    const uint8_t*b[4];
    for(uint32_t g=0;g<4;g++)b[g]=src+(((size_t)e*(rows/8)+row0/8+g)*nb+k0/256)*1152;
    float __attribute__((aligned(128))) scales[64],mins[64];
    for(uint32_t n=0;n<32;n++){
        const uint8_t*p=b[n/8],*sc=p+32+(k0%256/32)*12;const uint32_t lane=n%8,c=lane%4;
        const uint32_t s=lane<4?sc[c]&63u:(sc[8+c]&15u)|((sc[c]>>6)<<4);
        const uint32_t m=lane<4?sc[4+c]&63u:((uint32_t)sc[8+c]>>4)|(((uint32_t)sc[4+c]>>6)<<4);
        const float ds=oxn_h2f(oxn_native_u16(p+2*lane))*(float)s;
        const float dm=oxn_h2f(oxn_native_u16(p+16+2*lane))*(float)m;
        scales[2*n]=scales[2*n+1]=ds;mins[2*n]=mins[2*n+1]=dm;
    }
    const HVX_Vector sl=hvx_vmem(scales),sh=hvx_vmem(scales+32),ml=hvx_vmem(mins),mh=hvx_vmem(mins+32);
    const HVX_Vector zero=Q6_V_vzero(),mask=Q6_Vb_vsplat_R(15);
    for(uint32_t pair=0;pair<16;pair++){
        const uint32_t kk=k0+2*pair,packet=(kk%256/64)*256+(kk%32/16)*128;
        HVX_Vector codes=zero;
        for(uint32_t g=0;g<4;g++){
            HVX_Vector v=hvx_vmemu(b[g]+128+packet);
            v=oxn_native_permute(v,oxn_q4_controls[(kk%16)/2][g]);
            const HVX_VectorPred q=Q6_Q_and_QQn(Q6_Q_vsetq_R(16*g+16),Q6_Q_vsetq_R(16*g));
            codes=Q6_V_vor_VV(codes,Q6_V_vmux_QVV(q,v,zero));
        }
        if(kk%64>=32)codes=Q6_Vub_vlsr_VubR(codes,4);
        codes=Q6_V_vand_VV(codes,mask);
        const HVX_Vector half=Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(codes)));
        const HVX_VectorPair fp=hvx_vec_f16_to_f32(half);
        const HVX_Vector yl=hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(fp),sl),ml);
        const HVX_Vector yh=hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(fp),sh),mh);
        hvx_vmem(out+pair*64)=hvx_vec_f32_to_f16(yl,yh);
    }
    return 0;
}
/* Gather X/Y/Z byte planes from the native Q3 triple records. Each pair of
 * bounded128B loads covers a192B segment (overlap64B), never reads beyond it. */
static inline HVX_Vector oxn_native_q3_field(const uint8_t*const b[4],uint32_t kk,uint32_t field){
    const HVX_Vector zero=Q6_V_vzero();HVX_Vector result=zero;
    const uint32_t cut=field==2?8:12;
    for(uint32_t g=0;g<4;g++)for(uint32_t source=0;source<2;source++){
        HVX_Vector v=hvx_vmemu(b[g]+112+(kk%256/64)*192+64*source);
        v=oxn_native_permute(v,oxn_q3_controls[field][(kk%8)/2][g][source]);
        const uint32_t start=16*g+(source?cut:0),end=16*g+(source?16:cut);
        const HVX_VectorPred q=Q6_Q_and_QQn(Q6_Q_vsetq_R(end),Q6_Q_vsetq_R(start));
        result=Q6_V_vor_VV(result,Q6_V_vmux_QVV(q,v,zero));
    }
    return result;
}
static inline int oxn_native_q3_tile_hvx(uint16_t*out,const uint8_t*src,size_t bytes,
        uint32_t K,uint32_t rows,uint32_t experts,uint32_t e,uint32_t row0,uint32_t k0){
    const size_t total=oxn_native_bytes(3,K,rows,experts);
    if(!out||((uintptr_t)out&127u)||!src||!total||bytes<total||e>=experts||
        row0%32||k0%32||rows<32||row0>rows-32||k0>K-32)return -1;
    const uint8_t*b[4];for(uint32_t g=0;g<4;g++)b[g]=src+(((size_t)e*(rows/8)+row0/8+g)*(K/256)+k0/256)*880;
    float __attribute__((aligned(128))) scales[2][64];
    for(uint32_t part=0;part<2;part++)for(uint32_t n=0;n<32;n++){
        const uint8_t*p=b[n/8],*sc=p+16;const uint32_t lane=n%8,si=((k0%256)/16+part)*8+lane;
        const uint32_t lo=si<64?sc[si]&15u:sc[si-64]>>4;
        const int scale=(int)(lo|(((sc[64+si%32]>>(2*(si/32)))&3u)<<4))-32;
        const float d=oxn_h2f(oxn_native_u16(p+2*lane))*(float)scale;
        scales[part][2*n]=scales[part][2*n+1]=d;
    }
    const HVX_Vector v1=Q6_Vb_vsplat_R(1),v3=Q6_Vb_vsplat_R(3),v4=Q6_Vb_vsplat_R(4),v7=Q6_Vb_vsplat_R(7);
    for(uint32_t pair=0;pair<16;pair++){
        const uint32_t kk=k0+2*pair,which=(kk%64)/8;HVX_Vector code;
        if(which<6){
            code=oxn_native_q3_field(b,kk,which/2);
            code=Q6_Vub_vlsr_VubR(code,which%2?2:5);code=Q6_V_vand_VV(code,v7);
        }else if(which==6){
            HVX_Vector x=Q6_V_vand_VV(oxn_native_q3_field(b,kk,0),v3);
            HVX_Vector y=Q6_V_vand_VV(oxn_native_q3_field(b,kk,1),v1);
            y=Q6_Vb_vadd_VbVb(y,y);y=Q6_Vb_vadd_VbVb(y,y);code=Q6_V_vor_VV(x,y);
        }else{
            HVX_Vector y=Q6_V_vand_VV(Q6_Vub_vlsr_VubR(oxn_native_q3_field(b,kk,1),1),v1);
            HVX_Vector z=Q6_V_vand_VV(oxn_native_q3_field(b,kk,2),v3);
            z=Q6_Vb_vadd_VbVb(z,z);code=Q6_V_vor_VV(y,z);
        }
        code=Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(code,v4),v4);
        const HVX_Vector half=Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(code)));
        const HVX_VectorPair fp=hvx_vec_f16_to_f32(half);const float*sc=scales[pair/8];
        const HVX_Vector lo=hvx_vec_mul_f32_f32(Q6_V_lo_W(fp),hvx_vmem(sc));
        const HVX_Vector hi=hvx_vec_mul_f32_f32(Q6_V_hi_W(fp),hvx_vmem(sc+32));
        hvx_vmem(out+pair*64)=hvx_vec_f32_to_f16(lo,hi);
    }
    return 0;
}
#endif
