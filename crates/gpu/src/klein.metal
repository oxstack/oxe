// Strict Klein 4B. Keep the accumulator in FP32 through the next nonlinear
// operation. Early rounding of the gate and residual inputs compounds
// over 25 blocks. The two embedding projections also carry FP16 tails
// for the inputs and weights to avoid seeding every block with that error.
// Only a separate relaxed pipeline can narrow projection storage.
// Both pipelines retain FP32 MMA, normalization, and hidden state.
#ifdef KLEIN_RELAXED
typedef half KleinProjection;
typedef half4 KleinVector;
#else
typedef float KleinProjection;
typedef float4 KleinVector;
#endif
kernel void klein_embed(device const half *x, device const half *w, device KleinProjection *y,
    constant uint4 &d, uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row=tile.y*32+sg/2*16,col=tile.x*32+sg%2*16;
    simdgroup_float8x8 acc[4];
    simdgroup_half8x8 a[2][2],b[2][2];
    for(uint i=0;i<4;i++) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint h=0;h<=d.x;h+=8) {
        uint load=(h/8)%2, use=1-load;
        if(h<d.x) for(uint j=0;j<2;j++) {
            simdgroup_load(a[load][j],x+(row+j*8)*d.x+h,d.x);
            simdgroup_load(b[load][j],w+(col+j*8)*d.x+h,d.x,ulong2(0),true);
        }
        if(!h) continue;
        for(uint i=0;i<4;i++)
            simdgroup_multiply_accumulate(acc[i],a[use][i/2],b[use][i%2],acc[i]);
        // Preserve the original global j order even off the diagonal.
        simdgroup_half8x8 tail;
        for(uint j=0;j<4;j++) {
            if(j/2==sg/2) {
                simdgroup_load(tail,x+d.z+(tile.y*32+j*8)*d.x+h-8,d.x);
                for(uint i=0;i<2;i++)
                    simdgroup_multiply_accumulate(acc[2*(j%2)+i],tail,b[use][i],acc[2*(j%2)+i]);
            }
            if(j/2==sg%2) {
                simdgroup_load(tail,w+d.w+(tile.x*32+j*8)*d.x+h-8,d.x,ulong2(0),true);
                for(uint i=0;i<2;i++)
                    simdgroup_multiply_accumulate(acc[2*i+j%2],a[use][i],tail,acc[2*i+j%2]);
            }
        }
    }
    uint2 f=image_coords(lane);
    for(uint i=0;i<4;i++) for(uint e=0;e<2;e++)
        y[(row+i/2*8+f.x)*d.y+col+i%2*8+f.y+e]=KleinProjection(acc[i].thread_elements()[e]);
}

kernel void klein_gemm(device const half *x, device const half *w, device KleinProjection *y,
    constant uint4 &d, uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    image_tile32<true>(x,w,y,d.x,d.y,tile,lane);
}

kernel void klein_norm(device const float *x,device const float *mod,device half *y,
    constant uint4 &d,uint t [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint base=t*3072;
    float mean=0,inv=0;
    for(uint pass=0;pass<2;pass++) {
        float s=0;
        for(uint j=lane;j<3072;j+=32) {
            float a=x[base+j]-mean;
            s+=pass ? a*a : a;
        }
        float avg=simd_sum(s)/3072.f;
        if(pass) inv=rsqrt(avg+1e-6f); else mean=avg;
    }
    for(uint j=lane;j<3072;j+=32)
        y[base+j]=half((x[base+j]-mean)*inv*(1.f+mod[3072+j])+mod[j]);
}

kernel void klein_residual(device const KleinVector *x,device const float4 *gate,device float4 *y,
    constant uint4 &d,uint2 p [[thread_position_in_grid]]) {
    uint i=p.y*768+p.x;
    y[i]=d.x ? y[i]+float4(x[i])*gate[p.x] : float4(x[i]);
}

kernel void klein_rope(device const KleinProjection *x,device const half *scales,device half *y,
    constant uint4 &d,device const float *pe,uint2 p [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint ch=p.y*128+4*lane, base=p.x*d.x+ch, dst=p.x*9216+ch;
    for(uint plane=0;plane<2;plane++) {
        float4 a=float4(x[base],x[base+1],x[base+2],x[base+3]);
        float inv=rsqrt(simd_sum(dot(a,a))/128.f+1e-6f);
        for(uint j=0;j<4;j+=2) {
            uint k=plane*128+lane*4+j;
            float2 u=float2(a[j],a[j+1])*inv*float2(scales[k],scales[k+1]);
            uint r=p.x*256+lane*8+j*2;
            y[dst+j]=half(dot(u,float2(pe[r],pe[r+1])));
            y[dst+j+1]=half(dot(u,float2(pe[r+2],pe[r+3])));
        }
        base+=3072;
        dst+=3072;
    }
    for(uint i=0;i<4;i++) y[dst+i]=half(x[base+i]);
}

kernel void klein_gate(device const KleinVector *x,device const half *unused,device half4 *y,
    constant uint4 &d,uint2 p [[thread_position_in_grid]]) {
    uint src=(p.y*d.x+d.y)/4+p.x;
    float4 a=float4(x[src]);
    y[(p.y*d.z+d.w)/4+p.x]=half4(a/(1.f+exp(-a))*float4(x[src+2304]));
}

kernel void klein_flash(device const half *x [[buffer(0)]],device half *y [[buffer(2)]],
    constant uint4 &d [[buffer(3)]],device atomic_uint *bad [[buffer(5)]],
    uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 kv[1024];
    flash<128>(x,y,4608,d.x,tile,lane,bad,sg,(threadgroup half *)kv);
}

// Four SIMD groups share a 64x32 input panel and a 64x32 weight panel.
// Fixed resident shapes are multiples of 64, including the final 128 channels.
kernel void klein_gemm64(device const half *x, device const half *w, device KleinProjection *y,
    constant uint4 &d, uint2 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ax[64*32], bw[64*32];
    uint row=tile.y*64, col=tile.x*64;
    uint r=sg/2*32, c=sg%2*32;
    simdgroup_float8x8 acc[16];
    for(uint i=0;i<16;i++) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint h=0;h<d.x;h+=32) {
        if(h) threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<512;i+=128) {
            uint off=i/8*d.x+h+i%8*4;
            *((threadgroup half4 *)(ax+i*4))=*((device const half4 *)(x+row*d.x+off));
            *((threadgroup half4 *)(bw+i*4))=*((device const half4 *)(w+col*d.x+off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint u=0;u<32;u+=8) {
            simdgroup_half8x8 a[4],b[4];
            for(uint j=0;j<4;j++) {
                simdgroup_load(a[j],ax+(r+j*8)*32+u,32);
                simdgroup_load(b[j],bw+(c+j*8)*32+u,32,ulong2(0),true);
            }
            for(uint i=0;i<16;i++)
                simdgroup_multiply_accumulate(acc[i],a[i/4],b[i%4],acc[i]);
        }
    }
    uint2 f=image_coords(lane);
    for(uint i=0;i<16;i++) for(uint e=0;e<2;e++)
        y[(row+r+i/4*8+f.x)*d.y+col+c+i%4*8+f.y+e]=KleinProjection(acc[i].thread_elements()[e]);
}
