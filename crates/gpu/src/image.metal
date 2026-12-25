#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// 8 adjacent pixels/tokens by 8 output channels. Ideogram weights are
// output-major. Transpose the weight tile in registers during the load.
kernel void dit(device const float *x, device const float *w, device float *y,
                constant uint4 &d, uint2 p [[threadgroup_position_in_grid]]) {
    uint k=d.z, n=d.w;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint i=0; i<k; i+=8) {
        simdgroup_float8x8 a,b;
        simdgroup_load(a,x+p.y*8*k+i,k);
        simdgroup_load(b,w+p.x*8*k+i,k,ulong2(0),true);
        simdgroup_multiply_accumulate(acc,a,b,acc);
    }
    simdgroup_store(acc,y+p.y*8*n+p.x*8,n);
}

// FLUX.2 VAE, NHWC, same-size 3x3. Keep CPU tap and channel order.
kernel void vae(device const float *x, device const float4 *w, device float4 *y,
                constant uint4 &d, device const float4 *bias,
                uint2 p [[thread_position_in_grid]]) {
    uint h=d.x,width=d.y,k=d.z,n=d.w;
    if (p.x>=n/4 || p.y>=width*h) return;
    float4 v=bias[p.x];
    for (uint tap=0; tap<9; ++tap) {
        uint row=p.y/width+tap/3-1, col=p.y%width+tap%3-1;
        if (row>=h || col>=width) continue;
        uint offset=((p.x/4*9+tap)*k)*4+p.x%4;
        for (uint i=0; i<k; ++i)
            v=fma(float4(x[(row*width+col)*k+i]),w[offset+i*4],v);
    }
    y[p.y*(n/4)+p.x]=v;
}

#ifdef IMG_HALF
typedef half Storage;
#else
typedef float Storage;
#endif

inline void publish(device Storage *y, uint i, float value, device atomic_uint *bad) {
    Storage stored=Storage(value);
    if (!isfinite(float(stored))) atomic_store_explicit(bad,1u,memory_order_relaxed);
    y[i]=stored;
}

// Map each fragment directly to its two adjacent NHWC channels.
inline void store_fragment(simdgroup_float8x8 v,device Storage *y,uint pos,
                           float2 bias,device atomic_uint *bad) {
    publish(y,pos,v.thread_elements()[0]+bias.x,bad);
    publish(y,pos+1,v.thread_elements()[1]+bias.y,bad);
}

inline uint2 image_coords(uint lane) {
    return uint2(lane/16*4+lane/2%4,lane/8%2*4+lane%2*2);
}

// Full 16-channel tiles need neither a shared result nor padding.
kernel void image_small(device const Storage *x,device const float *w,device Storage *y,
                        constant uint4 &d,device atomic_uint *bad,
                        uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint2 f=image_coords(lane);
    simdgroup_float8x8 acc[4];
    for (uint i=0;i<4;++i) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint j=0;j<16;j+=8) {
        simdgroup_half8x8 a[2],b[2];
        for (uint i=0;i<2;++i) for (uint e=0;e<2;++e) {
            a[i].thread_elements()[e]=half(x[(group*16+i*8+f.x)*16+j+f.y+e]);
            b[i].thread_elements()[e]=half(w[(i*8+f.y+e)*16+j+f.x]);
        }
        for (uint i=0;i<4;++i)
            simdgroup_multiply_accumulate(acc[i],a[i/2],b[i%2],acc[i]);
    }
    for (uint i=0;i<4;++i)
        store_fragment(acc[i],y,(group*16+i/2*8+f.x)*16+i%2*8+f.y,0.f,bad);
}

// Four 32x32 quadrants. Alternate shared banks so the next K stripe
// can be written while other SIMD groups finish the previous one.
kernel void image_large(device const Storage *x,device const float *w,device Storage *y,
                        constant uint4 &d,device atomic_uint *bad,
                        uint2 tile [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a[2][2048], b[2][2048];
    uint r=tid/64*32,c=tid/32%2*32;
    simdgroup_float8x8 acc[16];
    for (uint i=0;i<16;++i) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint h=0;h<d.z;h+=32) {
        uint bank=h/32%2;
        for (uint i=tid;i<2048;i+=128) {
            a[bank][i]=half(x[(tile.y*64+i/32)*d.z+h+i%32]);
            b[bank][i]=half(w[(tile.x*64+i/32)*d.z+h+i%32]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j=0;j<32;j+=8) {
            simdgroup_half8x8 lhs[4],rhs[4];
            for (uint i=0;i<4;++i) {
                simdgroup_load(lhs[i],a[bank]+(r+i*8)*32+j,32);
                simdgroup_load(rhs[i],b[bank]+(c+i*8)*32+j,32,ulong2(0),true);
            }
            for (uint i=0;i<16;++i)
                simdgroup_multiply_accumulate(acc[i],lhs[i/4],rhs[i%4],acc[i]);
        }
    }
    uint2 f=image_coords(tid%32);
    for (uint i=0;i<16;++i)
        store_fragment(acc[i],y,(tile.y*64+r+i/4*8+f.x)*d.w+tile.x*64+c+i%4*8+f.y,0.f,bad);
}

// One 8x16 spatial tile plus its zero-padded border, shared by all nine taps.
kernel void image_halo(device const Storage *x,device const float *w,device Storage *y,
                       constant uint4 &d,device atomic_uint *bad,device const float *bias,
                       uint3 tile [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half pixels[10*18*16], weights[9*16*16];
    uint k=d.z,n=d.w,r=tile.y*8,c=tile.x*16,sg=tid/32;
    simdgroup_float8x8 acc[8];
    for (uint i=0;i<8;++i) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint h=0;h<k;h+=16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=tid;i<2880;i+=128) {
            uint a=r+i/288-1,b=c+i/16%18-1;
            pixels[i]=a<d.x && b<d.y ? half(x[(a*d.y+b)*k+h+i%16]) : half(0);
        }
        for (uint i=tid;i<2304;i+=128)
            weights[i]=half(w[((tile.z*9+i/256)*k+h)*16+i%256]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t=0;t<9;++t) for (uint j=0;j<16;j+=8) {
            simdgroup_half8x8 a[4],b[2];
            for (uint u=0;u<4;++u)
                simdgroup_load(a[u],pixels+((sg*2+u/2+t/3)*18+u%2*8+t%3)*16+j,16);
            for (uint v=0;v<2;++v) simdgroup_load(b[v],weights+t*256+j*16+v*8,16);
            for (uint i=0;i<8;++i)
                simdgroup_multiply_accumulate(acc[i],a[i/2],b[i%2],acc[i]);
        }
    }
    uint2 f=image_coords(tid%32);
    for (uint i=0;i<8;++i) {
        uint a=r+sg*2+i/4,b=c+i/2%2*8+f.x,ch=tile.z*16+i%2*8+f.y;
        if (a<d.x && b<d.y && ch+1<n)
            store_fragment(acc[i],y,(a*d.y+b)*n+ch,float2(bias[ch],bias[ch+1]),bad);
        else if (a<d.x && b<d.y && ch<n)
            publish(y,(a*d.y+b)*n+ch,acc[i].thread_elements()[0]+bias[ch],bad);
    }
}

// Four simdgroups own 16x32 quadrants. Stage one K stripe for all
// quadrants, lowering the current NHWC tap without an im2col allocation.
kernel void image_tile(device const Storage *x, device const float *w, device Storage *y,
                       constant uint4 &d, device const float *bias,
                       device atomic_uint *bad, uint2 tile [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half lhs[32*16], rhs[64*16];
    threadgroup float result[32*64];
    uint m=d.x*d.y,k=d.z,n=d.w;
    uint r0=tile.y*32,c0=tile.x*64;
    uint r=sg/2*16,c=sg%2*32;
    simdgroup_float8x8 acc[8];
    for (uint i=0;i<8;++i) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint h=0;h<k;h+=16) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=tid;i<512;i+=128) {
            uint p=r0+i/16;
            uint a=p/d.y,b=p%d.y;

            lhs[i]=p<m && a<d.x && b<d.y ? half(x[(a*d.y+b)*k+h+i%16]) : half(0);
        }
        for (uint i=tid;i<1024;i+=128) {
            uint col=c0+i/16,j=h+i%16;
            uint off=col*k+j;
            rhs[i]=col<n ? half(w[off]) : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j=0;j<16;j+=8) {
            simdgroup_half8x8 a[2],b[4];
            for (uint u=0;u<2;++u) simdgroup_load(a[u],lhs+(r+u*8)*16+j,16);
            for (uint v=0;v<4;++v) simdgroup_load(b[v],rhs+(c+v*8)*16+j,16,ulong2(0),true);
            for (uint u=0;u<2;++u) for (uint v=0;v<4;++v)
                simdgroup_multiply_accumulate(acc[u*4+v],a[u],b[v],acc[u*4+v]);
        }
    }
    for (uint i=0;i<8;++i)
        simdgroup_store(acc[i],result+(r+i/4*8)*64+c+i%4*8,64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<2048;i+=128) {
        uint row=r0+i/64,col=c0+i%64;
        if (row<m && col<n) publish(y,row*n+col,result[i],bad);
    }
}

// One workgroup per channel group. A second centered pass keeps small
// variances accurate when a group has a large common offset.
inline float2 norm_moments(device const Storage *x, uint4 d, uint group, uint tid,
                           threadgroup float *partial) {
    uint k=d.z, width=k/d.w,count=d.x*d.y*width;
    float mean=0,inv=0;
    for (uint pass=0;pass<2;++pass) {
        float sum=0;
        for (uint i=tid;i<count;i+=256) {
            float v=x[i/width*k+group*width+i%width]-mean;
            sum+=pass ? v*v : v;
        }
        sum=simd_sum(sum);
        if (tid%32==0) partial[tid/32]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float avg=simd_sum(tid%32<8 ? partial[tid%32] : 0.f)/float(count);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pass) inv=rsqrt(avg+1e-6f);
        else mean=avg;
    }
    return float2(mean,inv);
}

// Keep the reduction order identical to the fused kernel. Large VAE
// activations can then distribute the output pass across the entire GPU.
kernel void image_norm_stats(device const Storage *x, device float2 *stats,
                             constant uint4 &d, uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    float2 moments=norm_moments(x,d,group,tid,partial);
    if (!tid) stats[group]=moments;
}

// Each group spans a whole number of four-channel vectors.
kernel void image_norm_apply(device const half4 *x, device const float4 *gain,
                             device half4 *y, constant uint4 &d, device const float4 *bias,
                             device atomic_uint *bad, constant uint &plain,
                             device const float2 *stats, uint i [[thread_position_in_grid]]) {
    uint channels=d.z/4;
    if (i>=d.x*d.y*channels) return;
    uint c=i%channels;
    float2 moments=stats[c/(channels/d.w)];
    float4 v=(float4(x[i])-moments.x)*moments.y*gain[c]+bias[c];
    half4 value=half4(plain ? v : v/(1.f+exp(-v)));
    if (!all(isfinite(value))) atomic_store_explicit(bad,1u,memory_order_relaxed);
    y[i]=value;
}

kernel void image_norm(device const Storage *x, device const float *gain, device Storage *y,
                       constant uint4 &d, device const float *bias,
                       device atomic_uint *bad, constant uint &plain, uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    float2 moments=norm_moments(x,d,group,tid,partial);
    float mean=moments.x,inv=moments.y;
    uint k=d.z, width=k/d.w,count=d.x*d.y*width;
    for (uint i=tid;i<count;i+=256) {
        uint c=group*width+i%width,j=i/width*k+c;
        float v=(x[j]-mean)*inv*gain[c]+bias[c];
        publish(y,j,plain ? v : v/(1.f+exp(-v)),bad);
    }
}

kernel void image_branch(device const Storage *x, device const float *w, device Storage *y,
                         constant uint4 &d, device const float *bias, device atomic_uint *bad,
                         constant uint &op, device const Storage *skip, uint i [[thread_position_in_grid]]) {
    if (i>=d.x*d.y*d.w) return;
    if (op==2) y[i]=x[i];
    else if (op==3) {
        uint row=i/d.w, ch=i%d.w;
        float v=bias[ch];
        for (uint j=0;j<d.z;++j) v+=float(x[row*d.z+j])*w[ch*d.z+j];
        publish(y,i,v,bad);
    } else if (op==4) publish(y,i,float(x[i])+float(skip[i]),bad);
    else {
        uint p=i/d.w;
        y[i]=x[((p/d.y/2)*(d.y/2)+(p%d.y)/2)*d.w+i%d.w];
    }
}

// Noncausal attention. Q already includes 1/sqrt(128). Online softmax
// maintains only the running maximum, mass and four values per lane.
kernel void image_attention(device const Storage *x [[buffer(0)]],
                            device Storage *y [[buffer(2)]], constant uint4 &d [[buffer(3)]],
                            device atomic_uint *bad [[buffer(5)]],
                            uint2 p [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint n=d.y, plane=n*d.w, base=p.y*n*128+lane*4;
    float4 q=float4(x[base+p.x*128],x[base+p.x*128+1],x[base+p.x*128+2],x[base+p.x*128+3]);
    float peak=-INFINITY,mass=0;
    float4 sum=0;
    for (uint i=0;i<n;++i) {
        uint k=plane+base+i*128,v=k+plane;
        float score=simd_sum(dot(q,float4(x[k],x[k+1],x[k+2],x[k+3])));
        float next=max(peak,score),a=exp(peak-next),b=exp(score-next);
        sum=a*sum+b*float4(x[v],x[v+1],x[v+2],x[v+3]);
        mass=a*mass+b;
        peak=next;
    }
    for (uint j=0;j<4;++j) publish(y,p.x*d.w+p.y*128+lane*4+j,sum[j]/mass,bad);
}

// Eight queries per SIMD group. Each row spans four lanes (bits 0 and 3).
// Rescale the unnormalized numerator whenever the running maximum changes.
template<uint D>
inline void flash(device const half *qkv, device half *out, uint tokens, uint stride,
                  uint2 tile, uint lane, device atomic_uint *bad, uint sg, threadgroup half *kv) {
    uint width=D==512 ? 512 : 3072;
    uint2 f=image_coords(lane);
    uint start=tile.x*32+sg*8, head=tile.y*D;
    float peak=-INFINITY, mass=0;
    simdgroup_float8x8 sum[D/8];
    for(uint j=0;j<D/8;j++) sum[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    simdgroup_half8x8 q[D/8];
    for(uint j=0;j<D/8;j++)
        simdgroup_load(q[j],qkv+start*3*width+head+j*8,3*width);
    constexpr uint DS=D+8;
    const float inv=rsqrt(float(D));
    // Publish the next panel only after every group finished the prior one.
    for(uint t=0;t<tokens;t+=8) {
        auto panel=kv+(t/16%2)*32*DS;
        if(t%16==0) {
            for(uint i=sg*32+lane;i<32*D/8;i+=128) {
                uint row=i/(D/8), col=i%(D/8);
                uint src=(t+row%16)*3*width+(1+row/16)*width+head;
                ((threadgroup uint4 *)panel)[row*(DS/8)+col]=((device const uint4 *)(qkv+src))[col];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_float8x8 s=make_filled_simdgroup_matrix<float,8,8>(0.f);
        for(uint j=0;j<D/8;j++) {
            simdgroup_half8x8 k;
            simdgroup_load(k,panel+t%16*DS+j*8,DS,ulong2(0),true);
            simdgroup_multiply_accumulate(s,q[j],k,s);
        }
        float2 score=float2(s.thread_elements()[0],s.thread_elements()[1])*inv;
        float top=max(score.x,score.y);
        top=max(top,simd_shuffle_xor(top,1));
        top=max(top,simd_shuffle_xor(top,8));
        top=max(top,peak);
        float scale=exp(peak-top);
        float2 prob=exp(score-top);
        float z=prob.x+prob.y;
        z+=simd_shuffle_xor(z,1);
        z+=simd_shuffle_xor(z,8);
        mass=mass*scale+z;
        peak=top;
        simdgroup_half8x8 p;
        p.thread_elements()[0]=half(prob.x);
        p.thread_elements()[1]=half(prob.y);
        for(uint j=0;j<D/8;j++) {
            simdgroup_half8x8 v;
            simdgroup_load(v,panel+(16+t%16)*DS+j*8,DS);
            sum[j].thread_elements()[0]*=scale;
            sum[j].thread_elements()[1]*=scale;
            simdgroup_multiply_accumulate(sum[j],p,v,sum[j]);
        }
    }
    for(uint j=0;j<D/8;j++) {
        half2 val=half2(float2(sum[j].thread_elements()[0],sum[j].thread_elements()[1])/mass);
        if(!all(isfinite(val))) atomic_store_explicit(bad,1u,memory_order_relaxed);
        ((device half2 *)out)[((start+f.x)*stride+head+j*8+f.y)/2]=val;
    }
}
// Each group computes the complete ordered QK product for a different
// eight-key block. All groups consume scores in ascending key order.
kernel void mid_flash(device const half *x [[buffer(0)]],device half *y [[buffer(2)]],
    constant uint4 &d [[buffer(3)]],device atomic_uint *bad [[buffer(5)]],
    uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 scores[4][32];
    uint row=tile.x*8, col=sg*128;
    float peak=-INFINITY, mass=0;
    simdgroup_float8x8 sum[16];
    for(uint j=0;j<16;j++) sum[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint base=0;base<d.x*d.y;base+=32) {
        uint key=base+sg*8;
        if(key<d.x*d.y) {
            simdgroup_float8x8 s=make_filled_simdgroup_matrix<float,8,8>(0.f);
            for(uint j=0;j<512;j+=8) {
                simdgroup_half8x8 q,k;
                simdgroup_load(q,x+row*1536+j,1536);
                simdgroup_load(k,x+key*1536+512+j,1536,ulong2(0),true);
                simdgroup_multiply_accumulate(s,q,k,s);
            }
            scores[sg][lane]=float2(s.thread_elements()[0],s.thread_elements()[1])*rsqrt(512.f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint t=base;t<min(base+32,d.x*d.y);t+=8) {
            float2 score=scores[(t-base)/8][lane];
            float top=max(score.x,score.y);
            top=max(top,simd_shuffle_xor(top,1));
            top=max(top,simd_shuffle_xor(top,8));
            top=max(top,peak);
            float scale=exp(peak-top);
            float2 prob=exp(score-top);
            float z=prob.x+prob.y;
            z+=simd_shuffle_xor(z,1);
            z+=simd_shuffle_xor(z,8);
            mass=mass*scale+z;
            peak=top;
            simdgroup_half8x8 p;
            p.thread_elements()[0]=half(prob.x);
            p.thread_elements()[1]=half(prob.y);
            for(uint j=0;j<16;j++) {
                simdgroup_half8x8 v;
                simdgroup_load(v,x+t*1536+1024+col+j*8,1536);
                sum[j].thread_elements()[0]*=scale;
                sum[j].thread_elements()[1]*=scale;
                simdgroup_multiply_accumulate(sum[j],p,v,sum[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint2 f=image_coords(lane);
    for(uint j=0;j<16;j++) for(uint e=0;e<2;e++) {
        half val=half(sum[j].thread_elements()[e]/mass);
        if(!isfinite(val)) atomic_store_explicit(bad,1u,memory_order_relaxed);
        y[(row+f.x)*512+col+j*8+f.y+e]=val;
    }
}

// Four SIMD groups cover disjoint 16x16 quadrants. The batch validator
// guarantees K % 16 == 0. Load two stripes before consuming either bank
// so the compiler can resolve both matrix indices at compile time.
kernel void pointwise(device const half *x,device const half *w,device half *y,
    constant uint4 &d,device const float *bias,device atomic_uint *bad,
    uint2 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint2 f=image_coords(lane);
    uint row=tile.y*32+sg/2*16,col=tile.x*32+sg%2*16;
    simdgroup_float8x8 acc[4];
    simdgroup_half8x8 a[2][2],b[2][2];
    for(uint i=0;i<4;i++) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint base=0;base<d.z;base+=16) {
        #pragma unroll
        for(uint load=0;load<2;load++) {
            uint h=base+load*8;
            for(uint i=0;i<2;i++) {
                simdgroup_load(a[load][i],x+(row+i*8)*d.z+h,d.z);
                simdgroup_load(b[load][i],w+(col+i*8)*d.z+h,d.z,ulong2(0),true);
            }
        }
        #pragma unroll
        for(uint use=0;use<2;use++) {
            for(uint i=0;i<4;i++)
                simdgroup_multiply_accumulate(acc[i],a[use][i/2],b[use][i%2],acc[i]);
        }
    }
    for(uint i=0;i<4;i++) for(uint e=0;e<2;e++) {
        uint c=col+i%2*8+f.y+e;
        half v=half(acc[i].thread_elements()[e]+bias[c]);
        if(!isfinite(v)) atomic_store_explicit(bad,1u,memory_order_relaxed);
        y[(row+i/2*8+f.x)*d.w+c]=v;
    }
}

// F(2,3) input transform B^T x. Apply by rows and then columns.
inline float4 bt(float4 x) { return float4(x.x-x.z,x.y+x.z,x.z-x.y,x.y-x.w); }
inline float2 at(float4 x) { return float2(x.x+x.y+x.z,x.y-x.z-x.w); }
// Each stripe holds 4096 two-by-two tiles. Reuse the input transform
// across all output channels and the weight transform across all stripes.
kernel void win_input(device const half *x,device half *y,constant uint4 &d,
    constant uint &start,uint2 p [[thread_position_in_grid]]) {
    uint pos=start+p.y,r=pos/(d.y/2)*2,c=pos%(d.y/2)*2;
    float4 rows[4];
    for(uint i=0;i<4;i++) {
        float4 v;
        for(uint j=0;j<4;j++) {
            uint u=r+i-1,b=c+j-1;
            v[j]=u<d.x && b<d.y ? float(x[(u*d.y+b)*d.z+p.x]) : 0.f;
        }
        rows[i]=bt(v);
    }
    for(uint j=0;j<4;j++) {
        float4 v=bt(float4(rows[0][j],rows[1][j],rows[2][j],rows[3][j]));
        for(uint i=0;i<4;i++) y[((4*i+j)*4096+p.y)*d.z+p.x]=half(v[i]);
    }
}

// One SIMD group owns the entire 32 by 32 tile. Each operand
// fragment feeds four products, halving the loads versus four
// independent 16 by 16 tiles. Preserve K order for every accumulator.
template<bool Transpose, typename Output>
inline void image_tile32(device const half *x,device const half *w,device Output *y,
                         uint k,uint n,uint2 tile,uint lane) {
    uint row=tile.y*32,col=tile.x*32;
    simdgroup_float8x8 acc[16];
    for(uint i=0;i<16;i++) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint h=0;h<k;h+=8) {
        simdgroup_half8x8 a[4],b[4];
        for(uint j=0;j<4;j++) {
            simdgroup_load(a[j],x+(row+j*8)*k+h,k);
            if(Transpose) simdgroup_load(b[j],w+(col+j*8)*k+h,k,ulong2(0),true);
            else simdgroup_load(b[j],w+h*n+col+j*8,n);
        }
        for(uint i=0;i<16;i++)
            simdgroup_multiply_accumulate(acc[i],a[i/4],b[i%4],acc[i]);
    }
    uint2 f=image_coords(lane);
    for(uint i=0;i<16;i++) for(uint e=0;e<2;e++)
        y[(row+i/4*8+f.x)*n+col+i%4*8+f.y+e]=Output(acc[i].thread_elements()[e]);
}

// Four SIMD groups share alternating panels. Each lane copies two
// aligned vectors per operand. The barrier also protects panel reuse.
template<bool Transpose,uint PS,typename Pair,typename Output>
inline void image_tile64(device const half *x,device const half *w,device Output *y,
                         uint k,uint n,uint2 tile,uint lane,uint sg,uint tid,
                         threadgroup uint4 *ax,threadgroup uint4 *bw) {
    uint row=tile.y*64,col=tile.x*64,r=sg/2*32,c=sg%2*32;
    simdgroup_float8x8 acc[16];
    for(uint i=0;i<16;i++) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint h=0;h<k;h+=32) {
        uint base=h/32%2*64*(PS/8);
        for(uint i=tid;i<256;i+=128) {
            uint dst=base+i/4*(PS/8)+i%4;
            uint src=(row+i/4)*k+h+i%4*8;
            ax[dst]=*(device const uint4 *)(x+src);
            if(Transpose) bw[dst]=*(device const uint4 *)(w+(col+i/4)*k+h+i%4*8);
            else bw[base+i]=*(device const uint4 *)(w+(h+i/8)*n+col+i%8*8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint u=0;u<32;u+=8) {
            simdgroup_half8x8 a[4],b[4];
            for(uint j=0;j<4;j++) {
                simdgroup_load(a[j],(threadgroup half *)(ax+base)+(r+j*8)*PS+u,PS);
                auto weights=(threadgroup half *)(bw+base);
                if(Transpose) simdgroup_load(b[j],weights+(c+j*8)*PS+u,PS,ulong2(0),true);
                else simdgroup_load(b[j],weights+u*64+c+j*8,64);
            }
            for(uint i=0;i<16;i++)
                simdgroup_multiply_accumulate(acc[i],a[i/4],b[i%4],acc[i]);
        }
    }
    uint2 f=image_coords(lane);
    for(uint i=0;i<16;i++)
        ((device Pair *)y)[((row+r+i/4*8+f.x)*n+col+c+i%4*8+f.y)/2]=
            Pair(acc[i].thread_elements()[0],acc[i].thread_elements()[1]);
}

kernel void win_product(device const half *x,device const half *w,device half *y,
    constant uint4 &d,uint3 tile [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint4 ax[512],bw[512];
    x+=tile.z*4096*d.z;
    w+=tile.z*d.z*d.w;
    y+=tile.z*4096*d.w;
    if(d.z%32==0 && d.w%64==0)
        image_tile64<false,32,half2>(x,w,y,d.z,d.w,tile.xy,lane,sg,tid,ax,bw);
    else image_tile32<false>(x,w,y,d.z,d.w,tile.xy,lane);
}

kernel void win_output(device const half *x,constant uint &start,device half *y,
    constant uint4 &d,device atomic_uint *bad,device const float *bias,
    constant uint &add,device const half *skip,uint2 p [[thread_position_in_grid]]) {
    uint pos=start+p.y,r=pos/(d.y/2)*2,c=pos%(d.y/2)*2;
    float2 rows[4];
    for(uint i=0;i<4;i++) {
        float4 v;
        for(uint j=0;j<4;j++) v[j]=x[((4*i+j)*4096+p.y)*d.w+p.x];
        rows[i]=at(v);
    }
    for(uint j=0;j<2;j++) {
        float2 v=at(float4(rows[0][j],rows[1][j],rows[2][j],rows[3][j]));
        for(uint i=0;i<2;i++) {
            uint idx=((r+i)*d.y+c+j)*d.w+p.x;
            half value=half(v[i]+bias[p.x]+(add ? float(skip[idx]) : 0.f));
            if(!isfinite(value)) atomic_store_explicit(bad,1u,memory_order_relaxed);
            y[idx]=value;
        }
    }
}
