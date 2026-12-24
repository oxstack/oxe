//! Dispatch one 32-thread SIMD group per N tile. X is row-major half.
//! W is N rows of GGUF blocks, padded to a whole block per row.
use super::*;

pub fn emit_metal(s: KernelSpec) -> Result<(String, Schedule), &'static str> {
    let p = synthesize(s)?;
    if p.op != Op::HalfMma {
        return Err("expected Metal target");
    }
    p.reduction.verify(s)?;
    let (block, bytes, decode) = match s.quant {
        QuantFmt::BF16 => (1, 2, "return half(as_type<float>(uint(u16_at(b)) << 16));"),
        QuantFmt::Q8_0 => (
            32,
            34,
            "return half(float(as_type<half>(u16_at(b))) * float(as_type<char>(b[2+i])));",
        ),
        QuantFmt::Q4K => (
            256,
            144,
            r#"
    uint g=i/32, t=g%4;
    device const uchar *sc=b+4;
    uint d=g<4 ? sc[t]&63 : (sc[8+t]&15)|((sc[t]>>6)<<4);
    uint m=g<4 ? sc[t+4]&63 : (sc[8+t]>>4)|((sc[t+4]>>6)<<4);
    uint q=(b[16+32*(g/2)+i%32]>>(4*(g%2)))&15;
    return half(float(as_type<half>(u16_at(b)))*float(d)*float(q)
              - float(as_type<half>(u16_at(b+2)))*float(m));"#,
        ),
        QuantFmt::Q6K => (
            256,
            210,
            r#"
    uint g=(i%128)/32, j=i%32;
    uint lo=(b[64*(i/128)+32*(g%2)+j]>>(4*(g/2)))&15;
    uint hi=(b[128+32*(i/128)+j]>>(2*g))&3;
    int q=int(lo+16*hi)-32;
    return half(float(as_type<half>(u16_at(b+208)))*float(as_type<char>(b[192+i/16]))*float(q));"#,
        ),
    };
    let KernelSpec { m, k, n, .. } = s;
    let Schedule { mr, nr, .. } = p;
    let pitch = k.div_ceil(block) * bytes;
    let groups = p.reduction.groups;
    let bias = if s.has_bias { "v += bias[col];" } else { "" };
    let relu = if s.fused_epilogue {
        "v = max(v,0.0f);"
    } else {
        ""
    };
    let code = format!(
        r#"#include <metal_stdlib>
using namespace metal;
inline ushort u16_at(device const uchar *b) {{
    return ushort(b[0]) | (ushort(b[1]) << 8);
}}
inline half weight(device const uchar *w,uint row,uint index) {{
    device const uchar *b=w+ulong(row)*{pitch}+(index/{block})*{bytes};
    uint i=index%{block};
    {decode}
}}
// left fold: {groups} ordered half MMA8 operations, float accumulator
kernel void oxe_tile(device const half *x [[buffer(0)]],
                     device const uchar *w [[buffer(1)]],
                     device float *y [[buffer(2)]],
                     device const float *bias [[buffer(3)]],
                     uint tile [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {{
    constexpr uint M={m},K={k},N={n},R={mr},C={nr};
    threadgroup half a[R*8], b[C*8];
    threadgroup float out[R*C];
    simdgroup_float8x8 acc[R/8][C/8];
    for(uint r=0;r<R/8;r++)
        for(uint c=0;c<C/8;c++)
            acc[r][c]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint g=0;g<{groups};g++) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=lane;i<R*8;i+=32) {{
            uint row=i/8,t=g*8+i%8;
            a[i]=(row<M && t<K) ? x[row*K+t] : half(0);
        }}
        for(uint i=lane;i<C*8;i+=32) {{
            uint col=tile*C+i/8,t=g*8+i%8;
            b[i]=(col<N && t<K) ? weight(w,col,t) : half(0);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint r=0;r<R/8;r++) {{
            simdgroup_half8x8 l;
            simdgroup_load(l,a+r*64,8);
            for(uint c=0;c<C/8;c++) {{
                simdgroup_half8x8 h;
                simdgroup_load(h,b+c*64,8,ulong2(0),true);
                simdgroup_multiply_accumulate(acc[r][c],l,h,acc[r][c]);
            }}
        }}
    }}
    for(uint r=0;r<R/8;r++)
        for(uint c=0;c<C/8;c++)
            simdgroup_store(acc[r][c],out+r*8*C+c*8,C);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<R*C;i+=32) {{
        uint col=tile*C+i%C;
        if(i/C<M && col<N) {{
            float v=out[i];
            {bias}
            {relu}
            y[(i/C)*N+col]=v;
        }}
    }}
}}
"#
    );
    Ok((code, p))
}
