#include <metal_stdlib>
using namespace metal;
using bfloat16_t=bfloat;
using float16_t=half;
inline float ds_e4(float h){
    float m=max(simd_max(abs(h)),1.e-4f);
    uint u=as_type<uint>(m*(1.f/448.f));
    float scale=as_type<float>(((u>>23)+uint((u&0x7fffffu)!=0))<<23);
    float y=clamp(h/scale,-448.f,448.f);
    int e=max(int(as_type<uint>(abs(y))>>23)-3,118);
    float step=as_type<float>(uint(e)<<23);
    float q=min(rint(abs(y)/step)*step,448.f);
    return float(bfloat((y<0.f ? -q:q)*scale));
}
// With 3-bit affine codes the old kernel rounds twice at byte crossings.
// Keep both FMAs. Expand corresponding bytes of two octets in parallel.
// 1024+h is an exact half for h in [0,1023]. The powers of two in the
// activation compensate for each code's bit position in the original byte.
inline half2 unbias(uint pair,uint mask) {
    return as_type<half2>((pair & (mask*65537u))|0x64006400u)-half2(1024);
}
template<int Q,typename T>
inline T chunkDot(device const uint *w,uint block,thread const T *v) {
    T z=T(0);
    if constexpr(Q==2){
        uint word=w[block];
        for(uint h=0;h<2;h++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<8;j++){
                half2 q=unbias(j<5?word:word>>10,3u<<(2*(j%5)));
                z=fma(v[h*8+j],T(float(q[h])),z);
            }
        }
    }else{
        device const ushort *p=((device const ushort*)w)+3ul*block;
        uint lo=p[0],mid=p[1],hi=p[2];
        uint a=(lo&255u)|((mid&0xff00u)<<8);
        uint b=(lo>>8)|((hi&255u)<<16);
        uint c=(mid&255u)|((hi&0xff00u)<<8);
        half2 codes[10]={
            unbias(a,7),unbias(a,56),unbias(a,192),unbias(b<<8,256),
            unbias(b,14),unbias(b,112),unbias(b,128),unbias(c<<8,768),
            unbias(c,28),unbias(c,224)
        };
        constexpr uint order[]={0,1,2,2,3,4,5,5,6,7};
        #pragma clang loop unroll(full)
        for(uint h=0;h<2;h++)
          for(uint j=0;j<10;j++)z=fma(v[8*h+order[j]],T(float(codes[j][h])),z);
    }
    return z;
}
template<int Q,typename T>
inline void adjust(thread T *v){
    constexpr uint q3[]={0,3,6,1,4,7,2,5};
    for(uint j=0;j<16;j++)
        v[j]*=1.f/float(1u<<(Q==3?q3[j%8]:2*((j%8)%5)));
}
// Share activation reads, sums, and code normalization for both gate and up.
// For a paired occurrence T is float2, with an independent FMA chain per token.
template<int Q,int K,int R,typename T>
inline void rowsFma(device const uint *w,device const bfloat* sc,device const bfloat* bias,
                   uint row,uint k,thread const T* v,T sum,thread T* accum){
    for(uint r=0;r<R;r++){
        uint block=(row+r)*(K/16)+k/16;
        T p=chunkDot<Q,T>(w,block,v);
        accum[r]=fma(T(float(sc[block/4])),p,fma(T(float(bias[block/4])),sum,accum[r]));
    }
}
template<int QA_,int QB_,int K,int R,typename T,typename X>
inline void matrixFma(device const uint* w,device const bfloat* s,device const bfloat* b,
                      device const uint* w3,device const bfloat* s3,device const bfloat* b3,
                      uint row,X x,X y,uint lane,thread T* gate,thread T* up){
    for(uint r=0;r<R;r++){gate[r]=0;if constexpr(QB_!=0)up[r]=0;}
    for(uint k=16*lane;k<K;k+=512){
        T v[16],sum=T(0);
        for(uint j=0;j<16;j++){
            if constexpr(sizeof(T)==4)v[j]=float(x[k+j]);
            else v[j]=float2(float(x[k+j]),float(y[k+j]));
            sum+=v[j];
        }
        adjust<QA_>(v);
        rowsFma<QA_,K,R>(w,s,b,row,k,v,sum,gate);
        if constexpr(QB_!=0){
            if constexpr(QB_!=QA_){
                constexpr uint q3[]={0,3,6,1,4,7,2,5};
                for(uint j=0;j<16;j++)v[j]*=float(1u<<q3[j%8])/float(1u<<(2*((j%8)%5)));
            }
            rowsFma<QB_,K,R>(w3,s3,b3,row,k,v,sum,up);
        }
    }
    for(uint r=0;r<R;r++){
        gate[r]=simd_sum(gate[r]);
        if constexpr(QB_!=0)up[r]=simd_sum(up[r]);
    }
}
inline float activation(float a,float b,float rw,float lim){
    float g=min(float(bfloat(a)),lim),v=clamp(float(bfloat(b)),-lim,lim);
    return float(bfloat(rw*(g/(1.f+metal::precise::exp(-g))*v)));
}
kernel void fusedUp222(device const int *ids,device const float *rw,constant float *lim,
    device const bfloat *x,device const uint *w1,device const bfloat *s1,device const bfloat *b1,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,device float *out,
    device const uint2 *pairs,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    threadgroup float mem[64];
    uint row=uint(ids[p.x])*2304+tile.y*32+warp*4;
    auto l=x+(p.x/6)*5120;
    if(p.y==~0u){
        float g[4],v[4];
        matrixFma<2,2,5120,4>(w1,s1,b1,w3,s3,b3,row,l,l,lane,g,v);
        if(lane<4)mem[warp*4+lane]=activation(g[lane],v[lane],rw[p.x],lim[0]);
    }else{
        float2 g[4],v[4];
        matrixFma<2,2,5120,4>(w1,s1,b1,w3,s3,b3,row,l,x+(p.y/6)*5120,lane,g,v);
        if(lane<4)for(uint i=0;i<2;i++)
            mem[32*i+warp*4+lane]=activation(g[lane][i],v[lane][i],rw[p[i]],lim[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp<(p.y==~0u?1u:2u))out[p[warp]*2304+tile.y*32+lane]=ds_e4(mem[warp*32+lane]);
}
kernel void fusedDown222(device const float *x,device const int *ids,device const uint *w,
    device const bfloat *s,device const bfloat *b,device bfloat *out,device const uint2* pairs,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    uint row=(tile.y*8+warp)*4,base=uint(ids[p.x])*5120+row;
    auto l=x+p.x*2304;
    if(p.y==~0u){
        float a[4];
        matrixFma<2,0,2304,4>(w,s,b,w,s,b,base,l,l,lane,a,a);
        if(lane<4)out[p.x*5120+row+lane]=bfloat(a[lane]);
    }else{
        float2 a[4];
        matrixFma<2,0,2304,4>(w,s,b,w,s,b,base,l,x+p.y*2304,lane,a,a);
        if(lane<4)for(uint i=0;i<2;i++)out[p[i]*5120+row+lane]=bfloat(a[lane][i]);
    }
}
kernel void fusedUp322(device const int *ids,device const float *rw,constant float *lim,
    device const bfloat *x,device const uint *w1,device const bfloat *s1,device const bfloat *b1,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,device float *out,
    device const uint2 *pairs,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    threadgroup float mem[64];
    uint row=uint(ids[p.x])*2304+tile.y*32+warp*4;
    auto l=x+(p.x/6)*5120;
    if(p.y==~0u){
        float g[4],v[4];
        matrixFma<3,2,5120,4>(w1,s1,b1,w3,s3,b3,row,l,l,lane,g,v);
        if(lane<4)mem[warp*4+lane]=activation(g[lane],v[lane],rw[p.x],lim[0]);
    }else{
        float2 g[4],v[4];
        matrixFma<3,2,5120,4>(w1,s1,b1,w3,s3,b3,row,l,x+(p.y/6)*5120,lane,g,v);
        if(lane<4)for(uint i=0;i<2;i++)
            mem[32*i+warp*4+lane]=activation(g[lane][i],v[lane][i],rw[p[i]],lim[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp<(p.y==~0u?1u:2u))out[p[warp]*2304+tile.y*32+lane]=ds_e4(mem[warp*32+lane]);
}
kernel void fusedDown322(device const float *x,device const int *ids,device const uint *w,
    device const bfloat *s,device const bfloat *b,device bfloat *out,device const uint2* pairs,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    uint row=(tile.y*8+warp)*4,base=uint(ids[p.x])*5120+row;
    auto l=x+p.x*2304;
    if(p.y==~0u){
        float a[4];
        matrixFma<2,0,2304,4>(w,s,b,w,s,b,base,l,l,lane,a,a);
        if(lane<4)out[p.x*5120+row+lane]=bfloat(a[lane]);
    }else{
        float2 a[4];
        matrixFma<2,0,2304,4>(w,s,b,w,s,b,base,l,x+p.y*2304,lane,a,a);
        if(lane<4)for(uint i=0;i<2;i++)out[p[i]*5120+row+lane]=bfloat(a[lane][i]);
    }
}
kernel void fusedUp333(device const int *ids,device const float *rw,constant float *lim,
    device const bfloat *x,device const uint *w1,device const bfloat *s1,device const bfloat *b1,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,device float *out,
    device const uint2 *pairs,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    threadgroup float mem[64];
    uint row=uint(ids[p.x])*2304+tile.y*32+warp*4;
    auto l=x+(p.x/6)*5120;
    if(p.y==~0u){
        float g[4],v[4];
        matrixFma<3,3,5120,4>(w1,s1,b1,w3,s3,b3,row,l,l,lane,g,v);
        if(lane<4)mem[warp*4+lane]=activation(g[lane],v[lane],rw[p.x],lim[0]);
    }else{
        float2 g[4],v[4];
        matrixFma<3,3,5120,4>(w1,s1,b1,w3,s3,b3,row,l,x+(p.y/6)*5120,lane,g,v);
        if(lane<4)for(uint i=0;i<2;i++)
            mem[32*i+warp*4+lane]=activation(g[lane][i],v[lane][i],rw[p[i]],lim[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp<(p.y==~0u?1u:2u))out[p[warp]*2304+tile.y*32+lane]=ds_e4(mem[warp*32+lane]);
}
kernel void fusedDown333(device const float *x,device const int *ids,device const uint *w,
    device const bfloat *s,device const bfloat *b,device bfloat *out,device const uint2* pairs,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    uint row=(tile.y*8+warp)*2,base=uint(ids[p.x])*5120+row;
    auto l=x+p.x*2304;
    if(p.y==~0u){
        float a[2];
        matrixFma<3,0,2304,2>(w,s,b,w,s,b,base,l,l,lane,a,a);
        if(lane<2)out[p.x*5120+row+lane]=bfloat(a[lane]);
    }else{
        float2 a[2];
        matrixFma<3,0,2304,2>(w,s,b,w,s,b,base,l,x+p.y*2304,lane,a,a);
        if(lane<2)for(uint i=0;i<2;i++)out[p[i]*5120+row+lane]=bfloat(a[lane][i]);
    }
}
// One SIMD group per expert. A token's six contributions share a workgroup.
// Round each route before adding it in the model's original order.
kernel void compactDown222(device const float *x,device const int *ids,
    device const uint *w,device const bfloat *s,device const bfloat *b,
    device float *out,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    constexpr uint R=4;
    uint slot=tile.y*6+warp, row=tile.x*R;
    float a[R];
    auto v=x+slot*2304;
    matrixFma<2,0,2304,R>(w,s,b,w,s,b,uint(ids[slot])*5120+row,v,v,lane,a,a);
    threadgroup bfloat4 terms[6];
    if(!lane)terms[warp]=bfloat4(float4(a[0],a[1],a[2],a[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp && lane<R){
        float sum=0;
        for(uint j=0;j<6;j++)sum+=float(terms[j][lane]);
        out[tile.y*5120+row+lane]=sum;
    }
}
// Keep four rows in separate FP32 channels. 32 lanes walk 512 columns
// per iteration. The last 256 columns leave half of each SIMD group idle.
kernel void stripeDown222(device const float *x,device const int *ids,
    device const uint *w,device const bfloat *s,device const bfloat *b,
    device bfloat4 *terms,device const uint* order,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint slot=order[tile.x], local=tile.y*8+warp, row=uint(ids[slot])*5120+local*4;
    auto v=x+slot*2304;
    float4 a=0;
    for(uint k=lane*16;k<2304;k+=512){
        float z[16],sum=0;
        for(uint j=0;j<16;j++){z[j]=v[k+j];sum+=z[j];}
        adjust<2>(z);
        float4 scale,bias,dot;
        for(uint j=0;j<4;j++){
            uint block=(row+j)*144+k/16;
            scale[j]=float(s[block/4]);bias[j]=float(b[block/4]);
            dot[j]=chunkDot<2,float>(w,block,z);
        }
        a=fma(scale,dot,fma(bias,float4(sum),a));
    }
    a=simd_sum(a);
    if(!lane)terms[slot*1280+local]=bfloat4(a);
}
// One SIMD group per expert. A token's six contributions share a workgroup.
// Round each route before adding it in the model's original order.
kernel void compactDown322(device const float *x,device const int *ids,
    device const uint *w,device const bfloat *s,device const bfloat *b,
    device float *out,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    constexpr uint R=4;
    uint slot=tile.y*6+warp, row=tile.x*R;
    float a[R];
    auto v=x+slot*2304;
    matrixFma<2,0,2304,R>(w,s,b,w,s,b,uint(ids[slot])*5120+row,v,v,lane,a,a);
    threadgroup bfloat4 terms[6];
    if(!lane)terms[warp]=bfloat4(float4(a[0],a[1],a[2],a[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp && lane<R){
        float sum=0;
        for(uint j=0;j<6;j++)sum+=float(terms[j][lane]);
        out[tile.y*5120+row+lane]=sum;
    }
}
// Keep four rows in separate FP32 channels. 32 lanes walk 512 columns
// per iteration. The last 256 columns leave half of each SIMD group idle.
kernel void stripeDown322(device const float *x,device const int *ids,
    device const uint *w,device const bfloat *s,device const bfloat *b,
    device bfloat4 *terms,device const uint* order,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint slot=order[tile.x], local=tile.y*8+warp, row=uint(ids[slot])*5120+local*4;
    auto v=x+slot*2304;
    float4 a=0;
    for(uint k=lane*16;k<2304;k+=512){
        float z[16],sum=0;
        for(uint j=0;j<16;j++){z[j]=v[k+j];sum+=z[j];}
        adjust<2>(z);
        float4 scale,bias,dot;
        for(uint j=0;j<4;j++){
            uint block=(row+j)*144+k/16;
            scale[j]=float(s[block/4]);bias[j]=float(b[block/4]);
            dot[j]=chunkDot<2,float>(w,block,z);
        }
        a=fma(scale,dot,fma(bias,float4(sum),a));
    }
    a=simd_sum(a);
    if(!lane)terms[slot*1280+local]=bfloat4(a);
}
// One SIMD group per expert. A token's six contributions share a workgroup.
// Round each route before adding it in the model's original order.
kernel void compactDown333(device const float *x,device const int *ids,
    device const uint *w,device const bfloat *s,device const bfloat *b,
    device float *out,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    constexpr uint R=4;
    uint slot=tile.y*6+warp, row=tile.x*R;
    float a[R];
    auto v=x+slot*2304;
    matrixFma<3,0,2304,R>(w,s,b,w,s,b,uint(ids[slot])*5120+row,v,v,lane,a,a);
    threadgroup bfloat4 terms[6];
    if(!lane)terms[warp]=bfloat4(float4(a[0],a[1],a[2],a[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp && lane<R){
        float sum=0;
        for(uint j=0;j<6;j++)sum+=float(terms[j][lane]);
        out[tile.y*5120+row+lane]=sum;
    }
}
// Keep four rows in separate FP32 channels. 32 lanes walk 512 columns
// per iteration. The last 256 columns leave half of each SIMD group idle.
kernel void stripeDown333(device const float *x,device const int *ids,
    device const uint *w,device const bfloat *s,device const bfloat *b,
    device bfloat4 *terms,device const uint* order,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint slot=order[tile.x], local=tile.y*8+warp, row=uint(ids[slot])*5120+local*4;
    auto v=x+slot*2304;
    float4 a=0;
    for(uint k=lane*16;k<2304;k+=512){
        float z[16],sum=0;
        for(uint j=0;j<16;j++){z[j]=v[k+j];sum+=z[j];}
        adjust<3>(z);
        float4 scale,bias,dot;
        for(uint j=0;j<4;j++){
            uint block=(row+j)*144+k/16;
            scale[j]=float(s[block/4]);bias[j]=float(b[block/4]);
            dot[j]=chunkDot<3,float>(w,block,z);
        }
        a=fma(scale,dot,fma(bias,float4(sum),a));
    }
    a=simd_sum(a);
    if(!lane)terms[slot*1280+local]=bfloat4(a);
}
