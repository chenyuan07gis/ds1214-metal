#include <metal_stdlib>
using namespace metal;
using bfloat16_t=bfloat;
using float16_t=half;
// DS1214. 1..6 positions, 384 experts, six slots, groups of 64.
// Host supplies metal_stdlib and namespace metal. No MLX types in this file.
inline void ds_route(device const float *scores, device const float *bias,
                     constant float *scale, device int *ids, device float *rw,
                     uint t, uint lane) {
    scores += t * 384;
    float vals[12];
    for(uint j=0;j<12;j++) vals[j]=scores[32*j+lane]+bias[32*j+lane];
    uint order[6];
    for(uint k=0;k<6;k++){
        float v=vals[0];
        for(uint j=1;j<12;j++) v=max(v,vals[j]);
        const float high=simd_max(v);
        uint at=384;
        for(uint j=0;j<12;j++) if(vals[j]==high) at=min(at,32*j+lane);
        const uint best=simd_min(at);
        order[k]=best;
        for(uint j=0;j<12;j++) if(32*j+lane==best) vals[j]=-INFINITY;
    }
    if(lane==0){
        float total=0;
        for(uint k=0;k<6;k++) total+=scores[order[k]];
        for(uint k=0;k<6;k++){
            ids[6*t+k]=int(order[k]);
            rw[6*t+k]=scores[order[k]]/(total+1.e-20f)*scale[0];
        }
    }
}
// Match the two ordered contributions for each code straddling bytes.
// W2 can end on half a SIMD group. Inactive lanes still reduce their partials.
template<int Q,int K,int R,typename X>
inline void ds_dot(device const uint* w,device const bfloat* s,device const bfloat* b,
                   uint base,X x,uint lane,thread float* a){
    for(int r=0;r<R;r++) a[r]=0.f;
    for(uint k=16*lane;k<K;k+=512){
        float v[16], total=0;
        for(uint j=0;j<16;j++){v[j]=float(x[k+j]);total+=v[j];}
        if(Q==2){
            for(uint j=0;j<16;j++) v[j]*=1.f/float(1u<<(2*((j%8)%5)));
        }
        for(uint r=0;r<R;r++){
            uint row=base+r;
            uint g=row*(K/64)+k/64;
            float z=0;
            if(Q==2){
                uint word=w[row*(K/16)+k/16];
                half2 pairs[8];
                for(uint j=0;j<8;j++){
                    uint val=(j<5 ? word : word>>10)&(0x30003u<<(2*(j%5)));
                    pairs[j]=as_type<half2>(val|0x64006400u)-half2(1024);
                }
                for(uint j=0;j<8;j++) z=fma(v[j],float(pairs[j].x),z);
                for(uint j=0;j<8;j++) z=fma(v[j+8],float(pairs[j].y),z);
            }else{
                device const uchar* bytes=reinterpret_cast<device const uchar*>(w)
                      + size_t(row)*(K*3/8)+k*3/8;
                for(uint j=0;j<16;j++){
                    uint off=3*j/8, sh=3*j%8;
                    z=fma(v[j],float((bytes[off]>>sh)&7u),z);
                    if(sh>=6) z=fma(v[j],float((uint(bytes[off+1])<<(8-sh))&7u),z);
                }
            }
            a[r]=fma(float(s[g]),z,fma(float(b[g]),total,a[r]));
        }
    }
    for(int r=0;r<R;r++) a[r]=simd_sum(a[r]);
}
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
template<int A,int B>
inline void ds_up(device const int *ids,device const float *rw,constant float *lim,
    device const bfloat *x,device const uint *w1,device const bfloat *s1,device const bfloat *b1,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,
    device float *out,threadgroup float *mem,uint2 tile,uint warp,uint lane){
    uint slot=tile.x, row=uint(ids[slot])*2304+tile.y*32+warp*4;
    float gate[4], up[4];
    x+=(slot/6)*5120;
    ds_dot<A,5120,4>(w1,s1,b1,row,x,lane,gate);
    ds_dot<B,5120,4>(w3,s3,b3,row,x,lane,up);
    if(lane<4){
        float g=float(bfloat(gate[lane])),v=float(bfloat(up[lane]));
        float l=lim[0];
        if(l>0){g=min(g,l);v=clamp(v,-l,l);}
        float h=g/(1.f+metal::precise::exp(-g))*v;
        mem[4*warp+lane]=float(bfloat(rw[slot]*h));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp==0) out[slot*2304+tile.y*32+lane]=ds_e4(mem[lane]);
}
template<int Q,int R>
inline void ds_down(device const float *x,device const int *ids,device const uint *w,
    device const bfloat *s,device const bfloat *b,device float *out,
    threadgroup float *mem,uint2 tile,uint warp,uint lane){
    uint slot=tile.x*6+warp;
    float a[R];
    ds_dot<Q,2304,R>(w,s,b,uint(ids[slot])*5120+tile.y*R,x+slot*2304,lane,a);
    if(lane<R) mem[warp*R+lane]=float(bfloat(a[lane]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp==0 && lane<R){
        float z=0;
        for(uint j=0;j<6;j++) z+=mem[j*R+lane];
        out[tile.x*5120+tile.y*R+lane]=z;
    }
}
// Main model: sort <=36 routes by expert to keep equal weight pages adjacent.
// Output slots keep the original token and top-six rank, including duplicates.
kernel void groupRoutes(device const int* ids, constant uint &slots, device uint* sorted,
    uint s[[thread_position_in_grid]]){
    uint rank=0;
    int expert=ids[s];
    for(uint i=0;i<slots;i++)rank+=uint(ids[i]<expert||(ids[i]==expert&&i<s));
    sorted[rank]=s;
}
kernel void joinRoutes(device const bfloat *x,device float *y,uint2 tid[[thread_position_in_grid]]){
    float z=0;
    for(uint r=0;r<6;r++)z+=float(x[(tid.y*6+r)*5120+tid.x]);
    y[tid.y*5120+tid.x]=z;
}
kernel void batchUp222(device const int *ids, device const float *rw,constant float *lim,
    device const bfloat *x,device const uint *w1,device const bfloat *s1,device const bfloat *b1,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,device float *out,
    device const uint *sorted,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    threadgroup float mem[32];
    ds_up<2,2>(ids,rw,lim,x,w1,s1,b1,w3,s3,b3,out,mem,uint2(sorted[tile.x],tile.y),warp,lane);
}
// Workgroups cover rows of one expert. Round each contribution before reducing,
// so sorting dispatches changes locality without changing the addition order.
kernel void batchDown222(device const float *x,device const int *ids,device const uint *w,
    device const bfloat *s,device const bfloat *b,device bfloat *out,device const uint* sorted,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint slot=sorted[tile.x],row=(tile.y*8+warp)*4;
    float z[4];
    ds_dot<2,2304,4>(w,s,b,uint(ids[slot])*5120+row,x+slot*2304,lane,z);
    if(lane<4)out[slot*5120+row+lane]=bfloat(z[lane]);
}
kernel void batchUp322(device const int *ids, device const float *rw,constant float *lim,
    device const bfloat *x,device const uint *w1,device const bfloat *s1,device const bfloat *b1,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,device float *out,
    device const uint *sorted,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    threadgroup float mem[32];
    ds_up<3,2>(ids,rw,lim,x,w1,s1,b1,w3,s3,b3,out,mem,uint2(sorted[tile.x],tile.y),warp,lane);
}
// Workgroups cover rows of one expert. Round each contribution before reducing,
// so sorting dispatches changes locality without changing the addition order.
kernel void batchDown322(device const float *x,device const int *ids,device const uint *w,
    device const bfloat *s,device const bfloat *b,device bfloat *out,device const uint* sorted,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint slot=sorted[tile.x],row=(tile.y*8+warp)*4;
    float z[4];
    ds_dot<2,2304,4>(w,s,b,uint(ids[slot])*5120+row,x+slot*2304,lane,z);
    if(lane<4)out[slot*5120+row+lane]=bfloat(z[lane]);
}
kernel void batchUp333(device const int *ids, device const float *rw,constant float *lim,
    device const bfloat *x,device const uint *w1,device const bfloat *s1,device const bfloat *b1,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,device float *out,
    device const uint *sorted,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    threadgroup float mem[32];
    ds_up<3,3>(ids,rw,lim,x,w1,s1,b1,w3,s3,b3,out,mem,uint2(sorted[tile.x],tile.y),warp,lane);
}
// Workgroups cover rows of one expert. Round each contribution before reducing,
// so sorting dispatches changes locality without changing the addition order.
kernel void batchDown333(device const float *x,device const int *ids,device const uint *w,
    device const bfloat *s,device const bfloat *b,device bfloat *out,device const uint* sorted,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint slot=sorted[tile.x],row=(tile.y*8+warp)*2;
    float z[2];
    ds_dot<3,2304,2>(w,s,b,uint(ids[slot])*5120+row,x+slot*2304,lane,z);
    if(lane<2)out[slot*5120+row+lane]=bfloat(z[lane]);
}
