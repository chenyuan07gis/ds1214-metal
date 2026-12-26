#include <metal_stdlib>
using namespace metal;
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
// Sort routes by expert, then pair consecutive occurrences. Every destination
// retains its original slot so neither routing order nor output summation changes.
kernel void pairRoutes(device const int* ids, constant uint& slots, device uint2* pairs,
                       uint s[[thread_position_in_grid]]){
    int expert=ids[s];
    uint rank=0, prior=0, next=~0u;
    for(uint i=0;i<slots;i++){
        int x=ids[i];
        rank+=uint(x<expert||(x==expert&&i<s));
        prior+=uint(x==expert&&i<s);
        if(x==expert&&i>s)next=min(i,next);
    }
    reinterpret_cast<device uint*>(pairs)[max(72u,2*slots)+rank]=s;
    pairs[rank]=(prior&1)?uint2(~0u):uint2(s,next);
}
// Keep both chains of FMAs in register order. One lane owns a contiguous
// vector of 16 codes, sharing scale, bias, and decoded values across two rows.
template<int Q,int K,int R,typename X>
inline void dualDot(device const uint *w,device const bfloat *scale,device const bfloat *bias,
    uint base,X x,X y,uint lane,thread float* a,thread float* b){
    for(int r=0;r<R;r++)a[r]=b[r]=0.f;
    for(uint k=16*lane;k<K;k+=512){
        float2 v[16],sum=0;
        for(int j=0;j<16;j++){
           v[j]=float2(float(x[k+j]),float(y[k+j]));sum+=v[j];
        }
        for(uint r=0;r<R;r++){
            uint row=base+r,g=row*(K/64)+k/64;
            float2 z=0;
            if(Q==2){
                uint bits=w[row*(K/16)+k/16];
                for(uint j=0;j<16;j++)
                    z=fma(v[j],float2((bits>>(2*j))&3),z);
            }else{
                const device uchar* p=reinterpret_cast<device const uchar*>(w)+size_t(row)*(K*3/8)+k*3/8;
                for(uint j=0;j<16;j++){
                    uint offset=3*j/8,sh=3*j%8;
                    z=fma(v[j],float2((p[offset]>>sh)&7),z);
                    if(sh>=6)z=fma(v[j],float2((uint(p[offset+1])<<(8-sh))&7u),z);
                }
            }
            float2 t=fma(float2(float(scale[g])),z,fma(float2(float(bias[g])),sum,float2(a[r],b[r])));
            a[r]=t.x;b[r]=t.y;
        }
    }
    for(int r=0;r<R;r++){a[r]=simd_sum(a[r]);b[r]=simd_sum(b[r]);}
}
inline float gated(float a,float b,float rw,float lim){
    float g=min(float(bfloat(a)),lim),v=clamp(float(bfloat(b)),-lim,lim);
    float h=g/(1.f+metal::precise::exp(-g))*v;
    return float(bfloat(rw*h));
}
kernel void reuseUp222(device const int *ids,device const float *rw,constant float *lim,
    device const bfloat *x,device const uint *w1,device const bfloat *s1,device const bfloat *b1,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,device float *out,
    device const uint2 *pairs,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    threadgroup float mem[64];
    if(p.y==~0u){
        ds_up<2,2>(ids,rw,lim,x,w1,s1,b1,w3,s3,b3,out,mem,uint2(p.x,tile.y),warp,lane);
        return;
    }
    uint row=uint(ids[p.x])*2304+tile.y*32+warp*4;
    float ga[4],gb[4],ua[4],ub[4];
    auto l=x+(p.x/6)*5120,r=x+(p.y/6)*5120;
    dualDot<2,5120,4>(w1,s1,b1,row,l,r,lane,ga,gb);
    dualDot<2,5120,4>(w3,s3,b3,row,l,r,lane,ua,ub);
    if(lane<4){
        mem[warp*4+lane]=gated(ga[lane],ua[lane],rw[p.x],lim[0]);
        mem[32+warp*4+lane]=gated(gb[lane],ub[lane],rw[p.y],lim[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp<2)out[p[warp]*2304+tile.y*32+lane]=ds_e4(mem[warp*32+lane]);
}
kernel void reuseDown222(device const float *x,device const int *ids,device const uint *w,
    device const bfloat *s,device const bfloat *b,device bfloat *out,device const uint2* pairs,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    uint row=(tile.y*8+warp)*4,base=uint(ids[p.x])*5120+row;
    float a[4],c[4];
    if(p.y!=~0u){
        dualDot<2,2304,4>(w,s,b,base,x+p.x*2304,x+p.y*2304,lane,a,c);
        if(lane<4)out[p.y*5120+row+lane]=bfloat(c[lane]);
    }else ds_dot<2,2304,4>(w,s,b,base,x+p.x*2304,lane,a);
    if(lane<4)out[p.x*5120+row+lane]=bfloat(a[lane]);
}
kernel void reuseUp322(device const int *ids,device const float *rw,constant float *lim,
    device const bfloat *x,device const uint *w1,device const bfloat *s1,device const bfloat *b1,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,device float *out,
    device const uint2 *pairs,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    threadgroup float mem[64];
    if(p.y==~0u){
        ds_up<3,2>(ids,rw,lim,x,w1,s1,b1,w3,s3,b3,out,mem,uint2(p.x,tile.y),warp,lane);
        return;
    }
    uint row=uint(ids[p.x])*2304+tile.y*32+warp*4;
    float ga[4],gb[4],ua[4],ub[4];
    auto l=x+(p.x/6)*5120,r=x+(p.y/6)*5120;
    dualDot<3,5120,4>(w1,s1,b1,row,l,r,lane,ga,gb);
    dualDot<2,5120,4>(w3,s3,b3,row,l,r,lane,ua,ub);
    if(lane<4){
        mem[warp*4+lane]=gated(ga[lane],ua[lane],rw[p.x],lim[0]);
        mem[32+warp*4+lane]=gated(gb[lane],ub[lane],rw[p.y],lim[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp<2)out[p[warp]*2304+tile.y*32+lane]=ds_e4(mem[warp*32+lane]);
}
kernel void reuseDown322(device const float *x,device const int *ids,device const uint *w,
    device const bfloat *s,device const bfloat *b,device bfloat *out,device const uint2* pairs,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    uint row=(tile.y*8+warp)*4,base=uint(ids[p.x])*5120+row;
    float a[4],c[4];
    if(p.y!=~0u){
        dualDot<2,2304,4>(w,s,b,base,x+p.x*2304,x+p.y*2304,lane,a,c);
        if(lane<4)out[p.y*5120+row+lane]=bfloat(c[lane]);
    }else ds_dot<2,2304,4>(w,s,b,base,x+p.x*2304,lane,a);
    if(lane<4)out[p.x*5120+row+lane]=bfloat(a[lane]);
}
kernel void reuseUp333(device const int *ids,device const float *rw,constant float *lim,
    device const bfloat *x,device const uint *w1,device const bfloat *s1,device const bfloat *b1,
    device const uint *w3,device const bfloat *s3,device const bfloat *b3,device float *out,
    device const uint2 *pairs,uint2 tile[[threadgroup_position_in_grid]],
    uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    threadgroup float mem[64];
    if(p.y==~0u){
        ds_up<3,3>(ids,rw,lim,x,w1,s1,b1,w3,s3,b3,out,mem,uint2(p.x,tile.y),warp,lane);
        return;
    }
    uint row=uint(ids[p.x])*2304+tile.y*32+warp*4;
    float ga[4],gb[4],ua[4],ub[4];
    auto l=x+(p.x/6)*5120,r=x+(p.y/6)*5120;
    dualDot<3,5120,4>(w1,s1,b1,row,l,r,lane,ga,gb);
    dualDot<3,5120,4>(w3,s3,b3,row,l,r,lane,ua,ub);
    if(lane<4){
        mem[warp*4+lane]=gated(ga[lane],ua[lane],rw[p.x],lim[0]);
        mem[32+warp*4+lane]=gated(gb[lane],ub[lane],rw[p.y],lim[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(warp<2)out[p[warp]*2304+tile.y*32+lane]=ds_e4(mem[warp*32+lane]);
}
kernel void reuseDown333(device const float *x,device const int *ids,device const uint *w,
    device const bfloat *s,device const bfloat *b,device bfloat *out,device const uint2* pairs,
    uint2 tile[[threadgroup_position_in_grid]],uint warp[[simdgroup_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]]){
    uint2 p=pairs[tile.x];
    if(p.x==~0u)return;
    uint row=(tile.y*8+warp)*2,base=uint(ids[p.x])*5120+row;
    float a[2],c[2];
    if(p.y!=~0u){
        dualDot<3,2304,2>(w,s,b,base,x+p.x*2304,x+p.y*2304,lane,a,c);
        if(lane<2)out[p.y*5120+row+lane]=bfloat(c[lane]);
    }else ds_dot<3,2304,2>(w,s,b,base,x+p.x*2304,lane,a);
    if(lane<2)out[p.x*5120+row+lane]=bfloat(a[lane]);
}
// BF16 score key, order-preserving for finite numbers and infinities.
inline uint ordered(float x){
    if(x==0.f)return 32768u;
    uint v=as_type<uint>(x)>>16;
    return v^((v&32768u)?65535u:32768u);
}
// Each warp owns a contiguous chronological interval. Count strict winners
// and ties independently. Two small prefix scans replace per-page barriers.
kernel void batchSelect(device const float* scores,device const int* candidates,device int* out,
 constant uint *params,uint2 loc[[threadgroup_position_in_grid]],uint tid[[thread_index_in_threadgroup]],
 uint lane[[thread_index_in_simdgroup]],uint warp[[simdgroup_index_in_threadgroup]]){
    uint r=loc.y;
    params+=r*3;
    uint n=params[0],k=params[1],mode=params[2];
    scores+=r*(mode==1?16384:131072);out+=r*(mode==1?16384:512);
    if(mode==2)candidates+=r*16384;
    threadgroup atomic_uint hist[8*256];
    threadgroup uint cutoff,need,hits[32],ties[32];
    if(!tid){cutoff=0;need=k;}
    uint span=(n+1023)/1024;
    uint start=warp*32*span,stop=min(n,start+32*span);
    for(uint stage=0;stage<2;stage++){
        for(uint j=tid;j<2048;j+=1024)atomic_store_explicit(&hist[j],0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix=cutoff;
        for(uint j=start+lane;j<stop;j+=32){
            uint x=ordered(scores[j]);
            if(stage==0||(x&65280u)==prefix){
                uint slot=(warp%8)*256+(stage?(x&255):(x>>8));
                atomic_fetch_add_explicit(&hist[slot],1,memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<256){
            uint cnt=0;
            for(uint b=0;b<8;b++)cnt+=atomic_load_explicit(&hist[tid+b*256],memory_order_relaxed);
            atomic_store_explicit(&hist[tid],cnt,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!tid){
            uint rem=need;
            for(int j=255;j>=0;j--){
                uint cnt=atomic_load_explicit(&hist[j],memory_order_relaxed);
                if(cnt>=rem){cutoff=prefix|(uint(j)<<(stage?0:8));need=rem;break;}
                rem-=cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint threshold=cutoff,gt=0,eq=0;
    for(uint j=start+lane;j<stop;j+=32){
        uint x=ordered(scores[j]);
        gt+=uint(x>threshold);
        eq+=uint(x==threshold);
    }
    gt=simd_sum(gt);eq=simd_sum(eq);
    if(!lane){hits[warp]=gt;ties[warp]=eq;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp){
        uint a=simd_prefix_exclusive_sum(hits[lane]);
        uint b=simd_prefix_exclusive_sum(ties[lane]);
        hits[lane]=a+min(b,need);
        ties[lane]=b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint index=hits[warp],seen=ties[warp];
    if(gt==0&&(eq==0||seen>=need))return;
    for(uint base=start;base<stop;base+=32){
        uint j=base+lane;
        uint value=j<n?ordered(scores[j]):0;
        uint tie=uint(value==threshold);
        uint rank=seen+simd_prefix_exclusive_sum(tie);
        seen+=simd_sum(tie);
        uint take=uint(j<n&&(value>threshold||(tie&&rank<need)));
        uint dst=index+simd_prefix_exclusive_sum(take);
        index+=simd_sum(take);
        if(take&&dst<k){
            if(mode==1)for(uint a=0;a<8;a++)out[dst*8+a]=int(j*8+a);
            else out[dst]=mode==2?candidates[j]:int(j);
        }
    }
}
