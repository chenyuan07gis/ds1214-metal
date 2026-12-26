#include <metal_stdlib>
using namespace metal;
// Long prefix decode. Scores have already been rounded to bf16. Preserve chronology on ties.
inline uint rank16(float x){
    if(x==0.f) return 32768u;
    uint v=as_type<uint>(x)>>16;
    return v^((v&32768u)?65535u:32768u);
}
kernel void reduce8(device const float *a,device float *out,constant uint *p,uint i[[thread_position_in_grid]]){
    uint count=p[0];
    if(i*8>=count)return;
    float m=a[i*8];
    for(uint j=1;j<8 && i*8+j<count;j++)m=max(m,a[i*8+j]);
    out[i]=(i*8+8>=count)?INFINITY:m;
}
kernel void selectRows(device const float* scores,device const int* candidates,device int *out,
    constant uint *params,uint tid[[thread_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]],uint simd[[simdgroup_index_in_threadgroup]]){
    uint n=params[0], k=params[1], mode=params[2];
    threadgroup atomic_uint hist[256];
    threadgroup uint cutoff,need,base,ties,sum[32],matches[32];
    if(!tid){cutoff=0;need=k;base=0;ties=0;}
    for(uint stage=0;stage<2;stage++){
        if(tid<256)atomic_store_explicit(&hist[tid],0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix=cutoff;
        for(uint i=tid;i<n;i+=1024){
            uint v=rank16(scores[i]);
            if(!stage || (v&65280)==prefix)
                atomic_fetch_add_explicit(&hist[stage?(v&255):(v>>8)],1,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!tid){
            uint left=need;
            for(int b=255;b>=0;b--){
                uint num=atomic_load_explicit(&hist[b],memory_order_relaxed);
                if(num>=left){cutoff=prefix|(uint(b)<<(stage?0:8)); need=left;break;}
                left-=num;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint threshold=cutoff;
    for(uint i=tid;i<n+tid;i+=1024){
        uint value=i<n?rank16(scores[i]):0;
        uint eq=uint(value==threshold);
        uint before=simd_prefix_exclusive_sum(eq);
        uint cnt=simd_sum(eq);
        if(!lane) matches[simd]=cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!simd){
            uint delta=matches[lane];
            uint tot=simd_sum(delta);
            matches[lane]=ties+simd_prefix_exclusive_sum(delta);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if(!lane)ties+=tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool take=i<n && (value>threshold || (eq && matches[simd]+before<need));
        uint local=simd_prefix_exclusive_sum(uint(take));
        uint valid=simd_sum(uint(take));
        if(!lane)sum[simd]=valid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!simd){
            uint delta=sum[lane];
            uint tot=simd_sum(delta);
            sum[lane]=base+simd_prefix_exclusive_sum(delta);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if(!lane)base+=tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(take){
            uint pos=sum[simd]+local;
            if(pos<k){
                if(mode==1)for(uint a=0;a<8;a++)out[pos*8+a]=int(i*8+a);
                else out[pos]=mode==2?candidates[i]:int(i);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
