#include <metal_stdlib>
using namespace metal;
inline uint scoreRank(float x){
    if(x==0.f)return 32768u;
    uint v=as_type<uint>(x)>>16;
    return v^((v&32768u)?65535u:32768u);
}
// Exact radix cutoff over 32 independent striped chunks. One partial
// histogram per chunk avoids serial contention on the dominant exponent.
kernel void countRanks(device const float *scores,constant uint *params,device uint *hist,
    device const uint2 *cut,constant uint &stage,uint2 loc[[threadgroup_position_in_grid]],
    uint tid[[thread_index_in_threadgroup]],uint warp[[simdgroup_index_in_threadgroup]]){
    uint row=loc.y,chunk=loc.x,n=params[3*row];
    uint prefix=stage?cut[row].x:0;
    threadgroup atomic_uint bins[2048];
    for(uint j=tid;j<2048;j+=256)atomic_store_explicit(bins+j,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=chunk*256+tid;i<n;i+=8192){
        uint v=scoreRank(scores[row*131072+i]);
        if(!stage || (v&65280)==prefix)
            atomic_fetch_add_explicit(bins+warp*256+(stage?v&255:v>>8),1,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total=0;
    for(uint j=tid;j<2048;j+=256)total+=atomic_load_explicit(bins+j,memory_order_relaxed);
    hist[row*8192+chunk*256+tid]=total;
}
kernel void selectDigit(device const uint *hist,constant uint *params,device uint2 *cut,
    constant uint &stage,uint row[[threadgroup_position_in_grid]],uint tid[[thread_index_in_threadgroup]],
    uint lane[[thread_index_in_simdgroup]],uint warp[[simdgroup_index_in_threadgroup]]){
    threadgroup uint parts[8];
    threadgroup uint2 before;
    if(!tid) before=stage?cut[row]:uint2(0,params[3*row+1]);
    uint bin=255-tid,total=0;
    for(uint i=0;i<32;i++)total+=hist[row*8192+i*256+bin];
    uint block=simd_sum(total);
    if(!lane)parts[warp]=block;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prior=simd_prefix_exclusive_sum(total);
    for(uint w=0;w<warp;w++) prior+=parts[w];
    if(prior<before.y && before.y-prior<=total)
        cut[row]=uint2(before.x|(stage?bin:bin<<8),before.y-prior);
}
kernel void collectRanks(device const float* scores,device const int* candidates,device int* out,
 constant uint *params,device const uint2 *cut,uint2 loc[[threadgroup_position_in_grid]],uint tid[[thread_index_in_threadgroup]],
 uint lane[[thread_index_in_simdgroup]],uint warp[[simdgroup_index_in_threadgroup]]){
    uint r=loc.y;
    params+=r*3;
    uint n=params[0],k=params[1],mode=params[2];
    scores+=r*(mode==1?16384:131072);out+=r*(mode==1?16384:512);
    if(mode==2)candidates+=r*16384;
    threadgroup uint hits[32],ties[32];
    uint need=cut[r].y;
    uint span=(n+1023)/1024;
    uint start=warp*32*span, stop=min(n,start+32*span);
    uint threshold=cut[r].x,gt=0,eq=0;
    for(uint j=start+lane;j<stop;j+=32){
        uint x=scoreRank(scores[j]);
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
        uint value=j<n?scoreRank(scores[j]):0;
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
