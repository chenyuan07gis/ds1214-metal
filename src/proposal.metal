#include <metal_stdlib>
using namespace metal;
kernel void tap(device const bfloat* state,device bfloat* taps,constant uint& level,uint2 t[[thread_position_in_grid]]){
    uint base=t.y*20480+t.x;
    float v=0;
    for(uint j=0;j<4;j++)v+=float(state[base+j*5120]);
    taps[t.y*15360+level*5120+t.x]=bfloat(v*0.25f);
}
kernel void markovEmbedding(device const uint* prev, device const bfloat* table,
    device bfloat* input,uint i[[thread_position_in_grid]]){
    input[i]=table[prev[0]*256+i];
}
// A complete vocabulary reduction. Smallest id wins ties. Only the draft
// computes a confidence, which changes the width, never the target decision.
kernel void greedy(device const float* logits,device const float* bias,constant uint& draft,
    device uint* outputs,device float* confidence,uint row[[threadgroup_position_in_grid]],
    uint tid[[thread_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]],
    uint warp[[simdgroup_index_in_threadgroup]]){
    threadgroup float values[32];
    threadgroup uint ids[32];
    logits+=row*129280;
    float high=-INFINITY;
    uint best=129280;
    for(uint i=tid;i<129280;i+=1024){
        float s=logits[i]+(draft?bias[i]:0.f);
        if(s>high){high=s;best=i;}
    }
    float m=simd_max(high);
    uint at=simd_min(high==m?best:129280u);
    if(!lane){values[warp]=m;ids[warp]=at;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float global=simd_max(values[lane]);
    uint tok=simd_min(global==values[lane]?ids[lane]:129280u);
    if(!tid)outputs[row]=tok;
    if(draft){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum=0;
        float second=-INFINITY; uint alt=129280;
        for(uint i=tid;i<129280;i+=1024){
            float score=logits[i]+bias[i];
            sum+=exp(score-global);
            if(draft==2 && i!=tok && score>second){second=score;alt=i;}
        }
        sum=simd_sum(sum);
        if(!lane)values[warp]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum=simd_sum(values[lane]);
        if(!tid)confidence[row]=1.f/sum;
        if(draft==2){
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float next=simd_max(second);
            uint other=simd_min(second==next?alt:129280u);
            if(!lane){values[warp]=next;ids[warp]=other;}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float score=simd_max(values[lane]);
            uint candidate=simd_min(values[lane]==score?ids[lane]:129280u);
            if(!tid){outputs[row+5]=candidate;confidence[row+5]=exp(score-global)/sum;}
        }
    }
}
kernel void slide(device const uint* oldKV,device const uint* tail,device uint* dst,
 constant uint* shape,uint t[[thread_position_in_grid]]){
    uint keep=shape[0],filled=shape[1],length=min(128u,filled+keep);
    uint j=t+(filled+keep-length)*132;
    if(t<length*132)dst[t]=j<filled*132?oldKV[j]:tail[j-filled*132];
}

// Optional, proposal-only correction. No target logits enter this path.
kernel void refineDraft(device float *bias,device const uint *proposed,
    constant uint *hint,constant uint &step,constant float &bonus,constant float &scale,
    uint i[[thread_position_in_grid]]) {
    float score=bias[i]*scale;
    if(step<hint[0] && i==hint[step+1]){
        bool same=true;
        for(uint j=0;j<step;j++)same=same && proposed[j]==hint[j+1];
        if(same)score+=bonus;
    }
    bias[i]=score;
}
