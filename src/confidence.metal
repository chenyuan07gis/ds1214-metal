#include <metal_stdlib>
using namespace metal;

// Pre-RMS draft hidden state concatenated with the previous token's
// Markov embedding. Compute the checkpoint's 5376-to-1 projection.
kernel void draftTrust(device const bfloat *hidden,device const bfloat *embedding,
                       device const bfloat *weights,device float *out,
                       uint tid[[thread_index_in_threadgroup]],
                       uint lane[[thread_index_in_simdgroup]],
                       uint warp[[simdgroup_index_in_threadgroup]]){
    float dot=0;
    for(uint i=tid;i<5120;i+=256)
        dot=fma(float(hidden[i]),float(weights[i]),dot);
    dot=fma(float(embedding[tid]),float(weights[5120+tid]),dot);
    threadgroup float partial[8];
    float value=simd_sum(dot);
    if(!lane)partial[warp]=value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp){
        float sum=simd_sum(lane<8?partial[lane]:0.f);
        if(!lane)out[0]=1.f/(1.f+metal::precise::exp(-sum));
    }
}

// Two passes over disjoint 512-column vocabulary tiles. Reduce exact
// maxima and their lowest token IDs. Only the draft needs softmax mass.
struct Vote {float score;uint id; float sum;};
inline Vote reduceTile(float value,uint index,float mass,bool soft,
     threadgroup Vote *tmp,uint tid,uint lane,uint warp){
    float mx=simd_max(value);
    uint winner=simd_min(value==mx?index:129280u);
    float s=soft?simd_sum(mass*metal::precise::exp(value-mx)):0.f;
    if(!lane) tmp[warp]=Vote{mx,winner,s};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Vote v=tmp[lane&7];
    float best=simd_max(v.score);
    uint id=simd_min(v.score==best?v.id:129280u);
    float total=soft?simd_sum(lane<8?v.sum*metal::precise::exp(v.score-best):0.f):0.f;
    return Vote{best,id,total};
}
kernel void voteTiles(device const float *logits,device const float *bias,constant uint& draft,
   device Vote *dst,uint2 tile[[threadgroup_position_in_grid]],uint tid[[thread_index_in_threadgroup]],
   uint lane[[thread_index_in_simdgroup]],uint warp[[simdgroup_index_in_threadgroup]]) {
    uint i=tile.x*512+tid;
    logits+=tile.y*129280;
    float a=logits[i]+(draft?bias[i]:0.f);
    float b=i+256<129280?logits[i+256]+(draft?bias[i+256]:0.f):-INFINITY;
    float peak=max(a,b);
    float mass=draft?1.f+metal::precise::exp(min(a,b)-peak):0.f;
    threadgroup Vote partial[8];
    Vote v=reduceTile(peak,a>=b?i:i+256,mass,draft!=0,partial,tid,lane,warp);
    if(!tid)dst[tile.y*253+tile.x]=v;
}
kernel void voteFinal(device const Vote *src,constant uint& draft,device uint *output,
    device float *conf,uint row[[threadgroup_position_in_grid]],uint tid[[thread_index_in_threadgroup]],
    uint lane[[thread_index_in_simdgroup]],uint warp[[simdgroup_index_in_threadgroup]]) {
    Vote x=tid<253?src[253*row+tid]:Vote{-INFINITY,129280,0.f};
    threadgroup Vote partial[8];
    Vote v=reduceTile(x.score,x.id,x.sum,draft!=0,partial,tid,lane,warp);
    if(!tid){output[row]=v.id;if(draft)conf[row]=1.f/v.sum;}
}
