#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// 4 SIMD groups x 8 heads x 8 keys. Decode only the two key columns
// needed by each fragment. No intermediate decoded key matrix.
constant float e2m1[16]={0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6};
inline float readkey(device const uchar *k,int row,uint d){
    if(row<0)return 0.f;
    const device uchar *r=k+size_t(row)*68;
    uint v=(r[d/2]>>(4*(d&1)))&15;
    return ldexp(e2m1[v],int(r[64+d/32])-127);
}
kernel void batchScore(device const bfloat* q, device const uchar* k,
  device const float* weight,device const int* slots,constant int *shape,device float* scores,
  uint2 tile[[threadgroup_position_in_grid]],uint lane[[thread_index_in_simdgroup]],
  uint warp[[simdgroup_index_in_threadgroup]],uint tid[[thread_index_in_threadgroup]]){
    uint r=((lane>>2)&4)|((lane>>1)&3);
    uint col=((lane>>1)&4)|((lane&1)<<1);
    uint group=tile.x, row=tile.y;
    shape+=row*6;
    q+=row*4096;weight+=row*32;slots+=row*16384;scores+=row*131072;
    uint begin=group*8;
    uint total=uint(shape[1]), width=uint(shape[2]);
    bool narrow=width<total;
    int rows[2];
    for(uint j=0;j<2;j++){
        uint ix=begin+col+j;
        int id=ix<width?(narrow?slots[ix]:int(ix)):-1;
        rows[j]=uint(id)<total?id:-1;
        if(shape[5] && id==int(total)-1)rows[j]=shape[5];
    }
    simdgroup_matrix<float,8,8> dots,left,right;
    dots.thread_elements()[0]=dots.thread_elements()[1]=0.f;
    const device bfloat* query=q+(warp*8+r)*128+col;
    for(uint d=0;d<128;d+=8){
        for(uint j=0;j<2;j++){
            left.thread_elements()[j]=float(query[d+j]);
            right.thread_elements()[j]=readkey(k,rows[j],d+r);
        }
        simdgroup_multiply_accumulate(dots,left,right,dots);
    }
    threadgroup float sums[32];
    for(uint j=0;j<2;j++){
        float x=float(bfloat(max(0.f,float(bfloat(dots.thread_elements()[j])))*weight[warp*8+r]));
        x+=simd_shuffle_xor(x,2);
        x+=simd_shuffle_xor(x,4);
        x+=simd_shuffle_xor(x,16);
        if(!r)sums[8*warp+col+j]=x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<8 && begin+tid<width){
        uint ix=begin+tid;
        float x=(sums[tid]+sums[16+tid])+(sums[8+tid]+sums[24+tid]);
        scores[ix]=(narrow&&uint(slots[ix])>=total)?-INFINITY:float(bfloat(x));
    }
}

// Long prefix decode. Scores have already been rounded to bf16. Preserve chronology on ties.
inline uint rank16(float x){
    if(x==0.f) return 32768u;
    uint v=as_type<uint>(x)>>16;
    return v^((v&32768u)?65535u:32768u);
}
kernel void reduceBatch(device const float *a,device float *out,constant uint *p,uint2 tile[[thread_position_in_grid]]){
    uint i=tile.x;
    p+=tile.y*3;a+=tile.y*131072;out+=tile.y*16384;
    uint count=p[0];
    if(i*8>=count)return;
    float m=a[i*8];
    for(uint j=1;j<8 && i*8+j<count;j++)m=max(m,a[i*8+j]);
    out[i]=(i*8+8>=count)?INFINITY:m;
}
kernel void batchSelect(device const float* scores,device const int* candidates,device int *out,
    constant uint *params,uint2 loc[[threadgroup_position_in_grid]],uint tid[[thread_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]],uint simd[[simdgroup_index_in_threadgroup]]){
    uint r=loc.y;
    params+=r*3;
    uint n=params[0],k=params[1],mode=params[2];
    scores+=r*(mode==1?16384:131072);out+=r*(mode==1?16384:512);
    if(mode==2)candidates+=r*16384;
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
