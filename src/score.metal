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
kernel void scoreRows(device const bfloat* q, device const uchar* k,
  device const float* weight,device const int* slots,constant int *shape,device float* scores,
  uint group[[threadgroup_position_in_grid]],uint lane[[thread_index_in_simdgroup]],
  uint warp[[simdgroup_index_in_threadgroup]],uint tid[[thread_index_in_threadgroup]]){
    uint r=((lane>>2)&4)|((lane>>1)&3);
    uint col=((lane>>1)&4)|((lane&1)<<1);
    uint begin=group*8;
    uint total=uint(shape[1]), width=uint(shape[2]);
    bool narrow=width<total;
    int rows[2];
    for(uint j=0;j<2;j++){
        uint ix=begin+col+j;
        int id=ix<width?(narrow?slots[ix]:int(ix)):-1;
        rows[j]=uint(id)<total?id:-1;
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
