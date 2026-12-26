#include <metal_stdlib>
using namespace metal;
// E4M3 -> two halfs per instruction pair, with the exponent bias left
// shifted. Restore the factor of 256 only after the eight-term sum.
inline half2 unpackEven(uint x){
    return as_type<half2>(((x&0x00800080u)<<8)|((x&0x007F007Fu)<<7));
}
template<int K,int N,int R>
inline void projectRows(const device bfloat *x,const device uint *w,const device uchar *sc,
                        uint row,uint lane,thread float *acc){
    for(int z=0;z<N*R;z++)acc[z]=0;
    for(uint k=8*lane;k<K;k+=256){
        half2 values[R][4];
        float factor[R];
        for(int r=0;r<R;r++){
            auto p=w+(row+r)*(K/4)+k/4;
            uint lo=p[0],hi=p[1];
            values[r][0]=unpackEven(lo);
            values[r][1]=unpackEven(lo>>8);
            values[r][2]=unpackEven(hi);
            values[r][3]=unpackEven(hi>>8);
            uint e=sc[(row+r)*(K/32)+k/32];
            factor[r]=e==0?0x1p-127f:as_type<float>(e<<23);
        }
        for(int b=0;b<N;b++){
            auto v=x+b*K+k;
            for(int r=0;r<R;r++){
                float dot=0;
                for(int j=0;j<8;j++){
                    half2 t=values[r][(j/4)*2+(j&1)];
                    dot+=float(v[j])*float(t[(j>>1)&1]);
                }
                acc[r*N+b]+=(dot*256.f)*factor[r];
            }
        }
    }
    for(int z=0;z<N*R;z++)acc[z]=simd_sum(acc[z]);
}
kernel void L2_2_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=2;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L2_2_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=2;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L2_3_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=3;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L2_3_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=3;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L2_4_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=4;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L2_4_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=4;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L2_5_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=5;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L2_5_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=5;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L2_6_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=6;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L2_6_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=1280;
constexpr int NB_ROWS=512;
constexpr int K=5120;
constexpr int NB=6;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L4_2_2(device const bfloat *x [[buffer(0)]], device const uint *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], device const float *bi [[buffer(3)]], device const float *cosv [[buffer(4)]], device const float *sinv [[buffer(5)]], device bfloat *y [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int N=32768;
constexpr int K=1280;
constexpr int HD=512;
constexpr int RD=64;
constexpr int NB=2;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    projectRows<K,NB,R>(x,w,sc,row,lane,a);
        if(lane<NB*(R/2)){
            uint b=lane/(R/2),r=2*(lane%(R/2)),c=row+r;
            float v=float(bfloat(a[r*NB+b])),t=float(bfloat(a[(r+1)*NB+b]));
            if(c%512>=448){
                uint p=b*32+(c%512-448)/2;
                float cs=cosv[p],sn=sinv[p];
                float rot=v*cs-t*sn;
                t=v*sn+t*cs;v=rot;
            }
            y[b*32768+c]=bfloat(v);y[b*32768+c+1]=bfloat(t);
        }

}
kernel void L4_2_4(device const bfloat *x [[buffer(0)]], device const uint *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], device const float *bi [[buffer(3)]], device const float *cosv [[buffer(4)]], device const float *sinv [[buffer(5)]], device bfloat *y [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int N=32768;
constexpr int K=1280;
constexpr int HD=512;
constexpr int RD=64;
constexpr int NB=2;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    projectRows<K,NB,R>(x,w,sc,row,lane,a);
        if(lane<NB*(R/2)){
            uint b=lane/(R/2),r=2*(lane%(R/2)),c=row+r;
            float v=float(bfloat(a[r*NB+b])),t=float(bfloat(a[(r+1)*NB+b]));
            if(c%512>=448){
                uint p=b*32+(c%512-448)/2;
                float cs=cosv[p],sn=sinv[p];
                float rot=v*cs-t*sn;
                t=v*sn+t*cs;v=rot;
            }
            y[b*32768+c]=bfloat(v);y[b*32768+c+1]=bfloat(t);
        }

}
kernel void L4_3_2(device const bfloat *x [[buffer(0)]], device const uint *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], device const float *bi [[buffer(3)]], device const float *cosv [[buffer(4)]], device const float *sinv [[buffer(5)]], device bfloat *y [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int N=32768;
constexpr int K=1280;
constexpr int HD=512;
constexpr int RD=64;
constexpr int NB=3;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    projectRows<K,NB,R>(x,w,sc,row,lane,a);
        if(lane<NB*(R/2)){
            uint b=lane/(R/2),r=2*(lane%(R/2)),c=row+r;
            float v=float(bfloat(a[r*NB+b])),t=float(bfloat(a[(r+1)*NB+b]));
            if(c%512>=448){
                uint p=b*32+(c%512-448)/2;
                float cs=cosv[p],sn=sinv[p];
                float rot=v*cs-t*sn;
                t=v*sn+t*cs;v=rot;
            }
            y[b*32768+c]=bfloat(v);y[b*32768+c+1]=bfloat(t);
        }

}
kernel void L4_3_4(device const bfloat *x [[buffer(0)]], device const uint *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], device const float *bi [[buffer(3)]], device const float *cosv [[buffer(4)]], device const float *sinv [[buffer(5)]], device bfloat *y [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int N=32768;
constexpr int K=1280;
constexpr int HD=512;
constexpr int RD=64;
constexpr int NB=3;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    projectRows<K,NB,R>(x,w,sc,row,lane,a);
        if(lane<NB*(R/2)){
            uint b=lane/(R/2),r=2*(lane%(R/2)),c=row+r;
            float v=float(bfloat(a[r*NB+b])),t=float(bfloat(a[(r+1)*NB+b]));
            if(c%512>=448){
                uint p=b*32+(c%512-448)/2;
                float cs=cosv[p],sn=sinv[p];
                float rot=v*cs-t*sn;
                t=v*sn+t*cs;v=rot;
            }
            y[b*32768+c]=bfloat(v);y[b*32768+c+1]=bfloat(t);
        }

}
kernel void L4_4_2(device const bfloat *x [[buffer(0)]], device const uint *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], device const float *bi [[buffer(3)]], device const float *cosv [[buffer(4)]], device const float *sinv [[buffer(5)]], device bfloat *y [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int N=32768;
constexpr int K=1280;
constexpr int HD=512;
constexpr int RD=64;
constexpr int NB=4;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    projectRows<K,NB,R>(x,w,sc,row,lane,a);
        if(lane<NB*(R/2)){
            uint b=lane/(R/2),r=2*(lane%(R/2)),c=row+r;
            float v=float(bfloat(a[r*NB+b])),t=float(bfloat(a[(r+1)*NB+b]));
            if(c%512>=448){
                uint p=b*32+(c%512-448)/2;
                float cs=cosv[p],sn=sinv[p];
                float rot=v*cs-t*sn;
                t=v*sn+t*cs;v=rot;
            }
            y[b*32768+c]=bfloat(v);y[b*32768+c+1]=bfloat(t);
        }

}
kernel void L4_4_4(device const bfloat *x [[buffer(0)]], device const uint *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], device const float *bi [[buffer(3)]], device const float *cosv [[buffer(4)]], device const float *sinv [[buffer(5)]], device bfloat *y [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int N=32768;
constexpr int K=1280;
constexpr int HD=512;
constexpr int RD=64;
constexpr int NB=4;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    projectRows<K,NB,R>(x,w,sc,row,lane,a);
        if(lane<NB*(R/2)){
            uint b=lane/(R/2),r=2*(lane%(R/2)),c=row+r;
            float v=float(bfloat(a[r*NB+b])),t=float(bfloat(a[(r+1)*NB+b]));
            if(c%512>=448){
                uint p=b*32+(c%512-448)/2;
                float cs=cosv[p],sn=sinv[p];
                float rot=v*cs-t*sn;
                t=v*sn+t*cs;v=rot;
            }
            y[b*32768+c]=bfloat(v);y[b*32768+c+1]=bfloat(t);
        }

}
kernel void L4_5_2(device const bfloat *x [[buffer(0)]], device const uint *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], device const float *bi [[buffer(3)]], device const float *cosv [[buffer(4)]], device const float *sinv [[buffer(5)]], device bfloat *y [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int N=32768;
constexpr int K=1280;
constexpr int HD=512;
constexpr int RD=64;
constexpr int NB=5;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    projectRows<K,NB,R>(x,w,sc,row,lane,a);
        if(lane<NB*(R/2)){
            uint b=lane/(R/2),r=2*(lane%(R/2)),c=row+r;
            float v=float(bfloat(a[r*NB+b])),t=float(bfloat(a[(r+1)*NB+b]));
            if(c%512>=448){
                uint p=b*32+(c%512-448)/2;
                float cs=cosv[p],sn=sinv[p];
                float rot=v*cs-t*sn;
                t=v*sn+t*cs;v=rot;
            }
            y[b*32768+c]=bfloat(v);y[b*32768+c+1]=bfloat(t);
        }

}
kernel void L4_5_4(device const bfloat *x [[buffer(0)]], device const uint *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], device const float *bi [[buffer(3)]], device const float *cosv [[buffer(4)]], device const float *sinv [[buffer(5)]], device bfloat *y [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int N=32768;
constexpr int K=1280;
constexpr int HD=512;
constexpr int RD=64;
constexpr int NB=5;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    projectRows<K,NB,R>(x,w,sc,row,lane,a);
        if(lane<NB*(R/2)){
            uint b=lane/(R/2),r=2*(lane%(R/2)),c=row+r;
            float v=float(bfloat(a[r*NB+b])),t=float(bfloat(a[(r+1)*NB+b]));
            if(c%512>=448){
                uint p=b*32+(c%512-448)/2;
                float cs=cosv[p],sn=sinv[p];
                float rot=v*cs-t*sn;
                t=v*sn+t*cs;v=rot;
            }
            y[b*32768+c]=bfloat(v);y[b*32768+c+1]=bfloat(t);
        }

}
kernel void L4_6_2(device const bfloat *x [[buffer(0)]], device const uint *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], device const float *bi [[buffer(3)]], device const float *cosv [[buffer(4)]], device const float *sinv [[buffer(5)]], device bfloat *y [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int N=32768;
constexpr int K=1280;
constexpr int HD=512;
constexpr int RD=64;
constexpr int NB=6;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    projectRows<K,NB,R>(x,w,sc,row,lane,a);
        if(lane<NB*(R/2)){
            uint b=lane/(R/2),r=2*(lane%(R/2)),c=row+r;
            float v=float(bfloat(a[r*NB+b])),t=float(bfloat(a[(r+1)*NB+b]));
            if(c%512>=448){
                uint p=b*32+(c%512-448)/2;
                float cs=cosv[p],sn=sinv[p];
                float rot=v*cs-t*sn;
                t=v*sn+t*cs;v=rot;
            }
            y[b*32768+c]=bfloat(v);y[b*32768+c+1]=bfloat(t);
        }

}
kernel void L4_6_4(device const bfloat *x [[buffer(0)]], device const uint *w [[buffer(1)]], device const uchar *sc [[buffer(2)]], device const float *bi [[buffer(3)]], device const float *cosv [[buffer(4)]], device const float *sinv [[buffer(5)]], device bfloat *y [[buffer(6)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int N=32768;
constexpr int K=1280;
constexpr int HD=512;
constexpr int RD=64;
constexpr int NB=6;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    projectRows<K,NB,R>(x,w,sc,row,lane,a);
        if(lane<NB*(R/2)){
            uint b=lane/(R/2),r=2*(lane%(R/2)),c=row+r;
            float v=float(bfloat(a[r*NB+b])),t=float(bfloat(a[(r+1)*NB+b]));
            if(c%512>=448){
                uint p=b*32+(c%512-448)/2;
                float cs=cosv[p],sn=sinv[p];
                float rot=v*cs-t*sn;
                t=v*sn+t*cs;v=rot;
            }
            y[b*32768+c]=bfloat(v);y[b*32768+c+1]=bfloat(t);
        }

}
kernel void L8_2_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=2;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L8_2_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=2;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L8_3_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=3;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L8_3_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=3;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L8_4_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=4;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L8_4_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=4;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L8_5_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=5;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L8_5_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=5;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L8_6_2(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=6;
constexpr int R=2;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
kernel void L8_6_4(device const bfloat *x [[buffer(0)]], device const uint *wa [[buffer(1)]], device const uchar *sa [[buffer(2)]], device const float *ba [[buffer(3)]], device const uint *wb [[buffer(4)]], device const uchar *sb [[buffer(5)]], device const float *bb [[buffer(6)]], device bfloat *ya [[buffer(7)]], device bfloat *yb [[buffer(8)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
constexpr int NA=5120;
constexpr int NB_ROWS=0;
constexpr int K=8192;
constexpr int NB=6;
constexpr int R=4;

            const uint lane=thread_index_in_simdgroup;
            const uint row=(threadgroup_position_in_grid.x*2+simdgroup_index_in_threadgroup)*R;
            float a[R*NB];
                    if(row<NA){
            projectRows<K,NB,R>(x,wa,sa,row,lane,a);
            if(lane<NB*R)ya[(lane%NB)*NA+row+lane/NB]=bfloat(a[lane]);
        }else if(NB_ROWS>0){
            projectRows<K,NB,R>(x,wb,sb,row-NA,lane,a);
            if(lane<NB*R)yb[(lane%NB)*NB_ROWS+row-NA+lane/NB]=bfloat(a[lane]);
        }

}
