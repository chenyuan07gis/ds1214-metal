#include <metal_stdlib>
using namespace metal;
constant float fp4s[16]={0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6};
inline float unpack4(device const uint* words,device const uchar* exp,uint i){
    return float(bfloat(ldexp(fp4s[(words[i/8]>>(i%8*4))&15],int(exp[i/32])-127)));
}
kernel void packQ(device const uint *words,device const uchar *scales,device uint *Q,device bfloat *S,device bfloat *B,constant int &BITS,uint3 thread_position_in_grid[[thread_position_in_grid]]){
    constexpr int STEPS=4;
    uint tid=thread_position_in_grid.x;
    uint g=tid/32, lane=tid%32, i=g*64+lane;
    float a=unpack4(words,scales,i),b=unpack4(words,scales,i+32);
    float lo=simd_min(min(a,b)), hi=simd_max(max(a,b));
    float mean=simd_sum(a+b)*(1.f/64.f);
    float best=INFINITY, bs=1.f, bz=0.f, ca=0.f, cb=0.f;
    float levels=float((1<<BITS)-1);
    for(int seed=0;seed<2;seed++){
        float shrink=seed==0?1.f:0.70f;
        float s=max((hi-lo)*shrink/levels,1e-20f);
        float z=lo*shrink+mean*(1.f-shrink);
        for(int it=0;it<STEPS;it++){
            s=float(bfloat(s)); z=float(bfloat(z));
            float ia=clamp(rint((a-z)/s),0.f,levels);
            float ib=clamp(rint((b-z)/s),0.f,levels);
            float da=a-(ia*s+z), db=b-(ib*s+z);
            float loss=simd_sum(da*da+db*db);
            if(loss<best){best=loss;bs=s;bz=z;ca=ia;cb=ib;}
            float u=simd_sum(ia+ib)*(1.f/64.f);
            float d=simd_sum(ia*ia+ib*ib)-64.f*u*u;
            float xy=simd_sum(ia*a+ib*b)-64.f*u*mean;
            s=(d>0.f)?max(xy/d,1e-20f):1.f;
            z=mean-u*s;
        }
    }
    if(lane==0){S[g]=bfloat(bs); B[g]=bfloat(bz);}
    // Pack 32 consecutive codes in BITS little-endian uints using SIMD OR.
    for(int halfgroup=0;halfgroup<2;halfgroup++){
        uint c=uint(halfgroup==0?ca:cb), pos=lane*BITS;
        for(int word=0;word<BITS;word++){
            int shift=int(pos)-word*32;
            uint val=0;
            if(shift>=0 && shift<32)val=c<<uint(shift);
            if(shift<0 && shift> -BITS)val=c>>uint(-shift);
            uint packed=simd_sum(val);
            if(lane==0)Q[(2*g+halfgroup)*BITS+word]=packed;
        }
    }
}
kernel void prepare(device const bfloat *embed,device bfloat *state,device float *pre,uint i[[thread_position_in_grid]]){
 state[i]=embed[i%5120];if(i<4)pre[i]=i==0?1.f:0.f;
}
kernel void rows8(device const uchar *codes,device const uchar *scales,device bfloat *out,uint i[[thread_position_in_grid]]){
 uint c=codes[i], v=c&127u;
 float val=(v<8)?float(v)*0x1p-9f:ldexp(1.f+float(v%8)*.125f,int(v/8)-7);
 out[i]=bfloat(ldexp((c&128)?-val:val,int(scales[i/32])-127));
}
kernel void mergeHC(device const bfloat *a,device const float *p,device bfloat *b,uint i[[thread_position_in_grid]]){
 float v=0;for(uint j=0;j<4;j++){volatile float product=float(a[j*5120+i])*p[j];v+=product;}b[i]=bfloat(v);
}
kernel void rms(device const bfloat *x,device const bfloat *w,device bfloat *y,constant uint &n,uint t[[thread_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]],uint warp[[simdgroup_index_in_threadgroup]]){
 threadgroup float partial[32];
 float z=0;
 for(uint r=t*4;r<n;r+=4096)for(uint j=0;j<4;j++){float v=float(x[r+j]);z+=v*v;}
 z=simd_sum(z);if(!lane)partial[warp]=z;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float inv=metal::precise::rsqrt(simd_sum(partial[lane])*(1.f/float(n))+1.e-20f);
 for(uint i=t;i<n;i+=1024)y[i]=bfloat(float(x[i])*inv*float(w[i]));
}
kernel void linearBF(device const bfloat *x,device const bfloat *w,device float *out,
    constant uint &n,uint lane[[thread_index_in_simdgroup]],uint i[[thread_position_in_grid]]){
 uint row=i/32;
 float a=0;
 for(uint j=lane*4;j<n;j+=128)for(uint t=0;t<4;t++)a+=float(x[j+t])*float(w[row*n+j+t]);
 for(ushort i=16;i>0;i/=2)a+=simd_shuffle_down(a,i);if(!lane)out[row]=a;
}
kernel void castBF(device const float *x,device bfloat *y,uint i[[thread_position_in_grid]]){y[i]=bfloat(x[i]);}
kernel void compress2(device const float *a,device const float *b,device const float *c,device const float *d,device bfloat *out,uint i[[thread_position_in_grid]]){
 float m=max(b[i],d[i]), v=metal::precise::exp(b[i]-m),w=metal::precise::exp(d[i]-m);
 volatile float left=a[i]*(v/(v+w)),right=c[i]*(w/(v+w));out[i]=bfloat(left+right);
}
kernel void quantIndex(device const bfloat *x,device bfloat *y,uint i[[thread_position_in_grid]]){
 float v=float(x[i]);
 float m=max(simd_max(abs(v)),6.f*0x1p-126f);
 uint u=as_type<uint>(m*(1.f/6.f));
 float scale=as_type<float>(((u>>23)+uint((u&0x7fffffu)!=0))<<23);
 float z=abs(v)/scale;
 uint q=(z>0.25f)+(z>=0.75f)+(z>1.25f)+(z>=1.75f)+(z>2.5f)+(z>=3.5f)+(z>5.f);
 y[i]=bfloat(fp4s[q+(v<0?8:0)]*scale);
}
kernel void inject(device const bfloat *x,device const bfloat *kv,device const bfloat *qw,device const bfloat *kw,device bfloat *y,
    uint row[[threadgroup_position_in_grid]],uint t[[thread_index_in_threadgroup]],uint lane[[thread_index_in_simdgroup]],uint warp[[simdgroup_index_in_threadgroup]]){
 threadgroup float scratch[3][32];
 float a=0,b=0,c=0;
 for(uint z=row*5120+t*4;z<(row+1)*5120;z+=4096)for(uint j=0;j<4;j++){uint i=z+j;
    float u=float(x[i]),v=float(kv[i]);
    a+=u*u;b+=v*v;volatile float product=u*(float(qw[i])*float(kw[i]))*v;c+=product;
 }
 a=simd_sum(a); b=simd_sum(b); c=simd_sum(c);
 if(!lane){scratch[0][warp]=a;scratch[1][warp]=b;scratch[2][warp]=c;}
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float dot=simd_sum(scratch[2][lane])*(metal::precise::rsqrt(simd_sum(scratch[0][lane])*(1.f/5120.f)+1.e-20f)*metal::precise::rsqrt(simd_sum(scratch[1][lane])*(1.f/5120.f)+1.e-20f))*(1.f/metal::precise::sqrt(5120.f));
 float gate=1.f/(1.f+metal::precise::exp(metal::precise::sqrt(max(abs(dot),1.e-6f))));if(dot>=0)gate=1.f-gate;
 for(uint i=t;i<5120;i+=1024){volatile float v=gate*float(kv[20480+i]);y[row*5120+i]=bfloat(float(x[row*5120+i])+v);}
}
kernel void sequence(device int *ids,uint i[[thread_position_in_grid]]){ids[i]=int(i);}
kernel void checkpoint(device const bfloat *x,device bfloat *y,uint i[[thread_position_in_grid]]){y[i]=x[i];}
// The 512 and 128 element projections are reduced by one SIMD group.
// Four columns per lane per pass preserve the reference reduction order.
kernel void rmsShort(device const bfloat *x,device const bfloat *w,device bfloat *y,constant uint &n,uint t[[thread_index_in_simdgroup]]){
 float z=0;
 for(uint r=t*4;r<n;r+=128)for(uint j=0;j<4;j++){float v=float(x[r+j]);z+=v*v;}
 float inv=metal::precise::rsqrt(simd_sum(z)*(1.f/float(n))+1.e-20f);
 for(uint i=t;i<n;i+=32)y[i]=bfloat(float(x[i])*inv*float(w[i]));
}
// 32 head weights. Eight SIMD groups own interleaved 128-column stripes.
// Reduce stripes in ascending order before BF16 rounding.
kernel void indexWeights(device const bfloat* x,device const bfloat* w,device float* y,
    uint row[[threadgroup_position_in_grid]],uint lane[[thread_index_in_simdgroup]],
    uint warp[[simdgroup_index_in_threadgroup]]){
    threadgroup float stripe[8];
    float z=0;
    for(uint j=warp*128+lane*4;j<5120;j+=1024)
        for(uint t=0;t<4;t++)z+=float(x[j+t])*float(w[5120*row+j+t]);
    for(ushort k=16;k>0;k/=2)z+=simd_shuffle_down(z,k);
    if(!lane)stripe[warp]=z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!warp&&!lane){
        for(uint j=1;j<8;j++)z+=stripe[j];
        y[row]=float(bfloat(z))*(1.f/64.f);
    }
}
