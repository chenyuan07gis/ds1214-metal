#include <metal_stdlib>
using namespace metal;
using bfloat16_t=bfloat;
using float16_t=half;

constant float FP4_VALUES[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
inline float e8m0(uchar s) { return s == 0 ? 0x1p-127f : as_type<float>(uint(s) << 23); }
inline float e4m3(uint code) {
    const uint a = code & 127u, e = a >> 3, m = a & 7u;
    const float v = e == 0 ? float(m) * 0x1p-9f : as_type<float>(((e + 120u) << 23) | (m << 20));
    return (code & 128u) ? -v : v;
}
// act_quant scale for an amax already floored at 1e-4 (kernel.py fast_round_scale).
inline float act_scale(float amax) {
    const uint b = as_type<uint>(amax * (1.0f / 448.0f));
    const int e = int((b >> 23) & 0xFFu) - 127 + int((b & 0x7FFFFFu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}
// E4M3FN round-to-nearest-even of a value already clamped to [-448, 448].
inline float round_e4m3(float v) {
    const float a = abs(v);
    const int step_e = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}
// One act_quant(inplace) element: x / s clamped, cast to fp8, times s, cast to bf16.
inline float act_quant_value(float x, float s) {
    return float(bfloat16_t(round_e4m3(clamp(x / s, -448.0f, 448.0f)) * s));
}
inline void store_aq(device float& dst, float v) { dst = v; }
inline void store_aq(device bfloat16_t& dst, float v) { dst = bfloat16_t(v); }
// Exact FP8 E4M3 / FP4 E2M1 decode via fp16 bit patterns: shifting the code's exponent and
// mantissa bits into an fp16 encoding gives value * 2^-8 (E4M3) or value * 2^-14 (E2M1) for
// normal and subnormal codes alike. Products with act_quant-ed inputs (<= 4 significant bits,
// magnitude >= 2^-31) are exact in fp32 either way, and multiplying the group partial by 2^8 /
// 2^14 before the e8m0 scale is exact (no overflow or underflow at these magnitudes), so the
// per-group partial equals the reference's partial * scale for the same summation order.
// Codes are decoded two at a time: two codes 16 bits apart in a packed word become the two
// fp16 halves of one half2 with the same 32-bit masks and shifts, half the integer work of
// decoding them one by one (decode issue bounds these GEMVs: B=1..8 decode +4..9%).
// v[j] = E2M1 code j (bits 4j..4j+3) of p, times 2^-14.
inline void fp4_decode8(uint p, thread float* v) {
    for (int j = 0; j < 4; ++j) {
        const uint q = p >> (4 * j);
        const float2 f = float2(as_type<half2>(((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9)));
        v[j] = f.x; v[j + 4] = f.y;
    }
}
// v[j] = E4M3 code j (bits 8j..8j+7) of p, times 2^-8.
inline void fp8_decode4(uint p, thread float* v) {
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    v[0] = f02.x; v[1] = f13.x; v[2] = f02.y; v[3] = f13.y;
}

kernel void B6(device const float *PV_all [[buffer(0)]], device const float *DEN_all [[buffer(1)]], device const float *BMAX_all [[buffer(2)]], device const float *sink [[buffer(3)]], device const int *meta_all [[buffer(4)]], device const float *cosv_all [[buffer(5)]], device const float *sinv_all [[buffer(6)]], device bfloat *oq_all [[buffer(7)]], uint3 thread_position_in_grid [[thread_position_in_grid]]){
constexpr int NH=64;
constexpr int HD=512;
constexpr int RD=64;
constexpr int TPG=1024;
uint row=thread_position_in_grid.y;
    meta_all+=row*9; uint stride=meta_all[7]*64;
    PV_all+=row*stride*512; DEN_all+=row*stride; BMAX_all+=row*stride;
    cosv_all+=row*32; sinv_all+=row*32; oq_all+=row*32768;
// Scale each local attention result back into the running frame in chronological order.
uint i=thread_position_in_grid.x, h=i/512, d=i%512;
uint blocks=uint(meta_all[4]);
uint headStart=h*uint(meta_all[7]);
float peak=-1e30f, sum=0.f, value=0.f;
for(uint j=0;j<blocks;++j){
    uint r=headStart+j;
    float p=BMAX_all[r];
    if(p<=-1e29f)continue;
    float next=max(p,peak);
    float oldWeight=peak>-1e29f?exp(peak-next):0.f, weight=exp(p-next);
    sum=sum*oldWeight+DEN_all[r]*weight;
    value=value*oldWeight+PV_all[r*512+d]*weight;
    peak=next;
}
float x=float(bfloat(value/(sum+exp(sink[h]-peak))));
float y=simd_shuffle_xor(x,1u);
if(d>=448){
    uint at=(d-448)/2;
    float a=(i&1)?y:x, b=(i&1)?x:y;
    float cs=cosv_all[at],sn=-sinv_all[at];
    x=float(bfloat((i&1)?a*sn+b*cs:a*cs-b*sn));
}
float scale=act_scale(max(simd_max(abs(x)),1.e-4f));
oq_all[i]=bfloat(act_quant_value(x,scale));

}
