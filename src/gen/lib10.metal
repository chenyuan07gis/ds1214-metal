#include <metal_stdlib>
using namespace metal;
using bfloat16_t=bfloat;
using float16_t=half;

kernel void F18(device const bfloat *x [[buffer(0)]], device bfloat *y [[buffer(1)]], uint3 thread_position_in_grid [[thread_position_in_grid]]){
using T=bfloat;

    const uint i = thread_position_in_grid.x;
    uint n = 1;
    for (int dim = 0; dim < 1; ++dim) n *= 6144;
    const float v = i < n ? float(x[i]) : 0.0f;

    // DeepSeek-V4.1-Flash inference/kernel.py act_quant: amax = max(amax, 1e-4); the ue8m0
    // scale is fast_round_scale = 2^ceil(log2(amax * fp32(1/448))) taken from the product's
    // IEEE bits (exponent, +1 if any mantissa bit is set) rather than a transcendental log2.
    const float amax = max(simd_max(abs(v)), 1e-4f);
    const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int scale_exponent = int((scale_bits >> 23) & 0xFFu) - 127 + int((scale_bits & 0x7FFFFFu) != 0u);
    // Integer powers of two must be exact, including FP8 rounding ties.
    const float scale = as_type<float>(uint(scale_exponent + 127) << 23);
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float a = abs(scaled);
    // E4M3 grid step from the binade of a, read from its exponent bits (exact; a log2 can
    // misplace values just below a power of two). Subnormal grid below 2^-6 is 2^-9.
    const int step_exponent = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exponent + 127) << 23);

    const float q = sign(scaled) * min(rint(a / step) * step, 448.0f);
    if (i < n) y[i] = T(q * scale);

}

kernel void F43(device const bfloat *x [[buffer(0)]], device const float *cosv [[buffer(1)]], device const float *sinv [[buffer(2)]], device bfloat *y [[buffer(3)]], uint3 thread_position_in_grid [[thread_position_in_grid]]){
using T=bfloat;
constexpr int N=128;
constexpr int D=128;
constexpr int RD=64;
constexpr int L=1;
constexpr int ROW=128;
constexpr bool INVERSE=false;
constexpr bool QUANT=false;
constexpr bool HEADS_MAJOR=false;

    const uint i = thread_position_in_grid.x * 8;
    if (i >= uint(N)) return;
    uint src = i;
    if (HEADS_MAJOR) {
        const uint h = (i / D) % (ROW / D), l = (i / ROW) % L, b = i / (ROW * L);
        src = ((b * (ROW / D) + h) * L + l) * D + i % D;
    }
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = float(x[src + j]);
    const uint d = i % D;
    if (d >= uint(D - RD)) {
        const uint p = ((i / ROW) % L) * (RD / 2) + (d - (D - RD)) / 2;
        for (int j = 0; j < 8; j += 2) {
            const float cs = cosv[p + j / 2], sn = INVERSE ? -sinv[p + j / 2] : sinv[p + j / 2];
            const float a = v[j], b = v[j + 1];
            v[j] = float(T(a * cs - b * sn));
            v[j + 1] = float(T(a * sn + b * cs));
        }
    }
    if (!QUANT) {
        for (int j = 0; j < 8; ++j) y[i + j] = T(v[j]);
        return;
    }
    // act_quant (kernel.py): amax over the 32-group held by 4 adjacent lanes, ue8m0 scale,
    // E4M3 round to nearest even, as _SCALE / _ROUND above.
    float amax = 0.0f;
    for (int j = 0; j < 8; ++j) amax = max(amax, abs(v[j]));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    amax = max(max(amax, simd_shuffle_xor(amax, 2u)), 1e-4f);
    const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int scale_exponent = int((scale_bits >> 23) & 0xFFu) - 127 + int((scale_bits & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(scale_exponent + 127) << 23);
    for (int j = 0; j < 8; ++j) {
        const float scaled = clamp(v[j] / scale, -448.0f, 448.0f);
        const float a = abs(scaled);
        const int step_exponent = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
        const float step = as_type<float>(uint(step_exponent + 127) << 23);
        y[i + j] = T(sign(scaled) * min(rint(a / step) * step, 448.0f) * scale);
    }

}

kernel void F44(device const bfloat *x [[buffer(0)]], device uchar *y [[buffer(1)]], uint3 thread_position_in_grid [[thread_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
constexpr int D=128;
constexpr int BITS=4;
constexpr int G=32;
constexpr bool E4S=false;
constexpr int MIN_BITS=29360128;

 const uint d = thread_position_in_grid.x;
 const uint row = thread_position_in_grid.y;
 if (d >= D) return;
 const uint lane = thread_index_in_simdgroup;
 const float v = float(x[row * D + d]);
 auto power2 = [](int e) { return as_type<float>(uint(e + 127) << 23); };
 auto round8 = [&](float a) {
   float b = min(abs(a), 448.0f);
   // E4M3 binade from the exponent bits (exact), subnormal grid 2^-9 below 2^-6.
   int e = max(int((as_type<uint>(b) >> 23) & 255u) - 127 - 3, -9);
   float step = power2(e);
   return sign(a) * min(rint(b / step) * step, 448.0f);
 };
 auto code8 = [](float q) {
   uint b = as_type<uint>(q);
   uchar s = uchar((b >> 31) << 7);
   uint e = (b >> 23) & 255u;
   if (e <= 120u) return uchar(s | uchar(int(rint(abs(q) * 512.0f))));
   return uchar(s | uchar(((e - 120u) << 3) | ((b >> 20) & 7u)));
 };
 float amax = abs(v);
 for (uint offset = G / 2; offset > 0; offset >>= 1)
   amax = max(amax, simd_shuffle_xor(amax, offset));
 constexpr float limit = BITS == 8 ? 448.0f : 6.0f;
 amax = max(amax, as_type<float>(uint(MIN_BITS)));
 float scale;
 uchar sb;
 if (E4S) {
   // kernel.py fp4_quant_kernel: s = Cast(FP8, amax / fp4_max) -- a division, not * (1/6).
   scale = round8(amax / limit);
   sb = code8(scale);
 } else {
   // kernel.py fast_round_scale: 2^ceil(log2(amax * fp32(1/limit))) from the product's bits.
   const uint pb = as_type<uint>(amax * (1.0f / limit));
   int e = int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u);
   scale = power2(e);
   sb = uchar(e + 127);
 }
 float scaled = clamp(v / scale, -limit, limit);
 constexpr uint BYTES = D * BITS / 8;
 constexpr uint WIDTH = BYTES + D / G;
 if (BITS == 8) {
   y[row * WIDTH + d] = code8(round8(scaled));
 } else {
   float a = abs(scaled);
   uchar code = uchar(a > 0.25f) + uchar(a >= 0.75f) + uchar(a > 1.25f)
              + uchar(a >= 1.75f) + uchar(a > 2.5f) + uchar(a >= 3.5f)
              + uchar(a > 5.0f);
   code |= uchar(scaled < 0.0f) << 3;
   uint other = simd_shuffle_xor(uint(code), 1);
   if ((d & 1u) == 0u) y[row * WIDTH + d / 2] = code | uchar(other << 4);
 }
 if (lane % G == 0) y[row * WIDTH + BYTES + d / G] = sb;

}

kernel void F45(device const bfloat *x [[buffer(0)]], device bfloat *y [[buffer(1)]], uint3 thread_position_in_grid [[thread_position_in_grid]]){
using T=bfloat;

    const uint i = thread_position_in_grid.x;
    uint n = 1;
    for (int dim = 0; dim < 1; ++dim) n *= 1280;
    const float v = i < n ? float(x[i]) : 0.0f;

    // DeepSeek-V4.1-Flash inference/kernel.py act_quant: amax = max(amax, 1e-4); the ue8m0
    // scale is fast_round_scale = 2^ceil(log2(amax * fp32(1/448))) taken from the product's
    // IEEE bits (exponent, +1 if any mantissa bit is set) rather than a transcendental log2.
    const float amax = max(simd_max(abs(v)), 1e-4f);
    const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int scale_exponent = int((scale_bits >> 23) & 0xFFu) - 127 + int((scale_bits & 0x7FFFFFu) != 0u);
    // Integer powers of two must be exact, including FP8 rounding ties.
    const float scale = as_type<float>(uint(scale_exponent + 127) << 23);
    const float scaled = clamp(v / scale, -448.0f, 448.0f);
    const float a = abs(scaled);
    // E4M3 grid step from the binade of a, read from its exponent bits (exact; a log2 can
    // misplace values just below a power of two). Subnormal grid below 2^-6 is 2^-9.
    const int step_exponent = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_exponent + 127) << 23);

    const float q = sign(scaled) * min(rint(a / step) * step, 448.0f);
    if (i < n) y[i] = T(q * scale);

}

kernel void F47(device const bfloat *x [[buffer(0)]], device const float *cosv [[buffer(1)]], device const float *sinv [[buffer(2)]], device bfloat *y [[buffer(3)]], uint3 thread_position_in_grid [[thread_position_in_grid]]){
using T=bfloat;
constexpr int N=4096;
constexpr int D=128;
constexpr int RD=64;
constexpr int L=1;
constexpr int ROW=4096;
constexpr bool INVERSE=false;
constexpr bool QUANT=false;
constexpr bool HEADS_MAJOR=false;

    const uint i = thread_position_in_grid.x * 8;
    if (i >= uint(N)) return;
    uint src = i;
    if (HEADS_MAJOR) {
        const uint h = (i / D) % (ROW / D), l = (i / ROW) % L, b = i / (ROW * L);
        src = ((b * (ROW / D) + h) * L + l) * D + i % D;
    }
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = float(x[src + j]);
    const uint d = i % D;
    if (d >= uint(D - RD)) {
        const uint p = ((i / ROW) % L) * (RD / 2) + (d - (D - RD)) / 2;
        for (int j = 0; j < 8; j += 2) {
            const float cs = cosv[p + j / 2], sn = INVERSE ? -sinv[p + j / 2] : sinv[p + j / 2];
            const float a = v[j], b = v[j + 1];
            v[j] = float(T(a * cs - b * sn));
            v[j + 1] = float(T(a * sn + b * cs));
        }
    }
    if (!QUANT) {
        for (int j = 0; j < 8; ++j) y[i + j] = T(v[j]);
        return;
    }
    // act_quant (kernel.py): amax over the 32-group held by 4 adjacent lanes, ue8m0 scale,
    // E4M3 round to nearest even, as _SCALE / _ROUND above.
    float amax = 0.0f;
    for (int j = 0; j < 8; ++j) amax = max(amax, abs(v[j]));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    amax = max(max(amax, simd_shuffle_xor(amax, 2u)), 1e-4f);
    const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int scale_exponent = int((scale_bits >> 23) & 0xFFu) - 127 + int((scale_bits & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(scale_exponent + 127) << 23);
    for (int j = 0; j < 8; ++j) {
        const float scaled = clamp(v[j] / scale, -448.0f, 448.0f);
        const float a = abs(scaled);
        const int step_exponent = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
        const float step = as_type<float>(uint(step_exponent + 127) << 23);
        y[i + j] = T(sign(scaled) * min(rint(a / step) * step, 448.0f) * scale);
    }

}

kernel void F50(device const bfloat *x [[buffer(0)]], device const float *cosv [[buffer(1)]], device const float *sinv [[buffer(2)]], device bfloat *y [[buffer(3)]], uint3 thread_position_in_grid [[thread_position_in_grid]]){
using T=bfloat;
constexpr int N=512;
constexpr int D=512;
constexpr int RD=64;
constexpr int L=1;
constexpr int ROW=512;
constexpr bool INVERSE=false;
constexpr bool QUANT=false;
constexpr bool HEADS_MAJOR=false;

    const uint i = thread_position_in_grid.x * 8;
    if (i >= uint(N)) return;
    uint src = i;
    if (HEADS_MAJOR) {
        const uint h = (i / D) % (ROW / D), l = (i / ROW) % L, b = i / (ROW * L);
        src = ((b * (ROW / D) + h) * L + l) * D + i % D;
    }
    float v[8];
    for (int j = 0; j < 8; ++j) v[j] = float(x[src + j]);
    const uint d = i % D;
    if (d >= uint(D - RD)) {
        const uint p = ((i / ROW) % L) * (RD / 2) + (d - (D - RD)) / 2;
        for (int j = 0; j < 8; j += 2) {
            const float cs = cosv[p + j / 2], sn = INVERSE ? -sinv[p + j / 2] : sinv[p + j / 2];
            const float a = v[j], b = v[j + 1];
            v[j] = float(T(a * cs - b * sn));
            v[j + 1] = float(T(a * sn + b * cs));
        }
    }
    if (!QUANT) {
        for (int j = 0; j < 8; ++j) y[i + j] = T(v[j]);
        return;
    }
    // act_quant (kernel.py): amax over the 32-group held by 4 adjacent lanes, ue8m0 scale,
    // E4M3 round to nearest even, as _SCALE / _ROUND above.
    float amax = 0.0f;
    for (int j = 0; j < 8; ++j) amax = max(amax, abs(v[j]));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    amax = max(max(amax, simd_shuffle_xor(amax, 2u)), 1e-4f);
    const uint scale_bits = as_type<uint>(amax * (1.0f / 448.0f));
    const int scale_exponent = int((scale_bits >> 23) & 0xFFu) - 127 + int((scale_bits & 0x7FFFFFu) != 0u);
    const float scale = as_type<float>(uint(scale_exponent + 127) << 23);
    for (int j = 0; j < 8; ++j) {
        const float scaled = clamp(v[j] / scale, -448.0f, 448.0f);
        const float a = abs(scaled);
        const int step_exponent = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
        const float step = as_type<float>(uint(step_exponent + 127) << 23);
        y[i + j] = T(sign(scaled) * min(rint(a / step) * step, 448.0f) * scale);
    }

}

kernel void F51(device const bfloat *x [[buffer(0)]], device uchar *y [[buffer(1)]], uint3 thread_position_in_grid [[thread_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
constexpr int D=512;
constexpr int BITS=4;
constexpr int G=16;
constexpr bool E4S=true;
constexpr int MIN_BITS=1010827264;

 const uint d = thread_position_in_grid.x;
 const uint row = thread_position_in_grid.y;
 if (d >= D) return;
 const uint lane = thread_index_in_simdgroup;
 const float v = float(x[row * D + d]);
 auto power2 = [](int e) { return as_type<float>(uint(e + 127) << 23); };
 auto round8 = [&](float a) {
   float b = min(abs(a), 448.0f);
   // E4M3 binade from the exponent bits (exact), subnormal grid 2^-9 below 2^-6.
   int e = max(int((as_type<uint>(b) >> 23) & 255u) - 127 - 3, -9);
   float step = power2(e);
   return sign(a) * min(rint(b / step) * step, 448.0f);
 };
 auto code8 = [](float q) {
   uint b = as_type<uint>(q);
   uchar s = uchar((b >> 31) << 7);
   uint e = (b >> 23) & 255u;
   if (e <= 120u) return uchar(s | uchar(int(rint(abs(q) * 512.0f))));
   return uchar(s | uchar(((e - 120u) << 3) | ((b >> 20) & 7u)));
 };
 float amax = abs(v);
 for (uint offset = G / 2; offset > 0; offset >>= 1)
   amax = max(amax, simd_shuffle_xor(amax, offset));
 constexpr float limit = BITS == 8 ? 448.0f : 6.0f;
 amax = max(amax, as_type<float>(uint(MIN_BITS)));
 float scale;
 uchar sb;
 if (E4S) {
   // kernel.py fp4_quant_kernel: s = Cast(FP8, amax / fp4_max) -- a division, not * (1/6).
   scale = round8(amax / limit);
   sb = code8(scale);
 } else {
   // kernel.py fast_round_scale: 2^ceil(log2(amax * fp32(1/limit))) from the product's bits.
   const uint pb = as_type<uint>(amax * (1.0f / limit));
   int e = int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u);
   scale = power2(e);
   sb = uchar(e + 127);
 }
 float scaled = clamp(v / scale, -limit, limit);
 constexpr uint BYTES = D * BITS / 8;
 constexpr uint WIDTH = BYTES + D / G;
 if (BITS == 8) {
   y[row * WIDTH + d] = code8(round8(scaled));
 } else {
   float a = abs(scaled);
   uchar code = uchar(a > 0.25f) + uchar(a >= 0.75f) + uchar(a > 1.25f)
              + uchar(a >= 1.75f) + uchar(a > 2.5f) + uchar(a >= 3.5f)
              + uchar(a > 5.0f);
   code |= uchar(scaled < 0.0f) << 3;
   uint other = simd_shuffle_xor(uint(code), 1);
   if ((d & 1u) == 0u) y[row * WIDTH + d / 2] = code | uchar(other << 4);
 }
 if (lane % G == 0) y[row * WIDTH + BYTES + d / G] = sb;

}
