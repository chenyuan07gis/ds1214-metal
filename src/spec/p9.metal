#include <metal_stdlib>
using namespace metal;
using bfloat16_t=bfloat;
using float16_t=half;

inline float v41_fp8_e4m3(uchar bits) {
    ushort v = bits & 127;
    ushort sign_bit = ((ushort)((bits >> 7) & 1)) << 15;
    ushort u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    half scaled = converted * 256.0;
    return static_cast<float>(scaled);
}
inline float v41_e8m0(uchar bits) {
    uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
    return as_type<float>(out);
}
// MLX qdot for 8-bit values, kept as a separate function like the original.
inline float v41_qdot8(
    const device uint8_t* w, const thread float* x_thread, float scale) {
    float accum = 0;
    for (int i = 0; i < 8; i++) {
        accum += x_thread[i] * v41_fp8_e4m3(w[i]);
    }
    return scale * accum;
}

kernel void B19_2(device const uint *w [[buffer(0)]], device const uchar *scales [[buffer(1)]], device const bfloat *x [[buffer(2)]], device bfloat *y [[buffer(3)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
using T=bfloat;
constexpr int K=6144;
constexpr int N=25600;
constexpr int M=2;

    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int out_row = tid.y * 2 + simd_gid;
    const device uint8_t* ws =
        (const device uint8_t*)w + size_t(out_row) * K + simd_lid * 8;
    const device uint8_t* sl = scales + size_t(out_row) * G + simd_lid / 4;
    const device T* xp = x + simd_lid * 8;
    float result[M];
    for (int v = 0; v < M; v++) result[v] = 0;
    for (int k = 0; k < K; k += 256) {
        const float s = v41_e8m0(sl[0]);
        for (int v = 0; v < M; v++) {
            float x_thread[8];
            for (int i = 0; i < 8; i++) x_thread[i] = xp[v * K + i];
            result[v] += v41_qdot8(ws, x_thread, s);
        }
        ws += 256;
        sl += 8;
        xp += 256;
    }
    for (int v = 0; v < M; v++) {
        const float r = simd_sum(result[v]);
        if (simd_lid == 0) y[v * N + out_row] = static_cast<T>(r);
    }

}

kernel void B19_3(device const uint *w [[buffer(0)]], device const uchar *scales [[buffer(1)]], device const bfloat *x [[buffer(2)]], device bfloat *y [[buffer(3)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
using T=bfloat;
constexpr int K=6144;
constexpr int N=25600;
constexpr int M=3;

    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int out_row = tid.y * 2 + simd_gid;
    const device uint8_t* ws =
        (const device uint8_t*)w + size_t(out_row) * K + simd_lid * 8;
    const device uint8_t* sl = scales + size_t(out_row) * G + simd_lid / 4;
    const device T* xp = x + simd_lid * 8;
    float result[M];
    for (int v = 0; v < M; v++) result[v] = 0;
    for (int k = 0; k < K; k += 256) {
        const float s = v41_e8m0(sl[0]);
        for (int v = 0; v < M; v++) {
            float x_thread[8];
            for (int i = 0; i < 8; i++) x_thread[i] = xp[v * K + i];
            result[v] += v41_qdot8(ws, x_thread, s);
        }
        ws += 256;
        sl += 8;
        xp += 256;
    }
    for (int v = 0; v < M; v++) {
        const float r = simd_sum(result[v]);
        if (simd_lid == 0) y[v * N + out_row] = static_cast<T>(r);
    }

}

kernel void B19_4(device const uint *w [[buffer(0)]], device const uchar *scales [[buffer(1)]], device const bfloat *x [[buffer(2)]], device bfloat *y [[buffer(3)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
using T=bfloat;
constexpr int K=6144;
constexpr int N=25600;
constexpr int M=4;

    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int out_row = tid.y * 2 + simd_gid;
    const device uint8_t* ws =
        (const device uint8_t*)w + size_t(out_row) * K + simd_lid * 8;
    const device uint8_t* sl = scales + size_t(out_row) * G + simd_lid / 4;
    const device T* xp = x + simd_lid * 8;
    float result[M];
    for (int v = 0; v < M; v++) result[v] = 0;
    for (int k = 0; k < K; k += 256) {
        const float s = v41_e8m0(sl[0]);
        for (int v = 0; v < M; v++) {
            float x_thread[8];
            for (int i = 0; i < 8; i++) x_thread[i] = xp[v * K + i];
            result[v] += v41_qdot8(ws, x_thread, s);
        }
        ws += 256;
        sl += 8;
        xp += 256;
    }
    for (int v = 0; v < M; v++) {
        const float r = simd_sum(result[v]);
        if (simd_lid == 0) y[v * N + out_row] = static_cast<T>(r);
    }

}

kernel void B19_5(device const uint *w [[buffer(0)]], device const uchar *scales [[buffer(1)]], device const bfloat *x [[buffer(2)]], device bfloat *y [[buffer(3)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
using T=bfloat;
constexpr int K=6144;
constexpr int N=25600;
constexpr int M=5;

    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int out_row = tid.y * 2 + simd_gid;
    const device uint8_t* ws =
        (const device uint8_t*)w + size_t(out_row) * K + simd_lid * 8;
    const device uint8_t* sl = scales + size_t(out_row) * G + simd_lid / 4;
    const device T* xp = x + simd_lid * 8;
    float result[M];
    for (int v = 0; v < M; v++) result[v] = 0;
    for (int k = 0; k < K; k += 256) {
        const float s = v41_e8m0(sl[0]);
        for (int v = 0; v < M; v++) {
            float x_thread[8];
            for (int i = 0; i < 8; i++) x_thread[i] = xp[v * K + i];
            result[v] += v41_qdot8(ws, x_thread, s);
        }
        ws += 256;
        sl += 8;
        xp += 256;
    }
    for (int v = 0; v < M; v++) {
        const float r = simd_sum(result[v]);
        if (simd_lid == 0) y[v * N + out_row] = static_cast<T>(r);
    }

}

kernel void B19_6(device const uint *w [[buffer(0)]], device const uchar *scales [[buffer(1)]], device const bfloat *x [[buffer(2)]], device bfloat *y [[buffer(3)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
using T=bfloat;
constexpr int K=6144;
constexpr int N=25600;
constexpr int M=6;

    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int out_row = tid.y * 2 + simd_gid;
    const device uint8_t* ws =
        (const device uint8_t*)w + size_t(out_row) * K + simd_lid * 8;
    const device uint8_t* sl = scales + size_t(out_row) * G + simd_lid / 4;
    const device T* xp = x + simd_lid * 8;
    float result[M];
    for (int v = 0; v < M; v++) result[v] = 0;
    for (int k = 0; k < K; k += 256) {
        const float s = v41_e8m0(sl[0]);
        for (int v = 0; v < M; v++) {
            float x_thread[8];
            for (int i = 0; i < 8; i++) x_thread[i] = xp[v * K + i];
            result[v] += v41_qdot8(ws, x_thread, s);
        }
        ws += 256;
        sl += 8;
        xp += 256;
    }
    for (int v = 0; v < M; v++) {
        const float r = simd_sum(result[v]);
        if (simd_lid == 0) y[v * N + out_row] = static_cast<T>(r);
    }

}

kernel void B19_16(device const uint *w [[buffer(0)]], device const uchar *scales [[buffer(1)]], device const bfloat *x [[buffer(2)]], device bfloat *y [[buffer(3)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){
using T=bfloat;
constexpr int K=6144;
constexpr int N=25600;
constexpr int M=16;

    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int out_row = tid.y * 2 + simd_gid;
    const device uint8_t* ws =
        (const device uint8_t*)w + size_t(out_row) * K + simd_lid * 8;
    const device uint8_t* sl = scales + size_t(out_row) * G + simd_lid / 4;
    const device T* xp = x + simd_lid * 8;
    float result[M];
    for (int v = 0; v < M; v++) result[v] = 0;
    for (int k = 0; k < K; k += 256) {
        const float s = v41_e8m0(sl[0]);
        for (int v = 0; v < M; v++) {
            float x_thread[8];
            for (int i = 0; i < 8; i++) x_thread[i] = xp[v * K + i];
            result[v] += v41_qdot8(ws, x_thread, s);
        }
        ws += 256;
        sl += 8;
        xp += 256;
    }
    for (int v = 0; v < M; v++) {
        const float r = simd_sum(result[v]);
        if (simd_lid == 0) y[v * N + out_row] = static_cast<T>(r);
    }

}
