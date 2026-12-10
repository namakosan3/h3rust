#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <rocblas/rocblas.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define H3_HIP_CHECK(call)                                                      \
    do {                                                                        \
        hipError_t _err = (call);                                               \
        if (_err != hipSuccess) {                                               \
            std::fprintf(stderr, "[HIP ERROR] %s:%d: %s (%d)\n",                \
                         __FILE__, __LINE__, hipGetErrorString(_err), (int)_err); \
            return (int)_err;                                                   \
        }                                                                       \
    } while (0)

#define H3_ROCBLAS_CHECK(call)                                                  \
    do {                                                                        \
        rocblas_status _st = (call);                                            \
        if (_st != rocblas_status_success) {                                    \
            std::fprintf(stderr, "[rocBLAS ERROR] %s:%d: status=%d\n",          \
                         __FILE__, __LINE__, (int)_st);                         \
            return 1000 + (int)_st;                                             \
        }                                                                       \
    } while (0)

// RDNA3 (gfx11) vs RDNA4 (gfx12) device compilation guard
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__)
#define H3_RDNA3_DEVICE 1
#else
#define H3_RDNA3_DEVICE 0
#endif

// RDNA3/RDNA4 (gfx11/gfx12) does not use NVIDIA PDL; keep as no-op macros.
#define H3_PDL_WAIT()    ((void)0)
#define H3_PDL_LAUNCH()  ((void)0)

// Wave32 shuffle wrappers (built with -mno-wavefrontsize64 for RDNA4 native Wave32)
#define H3_SHFL_DOWN(val, offset) __shfl_down((val), (offset))
#define H3_SHFL_XOR(val, mask)    __shfl_xor((val), (mask))

template <typename KernelFunc, typename... Args>
inline hipError_t h3_launch_pdl(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    hipStream_t stream,
    bool /*enable_pdl*/,
    Args... args)
{
    hipLaunchKernelGGL(kernel, grid, block, smem_bytes, stream, args...);
    return hipGetLastError();
}

// ============================================================================
// Exact IEEE 754 Round-to-Nearest-Even BF16 / FP16 / FP8 E4M3FN helpers
// ============================================================================
using h3_bf16  = __hip_bfloat16;
using h3_bf162 = __hip_bfloat162;

__device__ __forceinline__ float bf16_to_f32(h3_bf16 v) {
    union {
        h3_bf16 bf;
        uint16_t u16;
    } in{v};
    uint32_t u32 = ((uint32_t)in.u16) << 16;
    return __uint_as_float(u32);
}

__device__ __forceinline__ h3_bf16 f32_to_bf16(float v) {
    uint32_t u = __float_as_uint(v);
    uint16_t out_bits;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // NaN -> quiet NaN
        out_bits = (uint16_t)((u >> 16) | 0x0040u);
    } else {
        uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
        out_bits = (uint16_t)((u + rounding_bias) >> 16);
    }
    union {
        uint16_t u16;
        h3_bf16 bf;
    } res{out_bits};
    return res.bf;
}

__device__ __forceinline__ h3_bf162 floats2bf162_rn(float v0, float v1) {
    h3_bf162 out;
    out.x = f32_to_bf16(v0);
    out.y = f32_to_bf16(v1);
    return out;
}

__device__ __forceinline__ float f16_to_f32(__half v) {
    return __half2float(v);
}

__device__ __forceinline__ __half f32_to_f16(float v) {
    return __float2half_rn(v);
}

// OCP FP8 E4M3FN (exact match to __NV_E4M3: 1 sign, 4 exp bias=7, 3 mant, max=448, NaN=0x7F/0xFF)
__device__ __forceinline__ float h3_fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t sign = (uint32_t)(bits >> 7) << 31;
    uint32_t exp  = (bits >> 3) & 0x0Fu;
    uint32_t mant = bits & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        // Subnormal: (-1)^s * mant * 2^(-9)
        float val = (float)mant * (1.0f / 512.0f);
        return sign ? -val : val;
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7FC00000u); // quiet NaN
    }
    uint32_t f32_exp  = (exp + 120u) << 23; // (exp - 7 + 127)
    uint32_t f32_mant = mant << 20;
    return __uint_as_float(sign | f32_exp | f32_mant);
}

__device__ __forceinline__ uint8_t h3_f32_to_fp8_e4m3_sat(float v) {
    uint32_t u = __float_as_uint(v);
    uint8_t sign = (uint8_t)((u >> 31) & 1u);
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return (uint8_t)((sign << 7) | 0x7Fu); // NaN
    }
    float ax = __uint_as_float(abs_u);
    if (ax >= 448.0f) {
        return (uint8_t)((sign << 7) | 0x7Eu); // saturate to +/-448.0
    }
    if (ax < 0.015625f) {
        // Subnormal range (< 2^-6): round to nearest even in units of 2^-9
        int m = (int)rintf(ax * 512.0f);
        if (m >= 8) {
            return (uint8_t)((sign << 7) | 0x08u); // smallest normal 2^-6
        }
        return (uint8_t)((sign << 7) | (uint8_t)m);
    }
    // Normal range: round mantissa to 3 bits (RNE)
    uint32_t bias = 0x7FFFFu + ((abs_u >> 20) & 1u);
    uint32_t ur = abs_u + bias;
    int e8 = (int)((ur >> 23) & 0xFFu) - 120; // - 127 + 7
    int m8 = (int)((ur >> 20) & 0x7u);
    if (e8 > 15 || (e8 == 15 && m8 == 7)) {
        e8 = 15;
        m8 = 6;
    }
    return (uint8_t)((sign << 7) | ((uint8_t)e8 << 3) | (uint8_t)m8);
}

struct H3Context {
    int device_id;
    int arch_major;
    int arch_minor;
    hipStream_t compute_stream;
    hipStream_t transfer_stream;
    rocblas_handle blas;
    void* cublas_workspace;
    size_t cublas_workspace_bytes;
};

// 4-point Regular Hadamard transform (ComfyUI ConvRot H4):
//   H4 = [[ 1, 1, 1,-1],
//         [ 1, 1,-1, 1],
//         [ 1,-1, 1, 1],
//         [-1, 1, 1, 1]] / 2
// Notice: y_k = 0.5*(x0+x1+x2+x3) - x_{3-k}
__device__ __forceinline__ void h4_reg_inplace(float& a, float& b, float& c, float& d) {
    float half_sum = 0.5f * (a + b + c + d);
    float y0 = half_sum - d;
    float y1 = half_sum - c;
    float y2 = half_sum - b;
    float y3 = half_sum - a;
    a = y0; b = y1; c = y2; d = y3;
}
