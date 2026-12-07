#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define H3_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%d)\n",               \
                         __FILE__, __LINE__, cudaGetErrorString(_err), (int)_err); \
            return (int)_err;                                                   \
        }                                                                       \
    } while (0)

#define H3_CUBLAS_CHECK(call)                                                   \
    do {                                                                        \
        cublasStatus_t _st = (call);                                            \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr, "[cuBLAS ERROR] %s:%d: status=%d\n",           \
                         __FILE__, __LINE__, (int)_st);                         \
            return 1000 + (int)_st;                                             \
        }                                                                       \
    } while (0)

// Blackwell (SM120) Programmatic Dependent Launch (PDL) helpers
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define H3_PDL_WAIT()    asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define H3_PDL_LAUNCH()  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory")
#else
#define H3_PDL_WAIT()    ((void)0)
#define H3_PDL_LAUNCH()  ((void)0)
#endif

// Helper to launch a kernel with Programmatic Dependent Launch attribute on Blackwell
template <typename KernelFunc, typename... Args>
inline cudaError_t h3_launch_pdl(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    Args... args)
{
    if (!enable_pdl) {
        kernel<<<grid, block, smem_bytes, stream>>>(args...);
        return cudaGetLastError();
    }
    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem_bytes;
    config.stream = stream;

    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;

    return cudaLaunchKernelEx(&config, kernel, args...);
}

// Inline device conversions
__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float f16_to_f32(__half v) {
    return __half2float(v);
}

__device__ __forceinline__ __half f32_to_f16(float v) {
    return __float2half_rn(v);
}

struct H3Context {
    int device_id;
    cudaStream_t compute_stream;
    cudaStream_t transfer_stream;
    cublasHandle_t cublas;
    cublasLtHandle_t cublas_lt;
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
