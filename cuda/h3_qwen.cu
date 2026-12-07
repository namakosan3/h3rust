#include "h3_common.cuh"
#include <cuda_fp8.h>

// E2M1 FP4 lookup table (4-bit code -> float)
__device__ __constant__ float E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// ============================================================================
// INT8 Embedding Gather: [vocab, dim] int8 + [vocab] f32 scale -> [seq, dim] bf16
// ============================================================================
__global__ void int8_embed_gather_bf16_kernel(
    const int8_t* __restrict__ table,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int seq_len, int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)seq_len * dim;
    if (idx >= total) return;
    int s = (int)(idx / dim);
    int d = (int)(idx % dim);
    int tok = ids[s];
    float sc = scales[tok];
    float v = (float)table[(size_t)tok * dim + d] * sc;
    out[idx] = __float2bfloat16_rn(v);
}

// ============================================================================
// NVFP4 Dequantize -> BF16 (with cuBLAS SWIZZLE_32_4_4 block scales)
// qweight:      [N, K/2] uint8 (hi nibble = even k, lo nibble = odd k)
// block_scales: swizzled FP8 E4M3FN [ceil(N,128), ceil(K/16,4)]
// scale2:       pointer to single float32 tensor scale on device
// out:          [N, K] bf16
// ============================================================================
__global__ void dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ qweight,
    const uint8_t* __restrict__ block_scales_fp8,
    const float* __restrict__ scale2_ptr,
    __nv_bfloat16* __restrict__ out,
    int N, int K)
{
    // Each thread decodes 16 elements (1 NVFP4 block = 8 bytes = 1 uint64!)
    int num_blocks_k = K >> 4;
    int n_col_tiles = (num_blocks_k + 3) >> 2;
    size_t block_idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_blocks = (size_t)N * num_blocks_k;
    if (block_idx >= total_blocks) return;

    int r = (int)(block_idx / num_blocks_k);
    int c = (int)(block_idx % num_blocks_k);

    // SWIZZLE_32_4_4 index lookup
    int rb = r >> 7;
    int r_in = r & 127;
    int r4 = r_in >> 5;
    int r32 = r_in & 31;
    int cb = c >> 2;
    int c4 = c & 3;
    size_t scale_off = ((size_t)rb * n_col_tiles + cb) * 512 + r32 * 16 + r4 * 4 + c4;

    __nv_fp8_storage_t fp8_raw = block_scales_fp8[scale_off];
    float bscale = __half2float(__nv_cvt_fp8_to_halfraw(fp8_raw, __NV_E4M3));
    float total_scale = bscale * (*scale2_ptr);

    // Load 8 bytes (16 FP4 elements) in one 64-bit load
    const uint8_t* src = qweight + ((size_t)r * (K >> 1) + (c << 3));
    uint64_t packed = *reinterpret_cast<const uint64_t*>(src);

    __nv_bfloat16* dst = out + ((size_t)r * K + (c << 4));
    __nv_bfloat162 vec[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t byte = (uint8_t)((packed >> (i * 8)) & 0xFF);
        float v0 = E2M1_LUT[byte >> 4] * total_scale;
        float v1 = E2M1_LUT[byte & 0x0F] * total_scale;
        vec[i] = __floats2bfloat162_rn(v0, v1);
    }
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(vec);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<uint4*>(vec + 4);
}

// ============================================================================
// Elementwise ops for Qwen3-VL LM & Vision (BF16)
// ============================================================================
__global__ void mul_row_vec_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out,
    int rows, int cols)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    int c = (int)(idx % cols);
    out[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) * __bfloat162float(vec[c]));
}

__global__ void silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * u);
}

__global__ void add_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

__global__ void layer_norm_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    int rows, int cols, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    auto wsum = [](float v) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        return v;
    };

    const __nv_bfloat16* xr = x + (size_t)row * cols;
    __nv_bfloat16* yr = out + (size_t)row * cols;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += __bfloat162float(xr[c]);
    sum = wsum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    float tot = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot = wsum(tot);
    __shared__ float s_mean, s_inv;
    if (threadIdx.x == 0) s_mean = tot / (float)cols;
    __syncthreads();
    float mean = s_mean;

    float var = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float d = __bfloat162float(xr[c]) - mean;
        var += d * d;
    }
    var = wsum(var);
    if (lane == 0) smem[wid] = var;
    __syncthreads();
    float vtot = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) vtot = wsum(vtot);
    if (threadIdx.x == 0) s_inv = rsqrtf(vtot / (float)cols + eps);
    __syncthreads();
    float inv = s_inv;

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = (__bfloat162float(xr[c]) - mean) * inv;
        if (weight) v *= __bfloat162float(weight[c]);
        if (bias) v += __bfloat162float(bias[c]);
        yr[c] = __float2bfloat16_rn(v);
    }
}

__global__ void gelu_bf16_kernel(__nv_bfloat16* __restrict__ x, size_t n, int approx_tanh) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(x[idx]);
    float out;
    if (approx_tanh) {
        const float k = 0.7978845608028654f; // sqrt(2/pi)
        out = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
    } else {
        out = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
    x[idx] = __float2bfloat16_rn(out);
}

// Per-head RMSNorm + Split-Half RoPE on a separate tensor X[S, H, D] (for Qwen3 LM Q/K or Vision Q/K)
// cos_sin: [S, D/2, 2] float32. If norm_weight == nullptr, skips RMSNorm (Vision attention).
__global__ void head_norm_rope_split_half_bf16_kernel(
    __nv_bfloat16* __restrict__ x,        // [S, H, D] (or strided)
    const float* __restrict__ cos_sin,    // [S, D/2, 2]
    const __nv_bfloat16* __restrict__ w,  // optional [D]
    int S, int H, int D, int64_t stride_s, int64_t stride_h, float eps, int do_norm)
{
    int sh = blockIdx.x;
    int h = sh % H;
    int s = sh / H;
    if (s >= S) return;

    __nv_bfloat16* vec = x + (int64_t)s * stride_s + (int64_t)h * stride_h;
    extern __shared__ float sbuf[]; // D + 8
    float* xn = sbuf;
    float* red = sbuf + D;

    int tid = threadIdx.x;
    float v = (tid < D) ? __bfloat162float(vec[tid]) : 0.0f;

    if (do_norm) {
        int lane = tid & 31;
        int wid = tid >> 5;
        int nwarps = (blockDim.x + 31) >> 5;
        float sq = v * v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(0xffffffff, sq, o);
        if (lane == 0) red[wid] = sq;
        __syncthreads();
        float tot = (tid < nwarps) ? red[tid] : 0.0f;
        if (wid == 0) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tot += __shfl_down_sync(0xffffffff, tot, o);
        }
        __shared__ float s_inv;
        if (tid == 0) s_inv = rsqrtf(tot / (float)D + eps);
        __syncthreads();
        if (tid < D) {
            v *= s_inv;
            if (w) v *= __bfloat162float(w[tid]);
        }
    }
    if (tid < D) xn[tid] = v;
    __syncthreads();

    if (tid < D) {
        int half = D >> 1;
        float out_v;
        if (tid < half) {
            const float* cs = cos_sin + ((size_t)s * half + tid) * 2;
            out_v = xn[tid] * cs[0] - xn[tid + half] * cs[1];
        } else {
            int p = tid - half;
            const float* cs = cos_sin + ((size_t)s * half + p) * 2;
            out_v = xn[p] * cs[1] + xn[tid] * cs[0];
        }
        vec[tid] = __float2bfloat16_rn(out_v);
    }
}

// ============================================================================
// FP32 Vision Encoder Ops (exact match to ComfyUI Qwen3-VL FP32 ViT)
// ============================================================================
__global__ void cast_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __bfloat162float(src[idx]);
}

__global__ void add_inplace_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] += src[idx];
}

__global__ void gelu_f32_kernel(float* __restrict__ x, size_t n, int approx_tanh) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = x[idx];
    if (approx_tanh) {
        const float k = 0.7978845608028654f; // sqrt(2/pi)
        x[idx] = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
    } else {
        x[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

__global__ void head_norm_rope_split_half_f32_kernel(
    float* __restrict__ x,               // [S, H, D] (or strided)
    const float* __restrict__ cos_sin,   // [S, D/2, 2]
    const float* __restrict__ w,         // optional [D]
    int S, int H, int D, int64_t stride_s, int64_t stride_h, float eps, int do_norm)
{
    int sh = blockIdx.x;
    int h = sh % H;
    int s = sh / H;
    if (s >= S) return;

    float* vec = x + (int64_t)s * stride_s + (int64_t)h * stride_h;
    extern __shared__ float sbuf[]; // D + 32
    float* xn = sbuf;
    float* red = sbuf + D;

    int tid = threadIdx.x;
    float v = (tid < D) ? vec[tid] : 0.0f;

    if (do_norm) {
        int lane = tid & 31;
        int wid = tid >> 5;
        int nwarps = (blockDim.x + 31) >> 5;
        float sq = v * v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(0xffffffff, sq, o);
        if (lane == 0) red[wid] = sq;
        __syncthreads();
        float tot = (tid < nwarps) ? red[tid] : 0.0f;
        if (wid == 0) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tot += __shfl_down_sync(0xffffffff, tot, o);
        }
        __shared__ float s_inv;
        if (tid == 0) s_inv = rsqrtf(tot / (float)D + eps);
        __syncthreads();
        if (tid < D) {
            v *= s_inv;
            if (w) v *= w[tid];
        }
    }
    if (tid < D) xn[tid] = v;
    __syncthreads();

    if (tid < D) {
        int half = D >> 1;
        float out_v;
        if (tid < half) {
            const float* cs = cos_sin + ((size_t)s * half + tid) * 2;
            out_v = xn[tid] * cs[0] - xn[tid + half] * cs[1];
        } else {
            int p = tid - half;
            const float* cs = cos_sin + ((size_t)s * half + p) * 2;
            out_v = xn[p] * cs[1] + xn[tid] * cs[0];
        }
        vec[tid] = out_v;
    }
}

// ============================================================================
// FP32 Residual Stream Ops for Qwen3-VL 50-Layer LM
// Prevents BF16 catastrophic cancellation on high-norm attention-sink tokens
// while keeping all heavy GEMMs and FlashAttention on BF16 TensorCores.
// ============================================================================
__global__ void int8_embed_gather_f32_kernel(
    const int8_t* __restrict__ table,
    const float* __restrict__ scales,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int seq_len, int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)seq_len * dim;
    if (idx >= total) return;
    int s = (int)(idx / dim);
    int d = (int)(idx % dim);
    int tok = ids[s];
    out[idx] = (float)table[(size_t)tok * dim + d] * scales[tok];
}

__global__ void add_bf16_into_f32_kernel(
    float* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] += __bfloat162float(src[idx]);
}

__global__ void rms_norm_f32_to_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    int rows, int cols, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    const float* xr = x + (size_t)row * cols;
    __nv_bfloat16* yr = out + (size_t)row * cols;

    float sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = xr[c];
        sq += v * v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(0xffffffff, sq, o);
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    float tot = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_down_sync(0xffffffff, tot, o);
    }
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(tot / (float)cols + eps);
    __syncthreads();
    float inv = s_inv;

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = xr[c] * inv;
        if (weight) v *= __bfloat162float(weight[c]);
        yr[c] = __float2bfloat16_rn(v);
    }
}

extern "C" {

int h3_int8_embed_gather_bf16(
    H3Context* ctx, const void* table, const float* scales, const int32_t* ids, void* out, int seq_len, int dim)
{
    size_t total = (size_t)seq_len * dim;
    int blocks = (int)((total + 255) / 256);
    int8_embed_gather_bf16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const int8_t*)table, scales, ids, (__nv_bfloat16*)out, seq_len, dim);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_dequant_nvfp4_to_bf16(
    H3Context* ctx, const void* qweight, const void* block_scales_fp8, const float* scale2_ptr, void* out, int N, int K)
{
    size_t total_blocks = (size_t)N * (K >> 4);
    int blocks = (int)((total_blocks + 255) / 256);
    dequant_nvfp4_to_bf16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const uint8_t*)qweight, (const uint8_t*)block_scales_fp8, scale2_ptr, (__nv_bfloat16*)out, N, K);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_mul_row_vec_bf16(H3Context* ctx, const void* x, const void* vec, void* out, int rows, int cols) {
    size_t total = (size_t)rows * cols;
    int blocks = (int)((total + 255) / 256);
    mul_row_vec_bf16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)vec, (__nv_bfloat16*)out, rows, cols);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_silu_mul_bf16(H3Context* ctx, const void* gate, const void* up, void* out, size_t n) {
    int blocks = (int)((n + 255) / 256);
    silu_mul_bf16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, (__nv_bfloat16*)out, n);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_add_inplace_bf16(H3Context* ctx, void* dst, const void* src, size_t n) {
    int blocks = (int)((n + 255) / 256);
    add_inplace_bf16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (__nv_bfloat16*)dst, (const __nv_bfloat16*)src, n);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_layer_norm_bf16(
    H3Context* ctx, void* out, const void* x, const void* w, const void* b, int rows, int cols, float eps)
{
    int threads = (cols <= 256) ? 256 : 512;
    layer_norm_bf16_kernel<<<rows, threads, 0, ctx->compute_stream>>>(
        (__nv_bfloat16*)out, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b,
        rows, cols, eps);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_gelu_bf16(H3Context* ctx, void* x, size_t n, int approx_tanh) {
    int blocks = (int)((n + 255) / 256);
    gelu_bf16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>((__nv_bfloat16*)x, n, approx_tanh);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_head_norm_rope_split_half_bf16(
    H3Context* ctx, void* x, const float* cos_sin, const void* w,
    int S, int H, int D, int64_t stride_s, int64_t stride_h, float eps, int do_norm)
{
    int threads = ((D + 31) / 32) * 32; // multiple of 32 (72 -> 96, 128 -> 128)
    size_t smem = (size_t)(D + 32) * sizeof(float);
    head_norm_rope_split_half_bf16_kernel<<<S * H, threads, smem, ctx->compute_stream>>>(
        (__nv_bfloat16*)x, cos_sin, (const __nv_bfloat16*)w,
        S, H, D, stride_s, stride_h, eps, do_norm);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_cast_bf16_to_f32(H3Context* ctx, const void* in_bf16, float* out_f32, size_t n) {
    int blocks = (int)((n + 255) / 256);
    cast_bf16_to_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const __nv_bfloat16*)in_bf16, out_f32, n);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_add_inplace_f32(H3Context* ctx, float* dst, const float* src, size_t n) {
    int blocks = (int)((n + 255) / 256);
    add_inplace_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(dst, src, n);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_gelu_f32(H3Context* ctx, float* x, size_t n, int approx_tanh) {
    int blocks = (int)((n + 255) / 256);
    gelu_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(x, n, approx_tanh);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_head_norm_rope_split_half_f32(
    H3Context* ctx, float* x, const float* cos_sin, const float* w,
    int S, int H, int D, int64_t stride_s, int64_t stride_h, float eps, int do_norm)
{
    int threads = ((D + 31) / 32) * 32; // multiple of 32 (72 -> 96, 128 -> 128)
    size_t smem = (size_t)(D + 32) * sizeof(float);
    head_norm_rope_split_half_f32_kernel<<<S * H, threads, smem, ctx->compute_stream>>>(
        x, cos_sin, w, S, H, D, stride_s, stride_h, eps, do_norm);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_int8_embed_gather_f32(
    H3Context* ctx, const void* table, const float* scales, const int32_t* ids, float* out, int seq_len, int dim)
{
    size_t total = (size_t)seq_len * dim;
    int blocks = (int)((total + 255) / 256);
    int8_embed_gather_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const int8_t*)table, scales, ids, out, seq_len, dim);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_add_bf16_into_f32(H3Context* ctx, float* dst, const void* src_bf16, size_t n) {
    int blocks = (int)((n + 255) / 256);
    add_bf16_into_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        dst, (const __nv_bfloat16*)src_bf16, n);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_rms_norm_f32_to_bf16(
    H3Context* ctx, void* out_bf16, const float* x_f32, const void* weight_bf16, int rows, int cols, float eps)
{
    int threads = (cols <= 256) ? 256 : 512;
    rms_norm_f32_to_bf16_kernel<<<rows, threads, 0, ctx->compute_stream>>>(
        (__nv_bfloat16*)out_bf16, x_f32, (const __nv_bfloat16*)weight_bf16, rows, cols, eps);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

} // extern "C"
