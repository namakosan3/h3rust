#include "h3_common.cuh"
#include <cuda_fp8.h>

// ============================================================================
// Device helper: 256-point Regular Hadamard Transform (ConvRot H4^⊗4 / 16)
// Executed by 64 threads per group (4 elements/thread) in shared memory `g[256]`.
// 4 radix-4 stages (strides 1, 4, 16, 64), exact match to comfy_kitchen _build_hadamard(256).
// ============================================================================
__device__ __forceinline__ void fwht256_regular_64t(float* g, int t64) {
    // Stage 1: stride 1 (contiguous quads)
    {
        int base = t64 * 4;
        float a = g[base + 0], b = g[base + 1], c = g[base + 2], d = g[base + 3];
        h4_reg_inplace(a, b, c, d);
        g[base + 0] = a; g[base + 1] = b; g[base + 2] = c; g[base + 3] = d;
    }
    __syncthreads();
    // Stage 2: stride 4
    {
        int grp = t64 >> 2;      // 0..15
        int sub = t64 & 3;       // 0..3
        int base = grp * 16 + sub;
        float a = g[base + 0], b = g[base + 4], c = g[base + 8], d = g[base + 12];
        h4_reg_inplace(a, b, c, d);
        g[base + 0] = a; g[base + 4] = b; g[base + 8] = c; g[base + 12] = d;
    }
    __syncthreads();
    // Stage 3: stride 16
    {
        int grp = t64 >> 4;      // 0..3
        int sub = t64 & 15;      // 0..15
        int base = grp * 64 + sub;
        float a = g[base + 0], b = g[base + 16], c = g[base + 32], d = g[base + 48];
        h4_reg_inplace(a, b, c, d);
        g[base + 0] = a; g[base + 16] = b; g[base + 32] = c; g[base + 48] = d;
    }
    __syncthreads();
    // Stage 4: stride 64
    {
        int base = t64;
        float a = g[base + 0], b = g[base + 64], c = g[base + 128], d = g[base + 192];
        h4_reg_inplace(a, b, c, d);
        g[base + 0] = a; g[base + 64] = b; g[base + 128] = c; g[base + 192] = d;
    }
    __syncthreads();
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* red) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffff, val, o);
    if (lane == 0) red[wid] = val;
    __syncthreads();
    val = (threadIdx.x < 8) ? red[threadIdx.x] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffff, val, o);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* red) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffff, val, o));
    if (lane == 0) red[wid] = val;
    __syncthreads();
    val = (threadIdx.x < 8) ? red[threadIdx.x] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffff, val, o));
    }
    return val;
}

__device__ __forceinline__ int8_t quant_i8_rn(float v, float inv_scale) {
    float q = rintf(v * inv_scale);
    q = fminf(fmaxf(q, -128.0f), 127.0f);
    return (int8_t)((int)q);
}

// ============================================================================
// Fused Kernel 1: RMSNorm + AdaLN(scale, shift) + 256-pt Regular FWHT + INT8 Quantize
// Handles K = 5376 (21 groups of 256) in a single pass with dynamic smem = K*4 + 64 bytes!
// Optionally writes unrotated BF16 `h_unrot_bf16` if non-null (for BF16 LoRA bypass).
// adaln_buf layout: [num_mod_rows, 6, K] F16 where [0]=shift_msa, [1]=scale_msa, [2]=gate_msa, [3]=shift_mlp, [4]=scale_mlp, [5]=gate_mlp
// ============================================================================
__global__ void dit_norm_adaln_convrot_i8_kernel(
    const __nv_bfloat16* __restrict__ x,          // [S, K]
    const __nv_bfloat16* __restrict__ norm_w,     // [K]
    const __half* __restrict__ adaln_buf,         // [num_mod_rows, 6, K]
    const int32_t* __restrict__ row_to_mod,       // [S]
    int shift_slot,                               // 0 for MSA, 3 for MLP
    int scale_slot,                               // 1 for MSA, 4 for MLP
    int8_t* __restrict__ out_i8,                  // [S, K]
    float* __restrict__ out_scale,                // [S]
    __nv_bfloat16* __restrict__ h_unrot_bf16,     // optional [S, K]
    int S, int K, float eps)
{
    H3_PDL_WAIT();
    int row = blockIdx.x;
    if (row >= S) return;

    extern __shared__ float smem[];
    float* s_row = smem;       // [K]
    float* s_red = smem + K;   // [16]
    __shared__ float s_scalar;

    int tid = threadIdx.x; // 0..255 (4 groups of 64 threads!)
    const __nv_bfloat16* xr = x + (size_t)row * K;
    int mod_r = row_to_mod[row];
    const __half* sh_ptr = adaln_buf + ((size_t)mod_r * 6 + shift_slot) * K;
    const __half* sc_ptr = adaln_buf + ((size_t)mod_r * 6 + scale_slot) * K;

    // 1. RMSNorm pass 1: sum of squares
    float sq = 0.0f;
    for (int c = tid; c < K; c += 256) {
        float v = __bfloat162float(xr[c]);
        s_row[c] = v;
        sq += v * v;
    }
    sq = block_reduce_sum_256(sq, s_red);
    if (tid == 0) s_scalar = rsqrtf(sq / (float)K + eps);
    __syncthreads();
    float inv_rms = s_scalar;

    // 2. Apply RMSNorm weight + AdaLN scale/shift (and optional BF16 save for LoRA)
    __nv_bfloat16* h_dst = h_unrot_bf16 ? (h_unrot_bf16 + (size_t)row * K) : nullptr;
    for (int c = tid; c < K; c += 256) {
        float h = s_row[c] * inv_rms * __bfloat162float(norm_w[c]);
        h = h * (1.0f + __half2float(sc_ptr[c])) + __half2float(sh_ptr[c]);
        // Round through BF16 to match ComfyUI precision
        __nv_bfloat16 h_bf = __float2bfloat16_rn(h);
        if (h_dst) h_dst[c] = h_bf;
        s_row[c] = __bfloat162float(h_bf);
    }
    __syncthreads();

    // 3. 256-pt Regular Hadamard across all K/256 groups (4 groups in parallel per step!)
    int num_groups = K >> 8;
    int g_local = tid >> 6; // 0..3
    int t64     = tid & 63; // 0..63
    for (int g_base = 0; g_base < num_groups; g_base += 4) {
        int g = g_base + g_local;
        // All threads must hit __syncthreads inside fwht256, so guard memory ops!
        float* gp = (g < num_groups) ? (s_row + g * 256) : nullptr;
        if (gp) {
            int b = t64 * 4;
            float a = gp[b], b0 = gp[b+1], c0 = gp[b+2], d0 = gp[b+3];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+1] = b0; gp[b+2] = c0; gp[b+3] = d0;
        }
        __syncthreads();
        if (gp) {
            int grp = t64 >> 2, sub = t64 & 3, b = grp * 16 + sub;
            float a = gp[b], b0 = gp[b+4], c0 = gp[b+8], d0 = gp[b+12];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+4] = b0; gp[b+8] = c0; gp[b+12] = d0;
        }
        __syncthreads();
        if (gp) {
            int grp = t64 >> 4, sub = t64 & 15, b = grp * 64 + sub;
            float a = gp[b], b0 = gp[b+16], c0 = gp[b+32], d0 = gp[b+48];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+16] = b0; gp[b+32] = c0; gp[b+48] = d0;
        }
        __syncthreads();
        if (gp) {
            int b = t64;
            float a = gp[b], b0 = gp[b+64], c0 = gp[b+128], d0 = gp[b+192];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+64] = b0; gp[b+128] = c0; gp[b+192] = d0;
        }
        __syncthreads();
    }

    // 4. Row absmax -> scale -> INT8 quantize
    float amax = 0.0f;
    for (int c = tid; c < K; c += 256) amax = fmaxf(amax, fabsf(s_row[c]));
    amax = block_reduce_max_256(amax, s_red);
    if (tid == 0) {
        float sc = fmaxf(amax / 127.0f, 1e-30f);
        out_scale[row] = sc;
        s_scalar = 1.0f / sc;
    }
    __syncthreads();
    float inv_sc = s_scalar;

    int8_t* dst_i8 = out_i8 + (size_t)row * K;
    for (int c = tid; c < K; c += 256) {
        dst_i8[c] = quant_i8_rn(s_row[c], inv_sc);
    }
    __syncthreads();
    H3_PDL_LAUNCH();
}

// ============================================================================
// Fused Kernel 2: SwiGLU + 256-pt Regular FWHT + INT8 Quantize
// Input: fc1_out[S, 2*K] ([gate | up], K = 14336 = 56*256). Dynamic smem = K*4 + 64 bytes (~57.4 KB).
// ============================================================================
__global__ void dit_swiglu_convrot_i8_kernel(
    const __nv_bfloat16* __restrict__ fc1_out, // [S, 2*K]
    int8_t* __restrict__ out_i8,               // [S, K]
    float* __restrict__ out_scale,             // [S]
    __nv_bfloat16* __restrict__ act_bf16,      // optional [S, K] for LoRA bypass
    int S, int K)
{
    H3_PDL_WAIT();
    int row = blockIdx.x;
    if (row >= S) return;

    extern __shared__ float smem[];
    float* s_row = smem;
    float* s_red = smem + K;
    __shared__ float s_scalar;

    int tid = threadIdx.x;
    const __nv_bfloat16* gate_p = fc1_out + (size_t)row * (2 * K);
    const __nv_bfloat16* up_p   = gate_p + K;
    __nv_bfloat16* act_dst = act_bf16 ? (act_bf16 + (size_t)row * K) : nullptr;

    for (int c = tid; c < K; c += 256) {
        float g = __bfloat162float(gate_p[c]);
        float u = __bfloat162float(up_p[c]);
        float v = (g / (1.0f + expf(-g))) * u;
        __nv_bfloat16 v_bf = __float2bfloat16_rn(v);
        if (act_dst) act_dst[c] = v_bf;
        s_row[c] = __bfloat162float(v_bf);
    }
    __syncthreads();

    int num_groups = K >> 8;
    int g_local = tid >> 6;
    int t64     = tid & 63;
    for (int g_base = 0; g_base < num_groups; g_base += 4) {
        int g = g_base + g_local;
        float* gp = (g < num_groups) ? (s_row + g * 256) : nullptr;
        if (gp) {
            int b = t64 * 4;
            float a = gp[b], b0 = gp[b+1], c0 = gp[b+2], d0 = gp[b+3];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+1] = b0; gp[b+2] = c0; gp[b+3] = d0;
        }
        __syncthreads();
        if (gp) {
            int grp = t64 >> 2, sub = t64 & 3, b = grp * 16 + sub;
            float a = gp[b], b0 = gp[b+4], c0 = gp[b+8], d0 = gp[b+12];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+4] = b0; gp[b+8] = c0; gp[b+12] = d0;
        }
        __syncthreads();
        if (gp) {
            int grp = t64 >> 4, sub = t64 & 15, b = grp * 64 + sub;
            float a = gp[b], b0 = gp[b+16], c0 = gp[b+32], d0 = gp[b+48];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+16] = b0; gp[b+32] = c0; gp[b+48] = d0;
        }
        __syncthreads();
        if (gp) {
            int b = t64;
            float a = gp[b], b0 = gp[b+64], c0 = gp[b+128], d0 = gp[b+192];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+64] = b0; gp[b+128] = c0; gp[b+192] = d0;
        }
        __syncthreads();
    }

    float amax = 0.0f;
    for (int c = tid; c < K; c += 256) amax = fmaxf(amax, fabsf(s_row[c]));
    amax = block_reduce_max_256(amax, s_red);
    if (tid == 0) {
        float sc = fmaxf(amax / 127.0f, 1e-30f);
        out_scale[row] = sc;
        s_scalar = 1.0f / sc;
    }
    __syncthreads();
    float inv_sc = s_scalar;

    int8_t* dst_i8 = out_i8 + (size_t)row * K;
    for (int c = tid; c < K; c += 256) {
        dst_i8[c] = quant_i8_rn(s_row[c], inv_sc);
    }
    __syncthreads();
    H3_PDL_LAUNCH();
}

// ============================================================================
// Fused Kernel 3: Standalone 256-pt Regular FWHT + INT8 Quantize (for attn_out[S, 7168] -> out_proj)
// ============================================================================
__global__ void dit_convrot_i8_kernel(
    const __nv_bfloat16* __restrict__ x, // [S, K]
    int8_t* __restrict__ out_i8,         // [S, K]
    float* __restrict__ out_scale,       // [S]
    int S, int K)
{
    H3_PDL_WAIT();
    int row = blockIdx.x;
    if (row >= S) return;

    extern __shared__ float smem[];
    float* s_row = smem;
    float* s_red = smem + K;
    __shared__ float s_scalar;

    int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * K;
    for (int c = tid; c < K; c += 256) s_row[c] = __bfloat162float(xr[c]);
    __syncthreads();

    int num_groups = K >> 8;
    int g_local = tid >> 6;
    int t64     = tid & 63;
    for (int g_base = 0; g_base < num_groups; g_base += 4) {
        int g = g_base + g_local;
        float* gp = (g < num_groups) ? (s_row + g * 256) : nullptr;
        if (gp) {
            int b = t64 * 4;
            float a = gp[b], b0 = gp[b+1], c0 = gp[b+2], d0 = gp[b+3];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+1] = b0; gp[b+2] = c0; gp[b+3] = d0;
        }
        __syncthreads();
        if (gp) {
            int grp = t64 >> 2, sub = t64 & 3, b = grp * 16 + sub;
            float a = gp[b], b0 = gp[b+4], c0 = gp[b+8], d0 = gp[b+12];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+4] = b0; gp[b+8] = c0; gp[b+12] = d0;
        }
        __syncthreads();
        if (gp) {
            int grp = t64 >> 4, sub = t64 & 15, b = grp * 64 + sub;
            float a = gp[b], b0 = gp[b+16], c0 = gp[b+32], d0 = gp[b+48];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+16] = b0; gp[b+32] = c0; gp[b+48] = d0;
        }
        __syncthreads();
        if (gp) {
            int b = t64;
            float a = gp[b], b0 = gp[b+64], c0 = gp[b+128], d0 = gp[b+192];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+64] = b0; gp[b+128] = c0; gp[b+192] = d0;
        }
        __syncthreads();
    }

    float amax = 0.0f;
    for (int c = tid; c < K; c += 256) amax = fmaxf(amax, fabsf(s_row[c]));
    amax = block_reduce_max_256(amax, s_red);
    if (tid == 0) {
        float sc = fmaxf(amax / 127.0f, 1e-30f);
        out_scale[row] = sc;
        s_scalar = 1.0f / sc;
    }
    __syncthreads();
    float inv_sc = s_scalar;

    int8_t* dst_i8 = out_i8 + (size_t)row * K;
    for (int c = tid; c < K; c += 256) {
        dst_i8[c] = quant_i8_rn(s_row[c], inv_sc);
    }
    __syncthreads();
    H3_PDL_LAUNCH();
}

// ============================================================================
// DiT Helper Kernels:
// - w_scale * gate[mod_row] for zero-copy CUTLASS gated residual epilogue
// - BF16 LoRA gated residual add (when LoRA bypass is active on out_proj / fc2)
// - FinalLayer RMSNorm + AdaLN -> FP32
// - Cast F32 -> BF16
// - GPU Stochastic-Rounding LoRA Merge into ConvRot INT8 weights
// ============================================================================
__global__ void dit_mul_wscale_gate_kernel(
    const float* __restrict__ w_scale,
    const __half* __restrict__ adaln_buf,
    int mod_row, int gate_slot,
    float* __restrict__ eff_scale,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        const __half* gate = adaln_buf + ((size_t)mod_row * 6 + gate_slot) * N;
        eff_scale[i] = w_scale[i] * __half2float(gate[i]);
    }
}

__global__ void dit_add_gated_lora_kernel(
    __nv_bfloat16* __restrict__ x,          // [M, N]
    const __nv_bfloat16* __restrict__ lora, // [M, N]
    const __half* __restrict__ adaln_buf,   // [num_mod, 6, N]
    int mod_row, int gate_slot,
    int M, int N)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx < total) {
        int col = (int)(idx % N);
        const __half* gate = adaln_buf + ((size_t)mod_row * 6 + gate_slot) * N;
        float v = __bfloat162float(x[idx]) + __bfloat162float(lora[idx]) * __half2float(gate[col]);
        x[idx] = __float2bfloat16_rn(v);
    }
}

__global__ void dit_final_norm_adaln_f32_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const __nv_bfloat16* __restrict__ norm_w, // [K]
    const __half* __restrict__ adaln_final,   // [M_t, 2, K] ([0]=shift, [1]=scale)
    int t_row_idx,
    float* __restrict__ out_f32,              // [M, K]
    int M, int K, float eps)
{
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_red[16];
    __shared__ float s_inv;
    int tid = threadIdx.x;

    const __nv_bfloat16* xr = x + (size_t)row * K;
    float sq = 0.0f;
    for (int c = tid; c < K; c += 256) {
        float v = __bfloat162float(xr[c]);
        sq += v * v;
    }
    sq = block_reduce_sum_256(sq, s_red);
    if (tid == 0) s_inv = rsqrtf(sq / (float)K + eps);
    __syncthreads();
    float inv = s_inv;

    const __half* shift = adaln_final + ((size_t)t_row_idx * 2 + 0) * K;
    const __half* scale = adaln_final + ((size_t)t_row_idx * 2 + 1) * K;
    float* yr = out_f32 + (size_t)row * K;
    for (int c = tid; c < K; c += 256) {
        float h = __bfloat162float(xr[c]) * inv * __bfloat162float(norm_w[c]);
        // Match ComfyUI: (norm(x) * (1 + scale) + shift).to(float32)
        float h_bf = __bfloat162float(__float2bfloat16_rn(h));
        float sc = __half2float(scale[c]);
        float sh = __half2float(shift[c]);
        yr[c] = h_bf * (1.0f + sc) + sh;
    }
}

__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = __float2bfloat16_rn(in[idx]);
}

// Rotate BF16 matrix A[R, K] in-place by 256-pt Regular Hadamard (for ConvRot LoRA merge!)
__global__ void rotate_bf16_rows_fwht256_kernel(
    const __nv_bfloat16* __restrict__ in_mat,
    __nv_bfloat16* __restrict__ out_mat,
    int R, int K)
{
    int row = blockIdx.x;
    int g   = blockIdx.y;
    if (row >= R || g >= (K >> 8)) return;
    __shared__ float s[256];
    int t64 = threadIdx.x; // 64 threads!
    const __nv_bfloat16* src = in_mat + (size_t)row * K + g * 256;
    __nv_bfloat16* dst = out_mat + (size_t)row * K + g * 256;
    #pragma unroll
    for (int k = 0; k < 4; ++k) s[t64 * 4 + k] = __bfloat162float(src[t64 * 4 + k]);
    __syncthreads();
    fwht256_regular_64t(s, t64);
    #pragma unroll
    for (int k = 0; k < 4; ++k) dst[t64 * 4 + k] = __float2bfloat16_rn(s[t64 * 4 + k]);
}

// Philox-style fast hash RNG for GPU stochastic rounding (0 <= u < 1)
__device__ __forceinline__ float hash_u01(uint64_t idx, uint64_t seed) {
    uint64_t x = idx ^ (seed * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return (float)(x >> 40) * (1.0f / 16777216.0f);
}

// Merge rotated BF16 delta_W_rot[N, K] into INT8 weight[N, K] + w_scale[N] using GPU stochastic rounding!
__global__ void merge_lora_stochastic_i8_kernel(
    int8_t* __restrict__ w_i8,
    float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ dw_rot,
    float lora_scale,
    int N, int K, uint64_t seed)
{
    int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float s_red[16];
    __shared__ float s_new_sc;
    int tid = threadIdx.x;

    int8_t* wr = w_i8 + (size_t)row * K;
    const __nv_bfloat16* dwr = dw_rot + (size_t)row * K;
    float old_sc = w_scale[row];

    // Pass 1: find new absmax of (dequant(w) + lora_scale * dw_rot)
    float amax = 0.0f;
    for (int c = tid; c < K; c += 256) {
        float v = (float)wr[c] * old_sc + lora_scale * __bfloat162float(dwr[c]);
        amax = fmaxf(amax, fabsf(v));
    }
    amax = block_reduce_max_256(amax, s_red);
    if (tid == 0) {
        s_new_sc = fmaxf(amax / 127.0f, 1e-30f);
        w_scale[row] = s_new_sc;
    }
    __syncthreads();
    float inv_sc = 1.0f / s_new_sc;

    // Pass 2: stochastic rounding into INT8
    for (int c = tid; c < K; c += 256) {
        float v = (float)wr[c] * old_sc + lora_scale * __bfloat162float(dwr[c]);
        float scaled = v * inv_sc;
        float u = hash_u01((uint64_t)row * K + c, seed);
        float q = floorf(scaled + u);
        q = fminf(fmaxf(q, -128.0f), 127.0f);
        wr[c] = (int8_t)((int)q);
    }
}

// Helper: 256-pt Regular FWHT across all K/256 groups in shared memory using 256 threads (4 groups/iter).
// Self-inverse (H_256 = H_256^T = H_256^-1).
__device__ __forceinline__ void fwht256_row_256t(float* s_row, int K, int tid) {
    int num_groups = K >> 8;
    int g_local = tid >> 6; // 0..3
    int t64     = tid & 63; // 0..63
    for (int g_base = 0; g_base < num_groups; g_base += 4) {
        int g = g_base + g_local;
        float* gp = (g < num_groups) ? (s_row + g * 256) : nullptr;
        if (gp) {
            int b = t64 * 4;
            float a = gp[b], b0 = gp[b+1], c0 = gp[b+2], d0 = gp[b+3];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+1] = b0; gp[b+2] = c0; gp[b+3] = d0;
        }
        __syncthreads();
        if (gp) {
            int grp = t64 >> 2, sub = t64 & 3, b = grp * 16 + sub;
            float a = gp[b], b0 = gp[b+4], c0 = gp[b+8], d0 = gp[b+12];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+4] = b0; gp[b+8] = c0; gp[b+12] = d0;
        }
        __syncthreads();
        if (gp) {
            int grp = t64 >> 4, sub = t64 & 15, b = grp * 64 + sub;
            float a = gp[b], b0 = gp[b+16], c0 = gp[b+32], d0 = gp[b+48];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+16] = b0; gp[b+32] = c0; gp[b+48] = d0;
        }
        __syncthreads();
        if (gp) {
            int b = t64;
            float a = gp[b], b0 = gp[b+64], c0 = gp[b+128], d0 = gp[b+192];
            h4_reg_inplace(a, b0, c0, d0);
            gp[b] = a; gp[b+64] = b0; gp[b+128] = c0; gp[b+192] = d0;
        }
        __syncthreads();
    }
}

// ComfyUI v0.42+ DynamicVRAM (ModelPatcherDynamic) compatible LoRA merge into ConvRot INT8 weights:
//   1) dequant(w_i8, w_scale) -> inverse FWHT_256 -> BF16
//   2) w_bf16 = bf16(bf16(w_unrot) + bf16(dw_f32))  (matches LowVramPatch compute_dtype=bfloat16)
//   3) forward FWHT_256 -> per-row absmax -> BF16 stochastic round to INT8
__global__ void merge_lora_comfy_i8_kernel(
    int8_t* __restrict__ w_i8,      // [cn, K] (slice starting at row n0)
    float* __restrict__ w_scale,    // [cn]
    const float* __restrict__ dw_f32, // [cn, K] (already scaled by lora_scale)
    int cn, int K, int row_offset, uint64_t seed)
{
    int row = blockIdx.x;
    if (row >= cn) return;

    extern __shared__ float smem[];
    float* s_row = smem;       // [K]
    float* s_red = smem + K;   // [16]
    __shared__ float s_scalar;

    int tid = threadIdx.x;
    int8_t* wr = w_i8 + (size_t)row * K;
    const float* dwr = dw_f32 + (size_t)row * K;
    float old_sc = w_scale[row];

    // 1. Dequantize rotated INT8 row into shared memory
    for (int c = tid; c < K; c += 256) {
        s_row[c] = (float)wr[c] * old_sc;
    }
    __syncthreads();

    // 2. Inverse 256-pt Regular Hadamard (unrotate to plain weight space)
    fwht256_row_256t(s_row, K, tid);

    // 3. ComfyUI DynamicVRAM (ModelPatcherDynamic) bfloat16 weight addition:
    //    bf16(bf16(w_unrot) + bf16(dw))
    //    Matches ComfyUI v0.42+ LowVramPatch(compute_dtype=bfloat16) which preserves
    //    previz tracking on distilled Turbo LoRAs by matching ComfyUI's BF16 rounding.
    for (int c = tid; c < K; c += 256) {
        float wb = __bfloat162float(__float2bfloat16_rn(s_row[c]));
        float db = __bfloat162float(__float2bfloat16_rn(dwr[c]));
        s_row[c] = __bfloat162float(__float2bfloat16_rn(wb + db));
    }
    __syncthreads();

    // 4. Forward 256-pt Regular Hadamard (re-rotate back to ConvRot space)
    fwht256_row_256t(s_row, K, tid);

    // 5. Row absmax -> new scale -> stochastic rounding into INT8
    float amax = 0.0f;
    for (int c = tid; c < K; c += 256) amax = fmaxf(amax, fabsf(s_row[c]));
    amax = block_reduce_max_256(amax, s_red);
    if (tid == 0) {
        float sc = fmaxf(amax / 127.0f, 1e-30f);
        w_scale[row] = sc;
        s_scalar = 1.0f / sc;
    }
    __syncthreads();
    float inv_sc = s_scalar;

    uint64_t g_row = (uint64_t)(row_offset + row);
    for (int c = tid; c < K; c += 256) {
        float scaled = s_row[c] * inv_sc;
        float u = hash_u01(g_row * (uint64_t)K + (uint64_t)c, seed);
        // Match comfy_kitchen's BF16 stochastic rounding arithmetic:
        // floorf((float)(__nv_bfloat16(scaled) + __nv_bfloat16(u)))
        float sb = __bfloat162float(__float2bfloat16_rn(
            __bfloat162float(__float2bfloat16_rn(scaled)) +
            __bfloat162float(__float2bfloat16_rn(u))));
        float q = floorf(sb);
        q = fminf(fmaxf(q, -128.0f), 127.0f);
        wr[c] = (int8_t)((int)q);
    }
}

// ComfyUI-compatible LoRA merge into BF16 weights (e.g. token_refiner):
//   w_bf16 = bf16(w_bf16 + bf16(dw_f32))
__global__ void merge_lora_comfy_bf16_kernel(
    __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ dw_f32,
    size_t total)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        float wb = __bfloat162float(w_bf16[idx]);
        float db = __bfloat162float(__float2bfloat16_rn(dw_f32[idx]));
        w_bf16[idx] = __float2bfloat16_rn(wb + db);
    }
}

// ============================================================================
// C API exports
// ============================================================================
extern "C" {

int h3_dit_norm_adaln_convrot_i8(
    H3Context* ctx,
    const void* x_bf16, const void* norm_w_bf16,
    const void* adaln_f16, const int32_t* row_to_mod,
    int shift_slot, int scale_slot,
    void* out_i8, float* out_scale, void* h_unrot_bf16,
    int S, int K, float eps, int enable_pdl)
{
    size_t smem = (size_t)(K + 16) * sizeof(float);
    if (smem > 48 * 1024) {
        H3_CUDA_CHECK(cudaFuncSetAttribute(
            dit_norm_adaln_convrot_i8_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem));
    }
    H3_CUDA_CHECK(h3_launch_pdl(
        dit_norm_adaln_convrot_i8_kernel,
        dim3(S), dim3(256), smem, ctx->compute_stream, enable_pdl != 0,
        (const __nv_bfloat16*)x_bf16, (const __nv_bfloat16*)norm_w_bf16,
        (const __half*)adaln_f16, row_to_mod,
        shift_slot, scale_slot,
        (int8_t*)out_i8, out_scale, (__nv_bfloat16*)h_unrot_bf16,
        S, K, eps));
    return 0;
}

int h3_dit_swiglu_convrot_i8(
    H3Context* ctx,
    const void* fc1_out_bf16,
    void* out_i8, float* out_scale, void* act_bf16,
    int S, int K, int enable_pdl)
{
    size_t smem = (size_t)(K + 16) * sizeof(float);
    if (smem > 48 * 1024) {
        H3_CUDA_CHECK(cudaFuncSetAttribute(
            dit_swiglu_convrot_i8_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem));
    }
    H3_CUDA_CHECK(h3_launch_pdl(
        dit_swiglu_convrot_i8_kernel,
        dim3(S), dim3(256), smem, ctx->compute_stream, enable_pdl != 0,
        (const __nv_bfloat16*)fc1_out_bf16,
        (int8_t*)out_i8, out_scale, (__nv_bfloat16*)act_bf16,
        S, K));
    return 0;
}

int h3_dit_convrot_i8(
    H3Context* ctx,
    const void* x_bf16,
    void* out_i8, float* out_scale,
    int S, int K, int enable_pdl)
{
    size_t smem = (size_t)(K + 16) * sizeof(float);
    if (smem > 48 * 1024) {
        H3_CUDA_CHECK(cudaFuncSetAttribute(
            dit_convrot_i8_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem));
    }
    H3_CUDA_CHECK(h3_launch_pdl(
        dit_convrot_i8_kernel,
        dim3(S), dim3(256), smem, ctx->compute_stream, enable_pdl != 0,
        (const __nv_bfloat16*)x_bf16,
        (int8_t*)out_i8, out_scale, S, K));
    return 0;
}

int h3_dit_mul_wscale_gate(
    H3Context* ctx, const float* w_scale, const void* adaln_f16,
    int mod_row, int gate_slot, float* eff_scale, int N)
{
    int blocks = (N + 255) / 256;
    dit_mul_wscale_gate_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        w_scale, (const __half*)adaln_f16, mod_row, gate_slot, eff_scale, N);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_dit_add_gated_lora(
    H3Context* ctx, void* x_bf16, const void* lora_bf16,
    const void* adaln_f16, int mod_row, int gate_slot, int M, int N)
{
    size_t total = (size_t)M * N;
    int blocks = (int)((total + 255) / 256);
    dit_add_gated_lora_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (__nv_bfloat16*)x_bf16, (const __nv_bfloat16*)lora_bf16,
        (const __half*)adaln_f16, mod_row, gate_slot, M, N);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_dit_final_norm_adaln_f32(
    H3Context* ctx, const void* x_bf16, const void* norm_w_bf16,
    const void* adaln_final_f16, int t_row_idx, float* out_f32, int M, int K, float eps)
{
    dit_final_norm_adaln_f32_kernel<<<M, 256, 0, ctx->compute_stream>>>(
        (const __nv_bfloat16*)x_bf16, (const __nv_bfloat16*)norm_w_bf16,
        (const __half*)adaln_final_f16, t_row_idx, out_f32, M, K, eps);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_cast_f32_to_bf16(H3Context* ctx, const float* in, void* out, size_t n) {
    int blocks = (int)((n + 255) / 256);
    cast_f32_to_bf16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(in, (__nv_bfloat16*)out, n);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

// GPU Stochastic-Rounding LoRA merge into ConvRot INT8 weight:
// Given W_i8[N, K], w_scale[N], lora_A[R, K] (bf16), lora_B[N, R] (bf16), lora_scale:
//   1) A_rot = rotate_256(lora_A)
//   2) dW_rot[N, K] = lora_B[N, R] @ A_rot[R, K]  (cuBLAS BF16 GEMM)
//   3) W_i8, w_scale = stochastic_round_i8(dequant(W_i8, w_scale) + lora_scale * dW_rot)
int h3_dit_merge_lora_stochastic_i8(
    H3Context* ctx,
    void* w_i8, float* w_scale,
    const void* lora_A_bf16, const void* lora_B_bf16,
    void* a_rot_scratch, void* dw_rot_scratch,
    int N, int K, int R, float lora_scale, uint64_t seed)
{
    // 1. Rotate lora_A [R, K]
    dim3 grid(R, K >> 8);
    rotate_bf16_rows_fwht256_kernel<<<grid, 64, 0, ctx->compute_stream>>>(
        (const __nv_bfloat16*)lora_A_bf16, (__nv_bfloat16*)a_rot_scratch, R, K);
    H3_CUDA_CHECK(cudaGetLastError());

    // 2. dW_rot[N, K] (row-major) = B[N, R] @ A_rot[R, K]
    // In col-major: dW^T[K, N] = A_rot^T[K, R] @ B^T[R, N] -> (N, N)
    float alpha = 1.0f, beta = 0.0f;
    H3_CUBLAS_CHECK(cublasGemmEx(
        ctx->cublas,
        CUBLAS_OP_N, CUBLAS_OP_N,
        K, N, R,
        &alpha,
        a_rot_scratch, CUDA_R_16BF, K,
        lora_B_bf16,   CUDA_R_16BF, R,
        &beta,
        dw_rot_scratch, CUDA_R_16BF, K,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 3. Merge + stochastic round back to INT8
    merge_lora_stochastic_i8_kernel<<<N, 256, 0, ctx->compute_stream>>>(
        (int8_t*)w_i8, w_scale, (const __nv_bfloat16*)dw_rot_scratch, lora_scale, N, K, seed);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

// ComfyUI v0.42+ DynamicVRAM compatible LoRA merge into ConvRot INT8 weight (chunked rows -> <=234 MB scratch):
//   Matches ComfyUI ModelPatcherDynamic LowVramPatch (compute_dtype=bfloat16 + ConvRot INT8 BF16 requantize).
int h3_dit_merge_lora_comfy_i8(
    H3Context* ctx,
    void* w_i8, float* w_scale,
    const void* lora_A_bf16, const void* lora_B_bf16,
    void* dw_f32_scratch, int chunk_rows,
    int N, int K, int R, float lora_scale, uint64_t seed)
{
    size_t smem = (size_t)(K + 16) * sizeof(float);
    if (smem > 48 * 1024) {
        H3_CUDA_CHECK(cudaFuncSetAttribute(
            merge_lora_comfy_i8_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem));
    }
    int step = chunk_rows > 0 ? chunk_rows : N;
    float alpha = lora_scale, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += step) {
        int cn = (N - n0 < step) ? (N - n0) : step;
        const __nv_bfloat16* b_chunk = (const __nv_bfloat16*)lora_B_bf16 + (size_t)n0 * R;
        H3_CUBLAS_CHECK(cublasGemmEx(
            ctx->cublas,
            CUBLAS_OP_N, CUBLAS_OP_N,
            K, cn, R,
            &alpha,
            lora_A_bf16,    CUDA_R_16BF, K,
            b_chunk,        CUDA_R_16BF, R,
            &beta,
            dw_f32_scratch, CUDA_R_32F,  K,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        merge_lora_comfy_i8_kernel<<<cn, 256, smem, ctx->compute_stream>>>(
            (int8_t*)w_i8 + (size_t)n0 * K,
            w_scale + n0,
            (const float*)dw_f32_scratch,
            cn, K, n0, seed);
        H3_CUDA_CHECK(cudaGetLastError());
    }
    return 0;
}

// ComfyUI v0.42+ DynamicVRAM compatible LoRA merge into BF16 weight (e.g. token_refiner):
//   w_bf16 = bf16(w_bf16 + bf16(lora_scale * B @ A))
int h3_dit_merge_lora_comfy_bf16(
    H3Context* ctx,
    void* w_bf16,
    const void* lora_A_bf16, const void* lora_B_bf16,
    void* dw_f32_scratch, int chunk_rows,
    int N, int K, int R, float lora_scale)
{
    int step = chunk_rows > 0 ? chunk_rows : N;
    float alpha = lora_scale, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += step) {
        int cn = (N - n0 < step) ? (N - n0) : step;
        const __nv_bfloat16* b_chunk = (const __nv_bfloat16*)lora_B_bf16 + (size_t)n0 * R;
        H3_CUBLAS_CHECK(cublasGemmEx(
            ctx->cublas,
            CUBLAS_OP_N, CUBLAS_OP_N,
            K, cn, R,
            &alpha,
            lora_A_bf16,    CUDA_R_16BF, K,
            b_chunk,        CUDA_R_16BF, R,
            &beta,
            dw_f32_scratch, CUDA_R_32F,  K,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        size_t total = (size_t)cn * K;
        int blocks = (int)((total + 255) / 256);
        merge_lora_comfy_bf16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
            (__nv_bfloat16*)w_bf16 + (size_t)n0 * K,
            (const float*)dw_f32_scratch,
            total);
        H3_CUDA_CHECK(cudaGetLastError());
    }
    return 0;
}

// ============================================================================
// ComfyUI Standard AsymW4A8Int8Layout (W6A8 & W4A8 ConvRot) + Local tela NVFP4
// ============================================================================
__device__ __constant__ float W4A8_FIXED_LUT[16] = {
    -0.980602f, -0.794529f, -0.638165f, -0.500986f,
    -0.377321f, -0.263187f, -0.155210f, -0.050720f,
     0.052541f,  0.156985f,  0.265284f,  0.379533f,
     0.502636f,  0.638953f,  0.794876f,  0.980671f
};

__device__ __constant__ float TELA_E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Unpack ComfyUI W6A8 (bits=6, packed_k=3K/4) or W4A8 (bits=4, packed_k=K/2) -> INT8 [N, K].
// Exact match to comfy_kitchen.backends.eager.w4a8_int8._dequant_int4_grouped_to_int8.
__global__ void unpack_w4a8_to_i8_kernel(
    const uint8_t* __restrict__ qdata,
    const void* __restrict__ s_rel,
    const float* __restrict__ codebook, // optional [16]
    int8_t* __restrict__ out_i8,
    int N, int K, int bits, int group_size, int s_rel_is_fp8, int use_fixed_lut)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * K;
    if (idx >= total) return;

    int r = (int)(idx / K);
    int c = (int)(idx % K);
    int packed_k = (bits == 6) ? ((K * 3) >> 2) : (K >> 1);
    const uint8_t* row_q = qdata + (size_t)r * packed_k;

    uint8_t low_byte = row_q[c >> 1];
    int code = (c & 1) ? ((low_byte >> 4) & 0x0F) : (low_byte & 0x0F);
    float val;
    if (bits == 6) {
        uint8_t hi_byte = row_q[(K >> 1) + (c >> 2)];
        int hi = (hi_byte >> ((c & 3) << 1)) & 0x03;
        code |= (hi << 4);
        val = (float)code - 32.0f;
    } else if (codebook != nullptr) {
        val = codebook[code];
    } else if (use_fixed_lut) {
        val = W4A8_FIXED_LUT[code];
    } else {
        val = (float)code - 8.0f;
    }

    int groups = K / group_size;
    int g = c / group_size;
    size_t s_idx = (size_t)r * groups + g;
    float sc = s_rel_is_fp8
        ? __half2float(__nv_cvt_fp8_to_halfraw(((const uint8_t*)s_rel)[s_idx], __NV_E4M3))
        : ((const float*)s_rel)[s_idx];

    int q = (int)rintf(val * sc);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    out_i8[idx] = (int8_t)q;
}

// Re-pack INT8 [N, K] -> ComfyUI W6A8 / W4A8 (qdata[N, packed_k], s_rel[N, K/G]) after load-time LoRA merge.
// 1 thread per (row, group): each group (size 16 or 32) owns disjoint bytes in low & hi planes.
__global__ void pack_i8_to_w4a8_kernel(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ codebook,
    uint8_t* __restrict__ qdata,
    void* __restrict__ s_rel,
    int N, int K, int bits, int group_size, int s_rel_is_fp8, int use_fixed_lut)
{
    int groups = K / group_size;
    size_t gidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_groups = (size_t)N * groups;
    if (gidx >= total_groups) return;

    int r = (int)(gidx / groups);
    int g = (int)(gidx % groups);
    int c0 = g * group_size;
    const int8_t* w_row = w_i8 + (size_t)r * K + c0;

    int amax = 0;
    for (int i = 0; i < group_size; ++i) {
        int a = (int)w_row[i];
        if (a < 0) a = -a;
        if (a > amax) amax = a;
    }

    float denom = (bits == 6) ? 31.0f
                : (codebook != nullptr ? fmaxf(fabsf(codebook[0]), fabsf(codebook[15]))
                : (use_fixed_lut ? 0.980671f : 7.0f));
    float s_raw = fmaxf((float)amax / denom, 1e-6f);
    float s_eff;
    if (s_rel_is_fp8) {
        __nv_fp8_storage_t fp8 = __nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3);
        ((uint8_t*)s_rel)[gidx] = (uint8_t)fp8;
        s_eff = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(fp8, __NV_E4M3)), 1e-6f);
    } else {
        ((float*)s_rel)[gidx] = s_raw;
        s_eff = s_raw;
    }

    int packed_k = (bits == 6) ? ((K * 3) >> 2) : (K >> 1);
    uint8_t* row_q = qdata + (size_t)r * packed_k;
    const float* lut = (codebook != nullptr) ? codebook : (use_fixed_lut ? W4A8_FIXED_LUT : nullptr);

    auto encode_one = [&](float v) -> int {
        if (bits == 6) {
            int c = (int)rintf(v / s_eff) + 32;
            return (c < 0) ? 0 : (c > 63 ? 63 : c);
        } else if (lut != nullptr) {
            float vn = v / s_eff;
            int best = 0;
            float best_err = fabsf(vn - lut[0]);
            #pragma unroll
            for (int k = 1; k < 16; ++k) {
                float e = fabsf(vn - lut[k]);
                if (e < best_err) { best_err = e; best = k; }
            }
            return best;
        } else {
            int c = (int)rintf(v / s_eff) + 8;
            return (c < 0) ? 0 : (c > 15 ? 15 : c);
        }
    };

    int nq = group_size >> 2;
    for (int q = 0; q < nq; ++q) {
        int u0 = encode_one((float)w_row[4 * q + 0]);
        int u1 = encode_one((float)w_row[4 * q + 1]);
        int u2 = encode_one((float)w_row[4 * q + 2]);
        int u3 = encode_one((float)w_row[4 * q + 3]);
        int col = c0 + 4 * q;
        row_q[(col >> 1) + 0] = (uint8_t)((u0 & 0x0F) | ((u1 & 0x0F) << 4));
        row_q[(col >> 1) + 1] = (uint8_t)((u2 & 0x0F) | ((u3 & 0x0F) << 4));
        if (bits == 6) {
            row_q[(K >> 1) + (col >> 2)] = (uint8_t)(
                ((u0 >> 4) & 3)
                | (((u1 >> 4) & 3) << 2)
                | (((u2 >> 4) & 3) << 4)
                | (((u3 >> 4) & 3) << 6));
        }
    }
}

// Unswizzled local tela NVFP4 dequantize -> physical BF16 weight [N, K]:
//   qweight:      [N, K/2] uint8 (lo nibble = even col, hi nibble = odd col)
//   block_scales: [N, K/16] FP8 E4M3FN row-major
//   scale2_ptr:   [1] float32 global tensor scale
//   smooth_scale: optional [K] BF16 (divides column c: W_phys[r, c] = W_nvfp4[r, c] / smooth_scale[c])
__global__ void dequant_tela_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ qweight,
    const uint8_t* __restrict__ block_scales_fp8,
    const float* __restrict__ scale2_ptr,
    const __nv_bfloat16* __restrict__ smooth_scale,
    __nv_bfloat16* __restrict__ out,
    int N, int K)
{
    int num_blocks_k = K >> 4;
    size_t bidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * num_blocks_k;
    if (bidx >= total) return;

    int r = (int)(bidx / num_blocks_k);
    int cb = (int)(bidx % num_blocks_k);

    float bscale = __half2float(__nv_cvt_fp8_to_halfraw(block_scales_fp8[bidx], __NV_E4M3));
    float total_scale = bscale * (*scale2_ptr);

    const uint8_t* src = qweight + ((size_t)r * (K >> 1) + (cb << 3));
    uint64_t packed = *reinterpret_cast<const uint64_t*>(src);

    int col0 = cb << 4;
    __nv_bfloat16* dst = out + ((size_t)r * K + col0);
    __nv_bfloat162 vec[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t byte = (uint8_t)((packed >> (i * 8)) & 0xFF);
        float v0 = TELA_E2M1_LUT[byte & 0x0F] * total_scale;
        float v1 = TELA_E2M1_LUT[byte >> 4] * total_scale;
        if (smooth_scale) {
            v0 /= __bfloat162float(smooth_scale[col0 + 2 * i + 0]);
            v1 /= __bfloat162float(smooth_scale[col0 + 2 * i + 1]);
        }
        vec[i] = __floats2bfloat162_rn(v0, v1);
    }
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(vec);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<uint4*>(vec + 4);
}

__global__ void bf16_to_f16_inplace_kernel(uint16_t* __restrict__ data, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    __nv_bfloat16 bv = *reinterpret_cast<const __nv_bfloat16*>(&data[idx]);
    __half hv = __float2half_rn(__bfloat162float(bv));
    data[idx] = *reinterpret_cast<const uint16_t*>(&hv);
}

__global__ void div_row_vec_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ mat,
    const __nv_bfloat16* __restrict__ vec,
    int rows, int cols)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    int c = (int)(idx % cols);
    mat[idx] = __float2bfloat16_rn(__bfloat162float(mat[idx]) / __bfloat162float(vec[c]));
}

int h3_unpack_w4a8_to_i8(
    H3Context* ctx,
    const void* qdata, const void* s_rel, const float* codebook, void* out_i8,
    int N, int K, int bits, int group_size, int s_rel_is_fp8, int use_fixed_lut)
{
    size_t total = (size_t)N * K;
    int blocks = (int)((total + 255) / 256);
    unpack_w4a8_to_i8_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const uint8_t*)qdata, s_rel, codebook, (int8_t*)out_i8,
        N, K, bits, group_size, s_rel_is_fp8, use_fixed_lut);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_pack_i8_to_w4a8(
    H3Context* ctx,
    const void* w_i8, const float* codebook, void* qdata, void* s_rel,
    int N, int K, int bits, int group_size, int s_rel_is_fp8, int use_fixed_lut)
{
    size_t total_groups = (size_t)N * (K / group_size);
    int blocks = (int)((total_groups + 255) / 256);
    pack_i8_to_w4a8_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const int8_t*)w_i8, codebook, (uint8_t*)qdata, s_rel,
        N, K, bits, group_size, s_rel_is_fp8, use_fixed_lut);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_dequant_tela_nvfp4_to_bf16(
    H3Context* ctx,
    const void* qweight, const void* block_scales_fp8, const float* scale2_ptr,
    const void* smooth_scale_bf16, void* out_bf16, int N, int K)
{
    size_t total_blocks = (size_t)N * (K >> 4);
    int blocks = (int)((total_blocks + 255) / 256);
    dequant_tela_nvfp4_to_bf16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const uint8_t*)qweight, (const uint8_t*)block_scales_fp8, scale2_ptr,
        (const __nv_bfloat16*)smooth_scale_bf16, (__nv_bfloat16*)out_bf16, N, K);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_dit_bf16_to_f16_inplace(H3Context* ctx, void* data, size_t n) {
    int blocks = (int)((n + 255) / 256);
    bf16_to_f16_inplace_kernel<<<blocks, 256, 0, ctx->compute_stream>>>((uint16_t*)data, n);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int h3_dit_div_row_vec_bf16_inplace(H3Context* ctx, void* mat, const void* vec, int rows, int cols) {
    size_t total = (size_t)rows * cols;
    int blocks = (int)((total + 255) / 256);
    div_row_vec_bf16_inplace_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (__nv_bfloat16*)mat, (const __nv_bfloat16*)vec, rows, cols);
    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

} // extern "C"
