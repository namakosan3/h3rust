#include "h3_common.cuh"

// ============================================================================
// RDNA4 (gfx1200 / gfx1201) Native Wave32 WMMA (16x16x16) SageAttention2
//
// Architecture mapping (Wave32, lane = 0..31, lane16 = lane & 15, klane = lane >> 4):
//   v_wmma_*_16x16x16(A, B, C) computes D[16, 16] = A[16, 16] @ B[16, 16]^T + C[16, 16]
//     - A fragment: lane holds A[lane16, klane*8 + 0..7]
//     - B fragment: lane holds B[lane16, klane*8 + 0..7]
//     - C/D accum : lane holds D[klane*8 + r, lane16] for r = 0..7
//
// Transposed Attention Trick (zero-shuffle Softmax -> PV, inspired by fa4-amd):
//   - GEMM1 computes S^T[kv, q] = K[kv, D] @ Q[q, D]^T
//       -> lane16 = query row q, klane*8 + r = kv position within 16-tok subtile.
//       -> Online softmax row reduction requires ONLY ONE __shfl_xor(v, 16)!
//       -> Softmax probabilities P[q, kv] are ALREADY in the exact B-fragment layout
//          for GEMM2 with ZERO cross-lane shuffles!
//   - GEMM2 computes O^T[d, q] = V^T[d, kv] @ P^T[kv, q]
//       -> lane16 = query row q, klane*8 + r = output channel d in [dc*16 .. dc*16+15].
//       -> Final O[q, d..d+7] is contiguous per lane -> single vectorized store!
// ============================================================================

using v8f32  = float    __attribute__((ext_vector_type(8)));
using v8i32  = int32_t  __attribute__((ext_vector_type(8)));
using v2i32  = int32_t  __attribute__((ext_vector_type(2)));
using v8f16  = _Float16 __attribute__((ext_vector_type(8)));
using v8bf16 = short    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8i32 wmma_i32_s8_16x16x16(v2i32 a, v2i32 b, v8i32 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

__device__ __forceinline__ v8f32 wmma_f32_fp8_16x16x16(v2i32 a, v2i32 b, v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

__device__ __forceinline__ v8f32 wmma_f32_f16_16x16x16(v8f16 a, v8f16 b, v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ v8f32 wmma_f32_bf16_16x16x16(v8bf16 a, v8bf16 b, v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// Hardware OCP FP8 E4M3FN conversion (v_cvt_pk_fp8_f32 on gfx12)
__device__ __forceinline__ uint8_t f32_to_e4m3_hw(float v) {
    float c = __builtin_amdgcn_fmed3f(v, 448.0f, -448.0f);
    int32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(c, 0.0f, 0, false);
    return (uint8_t)(pk & 0xFF);
}

__device__ __forceinline__ int32_t pack_f32x4_to_fp8x4(float a, float b, float c, float d) {
    a = __builtin_amdgcn_fmed3f(a, 448.0f, -448.0f);
    b = __builtin_amdgcn_fmed3f(b, 448.0f, -448.0f);
    c = __builtin_amdgcn_fmed3f(c, 448.0f, -448.0f);
    d = __builtin_amdgcn_fmed3f(d, 448.0f, -448.0f);
    int32_t w = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    w = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, w, true);
    return w;
}

template <typename T>
__device__ __forceinline__ float sa_to_f32(T v);
template <> __device__ __forceinline__ float sa_to_f32<h3_bf16>(h3_bf16 v) { return bf16_to_f32(v); }
template <> __device__ __forceinline__ float sa_to_f32<__half>(__half v)   { return f16_to_f32(v); }

template <typename T>
__device__ __forceinline__ T sa_from_f32(float v);
template <> __device__ __forceinline__ h3_bf16 sa_from_f32<h3_bf16>(float v) { return f32_to_bf16(v); }
template <> __device__ __forceinline__ __half  sa_from_f32<__half>(float v)  { return f32_to_f16(v); }

template <typename T>
struct PvWmmaTraits;

template <>
struct PvWmmaTraits<h3_bf16> {
    using FragT = v8bf16;
    __device__ __forceinline__ static FragT pack8(const float p[8]) {
        FragT out;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            h3_bf16 b = f32_to_bf16(p[i]);
            union { h3_bf16 bf; short s; } u{b};
            out[i] = u.s;
        }
        return out;
    }
    __device__ __forceinline__ static FragT load8(const h3_bf16* ptr) {
        return *reinterpret_cast<const FragT*>(ptr);
    }
    __device__ __forceinline__ static v8f32 mma(FragT a, FragT b, v8f32 c) {
        return wmma_f32_bf16_16x16x16(a, b, c);
    }
};

template <>
struct PvWmmaTraits<__half> {
    using FragT = v8f16;
    __device__ __forceinline__ static FragT pack8(const float p[8]) {
        FragT out;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = (_Float16)p[i];
        }
        return out;
    }
    __device__ __forceinline__ static FragT load8(const __half* ptr) {
        return *reinterpret_cast<const FragT*>(ptr);
    }
    __device__ __forceinline__ static v8f32 mma(FragT a, FragT b, v8f32 c) {
        return wmma_f32_f16_16x16x16(a, b, c);
    }
};

// ============================================================================
// Stage 1a: Deterministic 2-stage per-head Key Mean & Smooth-V Stats
// Zero atomicAdd -> 100% bit-exact deterministic across runs!
// ============================================================================
template <typename T, int D>
__global__ void sage_k_mean_stage1_kernel(
    const T* __restrict__ K,
    float* __restrict__ partial, // [H, nchunks, D]
    int S, int H, int nchunks, int64_t k_ss, int64_t k_sh)
{
    int chunk = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (chunk >= nchunks || h >= H || d >= D) return;
    int s0 = (int)(((int64_t)chunk * S) / nchunks);
    int s1 = (int)(((int64_t)(chunk + 1) * S) / nchunks);
    float sum = 0.0f;
    const T* base = K + (int64_t)h * k_sh + d;
    for (int s = s0; s < s1; ++s) {
        sum += sa_to_f32(base[(int64_t)s * k_ss]);
    }
    partial[((size_t)h * nchunks + chunk) * D + d] = sum;
}

template <int D>
__global__ void sage_k_mean_stage2_kernel(
    const float* __restrict__ partial, // [H, nchunks, D]
    float* __restrict__ k_mean,        // [H, D]
    int S, int H, int nchunks)
{
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= H || d >= D) return;
    const float* p = partial + (size_t)h * nchunks * D + d;
    float sum = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        sum += p[(size_t)c * D];
    }
    k_mean[h * D + d] = (S > 0) ? (sum / (float)S) : 0.0f;
}

template <typename T, int D>
__global__ void sage_k_mean_single_kernel(
    const T* __restrict__ K,
    float* __restrict__ k_mean,
    int S, int H_tot, int64_t k_ss, int64_t k_sh,
    int H_per_b = 0, int64_t k_sb = 0)
{
    int bh = blockIdx.x;
    int d = threadIdx.x;
    if (bh >= H_tot || d >= D) return;
    int64_t head_off = (H_per_b > 0)
        ? ((int64_t)(bh / H_per_b) * k_sb + (int64_t)(bh % H_per_b) * k_sh)
        : ((int64_t)bh * k_sh);
    float sum = 0.0f;
    const T* base = K + head_off + d;
    for (int s = 0; s < S; ++s) {
        sum += sa_to_f32(base[(int64_t)s * k_ss]);
    }
    k_mean[bh * D + d] = (S > 0) ? (sum / (float)S) : 0.0f;
}

template <typename T, int D>
__global__ void sage_kv_stats_stage1_kernel(
    const T* __restrict__ K,
    const T* __restrict__ V,
    float* __restrict__ k_partial,
    float* __restrict__ v_sum_partial,
    float* __restrict__ v_min_partial,
    float* __restrict__ v_max_partial,
    int S, int H, int nchunks,
    int64_t k_ss, int64_t k_sh,
    int64_t v_ss, int64_t v_sh)
{
    int chunk = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (chunk >= nchunks || h >= H || d >= D) return;
    int s0 = (int)(((int64_t)chunk * S) / nchunks);
    int s1 = (int)(((int64_t)(chunk + 1) * S) / nchunks);
    float ksum = 0.0f;
    float vsum = 0.0f;
    float vmin = 1e30f;
    float vmax = -1e30f;
    const T* kbase = K + (int64_t)h * k_sh + d;
    const T* vbase = V + (int64_t)h * v_sh + d;
    for (int s = s0; s < s1; ++s) {
        ksum += sa_to_f32(kbase[(int64_t)s * k_ss]);
        float vv = sa_to_f32(vbase[(int64_t)s * v_ss]);
        vsum += vv;
        vmin = fminf(vmin, vv);
        vmax = fmaxf(vmax, vv);
    }
    size_t idx = ((size_t)h * nchunks + chunk) * D + d;
    k_partial[idx] = ksum;
    v_sum_partial[idx] = vsum;
    v_min_partial[idx] = vmin;
    v_max_partial[idx] = vmax;
}

template <int D>
__global__ void sage_kv_stats_stage2_kernel(
    const float* __restrict__ k_partial,
    const float* __restrict__ v_sum_partial,
    const float* __restrict__ v_min_partial,
    const float* __restrict__ v_max_partial,
    float* __restrict__ k_mean,
    float* __restrict__ v_mean,
    float* __restrict__ v_scale,
    int S, int H, int nchunks, float v_fp8_max)
{
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= H || d >= D) return;
    size_t off = (size_t)h * nchunks * D + d;
    const float* kp = k_partial + off;
    const float* vsp = v_sum_partial + off;
    const float* vmnp = v_min_partial + off;
    const float* vmxp = v_max_partial + off;
    float ksum = 0.0f;
    float vsum = 0.0f;
    float vmin = 1e30f;
    float vmax = -1e30f;
    for (int c = 0; c < nchunks; ++c) {
        size_t o = (size_t)c * D;
        ksum += kp[o];
        vsum += vsp[o];
        vmin = fminf(vmin, vmnp[o]);
        vmax = fmaxf(vmax, vmxp[o]);
    }
    float inv_s = (S > 0) ? (1.0f / (float)S) : 0.0f;
    float vm = vsum * inv_s;
    float centered_amax = (S > 0) ? fmaxf(vmax - vm, vm - vmin) : 0.0f;
    k_mean[h * D + d] = ksum * inv_s;
    v_mean[h * D + d] = vm;
    v_scale[h * D + d] = fmaxf(centered_amax / v_fp8_max, 1e-30f);
}

// ============================================================================
// Stage 1b: Quantize & Pre-Transpose V tiles [H, nblk, D, 64] + Block Mean Pool
// ============================================================================
template <typename T, int D>
__global__ void sage_quant_pack_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const float* __restrict__ k_mean,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_sc,
    int8_t* __restrict__ k_i8,
    float* __restrict__ k_sc,
    T* __restrict__ v_tile_t,         // [H, nblk, D, 64]
    float* __restrict__ q_pool,
    float* __restrict__ k_pool,
    int S, int S_pad, int H,
    int64_t q_ss, int64_t q_sh,
    int64_t k_ss, int64_t k_sh,
    int64_t v_ss, int64_t v_sh,
    int H_per_b = 0, int64_t q_sb = 0, int64_t k_sb = 0, int64_t v_sb = 0)
{
    int blk = blockIdx.x;
    int h   = blockIdx.y;
    int d   = threadIdx.x; // 0..D-1
    int s0  = blk * 64;
    int nblk = S_pad >> 6;
    int64_t q_hoff = (H_per_b > 0) ? ((int64_t)(h / H_per_b) * q_sb + (int64_t)(h % H_per_b) * q_sh) : ((int64_t)h * q_sh);
    int64_t k_hoff = (H_per_b > 0) ? ((int64_t)(h / H_per_b) * k_sb + (int64_t)(h % H_per_b) * k_sh) : ((int64_t)h * k_sh);
    int64_t v_hoff = (H_per_b > 0) ? ((int64_t)(h / H_per_b) * v_sb + (int64_t)(h % H_per_b) * v_sh) : ((int64_t)h * v_sh);

    float km = k_mean ? k_mean[h * D + d] : 0.0f;
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    int valid_cnt = min(64, max(0, S - s0));

    __shared__ float s_red[4];
    __shared__ T s_vt[D][64];

    for (int t = 0; t < 64; ++t) {
        int s = s0 + t;
        size_t dst_tok = (size_t)h * S_pad + s;
        if (s < S) {
            float qv = sa_to_f32(Q[(int64_t)s * q_ss + q_hoff + d]);
            float kv = sa_to_f32(K[(int64_t)s * k_ss + k_hoff + d]) - km;
            s_vt[d][t] = V[(int64_t)s * v_ss + v_hoff + d];

            q_sum += qv;
            k_sum += kv;

            int lane = d & 31;
            int wid  = d >> 5;
            constexpr int NWARPS = D / 32;

            float qa = fabsf(qv);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) qa = fmaxf(qa, H3_SHFL_DOWN(qa, o));
            if (lane == 0) s_red[wid] = qa;
            __syncthreads();
            float qmax = (d < NWARPS) ? s_red[d] : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int o = NWARPS / 2; o > 0; o >>= 1) qmax = fmaxf(qmax, H3_SHFL_DOWN(qmax, o));
                if (d == 0) s_red[0] = fmaxf(qmax / 127.0f, 1e-30f);
            }
            __syncthreads();
            float q_scale = s_red[0];
            __syncthreads();
            if (d == 0) q_sc[dst_tok] = q_scale;
            float qq = rintf(qv / q_scale);
            q_i8[dst_tok * D + d] = (int8_t)((int)fminf(fmaxf(qq, -128.0f), 127.0f));

            float ka = fabsf(kv);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ka = fmaxf(ka, H3_SHFL_DOWN(ka, o));
            if (lane == 0) s_red[wid] = ka;
            __syncthreads();
            float kmax = (d < NWARPS) ? s_red[d] : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int o = NWARPS / 2; o > 0; o >>= 1) kmax = fmaxf(kmax, H3_SHFL_DOWN(kmax, o));
                if (d == 0) s_red[0] = fmaxf(kmax / 127.0f, 1e-30f);
            }
            __syncthreads();
            float k_scale = s_red[0];
            __syncthreads();
            if (d == 0) k_sc[dst_tok] = k_scale;
            float kq = rintf(kv / k_scale);
            k_i8[dst_tok * D + d] = (int8_t)((int)fminf(fmaxf(kq, -128.0f), 127.0f));
        } else {
            q_i8[dst_tok * D + d] = 0;
            k_i8[dst_tok * D + d] = 0;
            s_vt[d][t] = sa_from_f32<T>(0.0f);
            if (d == 0) {
                q_sc[dst_tok] = 0.0f;
                k_sc[dst_tok] = 0.0f;
            }
        }
    }
    __syncthreads();

    {
        uint4* dst_v = reinterpret_cast<uint4*>(v_tile_t + ((size_t)h * nblk + blk) * D * 64);
        const uint4* src_v = reinterpret_cast<const uint4*>(&s_vt[0][0]);
        constexpr int VEC_V = (D * 64) / 8;
        for (int idx = d; idx < VEC_V; idx += D) {
            dst_v[idx] = src_v[idx];
        }
    }

    if (q_pool && k_pool && valid_cnt > 0) {
        float inv_c = 1.0f / (float)valid_cnt;
        q_pool[((size_t)h * nblk + blk) * D + d] = q_sum * inv_c;
        k_pool[((size_t)h * nblk + blk) * D + d] = k_sum * inv_c;
    }
}

template <typename T, int D>
__global__ void sage_quant_pack_fp8v_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const float* __restrict__ k_mean,
    const float* __restrict__ v_mean,
    const float* __restrict__ v_scale,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_sc,
    int8_t* __restrict__ k_i8,
    float* __restrict__ k_sc,
    uint8_t* __restrict__ v_tile_fp8,  // [H, nblk, D, 64] linear E4M3FN
    float* __restrict__ q_pool,
    float* __restrict__ k_pool,
    int S, int S_pad, int H,
    int64_t q_ss, int64_t q_sh,
    int64_t k_ss, int64_t k_sh,
    int64_t v_ss, int64_t v_sh)
{
    int blk = blockIdx.x;
    int h   = blockIdx.y;
    int d   = threadIdx.x; // 0..D-1
    int s0  = blk * 64;
    int nblk = S_pad >> 6;

    float km = k_mean ? k_mean[h * D + d] : 0.0f;
    float vm = v_mean ? v_mean[h * D + d] : 0.0f;
    float inv_vs = v_scale ? (1.0f / v_scale[h * D + d]) : 1.0f;
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    int valid_cnt = min(64, max(0, S - s0));

    __shared__ float s_red[4];
    __shared__ uint8_t s_vt[D][64];

    for (int t = 0; t < 64; ++t) {
        int s = s0 + t;
        size_t dst_tok = (size_t)h * S_pad + s;
        if (s < S) {
            float qv = sa_to_f32(Q[(int64_t)s * q_ss + (int64_t)h * q_sh + d]);
            float kv = sa_to_f32(K[(int64_t)s * k_ss + (int64_t)h * k_sh + d]) - km;
            float vv = (sa_to_f32(V[(int64_t)s * v_ss + (int64_t)h * v_sh + d]) - vm) * inv_vs;
            s_vt[d][t] = f32_to_e4m3_hw(vv);

            q_sum += qv;
            k_sum += kv;

            int lane = d & 31;
            int wid  = d >> 5;
            constexpr int NWARPS = D / 32;

            float qa = fabsf(qv);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) qa = fmaxf(qa, H3_SHFL_DOWN(qa, o));
            if (lane == 0) s_red[wid] = qa;
            __syncthreads();
            float qmax = (d < NWARPS) ? s_red[d] : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int o = NWARPS / 2; o > 0; o >>= 1) qmax = fmaxf(qmax, H3_SHFL_DOWN(qmax, o));
                if (d == 0) s_red[0] = fmaxf(qmax / 127.0f, 1e-30f);
            }
            __syncthreads();
            float q_scale = s_red[0];
            __syncthreads();
            if (d == 0) q_sc[dst_tok] = q_scale;
            float qq = rintf(qv / q_scale);
            q_i8[dst_tok * D + d] = (int8_t)((int)fminf(fmaxf(qq, -128.0f), 127.0f));

            float ka = fabsf(kv);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ka = fmaxf(ka, H3_SHFL_DOWN(ka, o));
            if (lane == 0) s_red[wid] = ka;
            __syncthreads();
            float kmax = (d < NWARPS) ? s_red[d] : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int o = NWARPS / 2; o > 0; o >>= 1) kmax = fmaxf(kmax, H3_SHFL_DOWN(kmax, o));
                if (d == 0) s_red[0] = fmaxf(kmax / 127.0f, 1e-30f);
            }
            __syncthreads();
            float k_scale = s_red[0];
            __syncthreads();
            if (d == 0) k_sc[dst_tok] = k_scale;
            float kq = rintf(kv / k_scale);
            k_i8[dst_tok * D + d] = (int8_t)((int)fminf(fmaxf(kq, -128.0f), 127.0f));
        } else {
            q_i8[dst_tok * D + d] = 0;
            k_i8[dst_tok * D + d] = 0;
            s_vt[d][t] = 0;
            if (d == 0) {
                q_sc[dst_tok] = 0.0f;
                k_sc[dst_tok] = 0.0f;
            }
        }
    }
    __syncthreads();

    {
        uint4* dst_v = reinterpret_cast<uint4*>(v_tile_fp8 + ((size_t)h * nblk + blk) * D * 64);
        const uint4* src_v = reinterpret_cast<const uint4*>(&s_vt[0][0]);
        constexpr int VEC_V = (D * 64) / 16;
        for (int idx = d; idx < VEC_V; idx += D) {
            dst_v[idx] = src_v[idx];
        }
    }

    if (q_pool && k_pool && valid_cnt > 0) {
        float inv_c = 1.0f / (float)valid_cnt;
        q_pool[((size_t)h * nblk + blk) * D + d] = q_sum * inv_c;
        k_pool[((size_t)h * nblk + blk) * D + d] = k_sum * inv_c;
    }
}

// RDNA4 FP8 QK + FP8 V quantize & linear pre-transpose (full E4M3FN [-448, 448] range
// since gfx12 FP8 WMMA accumulates natively in FP32 with zero overflow risk!)
template <typename T, int D>
__global__ void sage_quant_pack_fp8qk_fp8v_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const float* __restrict__ k_mean,
    const float* __restrict__ v_mean,
    const float* __restrict__ v_scale,
    uint8_t* __restrict__ q_fp8,       // [H, S_pad, D]
    float* __restrict__ q_tok_sc,      // [H, S_pad]
    uint8_t* __restrict__ k_fp8,       // [H, S_pad, D]
    float* __restrict__ k_qtr_sc,      // [H, nblk * 4] per-16-tok K scale
    uint8_t* __restrict__ v_tile_fp8,  // [H, nblk, D, 64] linear E4M3FN
    float* __restrict__ q_pool,
    float* __restrict__ k_pool,
    int S, int S_pad, int H,
    int64_t q_ss, int64_t q_sh,
    int64_t k_ss, int64_t k_sh,
    int64_t v_ss, int64_t v_sh)
{
    constexpr float QK_FP8_MAX = 448.0f;
    constexpr int NWARPS = D / 32;

    int blk = blockIdx.x;
    int h   = blockIdx.y;
    int d   = threadIdx.x; // 0..D-1
    int s0  = blk * 64;
    int nblk = S_pad >> 6;
    int n_kqtrs = nblk * 4;
    int lane = d & 31;
    int wid  = d >> 5;

    float km = k_mean ? k_mean[h * D + d] : 0.0f;
    float vm = v_mean ? v_mean[h * D + d] : 0.0f;
    float inv_vs = v_scale ? (1.0f / v_scale[h * D + d]) : 1.0f;
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    int valid_cnt = min(64, max(0, S - s0));

    __shared__ float s_qred[16][4];
    __shared__ float s_red[4];
    __shared__ uint8_t s_vt[D][68]; // 68B stride avoids bank conflicts during linear column writes

    // 1. Per-token FP8 Q quantization (4 x 16-token batches)
    for (int qw = 0; qw < 4; ++qw) {
        float qv[16];
        int base_t = qw * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int s = s0 + base_t + i;
            float v = (s < S) ? sa_to_f32(Q[(int64_t)s * q_ss + (int64_t)h * q_sh + d]) : 0.0f;
            qv[i] = v;
            q_sum += v;
            float qa = fabsf(v);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) qa = fmaxf(qa, H3_SHFL_DOWN(qa, o));
            if (lane == 0) s_qred[i][wid] = qa;
        }
        __syncthreads();
        if (d < 16) {
            float m = fmaxf(fmaxf(s_qred[d][0], s_qred[d][1]), fmaxf(s_qred[d][2], s_qred[d][3]));
            int s = s0 + base_t + d;
            float sc = (s < S) ? fmaxf(m / QK_FP8_MAX, 1e-30f) : 0.0f;
            s_qred[d][0] = sc;
            q_tok_sc[(size_t)h * S_pad + s] = sc;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int s = s0 + base_t + i;
            size_t dst_tok = (size_t)h * S_pad + s;
            float inv_qsc = (s < S) ? (1.0f / s_qred[i][0]) : 0.0f;
            q_fp8[dst_tok * D + d] = (s < S) ? f32_to_e4m3_hw(qv[i] * inv_qsc) : 0;
        }
    }

    // 2. Per-16-token Smooth-K FP8 + per-channel Smooth-V linear transpose
    for (int kw = 0; kw < 4; ++kw) {
        float kv[16];
        float ka = 0.0f;
        int base_t = kw * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int t = base_t + i;
            int s = s0 + t;
            if (s < S) {
                float k_val = sa_to_f32(K[(int64_t)s * k_ss + (int64_t)h * k_sh + d]) - km;
                float v_val = (sa_to_f32(V[(int64_t)s * v_ss + (int64_t)h * v_sh + d]) - vm) * inv_vs;
                kv[i] = k_val;
                k_sum += k_val;
                ka = fmaxf(ka, fabsf(k_val));
                s_vt[d][t] = f32_to_e4m3_hw(v_val);
            } else {
                kv[i] = 0.0f;
                s_vt[d][t] = 0;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ka = fmaxf(ka, H3_SHFL_DOWN(ka, o));
        if (lane == 0) s_red[wid] = ka;
        __syncthreads();
        float kmax = (d < NWARPS) ? s_red[d] : 0.0f;
        if (wid == 0) {
            #pragma unroll
            for (int o = NWARPS / 2; o > 0; o >>= 1) kmax = fmaxf(kmax, H3_SHFL_DOWN(kmax, o));
            if (d == 0) s_red[0] = fmaxf(kmax / QK_FP8_MAX, 1e-30f);
        }
        __syncthreads();
        float k_scale = s_red[0];
        float inv_ksc = 1.0f / k_scale;
        if (d == 0) k_qtr_sc[(size_t)h * n_kqtrs + blk * 4 + kw] = k_scale;
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int s = s0 + base_t + i;
            size_t dst_tok = (size_t)h * S_pad + s;
            k_fp8[dst_tok * D + d] = (s < S) ? f32_to_e4m3_hw(kv[i] * inv_ksc) : 0;
        }
    }

    __syncthreads();
    {
        uint32_t* dst_v = reinterpret_cast<uint32_t*>(v_tile_fp8 + ((size_t)h * nblk + blk) * D * 64);
        constexpr int W_PER_ROW = 16;
        constexpr int TOT_W = D * W_PER_ROW;
        #pragma unroll
        for (int idx = d; idx < TOT_W; idx += D) {
            int r = idx >> 4;
            int w = idx & 15;
            dst_v[idx] = *reinterpret_cast<const uint32_t*>(&s_vt[r][w * 4]);
        }
    }

    if (q_pool && k_pool && valid_cnt > 0) {
        float inv_c = 1.0f / (float)valid_cnt;
        q_pool[((size_t)h * nblk + blk) * D + d] = q_sum * inv_c;
        k_pool[((size_t)h * nblk + blk) * D + d] = k_sum * inv_c;
    }
}

// ============================================================================
// Stage 2: Block-Sparse Active-List Builder (exact parity with CUDA blk_meta)
// ============================================================================
template <int D>
__global__ void sage_build_sparse_mask_kernel(
    const float* __restrict__ q_pool,
    const float* __restrict__ k_pool,
    const float* __restrict__ prior_stats,
    float* __restrict__ out_stats,
    const int32_t* __restrict__ blk_meta,
    int32_t* __restrict__ active_k_idx,
    int32_t* __restrict__ active_k_cnt,
    int H, int nblk, int nqsb, int nblk_prior,
    float sm_scale, float tau, int always_dense_head_blocks, int previz_band_cs)
{
    int qsb = blockIdx.x;
    int h   = blockIdx.y;
    if (qsb >= nqsb || h >= H) return;

    int qb0 = qsb * 2;
    int qb1 = min(nblk - 1, qb0 + 1);

    __shared__ float sQ0[D];
    __shared__ float sQ1[D];
    __shared__ float s_sc0[4096];
    __shared__ float s_sc1[4096];
    __shared__ float s_red[32];

    int tid = threadIdx.x;
    for (int d = tid; d < D; d += blockDim.x) {
        sQ0[d] = q_pool[((size_t)h * nblk + qb0) * D + d] * sm_scale;
        sQ1[d] = q_pool[((size_t)h * nblk + qb1) * D + d] * sm_scale;
    }
    __syncthreads();

    float lmax0 = -1e30f;
    float lmax1 = -1e30f;
    for (int kb = tid; kb < nblk; kb += blockDim.x) {
        const float* kp = k_pool + ((size_t)h * nblk + kb) * D;
        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            float kv = kp[d];
            d0 += sQ0[d] * kv;
            d1 += sQ1[d] * kv;
        }
        if (prior_stats && nblk_prior > 0) {
            int p_idx = (kb * nblk_prior) / nblk;
            float pb = 0.25f * prior_stats[h * nblk_prior + p_idx];
            d0 += pb;
            d1 += pb;
        }
        s_sc0[kb] = d0;
        s_sc1[kb] = d1;
        lmax0 = fmaxf(lmax0, d0);
        lmax1 = fmaxf(lmax1, d1);
    }

    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmax0 = fmaxf(lmax0, H3_SHFL_DOWN(lmax0, o));
        lmax1 = fmaxf(lmax1, H3_SHFL_DOWN(lmax1, o));
    }
    if (lane == 0) { s_red[wid] = lmax0; s_red[8 + wid] = lmax1; }
    __syncthreads();
    if (wid == 0) {
        float g0 = (tid < 8) ? s_red[tid] : -1e30f;
        float g1 = (tid < 8) ? s_red[8 + tid] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            g0 = fmaxf(g0, H3_SHFL_DOWN(g0, o));
            g1 = fmaxf(g1, H3_SHFL_DOWN(g1, o));
        }
        if (tid == 0) { s_red[0] = g0; s_red[1] = g1; }
    }
    __syncthreads();
    float gmax0 = s_red[0];
    float gmax1 = s_red[1];

    float margin = 4.5f / fmaxf(tau, 0.1f);
    float th0 = gmax0 - margin;
    float th1 = gmax1 - margin;
    float hi0 = gmax0 - 2.5f;
    float hi1 = gmax1 - 2.5f;

    if (tid == 0) {
        if (out_stats) {
            out_stats[h * nblk + qb0] = s_sc0[qb0] - gmax0;
            if (qb1 != qb0) out_stats[h * nblk + qb1] = s_sc1[qb1] - gmax1;
        }
        int32_t* dst = active_k_idx + ((size_t)h * nqsb + qsb) * nblk;
        int qt0 = blk_meta ? blk_meta[qb0] : -1;
        int qt1 = blk_meta ? blk_meta[qb1] : -1;
        bool has_meta = (blk_meta != nullptr);
        bool use_band = (has_meta && previz_band_cs > 0);
        auto far_previz = [&](int qt, int kt) -> bool {
            if (!use_band || qt == -1 || qt == -2 || kt == -1 || kt == -2) return false;
            bool q_prev = (qt <= -10000);
            bool k_prev = (kt <= -10000);
            if (!q_prev && !k_prev) return false;
            int tq = q_prev ? ((-qt) - 10000) : qt;
            int tk = k_prev ? ((-kt) - 10000) : kt;
            return abs(tq - tk) > previz_band_cs;
        };

        int cnt = 0;
        for (int kb = 0; kb < nblk; ++kb) {
            int kt = has_meta ? blk_meta[kb] : -1;
            bool keep = (kb < always_dense_head_blocks)
                     || (abs(kb - qb0) <= 1)
                     || (abs(kb - qb1) <= 1)
                     || (kt == -2);
            if (!keep && kt >= 0) {
                if ((qt0 >= 0 && abs(qt0 - kt) <= 30) || (qt1 >= 0 && abs(qt1 - kt) <= 30)) {
                    keep = true;
                }
            }
            if (!keep && kt <= -10000) {
                int tk = (-kt) - 10000;
                if ((qt0 >= 0 && abs(qt0 - tk) <= 15) || (qt1 >= 0 && abs(qt1 - tk) <= 15)) {
                    keep = true;
                }
            }
            if (!keep) {
                float t0 = far_previz(qt0, kt) ? hi0 : th0;
                float t1 = far_previz(qt1, kt) ? hi1 : th1;
                keep = (s_sc0[kb] >= t0) || (s_sc1[kb] >= t1);
            }
            if (keep) dst[cnt++] = kb;
        }
        active_k_cnt[h * nqsb + qsb] = cnt;
    }
}

// ============================================================================
// Stage 3A: RDNA4 Native Wave32 WMMA INT8 QK^T + BF16/FP16 PV Attention
//   - BLOCK_M = 128 (8 waves x 16 rows), BLOCK_N = 64 (4 x 16-tok subtiles)
//   - Zero LDS bank conflicts (K stride = D+8 bytes, Vt stride = 72 elems)
//   - Zero cross-lane shuffles between Softmax and PV WMMA!
// ============================================================================
template <typename T, int D, bool ENABLE_PV_SKIP>
__global__ void __launch_bounds__(256) sage_wmma_attn_kernel(
    const int8_t* __restrict__ q_i8,
    const float* __restrict__ q_sc,
    const int8_t* __restrict__ k_i8,
    const float* __restrict__ k_sc,
    const T* __restrict__ v_tile_t,           // [H, nblk, D, 64]
    const int32_t* __restrict__ active_k_idx,
    const int32_t* __restrict__ active_k_cnt,
    T* __restrict__ O,
    int S, int S_pad, int H, int nblk, int nqsb,
    int64_t o_ss, int64_t o_sh,
    float sm_scale,
    float pv_skip_log2,
    int H_per_b = 0, int64_t o_sb = 0)
{
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_N = 64;
    constexpr int K_STEPS = D / 16;          // 8 for D=128, 4 for D=64
    constexpr int D_CHUNKS = D / 16;         // 8 for D=128, 4 for D=64
    constexpr int K_STRIDE = D + 8;          // 136B (D=128) or 72B (D=64) -> 0 bank conflicts!
    constexpr int VT_STRIDE = 72;            // 144B -> 0 bank conflicts for ds_load_b128!
    constexpr float LOG2E = 1.4426950408889634f;

    int qsb = blockIdx.x;
    int h   = blockIdx.y;
    if (qsb >= nqsb || h >= H) return;

    int tid    = threadIdx.x; // 0..255
    int wid    = tid >> 5;    // 0..7
    int lane   = tid & 31;    // 0..31
    int lane16 = lane & 15;   // 0..15 (query row within wave, and A-row within 16x16 tile)
    int klane  = lane >> 4;   // 0..1  (k-half: 0..7 or 8..15)

    int q_actual = qsb * BLOCK_M + wid * 16 + lane16;
    int q_row    = min(S_pad - 1, q_actual);
    float q_scale_log2 = q_sc[(size_t)h * S_pad + q_row] * sm_scale * LOG2E;

    // Load Q fragment for this wave into VGPRs (16 VGPRs for D=128, 8 VGPRs for D=64)
    v2i32 q_reg[K_STEPS];
    {
        const int8_t* qp = q_i8 + ((size_t)h * S_pad + q_row) * D + klane * 8;
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            q_reg[ks] = *reinterpret_cast<const v2i32*>(qp + ks * 16);
        }
    }

    __shared__ alignas(16) int8_t sK[BLOCK_N][K_STRIDE];
    __shared__ alignas(16) T      sVt[D][VT_STRIDE];
    __shared__ float              sK_sc[BLOCK_N];

    v8f32 o_acc[D_CHUNKS];
    #pragma unroll
    for (int dc = 0; dc < D_CHUNKS; ++dc) {
        o_acc[dc] = (v8f32){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i = -1e30f;
    float l_i = 0.0f;

    int num_iters = active_k_cnt ? active_k_cnt[h * nqsb + qsb] : nblk;
    const int32_t* k_list = active_k_idx ? (active_k_idx + ((size_t)h * nqsb + qsb) * nblk) : nullptr;
    const int8_t* k_head_base = k_i8 + (size_t)h * S_pad * D;
    const float*  ksc_head    = k_sc + (size_t)h * S_pad;
    const T*      vt_head     = v_tile_t + (size_t)h * nblk * D * 64;

    using Traits = PvWmmaTraits<T>;
    using PFragT = typename Traits::FragT;

    for (int iter = 0; iter < num_iters; ++iter) {
        int kb = k_list ? k_list[iter] : iter;
        int k_start = kb * BLOCK_N;

        // Cooperative vectorized load of K[64, D] and V^T[D, 64]
        {
            constexpr int U4_PER_ROW = D / 16;
            constexpr int TOT_U4 = BLOCK_N * U4_PER_ROW;
            const uint4* src_k = reinterpret_cast<const uint4*>(k_head_base + (size_t)k_start * D);
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                int r = idx / U4_PER_ROW;
                int c = idx % U4_PER_ROW;
                *reinterpret_cast<uint4*>(&sK[r][c * 16]) = src_k[idx];
            }
            if (tid < BLOCK_N) sK_sc[tid] = ksc_head[k_start + tid];
        }
        {
            constexpr int U4_PER_ROW = 8;
            constexpr int TOT_U4 = D * U4_PER_ROW;
            const uint4* src_v = reinterpret_cast<const uint4*>(vt_head + (size_t)kb * D * 64);
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                int r = idx >> 3;
                int c = idx & 7;
                *reinterpret_cast<uint4*>(&sVt[r][c * 8]) = src_v[idx];
            }
        }
        __syncthreads();

        // 1. GEMM1: S^T[64, 16] = K[64, D] @ Q[16, D]^T via INT8 WMMA
        v8i32 s_i32[4];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            s_i32[nb] = (v8i32){0, 0, 0, 0, 0, 0, 0, 0};
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            v2i32 qb = q_reg[ks];
            int k_col = ks * 16 + klane * 8;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                v2i32 ka = *reinterpret_cast<const v2i32*>(&sK[nb * 16 + lane16][k_col]);
                s_i32[nb] = wmma_i32_s8_16x16x16(ka, qb, s_i32[nb]);
            }
        }

        // 2. Dequantize scores in-place + OOB mask + row max
        v8f32 s_f32[4];
        float local_max = -1e30f;
        int kv_half_off = klane * 8;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            int kv_base = nb * 16 + kv_half_off;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int kv_loc = kv_base + r;
                float sc = ((k_start + kv_loc) < S)
                    ? ((float)s_i32[nb][r] * q_scale_log2 * sK_sc[kv_loc])
                    : -1e30f;
                s_f32[nb][r] = sc;
                local_max = fmaxf(local_max, sc);
            }
        }

        float row_max = fmaxf(local_max, H3_SHFL_XOR(local_max, 16));

        if constexpr (ENABLE_PV_SKIP) {
            int skip_ok = (m_i > -1e29f) && ((row_max - m_i) < pv_skip_log2);
            if (__syncthreads_and(skip_ok)) {
                continue;
            }
        }

        float m_new = fmaxf(m_i, row_max);
        float alpha = (m_i > -1e29f) ? exp2f(m_i - m_new) : 0.0f;

        // Pack all 4 P fragments first so s_f32[4] (32 VGPRs) dies immediately before GEMM2!
        PFragT p_frag[4];
        float local_sum = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float p_tmp[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = (s_f32[nb][r] > -1e29f) ? exp2f(s_f32[nb][r] - m_new) : 0.0f;
                p_tmp[r] = p;
                local_sum += p;
            }
            p_frag[nb] = Traits::pack8(p_tmp);
        }
        float tile_sum = local_sum + H3_SHFL_XOR(local_sum, 16);

        if (alpha != 1.0f) {
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; ++dc) {
                o_acc[dc] *= alpha;
            }
        }
        l_i = l_i * alpha + tile_sum;
        m_i = m_new;

        // 3. GEMM2: nb outer, dc inner -> 8 independent o_acc[0..7] -> ZERO WMMA RAW stalls!
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            PFragT pb = p_frag[nb];
            int v_col = nb * 16 + kv_half_off;
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; ++dc) {
                PFragT va = Traits::load8(&sVt[dc * 16 + lane16][v_col]);
                o_acc[dc] = Traits::mma(va, pb, o_acc[dc]);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize and write O[q_actual, d] (8 contiguous elements per lane!)
    if (q_actual < S) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        int64_t head_off = (H_per_b > 0)
            ? ((int64_t)(h / H_per_b) * o_sb + (int64_t)(h % H_per_b) * o_sh)
            : ((int64_t)h * o_sh);
        T* o_row = O + (int64_t)q_actual * o_ss + head_off;
        int d_half = klane * 8;
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            T out_vec[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                out_vec[r] = sa_from_f32<T>(o_acc[dc][r] * inv_l);
            }
            *reinterpret_cast<uint4*>(o_row + dc * 16 + d_half) = *reinterpret_cast<const uint4*>(out_vec);
        }
    }
}

// ============================================================================
// Stage 3B: RDNA4 Native Wave32 WMMA INT8 QK^T + FP8 E4M3FN PV (308 TF/s PV!)
//   - Smooth-V in FP8 E4M3FN + native FP32 accumulation (zero overflow!)
//   - P packed with hardware v_cvt_pk_fp8_f32 (4 insns per 16-tok subtile, 0 shuffles)
//   - LDS = 18.2 KB -> up to 3 WGs/CU residency!
// ============================================================================
template <typename T, int D, bool ENABLE_PV_SKIP>
__global__ void __launch_bounds__(256) sage_wmma_attn_fp8v_kernel(
    const int8_t* __restrict__ q_i8,
    const float* __restrict__ q_sc,
    const int8_t* __restrict__ k_i8,
    const float* __restrict__ k_sc,
    const uint8_t* __restrict__ v_tile_fp8,   // [H, nblk, D, 64] linear E4M3FN
    const float* __restrict__ v_mean,         // [H, D]
    const float* __restrict__ v_scale,        // [H, D]
    const int32_t* __restrict__ active_k_idx,
    const int32_t* __restrict__ active_k_cnt,
    T* __restrict__ O,
    int S, int S_pad, int H, int nblk, int nqsb,
    int64_t o_ss, int64_t o_sh,
    float sm_scale,
    float pv_skip_log2)
{
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_N = 64;
    constexpr int K_STEPS = D / 16;
    constexpr int D_CHUNKS = D / 16;
    constexpr int K_STRIDE = D + 8;   // 136B -> 0 bank conflicts
    constexpr int VT_STRIDE = 72;     // 72B  -> 0 bank conflicts for 8B loads!
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float P_SCALE = 448.0f;
    constexpr float INV_P_SCALE = 1.0f / P_SCALE;

    int qsb = blockIdx.x;
    int h   = blockIdx.y;
    if (qsb >= nqsb || h >= H) return;

    int tid    = threadIdx.x;
    int wid    = tid >> 5;
    int lane   = tid & 31;
    int lane16 = lane & 15;
    int klane  = lane >> 4;

    int q_actual = qsb * BLOCK_M + wid * 16 + lane16;
    int q_row    = min(S_pad - 1, q_actual);
    float q_scale_log2 = q_sc[(size_t)h * S_pad + q_row] * sm_scale * LOG2E;

    v2i32 q_reg[K_STEPS];
    {
        const int8_t* qp = q_i8 + ((size_t)h * S_pad + q_row) * D + klane * 8;
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            q_reg[ks] = *reinterpret_cast<const v2i32*>(qp + ks * 16);
        }
    }

    __shared__ alignas(16) int8_t  sK[BLOCK_N][K_STRIDE];
    __shared__ alignas(16) uint8_t sVt[D][VT_STRIDE];
    __shared__ float               sK_sc[BLOCK_N];

    v8f32 o_acc[D_CHUNKS];
    #pragma unroll
    for (int dc = 0; dc < D_CHUNKS; ++dc) {
        o_acc[dc] = (v8f32){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i = -1e30f;
    float l_i = 0.0f;

    int num_iters = active_k_cnt ? active_k_cnt[h * nqsb + qsb] : nblk;
    const int32_t* k_list = active_k_idx ? (active_k_idx + ((size_t)h * nqsb + qsb) * nblk) : nullptr;
    const int8_t*  k_head_base = k_i8 + (size_t)h * S_pad * D;
    const float*   ksc_head    = k_sc + (size_t)h * S_pad;
    const uint8_t* vt_head     = v_tile_fp8 + (size_t)h * nblk * D * 64;

    for (int iter = 0; iter < num_iters; ++iter) {
        int kb = k_list ? k_list[iter] : iter;
        int k_start = kb * BLOCK_N;

        {
            constexpr int U4_PER_ROW = D / 16;
            constexpr int TOT_U4 = BLOCK_N * U4_PER_ROW;
            const uint4* src_k = reinterpret_cast<const uint4*>(k_head_base + (size_t)k_start * D);
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                int r = idx / U4_PER_ROW;
                int c = idx % U4_PER_ROW;
                *reinterpret_cast<uint4*>(&sK[r][c * 16]) = src_k[idx];
            }
            if (tid < BLOCK_N) sK_sc[tid] = ksc_head[k_start + tid];
        }
        {
            constexpr int U4_PER_ROW = 4;
            constexpr int TOT_U4 = D * U4_PER_ROW;
            const uint4* src_v = reinterpret_cast<const uint4*>(vt_head + (size_t)kb * D * 64);
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                int r = idx >> 2;
                int c = idx & 3;
                *reinterpret_cast<uint4*>(&sVt[r][c * 16]) = src_v[idx];
            }
        }
        __syncthreads();

        // 1. GEMM1: INT8 WMMA QK^T
        v8i32 s_i32[4];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            s_i32[nb] = (v8i32){0, 0, 0, 0, 0, 0, 0, 0};
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            v2i32 qb = q_reg[ks];
            int k_col = ks * 16 + klane * 8;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                v2i32 ka = *reinterpret_cast<const v2i32*>(&sK[nb * 16 + lane16][k_col]);
                s_i32[nb] = wmma_i32_s8_16x16x16(ka, qb, s_i32[nb]);
            }
        }

        v8f32 s_f32[4];
        float local_max = -1e30f;
        int kv_half_off = klane * 8;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            int kv_base = nb * 16 + kv_half_off;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int kv_loc = kv_base + r;
                float sc = ((k_start + kv_loc) < S)
                    ? ((float)s_i32[nb][r] * q_scale_log2 * sK_sc[kv_loc])
                    : -1e30f;
                s_f32[nb][r] = sc;
                local_max = fmaxf(local_max, sc);
            }
        }

        float row_max = fmaxf(local_max, H3_SHFL_XOR(local_max, 16));

        if constexpr (ENABLE_PV_SKIP) {
            int skip_ok = (m_i > -1e29f) && ((row_max - m_i) < pv_skip_log2);
            if (__syncthreads_and(skip_ok)) {
                continue;
            }
        }

        float m_new = fmaxf(m_i, row_max);
        float alpha = (m_i > -1e29f) ? exp2f(m_i - m_new) : 0.0f;

        // Pack all 4 FP8 P fragments (8 VGPRs) first so s_f32[4] (32 VGPRs) dies before GEMM2!
        v2i32 p_frag[4];
        float local_sum = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float p[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float v = (s_f32[nb][r] > -1e29f) ? exp2f(s_f32[nb][r] - m_new) : 0.0f;
                p[r] = v;
                local_sum += v;
            }
            p_frag[nb][0] = pack_f32x4_to_fp8x4(p[0] * P_SCALE, p[1] * P_SCALE, p[2] * P_SCALE, p[3] * P_SCALE);
            p_frag[nb][1] = pack_f32x4_to_fp8x4(p[4] * P_SCALE, p[5] * P_SCALE, p[6] * P_SCALE, p[7] * P_SCALE);
        }
        float tile_sum = local_sum + H3_SHFL_XOR(local_sum, 16);

        if (alpha != 1.0f) {
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; ++dc) {
                o_acc[dc] *= alpha;
            }
        }
        l_i = l_i * alpha + tile_sum;
        m_i = m_new;

        // 3. GEMM2: nb outer, dc inner -> 8 independent o_acc[0..7] -> ZERO WMMA RAW stalls!
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            v2i32 pb = p_frag[nb];
            int v_col = nb * 16 + kv_half_off;
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; ++dc) {
                v2i32 va = *reinterpret_cast<const v2i32*>(&sVt[dc * 16 + lane16][v_col]);
                o_acc[dc] = wmma_f32_fp8_16x16x16(va, pb, o_acc[dc]);
            }
        }
        __syncthreads();
    }

    if (q_actual < S) {
        float inv_l_scaled = (l_i > 0.0f) ? (INV_P_SCALE / l_i) : 0.0f;
        T* o_row = O + (int64_t)q_actual * o_ss + (int64_t)h * o_sh;
        const float* vm_h = v_mean + (size_t)h * D;
        const float* vs_h = v_scale + (size_t)h * D;
        int d_half = klane * 8;
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            int d0 = dc * 16 + d_half;
            T out_vec[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float v = o_acc[dc][r] * inv_l_scaled * vs_h[d0 + r] + vm_h[d0 + r];
                out_vec[r] = sa_from_f32<T>(v);
            }
            *reinterpret_cast<uint4*>(o_row + d0) = *reinterpret_cast<const uint4*>(out_vec);
        }
    }
}

// ============================================================================
// Stage 3C: RDNA4 Native Wave32 WMMA FP8 QK^T + FP8 PV (SageAttention2++ gfx12)
//   - BOTH QK^T and PV run at full 308 TFLOP/s OCP FP8 E4M3FN -> FP32 peak!
//   - Per-token Q scale + per-16-tok Smooth-K scale (1:1 with WMMA subtile nb!)
//   - Per-channel Smooth-V + zero FP16 overflow risk + 18.2 KB LDS!
// ============================================================================
template <typename T, int D, bool ENABLE_PV_SKIP>
__global__ void __launch_bounds__(256) sage_wmma_attn_fp8qk_fp8v_kernel(
    const uint8_t* __restrict__ q_fp8,        // [H, S_pad, D]
    const float* __restrict__ q_tok_sc,       // [H, S_pad]
    const uint8_t* __restrict__ k_fp8,        // [H, S_pad, D]
    const float* __restrict__ k_qtr_sc,       // [H, nblk * 4]
    const uint8_t* __restrict__ v_tile_fp8,   // [H, nblk, D, 64]
    const float* __restrict__ v_mean,         // [H, D]
    const float* __restrict__ v_scale,        // [H, D]
    const int32_t* __restrict__ active_k_idx,
    const int32_t* __restrict__ active_k_cnt,
    T* __restrict__ O,
    int S, int S_pad, int H, int nblk, int nqsb,
    int64_t o_ss, int64_t o_sh,
    float sm_scale,
    float pv_skip_log2)
{
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_N = 64;
    constexpr int K_STEPS = D / 16;
    constexpr int D_CHUNKS = D / 16;
    constexpr int K_STRIDE = D + 8;   // 136B -> 0 bank conflicts
    constexpr int VT_STRIDE = 72;     // 72B  -> 0 bank conflicts
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float P_SCALE = 448.0f;
    constexpr float INV_P_SCALE = 1.0f / P_SCALE;

    int qsb = blockIdx.x;
    int h   = blockIdx.y;
    if (qsb >= nqsb || h >= H) return;

    int tid    = threadIdx.x;
    int wid    = tid >> 5;
    int lane   = tid & 31;
    int lane16 = lane & 15;
    int klane  = lane >> 4;

    int q_actual = qsb * BLOCK_M + wid * 16 + lane16;
    int q_row    = min(S_pad - 1, q_actual);
    float q_scale_log2 = q_tok_sc[(size_t)h * S_pad + q_row] * sm_scale * LOG2E;

    v2i32 q_reg[K_STEPS];
    {
        const uint8_t* qp = q_fp8 + ((size_t)h * S_pad + q_row) * D + klane * 8;
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            q_reg[ks] = *reinterpret_cast<const v2i32*>(qp + ks * 16);
        }
    }

    __shared__ alignas(16) uint8_t sK[BLOCK_N][K_STRIDE];
    __shared__ alignas(16) uint8_t sVt[D][VT_STRIDE];

    v8f32 o_acc[D_CHUNKS];
    #pragma unroll
    for (int dc = 0; dc < D_CHUNKS; ++dc) {
        o_acc[dc] = (v8f32){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i = -1e30f;
    float l_i = 0.0f;

    int num_iters = active_k_cnt ? active_k_cnt[h * nqsb + qsb] : nblk;
    const int32_t* k_list = active_k_idx ? (active_k_idx + ((size_t)h * nqsb + qsb) * nblk) : nullptr;
    const uint8_t* k_head_base = k_fp8 + (size_t)h * S_pad * D;
    const float*   kqtr_head   = k_qtr_sc + (size_t)h * (nblk * 4);
    const uint8_t* vt_head     = v_tile_fp8 + (size_t)h * nblk * D * 64;

    for (int iter = 0; iter < num_iters; ++iter) {
        int kb = k_list ? k_list[iter] : iter;
        int k_start = kb * BLOCK_N;

        {
            constexpr int U4_PER_ROW = D / 16;
            constexpr int TOT_U4 = BLOCK_N * U4_PER_ROW;
            const uint4* src_k = reinterpret_cast<const uint4*>(k_head_base + (size_t)k_start * D);
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                int r = idx / U4_PER_ROW;
                int c = idx % U4_PER_ROW;
                *reinterpret_cast<uint4*>(&sK[r][c * 16]) = src_k[idx];
            }
        }
        {
            constexpr int U4_PER_ROW = 4;
            constexpr int TOT_U4 = D * U4_PER_ROW;
            const uint4* src_v = reinterpret_cast<const uint4*>(vt_head + (size_t)kb * D * 64);
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                int r = idx >> 2;
                int c = idx & 3;
                *reinterpret_cast<uint4*>(&sVt[r][c * 16]) = src_v[idx];
            }
        }
        __syncthreads();

        // 1. GEMM1: FP8 E4M3FN WMMA QK^T (308 TFLOP/s peak!)
        v8f32 s_acc[4];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            s_acc[nb] = (v8f32){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            v2i32 qb = q_reg[ks];
            int k_col = ks * 16 + klane * 8;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                v2i32 ka = *reinterpret_cast<const v2i32*>(&sK[nb * 16 + lane16][k_col]);
                s_acc[nb] = wmma_f32_fp8_16x16x16(ka, qb, s_acc[nb]);
            }
        }

        // 2. In-place scale + OOB mask + row max (zero extra 32-VGPR array!)
        float local_max = -1e30f;
        int kv_half_off = klane * 8;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float qk_sc = q_scale_log2 * kqtr_head[kb * 4 + nb];
            int kv_base = k_start + nb * 16 + kv_half_off;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float sc = ((kv_base + r) < S) ? (s_acc[nb][r] * qk_sc) : -1e30f;
                s_acc[nb][r] = sc;
                local_max = fmaxf(local_max, sc);
            }
        }

        float row_max = fmaxf(local_max, H3_SHFL_XOR(local_max, 16));

        if constexpr (ENABLE_PV_SKIP) {
            int skip_ok = (m_i > -1e29f) && ((row_max - m_i) < pv_skip_log2);
            if (__syncthreads_and(skip_ok)) {
                continue;
            }
        }

        float m_new = fmaxf(m_i, row_max);
        float alpha = (m_i > -1e29f) ? exp2f(m_i - m_new) : 0.0f;

        // Pack all 4 FP8 P fragments (8 VGPRs) first so s_acc[4] (32 VGPRs) dies before GEMM2!
        v2i32 p_frag[4];
        float local_sum = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float p[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float v = (s_acc[nb][r] > -1e29f) ? exp2f(s_acc[nb][r] - m_new) : 0.0f;
                p[r] = v;
                local_sum += v;
            }
            p_frag[nb][0] = pack_f32x4_to_fp8x4(p[0] * P_SCALE, p[1] * P_SCALE, p[2] * P_SCALE, p[3] * P_SCALE);
            p_frag[nb][1] = pack_f32x4_to_fp8x4(p[4] * P_SCALE, p[5] * P_SCALE, p[6] * P_SCALE, p[7] * P_SCALE);
        }
        float tile_sum = local_sum + H3_SHFL_XOR(local_sum, 16);

        if (alpha != 1.0f) {
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; ++dc) {
                o_acc[dc] *= alpha;
            }
        }
        l_i = l_i * alpha + tile_sum;
        m_i = m_new;

        // 3. GEMM2: nb outer, dc inner -> 8 independent o_acc[0..7] -> ZERO WMMA RAW stalls!
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            v2i32 pb = p_frag[nb];
            int v_col = nb * 16 + kv_half_off;
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; ++dc) {
                v2i32 va = *reinterpret_cast<const v2i32*>(&sVt[dc * 16 + lane16][v_col]);
                o_acc[dc] = wmma_f32_fp8_16x16x16(va, pb, o_acc[dc]);
            }
        }
        __syncthreads();
    }

    if (q_actual < S) {
        float inv_l_scaled = (l_i > 0.0f) ? (INV_P_SCALE / l_i) : 0.0f;
        T* o_row = O + (int64_t)q_actual * o_ss + (int64_t)h * o_sh;
        const float* vm_h = v_mean + (size_t)h * D;
        const float* vs_h = v_scale + (size_t)h * D;
        int d_half = klane * 8;
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            int d0 = dc * 16 + d_half;
            T out_vec[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float v = o_acc[dc][r] * inv_l_scaled * vs_h[d0 + r] + vm_h[d0 + r];
                out_vec[r] = sa_from_f32<T>(v);
            }
            *reinterpret_cast<uint4*>(o_row + d0) = *reinterpret_cast<const uint4*>(out_vec);
        }
    }
}

// ============================================================================
// C API exports (D=128 BF16 for DiT, D=64 FP16 for Video VAE)
// ============================================================================
extern "C" {

int h3_flash_attn_f16(
    H3Context* ctx,
    const void* Q, const void* K, const void* V, void* O,
    int B, int Sq, int Sk, int Hq, int Hkv, int D,
    int64_t q_sb, int64_t q_ss, int64_t q_sh,
    int64_t k_sb, int64_t k_ss, int64_t k_sh,
    int64_t v_sb, int64_t v_ss, int64_t v_sh,
    int64_t o_sb, int64_t o_ss, int64_t o_sh,
    float scale, int is_causal);

int h3_sage_sparse_attn_d128_bf16_v2(
    H3Context* ctx,
    const void* Q, const void* K, const void* V, void* O,
    int S, int H,
    int64_t q_ss, int64_t q_sh,
    int64_t k_ss, int64_t k_sh,
    int64_t v_ss, int64_t v_sh,
    int64_t o_ss, int64_t o_sh,
    float sm_scale,
    float tau,
    int always_dense_head_blocks,
    const float* prior_stats,
    int nblk_prior,
    float* out_stats,
    void* scratch_ptr,
    int /*enable_pdl*/,
    int use_fp8_pv,
    float pv_skip_log2,
    const int32_t* blk_meta,
    int previz_band_cs)
{
    int nblk = (S + 63) >> 6;
    int nqsb = (S + 127) >> 7;
    int S_pad = nblk << 6;
    constexpr int D = 128;

    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
    uint8_t* p = (uint8_t*)scratch_ptr;
    float* k_mean = (float*)p;                p += align256((size_t)H * D * 4);
    int8_t* q_i8  = (int8_t*)p;               p += align256((size_t)H * S_pad * D);
    float* q_sc   = (float*)p;                p += align256((size_t)H * S_pad * 4);
    int8_t* k_i8  = (int8_t*)p;               p += align256((size_t)H * S_pad * D);
    float* k_sc   = (float*)p;                p += align256((size_t)H * S_pad * 4);
    uint8_t* v_slot = p;                      p += align256((size_t)H * S_pad * D * 2);
    float* q_pool = (float*)p;                p += align256((size_t)H * nblk * D * 4);
    float* k_pool = (float*)p;                p += align256((size_t)H * nblk * D * 4);
    int32_t* act_idx = (int32_t*)p;           p += align256((size_t)H * nqsb * nblk * 4);
    int32_t* act_cnt = (int32_t*)p;

    bool use_sparse = (tau > 0.0f && nblk > always_dense_head_blocks + 4 && nblk <= 4096);
    bool do_pv_skip = (pv_skip_log2 > -100.0f);
    int nchunks = min(nblk, 128);
    if (nchunks < 1) nchunks = 1;

    if (use_fp8_pv == 2) {
        // Mode 2: Native RDNA4 FP8 E4M3FN QK^T + FP8 E4M3FN PV (308 TFLOP/s, FP32 acc!)
        uint8_t* q_fp8 = (uint8_t*)q_i8;
        float* q_tok_sc = q_sc;
        uint8_t* k_fp8 = (uint8_t*)k_i8;
        float* k_qtr_sc = k_sc;
        uint8_t* v_tile_fp8 = v_slot;
        size_t fp8_bytes = align256((size_t)H * S_pad * D);
        float* v_scale = (float*)(v_slot + fp8_bytes);
        float* v_mean  = (float*)(v_slot + fp8_bytes + align256((size_t)H * D * 4));

        size_t part_bytes = align256((size_t)H * nchunks * D * 4);
        float* v_min_part = (float*)v_slot;
        float* v_max_part = (float*)(v_slot + part_bytes);

        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(sage_kv_stats_stage1_kernel<h3_bf16, D>),
            dim3(nchunks, H), dim3(D), 0, ctx->compute_stream,
            (const h3_bf16*)K, (const h3_bf16*)V,
            q_pool, k_pool, v_min_part, v_max_part,
            S, H, nchunks, k_ss, k_sh, v_ss, v_sh);
        H3_HIP_CHECK(hipGetLastError());

        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(sage_kv_stats_stage2_kernel<D>),
            dim3(H), dim3(D), 0, ctx->compute_stream,
            q_pool, k_pool, v_min_part, v_max_part,
            k_mean, v_mean, v_scale, S, H, nchunks, 448.0f);
        H3_HIP_CHECK(hipGetLastError());

        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(sage_quant_pack_fp8qk_fp8v_kernel<h3_bf16, D>),
            dim3(nblk, H), dim3(D), 0, ctx->compute_stream,
            (const h3_bf16*)Q, (const h3_bf16*)K, (const h3_bf16*)V,
            k_mean, v_mean, v_scale, q_fp8, q_tok_sc, k_fp8, k_qtr_sc, v_tile_fp8,
            use_sparse ? q_pool : nullptr,
            use_sparse ? k_pool : nullptr,
            S, S_pad, H, q_ss, q_sh, k_ss, k_sh, v_ss, v_sh);
        H3_HIP_CHECK(hipGetLastError());

        if (use_sparse) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(sage_build_sparse_mask_kernel<D>),
                dim3(nqsb, H), dim3(256), 0, ctx->compute_stream,
                q_pool, k_pool, prior_stats, out_stats, blk_meta, act_idx, act_cnt,
                H, nblk, nqsb, nblk_prior, sm_scale, tau, always_dense_head_blocks, previz_band_cs);
            H3_HIP_CHECK(hipGetLastError());
        }

        if (do_pv_skip) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(sage_wmma_attn_fp8qk_fp8v_kernel<h3_bf16, D, true>),
                dim3(nqsb, H), dim3(256), 0, ctx->compute_stream,
                q_fp8, q_tok_sc, k_fp8, k_qtr_sc, v_tile_fp8, v_mean, v_scale,
                use_sparse ? act_idx : nullptr,
                use_sparse ? act_cnt : nullptr,
                (h3_bf16*)O,
                S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(sage_wmma_attn_fp8qk_fp8v_kernel<h3_bf16, D, false>),
                dim3(nqsb, H), dim3(256), 0, ctx->compute_stream,
                q_fp8, q_tok_sc, k_fp8, k_qtr_sc, v_tile_fp8, v_mean, v_scale,
                use_sparse ? act_idx : nullptr,
                use_sparse ? act_cnt : nullptr,
                (h3_bf16*)O,
                S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2);
        }
        H3_HIP_CHECK(hipGetLastError());
        return 0;
    }

    if (use_fp8_pv) {
        // Mode 1: INT8 QK^T + FP8 E4M3FN PV
        uint8_t* v_tile_fp8 = v_slot;
        size_t fp8_bytes = align256((size_t)H * S_pad * D);
        float* v_scale = (float*)(v_slot + fp8_bytes);
        float* v_mean  = (float*)(v_slot + fp8_bytes + align256((size_t)H * D * 4));

        size_t part_bytes = align256((size_t)H * nchunks * D * 4);
        float* v_min_part = (float*)v_slot;
        float* v_max_part = (float*)(v_slot + part_bytes);

        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(sage_kv_stats_stage1_kernel<h3_bf16, D>),
            dim3(nchunks, H), dim3(D), 0, ctx->compute_stream,
            (const h3_bf16*)K, (const h3_bf16*)V,
            q_pool, k_pool, v_min_part, v_max_part,
            S, H, nchunks, k_ss, k_sh, v_ss, v_sh);
        H3_HIP_CHECK(hipGetLastError());

        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(sage_kv_stats_stage2_kernel<D>),
            dim3(H), dim3(D), 0, ctx->compute_stream,
            q_pool, k_pool, v_min_part, v_max_part,
            k_mean, v_mean, v_scale, S, H, nchunks, 448.0f);
        H3_HIP_CHECK(hipGetLastError());

        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(sage_quant_pack_fp8v_kernel<h3_bf16, D>),
            dim3(nblk, H), dim3(D), 0, ctx->compute_stream,
            (const h3_bf16*)Q, (const h3_bf16*)K, (const h3_bf16*)V,
            k_mean, v_mean, v_scale, q_i8, q_sc, k_i8, k_sc, v_tile_fp8,
            use_sparse ? q_pool : nullptr,
            use_sparse ? k_pool : nullptr,
            S, S_pad, H, q_ss, q_sh, k_ss, k_sh, v_ss, v_sh);
        H3_HIP_CHECK(hipGetLastError());

        if (use_sparse) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(sage_build_sparse_mask_kernel<D>),
                dim3(nqsb, H), dim3(256), 0, ctx->compute_stream,
                q_pool, k_pool, prior_stats, out_stats, blk_meta, act_idx, act_cnt,
                H, nblk, nqsb, nblk_prior, sm_scale, tau, always_dense_head_blocks, previz_band_cs);
            H3_HIP_CHECK(hipGetLastError());
        }

        if (do_pv_skip) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(sage_wmma_attn_fp8v_kernel<h3_bf16, D, true>),
                dim3(nqsb, H), dim3(256), 0, ctx->compute_stream,
                q_i8, q_sc, k_i8, k_sc, v_tile_fp8, v_mean, v_scale,
                use_sparse ? act_idx : nullptr,
                use_sparse ? act_cnt : nullptr,
                (h3_bf16*)O,
                S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(sage_wmma_attn_fp8v_kernel<h3_bf16, D, false>),
                dim3(nqsb, H), dim3(256), 0, ctx->compute_stream,
                q_i8, q_sc, k_i8, k_sc, v_tile_fp8, v_mean, v_scale,
                use_sparse ? act_idx : nullptr,
                use_sparse ? act_cnt : nullptr,
                (h3_bf16*)O,
                S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2);
        }
        H3_HIP_CHECK(hipGetLastError());
        return 0;
    }

    // Mode 0: INT8 QK^T + BF16 PV
    h3_bf16* v_tile = (h3_bf16*)v_slot;

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(sage_k_mean_stage1_kernel<h3_bf16, D>),
        dim3(nchunks, H), dim3(D), 0, ctx->compute_stream,
        (const h3_bf16*)K, q_pool, S, H, nchunks, k_ss, k_sh);
    H3_HIP_CHECK(hipGetLastError());

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(sage_k_mean_stage2_kernel<D>),
        dim3(H), dim3(D), 0, ctx->compute_stream,
        q_pool, k_mean, S, H, nchunks);
    H3_HIP_CHECK(hipGetLastError());

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(sage_quant_pack_kernel<h3_bf16, D>),
        dim3(nblk, H), dim3(D), 0, ctx->compute_stream,
        (const h3_bf16*)Q, (const h3_bf16*)K, (const h3_bf16*)V,
        k_mean, q_i8, q_sc, k_i8, k_sc, v_tile,
        use_sparse ? q_pool : nullptr,
        use_sparse ? k_pool : nullptr,
        S, S_pad, H, q_ss, q_sh, k_ss, k_sh, v_ss, v_sh,
        0, (int64_t)0, (int64_t)0, (int64_t)0);
    H3_HIP_CHECK(hipGetLastError());

    if (use_sparse) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(sage_build_sparse_mask_kernel<D>),
            dim3(nqsb, H), dim3(256), 0, ctx->compute_stream,
            q_pool, k_pool, prior_stats, out_stats, blk_meta, act_idx, act_cnt,
            H, nblk, nqsb, nblk_prior, sm_scale, tau, always_dense_head_blocks, previz_band_cs);
        H3_HIP_CHECK(hipGetLastError());
    }

    if (do_pv_skip) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(sage_wmma_attn_kernel<h3_bf16, D, true>),
            dim3(nqsb, H), dim3(256), 0, ctx->compute_stream,
            q_i8, q_sc, k_i8, k_sc, v_tile,
            use_sparse ? act_idx : nullptr,
            use_sparse ? act_cnt : nullptr,
            (h3_bf16*)O,
            S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2, 0, (int64_t)0);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(sage_wmma_attn_kernel<h3_bf16, D, false>),
            dim3(nqsb, H), dim3(256), 0, ctx->compute_stream,
            q_i8, q_sc, k_i8, k_sc, v_tile,
            use_sparse ? act_idx : nullptr,
            use_sparse ? act_cnt : nullptr,
            (h3_bf16*)O,
            S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2, 0, (int64_t)0);
    }
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_sage_sparse_attn_d128_bf16(
    H3Context* ctx,
    const void* Q, const void* K, const void* V, void* O,
    int S, int H,
    int64_t q_ss, int64_t q_sh,
    int64_t k_ss, int64_t k_sh,
    int64_t v_ss, int64_t v_sh,
    int64_t o_ss, int64_t o_sh,
    float sm_scale,
    float tau,
    int always_dense_head_blocks,
    const float* prior_stats,
    int nblk_prior,
    float* out_stats,
    void* scratch_ptr,
    int enable_pdl)
{
    return h3_sage_sparse_attn_d128_bf16_v2(
        ctx, Q, K, V, O, S, H,
        q_ss, q_sh, k_ss, k_sh, v_ss, v_sh, o_ss, o_sh,
        sm_scale, tau, always_dense_head_blocks,
        prior_stats, nblk_prior, out_stats, scratch_ptr, enable_pdl,
        0, -1000.0f, nullptr, 0);
}

int h3_sage_attn_d64_f16(
    H3Context* ctx,
    const void* Q, const void* K, const void* V, void* O,
    int S, int H,
    int64_t q_ss, int64_t q_sh,
    int64_t k_ss, int64_t k_sh,
    int64_t v_ss, int64_t v_sh,
    int64_t o_ss, int64_t o_sh,
    float sm_scale,
    void* scratch_ptr)
{
    if (S <= 4096) {
        return h3_flash_attn_f16(
            ctx, Q, K, V, O,
            1, S, S, H, H, 64,
            0, q_ss, q_sh,
            0, k_ss, k_sh,
            0, v_ss, v_sh,
            0, o_ss, o_sh,
            sm_scale, 0);
    }
    int nblk = (S + 63) >> 6;
    int nqsb = (S + 127) >> 7;
    int S_pad = nblk << 6;
    constexpr int D = 64;

    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
    uint8_t* p = (uint8_t*)scratch_ptr;
    float* k_mean = (float*)p;  p += align256((size_t)H * D * 4);
    int8_t* q_i8  = (int8_t*)p; p += align256((size_t)H * S_pad * D);
    float* q_sc   = (float*)p;  p += align256((size_t)H * S_pad * 4);
    int8_t* k_i8  = (int8_t*)p; p += align256((size_t)H * S_pad * D);
    float* k_sc   = (float*)p;  p += align256((size_t)H * S_pad * 4);
    __half* v_tile = (__half*)p;

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(sage_k_mean_single_kernel<__half, D>),
        dim3(H), dim3(D), 0, ctx->compute_stream,
        (const __half*)K, k_mean, S, H, k_ss, k_sh, 0, (int64_t)0);
    H3_HIP_CHECK(hipGetLastError());

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(sage_quant_pack_kernel<__half, D>),
        dim3(nblk, H), dim3(D), 0, ctx->compute_stream,
        (const __half*)Q, (const __half*)K, (const __half*)V,
        k_mean, q_i8, q_sc, k_i8, k_sc, v_tile,
        (float*)nullptr, (float*)nullptr,
        S, S_pad, H, q_ss, q_sh, k_ss, k_sh, v_ss, v_sh,
        0, (int64_t)0, (int64_t)0, (int64_t)0);
    H3_HIP_CHECK(hipGetLastError());

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(sage_wmma_attn_kernel<__half, D, false>),
        dim3(nqsb, H), dim3(256), 0, ctx->compute_stream,
        q_i8, q_sc, k_i8, k_sc, v_tile,
        (const int32_t*)nullptr, (const int32_t*)nullptr,
        (__half*)O,
        S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, -1000.0f, 0, (int64_t)0);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_sage_attn_d64_f16_batched(
    H3Context* ctx,
    const void* Q, const void* K, const void* V, void* O,
    int B, int S, int H,
    int64_t q_sb, int64_t q_ss, int64_t q_sh,
    int64_t k_sb, int64_t k_ss, int64_t k_sh,
    int64_t v_sb, int64_t v_ss, int64_t v_sh,
    int64_t o_sb, int64_t o_ss, int64_t o_sh,
    float sm_scale,
    void* scratch_ptr)
{
    int bh = B * H;
    if (S <= 4096) {
        return h3_flash_attn_f16(
            ctx, Q, K, V, O,
            B, S, S, H, H, 64,
            q_sb, q_ss, q_sh,
            k_sb, k_ss, k_sh,
            v_sb, v_ss, v_sh,
            o_sb, o_ss, o_sh,
            sm_scale, 0);
    }
    int nblk = (S + 63) >> 6;
    int nqsb = (S + 127) >> 7;
    int S_pad = nblk << 6;
    constexpr int D = 64;

    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
    uint8_t* p = (uint8_t*)scratch_ptr;
    float* k_mean = (float*)p;  p += align256((size_t)bh * D * 4);
    int8_t* q_i8  = (int8_t*)p; p += align256((size_t)bh * S_pad * D);
    float* q_sc   = (float*)p;  p += align256((size_t)bh * S_pad * 4);
    int8_t* k_i8  = (int8_t*)p; p += align256((size_t)bh * S_pad * D);
    float* k_sc   = (float*)p;  p += align256((size_t)bh * S_pad * 4);
    __half* v_tile = (__half*)p;

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(sage_k_mean_single_kernel<__half, D>),
        dim3(bh), dim3(D), 0, ctx->compute_stream,
        (const __half*)K, k_mean, S, bh, k_ss, k_sh, H, k_sb);
    H3_HIP_CHECK(hipGetLastError());

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(sage_quant_pack_kernel<__half, D>),
        dim3(nblk, bh), dim3(D), 0, ctx->compute_stream,
        (const __half*)Q, (const __half*)K, (const __half*)V,
        k_mean, q_i8, q_sc, k_i8, k_sc, v_tile,
        (float*)nullptr, (float*)nullptr,
        S, S_pad, bh, q_ss, q_sh, k_ss, k_sh, v_ss, v_sh,
        H, q_sb, k_sb, v_sb);
    H3_HIP_CHECK(hipGetLastError());

    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(sage_wmma_attn_kernel<__half, D, false>),
        dim3(nqsb, bh), dim3(256), 0, ctx->compute_stream,
        q_i8, q_sc, k_i8, k_sc, v_tile,
        (const int32_t*)nullptr, (const int32_t*)nullptr,
        (__half*)O,
        S, S_pad, bh, nblk, nqsb, o_ss, o_sh, sm_scale, -1000.0f, H, o_sb);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

size_t h3_sage_scratch_bytes(int S, int H, int D) {
    int nblk = (S + 63) >> 6;
    int nqsb = (S + 127) >> 7;
    int S_pad = nblk << 6;
    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
    size_t tot = 0;
    tot += align256((size_t)H * D * 4);           // k_mean
    tot += align256((size_t)H * S_pad * D);       // q_i8
    tot += align256((size_t)H * S_pad * 4);       // q_sc
    tot += align256((size_t)H * S_pad * D);       // k_i8
    tot += align256((size_t)H * S_pad * 4);       // k_sc
    tot += align256((size_t)H * S_pad * D * 2);   // v_tile_t
    tot += align256((size_t)H * nblk * D * 4);    // q_pool
    tot += align256((size_t)H * nblk * D * 4);    // k_pool
    tot += align256((size_t)H * nqsb * nblk * 4); // active_k_idx
    tot += align256((size_t)H * nqsb * 4);        // active_k_cnt
    return tot;
}

} // extern "C"
