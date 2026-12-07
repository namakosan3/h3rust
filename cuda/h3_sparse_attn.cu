#include "h3_common.cuh"

// ============================================================================
// Hardware PTX Tensor Core MMA & cp.async wrappers (SM80+ / SM120 Blackwell)
// ============================================================================
__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Hardware FP8 (E4M3) Tensor Core MMA with FP32 accumulator (SM89 Ada / SM120 Blackwell)
__device__ __forceinline__ void mma_e4m3_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// Hardware FP8 (E4M3) Tensor Core MMA with FP16 accumulator (2x peak vs FP32 acc on SM89/SM120!)
__device__ __forceinline__ void mma_e4m3_f16acc_m16n8k32(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr)
{
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

// Convert two f32 values (lo -> bits[7:0], hi -> bits[15:8]) to packed E4M3x2 (SM89+)
// Note PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b places `a` in upper byte [15:8] and `b` in lower byte [7:0].
__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
#else
    (void)lo; (void)hi;
    return 0;
#endif
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
    return static_cast<uint8_t>(f32x2_to_e4m3x2(v, 0.0f) & 0xffu);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

template <typename T>
__device__ __forceinline__ float sa_to_f32(T v);
template <> __device__ __forceinline__ float sa_to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float sa_to_f32<__half>(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ T sa_from_f32(float v);
template <> __device__ __forceinline__ __nv_bfloat16 sa_from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <> __device__ __forceinline__ __half sa_from_f32<__half>(float v) { return __float2half_rn(v); }

template <typename T>
__device__ __forceinline__ uint32_t sa_pack2(float a, float b);
template <> __device__ __forceinline__ uint32_t sa_pack2<__nv_bfloat16>(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}
template <> __device__ __forceinline__ uint32_t sa_pack2<__half>(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

template <typename T>
__device__ __forceinline__ void mma_pv_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3);

template <>
__device__ __forceinline__ void mma_pv_m16n8k16<__nv_bfloat16>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}

template <>
__device__ __forceinline__ void mma_pv_m16n8k16<__half>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    mma_f16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}

// ============================================================================
// Stage 1a: Deterministic 2-stage per-head Key Mean [H, D] (SageAttention Key Smoothing)
// Zero atomicAdd -> 100% bit-exact deterministic across runs and head-slicing!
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

// Deterministic 2-stage per-head K mean [H, D] + V Smooth-V mean [H, D] + V scale [H, D]
// Exact identity: max_s |V[s] - v_mean| == max(v_max - v_mean, v_mean - v_min) -> single pass!
template <typename T, int D>
__global__ void sage_kv_stats_stage1_kernel(
    const T* __restrict__ K,
    const T* __restrict__ V,
    float* __restrict__ k_partial,     // [H, nchunks, D]
    float* __restrict__ v_sum_partial, // [H, nchunks, D]
    float* __restrict__ v_min_partial, // [H, nchunks, D]
    float* __restrict__ v_max_partial, // [H, nchunks, D]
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
    const float* __restrict__ k_partial,     // [H, nchunks, D]
    const float* __restrict__ v_sum_partial, // [H, nchunks, D]
    const float* __restrict__ v_min_partial, // [H, nchunks, D]
    const float* __restrict__ v_max_partial, // [H, nchunks, D]
    float* __restrict__ k_mean,              // [H, D]
    float* __restrict__ v_mean,              // [H, D]
    float* __restrict__ v_scale,             // [H, D] = max(|V - v_mean|) / v_fp8_max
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
// Stage 1b: Per-token INT8 quantize Q and smoothed K, PRE-TRANSPOSE V into
//           [H, nblk, D, 64] tiles for zero-overhead coalesced cp.async in Attn,
//           PLUS 64-token block mean pooling!
// ============================================================================
template <typename T, int D>
__global__ void sage_quant_pack_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const float* __restrict__ k_mean, // [H, D]
    int8_t* __restrict__ q_i8,        // [H, S_pad, D]
    float* __restrict__ q_sc,         // [H, S_pad]
    int8_t* __restrict__ k_i8,        // [H, S_pad, D]
    float* __restrict__ k_sc,         // [H, S_pad]
    T* __restrict__ v_tile_t,         // [H, nblk, D, 64] pre-transposed per 64-tok tile!
    float* __restrict__ q_pool,       // optional [H, nblk, D]
    float* __restrict__ k_pool,       // optional [H, nblk, D]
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
    __shared__ T s_vt[D][64]; // 16 KB for D=128, 8 KB for D=64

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
            for (int o = 16; o > 0; o >>= 1) qa = fmaxf(qa, __shfl_down_sync(0xffffffff, qa, o));
            if (lane == 0) s_red[wid] = qa;
            __syncthreads();
            float qmax = (d < NWARPS) ? s_red[d] : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int o = NWARPS / 2; o > 0; o >>= 1) qmax = fmaxf(qmax, __shfl_down_sync(0xffffffff, qmax, o));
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
            for (int o = 16; o > 0; o >>= 1) ka = fmaxf(ka, __shfl_down_sync(0xffffffff, ka, o));
            if (lane == 0) s_red[wid] = ka;
            __syncthreads();
            float kmax = (d < NWARPS) ? s_red[d] : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int o = NWARPS / 2; o > 0; o >>= 1) kmax = fmaxf(kmax, __shfl_down_sync(0xffffffff, kmax, o));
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

    // Flush pre-transposed V tile [D, 64] to global memory with 100% coalesced uint4 stores!
    {
        uint4* dst_v = reinterpret_cast<uint4*>(v_tile_t + ((size_t)h * nblk + blk) * D * 64);
        const uint4* src_v = reinterpret_cast<const uint4*>(&s_vt[0][0]);
        constexpr int VEC_V = (D * 64) / 8; // 1024 for D=128, 512 for D=64
        for (int idx = d; idx < VEC_V; idx += D) {
            dst_v[idx] = src_v[idx];
        }
    }

    if (q_pool && k_pool && valid_cnt > 0) {
        float inv_c = 1.0f / (float)valid_cnt;
        q_pool[((size_t)h * nblk + blk) * D + d] = q_sum * inv_c;
        k_pool[((size_t)h * nblk + blk) * D + d] = k_sum * inv_c;
    }
    __syncthreads();
    H3_PDL_LAUNCH();
}

// Stage 1b (FP8 V variant): Quantize Q/K to INT8 + quantize & pre-transpose V into
// [H, nblk, D, 64] E4M3 tiles (2x smaller V bandwidth & shared memory!) + 64-tok block mean pooling!
template <typename T, int D>
__global__ void sage_quant_pack_fp8v_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const float* __restrict__ k_mean,  // [H, D]
    const float* __restrict__ v_mean,  // [H, D]
    const float* __restrict__ v_scale, // [H, D]
    int8_t* __restrict__ q_i8,         // [H, S_pad, D]
    float* __restrict__ q_sc,          // [H, S_pad]
    int8_t* __restrict__ k_i8,         // [H, S_pad, D]
    float* __restrict__ k_sc,          // [H, S_pad]
    uint8_t* __restrict__ v_tile_fp8,  // [H, nblk, D, 64] E4M3 pre-transposed!
    float* __restrict__ q_pool,        // optional [H, nblk, D]
    float* __restrict__ k_pool,        // optional [H, nblk, D]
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
    __shared__ uint8_t s_vt[D][64]; // Only 8 KB for D=128!

    for (int t = 0; t < 64; ++t) {
        int s = s0 + t;
        size_t dst_tok = (size_t)h * S_pad + s;
        if (s < S) {
            float qv = sa_to_f32(Q[(int64_t)s * q_ss + (int64_t)h * q_sh + d]);
            float kv = sa_to_f32(K[(int64_t)s * k_ss + (int64_t)h * k_sh + d]) - km;
            float vv = (sa_to_f32(V[(int64_t)s * v_ss + (int64_t)h * v_sh + d]) - vm) * inv_vs;
            s_vt[d][t] = f32_to_e4m3(vv);

            q_sum += qv;
            k_sum += kv;

            int lane = d & 31;
            int wid  = d >> 5;
            constexpr int NWARPS = D / 32;

            float qa = fabsf(qv);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) qa = fmaxf(qa, __shfl_down_sync(0xffffffff, qa, o));
            if (lane == 0) s_red[wid] = qa;
            __syncthreads();
            float qmax = (d < NWARPS) ? s_red[d] : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int o = NWARPS / 2; o > 0; o >>= 1) qmax = fmaxf(qmax, __shfl_down_sync(0xffffffff, qmax, o));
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
            for (int o = 16; o > 0; o >>= 1) ka = fmaxf(ka, __shfl_down_sync(0xffffffff, ka, o));
            if (lane == 0) s_red[wid] = ka;
            __syncthreads();
            float kmax = (d < NWARPS) ? s_red[d] : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int o = NWARPS / 2; o > 0; o >>= 1) kmax = fmaxf(kmax, __shfl_down_sync(0xffffffff, kmax, o));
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

    // Flush pre-transposed FP8 V tile [D, 64] to global memory with 100% coalesced uint4 stores!
    {
        uint4* dst_v = reinterpret_cast<uint4*>(v_tile_fp8 + ((size_t)h * nblk + blk) * D * 64);
        const uint4* src_v = reinterpret_cast<const uint4*>(&s_vt[0][0]);
        constexpr int VEC_V = (D * 64) / 16; // 512 for D=128 (4/thr!)
        for (int idx = d; idx < VEC_V; idx += D) {
            dst_v[idx] = src_v[idx];
        }
    }

    if (q_pool && k_pool && valid_cnt > 0) {
        float inv_c = 1.0f / (float)valid_cnt;
        q_pool[((size_t)h * nblk + blk) * D + d] = q_sum * inv_c;
        k_pool[((size_t)h * nblk + blk) * D + d] = k_sum * inv_c;
    }
    __syncthreads();
    H3_PDL_LAUNCH();
}

// Stage 1b (FP8 QK + FP8 V, SageAttention2++ FP16-acc variant):
// - Per-token (1-tok) FP8 E4M3 Q scaled to [-20, 20] (128 * 20 * 20 = 51200 < 65504 -> zero FP16 overflow!)
// - Per-16-token quarter-block Smooth-K FP8 E4M3 K scaled to [-20, 20] (isolates attention-sink outliers!)
// - Per-channel Smooth-V FP8 E4M3 V scaled to [-56, 56] (64 * 16 * 56 = 57344 < 65504 -> 16x wider V dynamic range!)
// - Pre-transposed AND register-layout permuted V tiles [H, nblk, D, 64] (eliminates ALL warp shuffles in P-pack!)
template <typename T, int D>
__global__ void sage_quant_pack_fp8qk_fp8v_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const float* __restrict__ k_mean,  // [H, D]
    const float* __restrict__ v_mean,  // [H, D]
    const float* __restrict__ v_scale, // [H, D] = max(|V - v_mean|) / 56.0f
    uint8_t* __restrict__ q_fp8,       // [H, S_pad, D] E4M3
    float* __restrict__ q_tok_sc,      // [H, S_pad] per-token Q scale
    uint8_t* __restrict__ k_fp8,       // [H, S_pad, D] E4M3
    float* __restrict__ k_qtr_sc,      // [H, nblk * 4] per-16-token K scale
    uint8_t* __restrict__ v_tile_fp8,  // [H, nblk, D, 64] E4M3 pre-transposed & permuted
    float* __restrict__ q_pool,        // optional [H, nblk, D]
    float* __restrict__ k_pool,        // optional [H, nblk, D]
    int S, int S_pad, int H,
    int64_t q_ss, int64_t q_sh,
    int64_t k_ss, int64_t k_sh,
    int64_t v_ss, int64_t v_sh)
{
    constexpr float QK_FP8_MAX = 20.0f;
    constexpr int NWARPS = D / 32; // 4 for D=128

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

    __shared__ float s_qred[16][4];   // 256 B: parallel per-token Q max reduction for 16 tokens in 1 barrier!
    __shared__ float s_red[4];
    __shared__ uint8_t s_vt[D][68];   // 8.5 KB: stride 68B (17 banks, gcd(17,32)=1) -> ZERO bank conflicts!

    // 1. Per-token FP8 Q quantization in 4 x 16-token batches (only 2 barriers per 16 tokens!)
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
            for (int o = 16; o > 0; o >>= 1) qa = fmaxf(qa, __shfl_down_sync(0xffffffff, qa, o));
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
            q_fp8[dst_tok * D + d] = (s < S) ? f32_to_e4m3(qv[i] * inv_qsc) : 0;
        }
    }

    // 2. Per-16-token Smooth-K FP8 quantization + per-channel Smooth-V permute (in registers -> saves 32 KB SMEM!)
    for (int kw = 0; kw < 4; ++kw) {
        float kv[16];
        float ka = 0.0f;
        int base_t = kw * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int t = base_t + i;
            int s = s0 + t;
            int p_idx = (t & 0x30) | (((t >> 1) & 3) << 2) | (((t >> 3) & 1) << 1) | (t & 1);
            if (s < S) {
                float k_val = sa_to_f32(K[(int64_t)s * k_ss + (int64_t)h * k_sh + d]) - km;
                float v_val = (sa_to_f32(V[(int64_t)s * v_ss + (int64_t)h * v_sh + d]) - vm) * inv_vs;
                kv[i] = k_val;
                k_sum += k_val;
                ka = fmaxf(ka, fabsf(k_val));
                s_vt[d][p_idx] = f32_to_e4m3(v_val);
            } else {
                kv[i] = 0.0f;
                s_vt[d][p_idx] = 0;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ka = fmaxf(ka, __shfl_down_sync(0xffffffff, ka, o));
        if (lane == 0) s_red[wid] = ka;
        __syncthreads();
        float kmax = (d < NWARPS) ? s_red[d] : 0.0f;
        if (wid == 0) {
            #pragma unroll
            for (int o = NWARPS / 2; o > 0; o >>= 1) kmax = fmaxf(kmax, __shfl_down_sync(0xffffffff, kmax, o));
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
            k_fp8[dst_tok * D + d] = (s < S) ? f32_to_e4m3(kv[i] * inv_ksc) : 0;
        }
    }

    // Flush pre-transposed & permuted FP8 V tile [D, 64] to global memory with coalesced uint32 stores (zero bank conflicts)!
    __syncthreads();
    {
        uint32_t* dst_v = reinterpret_cast<uint32_t*>(v_tile_fp8 + ((size_t)h * nblk + blk) * D * 64);
        constexpr int W_PER_ROW = 16; // 64B / 4B = 16 uint32 per row
        constexpr int TOT_W = D * W_PER_ROW; // 2048 for D=128 (16 uint32/thr)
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
    __syncthreads();
    H3_PDL_LAUNCH();
}

// ============================================================================
// Stage 2: Block-Sparse Active-List Builder (per head, per Q-superblock of 128)
// Since TensorCore Attn uses BLOCK_M = 128 (two 64-tok blocks per CTA), we
// union the active K-blocks of (2*qsb) and (2*qsb + 1)!
// Optional Structured Sparse & Previz Temporal-Band Metadata (`blk_meta[nblk]`):
//   blk_meta[b] == -2       -> Always-Keep Protected (Text / RefImage / Keyframe / Audio / Short RefVideo)
//   blk_meta[b] == -1       -> Coarse Previz Anchor (exempt from temporal-band pruning; governed by tau)
//   blk_meta[b] >= 0        -> Target Video block at time `blk_meta[b]` (centiseconds)
//   blk_meta[b] <= -10000   -> Previz CondVideo block at time `(-blk_meta[b]) - 10000` (centiseconds)
// ============================================================================
template <int D>
__global__ void sage_build_sparse_mask_kernel(
    const float* __restrict__ q_pool,      // [H, nblk, D]
    const float* __restrict__ k_pool,      // [H, nblk, D]
    const float* __restrict__ prior_stats, // optional [H, nblk_prior]
    float* __restrict__ out_stats,         // optional [H, nblk]
    const int32_t* __restrict__ blk_meta,  // optional [nblk]
    int32_t* __restrict__ active_k_idx,    // [H, nqsb, nblk]
    int32_t* __restrict__ active_k_cnt,    // [H, nqsb]
    int H, int nblk, int nqsb, int nblk_prior,
    float sm_scale, float tau, int always_dense_head_blocks, int previz_band_cs)
{
    int qsb = blockIdx.x; // 0..nqsb-1 (covers 64-tok blocks 2*qsb and 2*qsb+1)
    int h   = blockIdx.y;
    if (qsb >= nqsb || h >= H) return;

    int qb0 = qsb * 2;
    int qb1 = min(nblk - 1, qb0 + 1);

    __shared__ float sQ0[D];
    __shared__ float sQ1[D];
    __shared__ float s_sc0[4096]; // supports up to 262,144 tokens (362+ frames @ 1280x704 + refs!)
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
        lmax0 = fmaxf(lmax0, __shfl_down_sync(0xffffffff, lmax0, o));
        lmax1 = fmaxf(lmax1, __shfl_down_sync(0xffffffff, lmax1, o));
    }
    if (lane == 0) { s_red[wid] = lmax0; s_red[8 + wid] = lmax1; }
    __syncthreads();
    if (wid == 0) {
        float g0 = (tid < 8) ? s_red[tid] : -1e30f;
        float g1 = (tid < 8) ? s_red[8 + tid] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            g0 = fmaxf(g0, __shfl_down_sync(0xffffffff, g0, o));
            g1 = fmaxf(g1, __shfl_down_sync(0xffffffff, g1, o));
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
            if (!q_prev && !k_prev) return false; // TargetVideo <-> TargetVideo stays full-range!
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
                     // Always protect Text / RefImages (character face!) / Keyframes / Audio!
                     || (kt == -2);
            // Always protect Target Video temporal neighbors (+/- 2 latent frames ~= +/- 0.30s)
            // so rapid blinks & expression transitions never lose adjacent eye/face context!
            if (!keep && kt >= 0) {
                if ((qt0 >= 0 && abs(qt0 - kt) <= 30) || (qt1 >= 0 && abs(qt1 - kt) <= 30)) {
                    keep = true;
                }
            }
            // Always protect time-aligned Previz frame (+/- 1 latent frame ~= +/- 0.15s) for Target Video!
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
    __syncthreads();
    H3_PDL_LAUNCH();
}

// ============================================================================
// Stage 3: High-Throughput Pipelined TensorCore Attention (BLOCK_M=128, BLOCK_N=64)
// - 8 warps (256 threads) -> 2x K/V reuse + 2x SM occupancy!
// - XOR-swizzled uint4 shared memory -> ZERO bank conflicts!
// - cp.async double-buffered sK + overlapped sVt load behind QK^T & PV MMAs!
// - Optional SpargeAttn dynamic PV-Skip (__syncthreads_and on row_max - m < pv_skip_log2)!
// - Separate specializations for BF16/FP16 PV and FP8 (E4M3) PV!
// ============================================================================
template <typename T, int D, bool ENABLE_PV_SKIP>
__global__ void __launch_bounds__(256) sage_tensorcore_attn_kernel(
    const int8_t* __restrict__ q_i8,          // [H, S_pad, D]
    const float* __restrict__ q_sc,           // [H, S_pad]
    const int8_t* __restrict__ k_i8,          // [H, S_pad, D]
    const float* __restrict__ k_sc,           // [H, S_pad]
    const T* __restrict__ v_tile_t,           // [H, nblk, D, 64]
    const int32_t* __restrict__ active_k_idx, // optional [H, nqsb, nblk]
    const int32_t* __restrict__ active_k_cnt, // optional [H, nqsb]
    T* __restrict__ O,                        // [S, H, D]
    int S, int S_pad, int H, int nblk, int nqsb,
    int64_t o_ss, int64_t o_sh,
    float sm_scale,
    float pv_skip_log2,
    int H_per_b = 0, int64_t o_sb = 0)
{
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_N = 64;
    constexpr int D_TILES = D / 8;      // 16 for D=128, 8 for D=64
    constexpr int K_STEPS = D / 32;     // 4 for D=128, 2 for D=64
    constexpr int K_U4_PER_ROW = D / 16;// 8 for D=128, 4 for D=64
    constexpr int K_SWIZ_MASK = K_U4_PER_ROW - 1; // 7 for D=128, 3 for D=64
    constexpr int V_U4_PER_ROW = 8;     // 64 * 2B / 16B = 8

    int qsb = blockIdx.x;
    int h   = blockIdx.y;
    if (qsb >= nqsb || h >= H) return;

    int tid  = threadIdx.x; // 0..255
    int wid  = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int grp  = lane >> 2;   // 0..7
    int t4   = lane & 3;    // 0..3

    int q_row0 = min(S_pad - 1, qsb * BLOCK_M + wid * 16 + grp);
    int q_row1 = min(S_pad - 1, qsb * BLOCK_M + wid * 16 + grp + 8);
    int q_actual0 = qsb * BLOCK_M + wid * 16 + grp;
    int q_actual1 = q_actual0 + 8;

    H3_PDL_WAIT();

    // Load warp's 16xD Q_i8 slice permanently into registers
    uint32_t q_reg[K_STEPS][4];
    const int8_t* q_head = q_i8 + (size_t)h * S_pad * D;
    const float* qsc_head = q_sc + (size_t)h * S_pad;
    float qsc0 = qsc_head[q_row0] * sm_scale * 1.4426950408889634f;
    float qsc1 = qsc_head[q_row1] * sm_scale * 1.4426950408889634f;

    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
        int k_off = ks * 32 + t4 * 4;
        q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row0 * D + k_off);
        q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row1 * D + k_off);
        q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row0 * D + k_off + 16);
        q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row1 * D + k_off + 16);
    }

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    // Double-buffered XOR-swizzled sK (2 x 8KB) + single XOR-swizzled sVt (16KB) = 32.5 KB!
    __shared__ uint4 sK[2][BLOCK_N][K_U4_PER_ROW];
    __shared__ float sKsc[2][BLOCK_N];
    __shared__ uint4 sVt[D][V_U4_PER_ROW];

    const int8_t* k_head = k_i8 + (size_t)h * S_pad * D;
    const float* ksc_head = k_sc + (size_t)h * S_pad;
    const T* vt_head = v_tile_t + (size_t)h * nblk * D * 64;

    int num_iter = active_k_cnt ? active_k_cnt[h * nqsb + qsb] : nblk;
    const int32_t* k_list = active_k_idx ? (active_k_idx + ((size_t)h * nqsb + qsb) * nblk) : nullptr;
    if (num_iter <= 0) return;

    auto issue_load_k = [&](int stage, int kb) {
        int k_base = kb * BLOCK_N;
        const uint4* src_k = reinterpret_cast<const uint4*>(k_head + (size_t)k_base * D);
        constexpr int VEC_K = BLOCK_N * K_U4_PER_ROW; // 512 for D=128 (2/thr!), 256 for D=64 (1/thr!)
        #pragma unroll
        for (int idx = tid; idx < VEC_K; idx += 256) {
            int r = idx / K_U4_PER_ROW;
            int u = idx & K_SWIZ_MASK;
            cp_async_cg_16(&sK[stage][r][u ^ (r & K_SWIZ_MASK)], &src_k[idx]);
        }
        if (tid < BLOCK_N) {
            sKsc[stage][tid] = ksc_head[k_base + tid];
        }
        cp_async_commit();
    };

    auto issue_load_vt = [&](int kb) {
        const uint4* src_v = reinterpret_cast<const uint4*>(vt_head + (size_t)kb * D * 64);
        constexpr int VEC_V = D * V_U4_PER_ROW; // 1024 for D=128 (4/thr!), 512 for D=64 (2/thr!)
        #pragma unroll
        for (int idx = tid; idx < VEC_V; idx += 256) {
            int r = idx >> 3;  // 0..D-1
            int u = idx & 7;   // 0..7
            cp_async_cg_16(&sVt[r][u ^ (r & 7)], &src_v[idx]);
        }
        cp_async_commit();
    };

    // Prologue: prefetch K[0]
    int cur = 0;
    int kb_cur = k_list ? k_list[0] : 0;
    issue_load_k(0, kb_cur);
    cp_async_wait_all();
    __syncthreads();

    for (int it = 0; it < num_iter; ++it) {
        int k_base = kb_cur * BLOCK_N;

        // Overlap V_tile[it] load from global/L2 WHILE TensorCores compute QK^T + softmax (when PV-Skip disabled)!
        if constexpr (!ENABLE_PV_SKIP) {
            issue_load_vt(kb_cur);
        }

        // 1. Hardware INT8 TensorCore QK^T: S[16, 64] = Q_i8[16, D] @ sK[cur][64, D]^T
        float s_f32[8][4];
        float row_max0 = -1e30f;
        float row_max1 = -1e30f;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            int n_row = nt * 8 + grp;
            int n_swiz = n_row & K_SWIZ_MASK;
            #pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sK[cur][n_row][(ks * 2) ^ n_swiz]);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&sK[cur][n_row][(ks * 2 + 1) ^ n_swiz]);
                mma_s8_m16n8k32(
                    acc0, acc1, acc2, acc3,
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    p0[t4], p1[t4],
                    acc0, acc1, acc2, acc3);
            }
            int col0 = nt * 8 + t4 * 2;
            int col1 = col0 + 1;
            float sc0 = sKsc[cur][col0];
            float sc1 = sKsc[cur][col1];
            bool v0 = (k_base + col0) < S;
            bool v1 = (k_base + col1) < S;

            float f0 = v0 ? ((float)acc0 * qsc0 * sc0) : -1e30f;
            float f1 = v1 ? ((float)acc1 * qsc0 * sc1) : -1e30f;
            float f2 = v0 ? ((float)acc2 * qsc1 * sc0) : -1e30f;
            float f3 = v1 ? ((float)acc3 * qsc1 * sc1) : -1e30f;

            s_f32[nt][0] = f0; s_f32[nt][1] = f1;
            s_f32[nt][2] = f2; s_f32[nt][3] = f3;

            row_max0 = fmaxf(row_max0, fmaxf(f0, f1));
            row_max1 = fmaxf(row_max1, fmaxf(f2, f3));
        }

        // Reduce row_max across the 4 lanes owning the same query row
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 2));

        // SpargeAttn Dynamic PV-Skip: if ALL 128 query rows have negligible weight in this K-block,
        // skip V load, exp2f, and PV MMA completely!
        if constexpr (ENABLE_PV_SKIP) {
            bool skip0 = (q_actual0 >= S) || ((m0 > -1e20f) && ((row_max0 - m0) < pv_skip_log2));
            bool skip1 = (q_actual1 >= S) || ((m1 > -1e20f) && ((row_max1 - m1) < pv_skip_log2));
            if (__syncthreads_and(skip0 && skip1)) {
                if (it + 1 < num_iter) {
                    int next = cur ^ 1;
                    int kb_next = k_list ? k_list[it + 1] : (it + 1);
                    issue_load_k(next, kb_next);
                    cp_async_wait_all();
                    __syncthreads();
                    cur = next;
                    kb_cur = kb_next;
                }
                continue;
            }
            // Overlap V load behind online softmax + exp2f + P packing!
            issue_load_vt(kb_cur);
        }

        float m0_new = fmaxf(m0, row_max0);
        float m1_new = fmaxf(m1, row_max1);
        float alpha0 = exp2f(m0 - m0_new);
        float alpha1 = exp2f(m1 - m1_new);
        l0 *= alpha0;
        l1 *= alpha1;

        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }

        uint32_t p_reg[4][4];
        float p_sum0 = 0.0f;
        float p_sum1 = 0.0f;

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int nt0 = kt * 2;
            int nt1 = kt * 2 + 1;
            float p0 = exp2f(s_f32[nt0][0] - m0_new);
            float p1 = exp2f(s_f32[nt0][1] - m0_new);
            float p2 = exp2f(s_f32[nt0][2] - m1_new);
            float p3 = exp2f(s_f32[nt0][3] - m1_new);
            float p4 = exp2f(s_f32[nt1][0] - m0_new);
            float p5 = exp2f(s_f32[nt1][1] - m0_new);
            float p6 = exp2f(s_f32[nt1][2] - m1_new);
            float p7 = exp2f(s_f32[nt1][3] - m1_new);

            p_sum0 += (p0 + p1 + p4 + p5);
            p_sum1 += (p2 + p3 + p6 + p7);

            p_reg[kt][0] = sa_pack2<T>(p0, p1);
            p_reg[kt][1] = sa_pack2<T>(p2, p3);
            p_reg[kt][2] = sa_pack2<T>(p4, p5);
            p_reg[kt][3] = sa_pack2<T>(p6, p7);
        }

        p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 1);
        p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 2);
        p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 1);
        p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 2);
        l0 += p_sum0;
        l1 += p_sum1;
        m0 = m0_new;
        m1 = m1_new;

        // Wait for V_tile[it] to arrive!
        cp_async_wait_all();
        __syncthreads();

        // Overlap K[it + 1] prefetch into sK[1 - cur] WHILE TensorCores compute PV!
        int next = cur ^ 1;
        int kb_next = 0;
        if (it + 1 < num_iter) {
            kb_next = k_list ? k_list[it + 1] : (it + 1);
            issue_load_k(next, kb_next);
        }

        // 2. Hardware BF16/FP16 TensorCore PV: O_acc[16, D] += P[16, 64] @ sVt[D, 64]^T
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int d_row = dt * 8 + grp;
            int d_swiz = d_row & 7;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(&sVt[d_row][(kt * 2) ^ d_swiz]);
                const uint32_t* vp1 = reinterpret_cast<const uint32_t*>(&sVt[d_row][(kt * 2 + 1) ^ d_swiz]);
                mma_pv_m16n8k16<T>(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                    vp0[t4], vp1[t4],
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
            }
        }

        if (it + 1 < num_iter) {
            cp_async_wait_all();
            __syncthreads();
            cur = next;
            kb_cur = kb_next;
        }
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    int64_t o_hoff = (H_per_b > 0)
        ? ((int64_t)(h / H_per_b) * o_sb + (int64_t)(h % H_per_b) * o_sh)
        : ((int64_t)h * o_sh);

    if (q_actual0 < S) {
        T* out0 = O + (int64_t)q_actual0 * o_ss + o_hoff;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int c0 = dt * 8 + t4 * 2;
            out0[c0 + 0] = sa_from_f32<T>(o_acc[dt][0] * inv_l0);
            out0[c0 + 1] = sa_from_f32<T>(o_acc[dt][1] * inv_l0);
        }
    }
    if (q_actual1 < S) {
        T* out1 = O + (int64_t)q_actual1 * o_ss + o_hoff;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int c0 = dt * 8 + t4 * 2;
            out1[c0 + 0] = sa_from_f32<T>(o_acc[dt][2] * inv_l1);
            out1[c0 + 1] = sa_from_f32<T>(o_acc[dt][3] * inv_l1);
        }
    }
}

// ============================================================================
// Stage 3 (FP8 E4M3 PV Variant): SageAttention2 INT8 QK^T + FP8 E4M3 PV + SpargeAttn PV-Skip
// - 2x higher PV TensorCore throughput on SM89 (RTX 4090) & SM120 (RTX 5090)!
// - 2x smaller V global/L2 bandwidth & 8 KB sVt shared memory (zero bank conflicts)!
// - Per-channel v_scale[H, D] + 448.0f P scaling preserves high accuracy!
// ============================================================================
template <typename T, int D, bool ENABLE_PV_SKIP>
__global__ void __launch_bounds__(256) sage_tensorcore_attn_fp8v_kernel(
    const int8_t* __restrict__ q_i8,          // [H, S_pad, D]
    const float* __restrict__ q_sc,           // [H, S_pad]
    const int8_t* __restrict__ k_i8,          // [H, S_pad, D]
    const float* __restrict__ k_sc,           // [H, S_pad]
    const uint8_t* __restrict__ v_tile_fp8,   // [H, nblk, D, 64] E4M3
    const float* __restrict__ v_mean,         // [H, D] Smooth-V mean
    const float* __restrict__ v_scale,        // [H, D] Smooth-V scale
    const int32_t* __restrict__ active_k_idx, // optional [H, nqsb, nblk]
    const int32_t* __restrict__ active_k_cnt, // optional [H, nqsb]
    T* __restrict__ O,                        // [S, H, D]
    int S, int S_pad, int H, int nblk, int nqsb,
    int64_t o_ss, int64_t o_sh,
    float sm_scale,
    float pv_skip_log2)
{
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_N = 64;
    constexpr int D_TILES = D / 8;      // 16 for D=128
    constexpr int K_STEPS = D / 32;     // 4 for D=128
    constexpr int K_U4_PER_ROW = D / 16;// 8 for D=128
    constexpr int K_SWIZ_MASK = K_U4_PER_ROW - 1;
    constexpr int V_U4_PER_ROW = 4;     // 64 * 1B / 16B = 4

    int qsb = blockIdx.x;
    int h   = blockIdx.y;
    if (qsb >= nqsb || h >= H) return;

    int tid  = threadIdx.x; // 0..255
    int wid  = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int grp  = lane >> 2;   // 0..7
    int t4   = lane & 3;    // 0..3
    int lane_base = lane & ~3;
    int src_lo = lane_base + ((t4 & 1) * 2);
    int src_hi = src_lo + 1;

    int q_row0 = min(S_pad - 1, qsb * BLOCK_M + wid * 16 + grp);
    int q_row1 = min(S_pad - 1, qsb * BLOCK_M + wid * 16 + grp + 8);
    int q_actual0 = qsb * BLOCK_M + wid * 16 + grp;
    int q_actual1 = q_actual0 + 8;

    H3_PDL_WAIT();

    uint32_t q_reg[K_STEPS][4];
    const int8_t* q_head = q_i8 + (size_t)h * S_pad * D;
    const float* qsc_head = q_sc + (size_t)h * S_pad;
    float qsc0 = qsc_head[q_row0] * sm_scale * 1.4426950408889634f;
    float qsc1 = qsc_head[q_row1] * sm_scale * 1.4426950408889634f;

    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
        int k_off = ks * 32 + t4 * 4;
        q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row0 * D + k_off);
        q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row1 * D + k_off);
        q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row0 * D + k_off + 16);
        q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row1 * D + k_off + 16);
    }

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    // Double-buffered XOR-swizzled sK (2 x 8KB) + single FP8 sVt (8KB) = only 24.5 KB!
    __shared__ uint4 sK[2][BLOCK_N][K_U4_PER_ROW];
    __shared__ float sKsc[2][BLOCK_N];
    __shared__ uint4 sVt[D][V_U4_PER_ROW];

    const int8_t* k_head = k_i8 + (size_t)h * S_pad * D;
    const float* ksc_head = k_sc + (size_t)h * S_pad;
    const uint8_t* vt_head = v_tile_fp8 + (size_t)h * nblk * D * 64;

    int num_iter = active_k_cnt ? active_k_cnt[h * nqsb + qsb] : nblk;
    const int32_t* k_list = active_k_idx ? (active_k_idx + ((size_t)h * nqsb + qsb) * nblk) : nullptr;
    if (num_iter <= 0) return;

    auto issue_load_k = [&](int stage, int kb) {
        int k_base = kb * BLOCK_N;
        const uint4* src_k = reinterpret_cast<const uint4*>(k_head + (size_t)k_base * D);
        constexpr int VEC_K = BLOCK_N * K_U4_PER_ROW;
        #pragma unroll
        for (int idx = tid; idx < VEC_K; idx += 256) {
            int r = idx / K_U4_PER_ROW;
            int u = idx & K_SWIZ_MASK;
            cp_async_cg_16(&sK[stage][r][u ^ (r & K_SWIZ_MASK)], &src_k[idx]);
        }
        if (tid < BLOCK_N) {
            sKsc[stage][tid] = ksc_head[k_base + tid];
        }
        cp_async_commit();
    };

    auto issue_load_vt = [&](int kb) {
        const uint4* src_v = reinterpret_cast<const uint4*>(vt_head + (size_t)kb * D * 64);
        constexpr int VEC_V = D * V_U4_PER_ROW; // 512 for D=128 (only 2 uint4/thread!)
        #pragma unroll
        for (int idx = tid; idx < VEC_V; idx += 256) {
            int r = idx >> 2;  // 0..D-1
            int u = idx & 3;   // 0..3
            cp_async_cg_16(&sVt[r][u ^ ((r >> 1) & 3)], &src_v[idx]);
        }
        cp_async_commit();
    };

    int cur = 0;
    int kb_cur = k_list ? k_list[0] : 0;
    issue_load_k(0, kb_cur);
    cp_async_wait_all();
    __syncthreads();

    for (int it = 0; it < num_iter; ++it) {
        int k_base = kb_cur * BLOCK_N;

        if constexpr (!ENABLE_PV_SKIP) {
            issue_load_vt(kb_cur);
        }

        // 1. Hardware INT8 TensorCore QK^T
        float s_f32[8][4];
        float row_max0 = -1e30f;
        float row_max1 = -1e30f;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            int n_row = nt * 8 + grp;
            int n_swiz = n_row & K_SWIZ_MASK;
            #pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sK[cur][n_row][(ks * 2) ^ n_swiz]);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&sK[cur][n_row][(ks * 2 + 1) ^ n_swiz]);
                mma_s8_m16n8k32(
                    acc0, acc1, acc2, acc3,
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    p0[t4], p1[t4],
                    acc0, acc1, acc2, acc3);
            }
            int col0 = nt * 8 + t4 * 2;
            int col1 = col0 + 1;
            float sc0 = sKsc[cur][col0];
            float sc1 = sKsc[cur][col1];
            bool v0 = (k_base + col0) < S;
            bool v1 = (k_base + col1) < S;

            float f0 = v0 ? ((float)acc0 * qsc0 * sc0) : -1e30f;
            float f1 = v1 ? ((float)acc1 * qsc0 * sc1) : -1e30f;
            float f2 = v0 ? ((float)acc2 * qsc1 * sc0) : -1e30f;
            float f3 = v1 ? ((float)acc3 * qsc1 * sc1) : -1e30f;

            s_f32[nt][0] = f0; s_f32[nt][1] = f1;
            s_f32[nt][2] = f2; s_f32[nt][3] = f3;

            row_max0 = fmaxf(row_max0, fmaxf(f0, f1));
            row_max1 = fmaxf(row_max1, fmaxf(f2, f3));
        }

        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 2));

        // 2-Level SpargeAttn Dynamic PV-Skip:
        // Level 1 (CTA): if ALL 128 query rows skip, skip V global load + exp2f + PV MMA!
        // Level 2 (Warp): even if CTA loads V, any warp whose 16 query rows skip skips exp2f + P pack + PV MMA!
        bool warp_skip = false;
        if constexpr (ENABLE_PV_SKIP) {
            bool skip0 = (q_actual0 >= S) || ((m0 > -1e20f) && ((row_max0 - m0) < pv_skip_log2));
            bool skip1 = (q_actual1 >= S) || ((m1 > -1e20f) && ((row_max1 - m1) < pv_skip_log2));
            bool my_skip = skip0 && skip1;
            if (__syncthreads_and(my_skip)) {
                if (it + 1 < num_iter) {
                    int next = cur ^ 1;
                    int kb_next = k_list ? k_list[it + 1] : (it + 1);
                    issue_load_k(next, kb_next);
                    cp_async_wait_all();
                    __syncthreads();
                    cur = next;
                    kb_cur = kb_next;
                }
                continue;
            }
            warp_skip = (__all_sync(0xffffffff, my_skip) != 0);
            // Overlap 8 KB FP8 V load behind online softmax + exp2f + E4M3 shuffles!
            issue_load_vt(kb_cur);
        }

        uint32_t p_reg[2][4];
        if (!warp_skip) {
            float m0_new = fmaxf(m0, row_max0);
            float m1_new = fmaxf(m1, row_max1);
            if (m0_new > m0) {
                float alpha0 = exp2f(m0 - m0_new);
                l0 *= alpha0;
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                }
            }
            if (m1_new > m1) {
                float alpha1 = exp2f(m1 - m1_new);
                l1 *= alpha1;
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
                }
            }

            // Convert P -> FP8 (scaled by 448.0f) and permute lanes for m16n8k32 in registers!
            float p_sum0 = 0.0f;
            float p_sum1 = 0.0f;

            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                // Half 0 (cols kt*32 + 0..15) -> a0 (row grp), a1 (row grp+8)
                {
                    int ntA = kt * 4 + 0;
                    int ntB = kt * 4 + 1;
                    float p0 = exp2f(s_f32[ntA][0] - m0_new);
                    float p1 = exp2f(s_f32[ntA][1] - m0_new);
                    float p2 = exp2f(s_f32[ntA][2] - m1_new);
                    float p3 = exp2f(s_f32[ntA][3] - m1_new);
                    float p4 = exp2f(s_f32[ntB][0] - m0_new);
                    float p5 = exp2f(s_f32[ntB][1] - m0_new);
                    float p6 = exp2f(s_f32[ntB][2] - m1_new);
                    float p7 = exp2f(s_f32[ntB][3] - m1_new);

                    p_sum0 += (p0 + p1 + p4 + p5);
                    p_sum1 += (p2 + p3 + p6 + p7);

                    uint32_t pack_a = (uint32_t)f32x2_to_e4m3x2(p0 * 448.0f, p1 * 448.0f)
                                    | ((uint32_t)f32x2_to_e4m3x2(p2 * 448.0f, p3 * 448.0f) << 16);
                    uint32_t pack_b = (uint32_t)f32x2_to_e4m3x2(p4 * 448.0f, p5 * 448.0f)
                                    | ((uint32_t)f32x2_to_e4m3x2(p6 * 448.0f, p7 * 448.0f) << 16);

                    uint32_t a_lo = __shfl_sync(0xffffffff, pack_a, src_lo);
                    uint32_t a_hi = __shfl_sync(0xffffffff, pack_a, src_hi);
                    uint32_t b_lo = __shfl_sync(0xffffffff, pack_b, src_lo);
                    uint32_t b_hi = __shfl_sync(0xffffffff, pack_b, src_hi);
                    uint32_t lo = (t4 < 2) ? a_lo : b_lo;
                    uint32_t hi = (t4 < 2) ? a_hi : b_hi;

                    p_reg[kt][0] = (lo & 0xffffu) | ((hi & 0xffffu) << 16);
                    p_reg[kt][1] = (lo >> 16)     | (hi & 0xffff0000u);
                }
                // Half 1 (cols kt*32 + 16..31) -> a2 (row grp), a3 (row grp+8)
                {
                    int ntC = kt * 4 + 2;
                    int ntD = kt * 4 + 3;
                    float p0 = exp2f(s_f32[ntC][0] - m0_new);
                    float p1 = exp2f(s_f32[ntC][1] - m0_new);
                    float p2 = exp2f(s_f32[ntC][2] - m1_new);
                    float p3 = exp2f(s_f32[ntC][3] - m1_new);
                    float p4 = exp2f(s_f32[ntD][0] - m0_new);
                    float p5 = exp2f(s_f32[ntD][1] - m0_new);
                    float p6 = exp2f(s_f32[ntD][2] - m1_new);
                    float p7 = exp2f(s_f32[ntD][3] - m1_new);

                    p_sum0 += (p0 + p1 + p4 + p5);
                    p_sum1 += (p2 + p3 + p6 + p7);

                    uint32_t pack_c = (uint32_t)f32x2_to_e4m3x2(p0 * 448.0f, p1 * 448.0f)
                                    | ((uint32_t)f32x2_to_e4m3x2(p2 * 448.0f, p3 * 448.0f) << 16);
                    uint32_t pack_d = (uint32_t)f32x2_to_e4m3x2(p4 * 448.0f, p5 * 448.0f)
                                    | ((uint32_t)f32x2_to_e4m3x2(p6 * 448.0f, p7 * 448.0f) << 16);

                    uint32_t c_lo = __shfl_sync(0xffffffff, pack_c, src_lo);
                    uint32_t c_hi = __shfl_sync(0xffffffff, pack_c, src_hi);
                    uint32_t d_lo = __shfl_sync(0xffffffff, pack_d, src_lo);
                    uint32_t d_hi = __shfl_sync(0xffffffff, pack_d, src_hi);
                    uint32_t lo = (t4 < 2) ? c_lo : d_lo;
                    uint32_t hi = (t4 < 2) ? c_hi : d_hi;

                    p_reg[kt][2] = (lo & 0xffffu) | ((hi & 0xffffu) << 16);
                    p_reg[kt][3] = (lo >> 16)     | (hi & 0xffff0000u);
                }
            }

            p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 1);
            p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 2);
            p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 1);
            p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 2);
            l0 += p_sum0;
            l1 += p_sum1;
            m0 = m0_new;
            m1 = m1_new;
        }

        cp_async_wait_all();
        __syncthreads();

        int next = cur ^ 1;
        int kb_next = 0;
        if (it + 1 < num_iter) {
            kb_next = k_list ? k_list[it + 1] : (it + 1);
            issue_load_k(next, kb_next);
        }

        // 2. Hardware FP8 (E4M3) TensorCore PV with SageAttention2 Two-Level FP32 Accumulation!
        // Accumulates each 64-tok K-block into local temp (t0..t3), then adds in true IEEE FP32
        // to o_acc -> completely eliminates SM89/SM120 FP8 MMA FP22 accumulator truncation!
        if (!warp_skip) {
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int d_row = dt * 8 + grp;
                int d_swiz = (d_row >> 1) & 3;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(&sVt[d_row][(kt * 2) ^ d_swiz]);
                    const uint32_t* vp1 = reinterpret_cast<const uint32_t*>(&sVt[d_row][(kt * 2 + 1) ^ d_swiz]);
                    mma_e4m3_m16n8k32(
                        t0, t1, t2, t3,
                        p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                        vp0[t4], vp1[t4],
                        t0, t1, t2, t3);
                }
                o_acc[dt][0] += t0; o_acc[dt][1] += t1;
                o_acc[dt][2] += t2; o_acc[dt][3] += t3;
            }
        }

        if (it + 1 < num_iter) {
            cp_async_wait_all();
            __syncthreads();
            cur = next;
            kb_cur = kb_next;
        }
    }

    const float* vm_head = v_mean + (size_t)h * D;
    const float* vs_head = v_scale + (size_t)h * D;
    float inv_l0_s = (l0 > 0.0f) ? (1.0f / (l0 * 448.0f)) : 0.0f;
    float inv_l1_s = (l1 > 0.0f) ? (1.0f / (l1 * 448.0f)) : 0.0f;

    if (q_actual0 < S) {
        T* out0 = O + (int64_t)q_actual0 * o_ss + (int64_t)h * o_sh;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int c0 = dt * 8 + t4 * 2;
            out0[c0 + 0] = sa_from_f32<T>(o_acc[dt][0] * inv_l0_s * vs_head[c0 + 0] + vm_head[c0 + 0]);
            out0[c0 + 1] = sa_from_f32<T>(o_acc[dt][1] * inv_l0_s * vs_head[c0 + 1] + vm_head[c0 + 1]);
        }
    }
    if (q_actual1 < S) {
        T* out1 = O + (int64_t)q_actual1 * o_ss + (int64_t)h * o_sh;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int c0 = dt * 8 + t4 * 2;
            out1[c0 + 0] = sa_from_f32<T>(o_acc[dt][2] * inv_l1_s * vs_head[c0 + 0] + vm_head[c0 + 0]);
            out1[c0 + 1] = sa_from_f32<T>(o_acc[dt][3] * inv_l1_s * vs_head[c0 + 1] + vm_head[c0 + 1]);
        }
    }
}

// ============================================================================
// Stage 3 (FP8 QK + FP8 PV + FP16 TensorCore Acc, SageAttention2++ style):
// - Both QK^T and PV use mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16
//   (4x peak vs BF16, 2x peak vs INT8/FP8-F32acc on RTX 4090 SM89 & RTX 5090 SM120!)
// - 3-stage cp.async pipeline (sK[3] + sVt[3] = 48 KB -> 2 CTAs/SM, 16 warps/SM,
//   ONLY ONE __syncthreads() per K-block!)
// - ldmatrix.x4 bank-conflict-free loads for both K and V (4x fewer LDS instructions!)
// - Pre-permuted V eliminates ALL 16 __shfl_sync instructions in P-packing!
// - Folded log2(128.0f) scaling cancels out between o_acc & l -> zero P multiply!
// - Two-level FP32 accumulation (FP16 per 64-tok block -> FP32 across blocks)
//   with mathematically guaranteed zero FP16 overflow (QK <= 32768, PV <= 57344 < 65504)!
// ============================================================================
template <typename T, int D, bool ENABLE_PV_SKIP>
__global__ void __launch_bounds__(256, 2) sage_tensorcore_attn_fp8qk_fp8v_f16acc_kernel(
    const uint8_t* __restrict__ q_fp8,        // [H, S_pad, D] E4M3
    const float* __restrict__ q_tok_sc,       // [H, S_pad] per-token Q scale
    const uint8_t* __restrict__ k_fp8,        // [H, S_pad, D] E4M3
    const float* __restrict__ k_qtr_sc,       // [H, nblk * 4] per-16-token K scale
    const uint8_t* __restrict__ v_tile_fp8,   // [H, nblk, D, 64] E4M3 permuted
    const float* __restrict__ v_mean,         // [H, D] Smooth-V mean
    const float* __restrict__ v_scale,        // [H, D] Smooth-V scale (amax / 14.0f)
    const int32_t* __restrict__ active_k_idx, // optional [H, nqsb, nblk]
    const int32_t* __restrict__ active_k_cnt, // optional [H, nqsb]
    T* __restrict__ O,                        // [S, H, D]
    int S, int S_pad, int H, int nblk, int nqsb,
    int64_t o_ss, int64_t o_sh,
    float sm_scale,
    float pv_skip_log2)
{
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_N = 64;
    constexpr int STAGES  = 3;
    constexpr int D_TILES = D / 8;      // 16 for D=128
    constexpr int K_STEPS = D / 32;     // 4 for D=128
    constexpr int K_U4_PER_ROW = D / 16;// 8 for D=128
    constexpr int K_SWIZ_MASK = K_U4_PER_ROW - 1;
    constexpr int V_U4_PER_ROW = 4;     // 64 * 1B / 16B = 4
    constexpr float LOG2_P_SCALE = 6.0f;// P_SCALE = 64.0f (exact power of 2; 64*64*14 = 57344 < 65504!)

    int qsb = blockIdx.x;
    int h   = blockIdx.y;
    if (qsb >= nqsb || h >= H) return;

    int tid  = threadIdx.x; // 0..255
    int wid  = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int grp  = lane >> 2;   // 0..7
    int t4   = lane & 3;    // 0..3
    int mat      = lane >> 3; // 0..3 for ldmatrix.x4
    int r_in_mat = lane & 7;  // 0..7 for ldmatrix.x4

    int q_row0 = min(S_pad - 1, qsb * BLOCK_M + wid * 16 + grp);
    int q_row1 = min(S_pad - 1, qsb * BLOCK_M + wid * 16 + grp + 8);
    int q_actual0 = qsb * BLOCK_M + wid * 16 + grp;
    int q_actual1 = q_actual0 + 8;

    H3_PDL_WAIT();

    float sm_log2 = sm_scale * 1.4426950408889634f;
    float qsc0 = q_tok_sc[(size_t)h * S_pad + q_row0] * sm_log2;
    float qsc1 = q_tok_sc[(size_t)h * S_pad + q_row1] * sm_log2;

    uint32_t q_reg[K_STEPS][4];
    const uint8_t* q_head = q_fp8 + (size_t)h * S_pad * D;
    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
        int k_off = ks * 32 + t4 * 4;
        q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row0 * D + k_off);
        q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row1 * D + k_off);
        q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row0 * D + k_off + 16);
        q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(q_head + (size_t)q_row1 * D + k_off + 16);
    }

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    // 3-stage circular buffer: sK (3 x 8KB = 24KB) + sVt (3 x 8KB = 24KB) = 48 KB exact!
    __shared__ uint4 sK[STAGES][BLOCK_N][K_U4_PER_ROW];
    __shared__ uint4 sVt[STAGES][D][V_U4_PER_ROW];

    const uint8_t* k_head   = k_fp8 + (size_t)h * S_pad * D;
    const float*   ksc_head = k_qtr_sc + (size_t)h * (nblk * 4);
    const uint8_t* vt_head  = v_tile_fp8 + (size_t)h * nblk * D * 64;

    int num_iter = active_k_cnt ? active_k_cnt[h * nqsb + qsb] : nblk;
    const int32_t* k_list = active_k_idx ? (active_k_idx + ((size_t)h * nqsb + qsb) * nblk) : nullptr;
    if (num_iter <= 0) return;

    auto issue_load_kv = [&](int st, int kb) {
        int k_base = kb * BLOCK_N;
        const uint4* src_k = reinterpret_cast<const uint4*>(k_head + (size_t)k_base * D);
        constexpr int VEC_K = BLOCK_N * K_U4_PER_ROW; // 512 uint4 (2/thr)
        #pragma unroll
        for (int idx = tid; idx < VEC_K; idx += 256) {
            int r = idx >> 3;
            int u = idx & K_SWIZ_MASK;
            cp_async_cg_16(&sK[st][r][u ^ (r & K_SWIZ_MASK)], &src_k[idx]);
        }
        const uint4* src_v = reinterpret_cast<const uint4*>(vt_head + (size_t)kb * D * 64);
        constexpr int VEC_V = D * V_U4_PER_ROW; // 512 uint4 (2/thr)
        #pragma unroll
        for (int idx = tid; idx < VEC_V; idx += 256) {
            int r = idx >> 2;
            int u = idx & 3;
            cp_async_cg_16(&sVt[st][r][u ^ ((r >> 1) & 3)], &src_v[idx]);
        }
        cp_async_commit();
    };

    // Prologue: prefetch first 2 K+V stages
    int kb0 = k_list ? k_list[0] : 0;
    issue_load_kv(0, kb0);
    if (num_iter > 1) {
        int kb1 = k_list ? k_list[1] : 1;
        issue_load_kv(1, kb1);
    }

    int st = 0;
    for (int it = 0; it < num_iter; ++it) {
        if (it + 1 < num_iter) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        if (it + 2 < num_iter) {
            int st_pf = (st == 0) ? 2 : (st - 1);
            int kb_pf = k_list ? k_list[it + 2] : (it + 2);
            issue_load_kv(st_pf, kb_pf);
        }

        int kb_cur = k_list ? k_list[it] : it;
        int k_base = kb_cur * BLOCK_N;
        float4 ksc4 = __ldg(reinterpret_cast<const float4*>(ksc_head + (size_t)kb_cur * 4));
        float qk_sc0[4] = { qsc0 * ksc4.x, qsc0 * ksc4.y, qsc0 * ksc4.z, qsc0 * ksc4.w };
        float qk_sc1[4] = { qsc1 * ksc4.x, qsc1 * ksc4.y, qsc1 * ksc4.z, qsc1 * ksc4.w };
        bool is_tail = (k_base + BLOCK_N > S);

        // 1. Hardware FP8 QK^T (ks-outer / nt_pair-inner -> all 8 accumulators in flight, zero RAW stalls!)
        uint32_t s_f16[8][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_f16[nt][0] = 0;
            s_f16[nt][1] = 0;
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int ku = ks * 2 + (mat & 1);
            #pragma unroll
            for (int nt_pair = 0; nt_pair < 4; ++nt_pair) {
                int kr = nt_pair * 16 + ((mat >> 1) * 8) + r_in_mat;
                uint32_t b0_a, b1_a, b0_b, b1_b;
                ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &sK[st][kr][ku ^ (kr & K_SWIZ_MASK)]);
                int nt0 = nt_pair * 2;
                int nt1 = nt0 + 1;
                mma_e4m3_f16acc_m16n8k32(
                    s_f16[nt0][0], s_f16[nt0][1],
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    b0_a, b1_a, s_f16[nt0][0], s_f16[nt0][1]);
                mma_e4m3_f16acc_m16n8k32(
                    s_f16[nt1][0], s_f16[nt1][1],
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    b0_b, b1_b, s_f16[nt1][0], s_f16[nt1][1]);
            }
        }

        float row_max0 = -1e30f;
        float row_max1 = -1e30f;
        if (!is_tail) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                __half2 rm0_h2 = __hmax2(
                    *reinterpret_cast<const __half2*>(&s_f16[q * 2][0]),
                    *reinterpret_cast<const __half2*>(&s_f16[q * 2 + 1][0]));
                __half2 rm1_h2 = __hmax2(
                    *reinterpret_cast<const __half2*>(&s_f16[q * 2][1]),
                    *reinterpret_cast<const __half2*>(&s_f16[q * 2 + 1][1]));
                float2 rm0 = __half22float2(rm0_h2);
                float2 rm1 = __half22float2(rm1_h2);
                row_max0 = fmaxf(row_max0, fmaxf(rm0.x, rm0.y) * qk_sc0[q]);
                row_max1 = fmaxf(row_max1, fmaxf(rm1.x, rm1.y) * qk_sc1[q]);
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int q = nt >> 1;
                int col0 = k_base + nt * 8 + t4 * 2;
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_f16[nt][0]));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_f16[nt][1]));
                if (col0     < S) { row_max0 = fmaxf(row_max0, f0.x * qk_sc0[q]); row_max1 = fmaxf(row_max1, f1.x * qk_sc1[q]); }
                if (col0 + 1 < S) { row_max0 = fmaxf(row_max0, f0.y * qk_sc0[q]); row_max1 = fmaxf(row_max1, f1.y * qk_sc1[q]); }
            }
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 2));

        bool warp_skip = false;
        if constexpr (ENABLE_PV_SKIP) {
            bool skip0 = (q_actual0 >= S) || ((m0 > -1e20f) && ((row_max0 - m0) < pv_skip_log2));
            bool skip1 = (q_actual1 >= S) || ((m1 > -1e20f) && ((row_max1 - m1) < pv_skip_log2));
            warp_skip = (__all_sync(0xffffffff, skip0 && skip1) != 0);
        }

        if (!warp_skip) {
            float m0_new = fmaxf(m0, row_max0);
            float m1_new = fmaxf(m1, row_max1);
            if (m0_new > m0) {
                float alpha0 = exp2f(m0 - m0_new);
                l0 *= alpha0;
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                }
            }
            if (m1_new > m1) {
                float alpha1 = exp2f(m1 - m1_new);
                l1 *= alpha1;
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
                }
            }

            // 2. Online Softmax + Direct Zero-Shuffle FP8 E4M3 P Packing!
            float neg_m0_p = LOG2_P_SCALE - m0_new;
            float neg_m1_p = LOG2_P_SCALE - m1_new;
            float p_sum0 = 0.0f;
            float p_sum1 = 0.0f;
            uint32_t p_reg[2][4];

            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int q = kt * 2 + half;
                    float sc0 = qk_sc0[q];
                    float sc1 = qk_sc1[q];
                    int ntA = q * 2;
                    int ntB = ntA + 1;
                    float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&s_f16[ntA][0]));
                    float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&s_f16[ntA][1]));
                    float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&s_f16[ntB][0]));
                    float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&s_f16[ntB][1]));

                    float p0 = exp2f(__fmaf_rn(a0.x, sc0, neg_m0_p));
                    float p1 = exp2f(__fmaf_rn(a0.y, sc0, neg_m0_p));
                    float p2 = exp2f(__fmaf_rn(a1.x, sc1, neg_m1_p));
                    float p3 = exp2f(__fmaf_rn(a1.y, sc1, neg_m1_p));
                    float p4 = exp2f(__fmaf_rn(b0.x, sc0, neg_m0_p));
                    float p5 = exp2f(__fmaf_rn(b0.y, sc0, neg_m0_p));
                    float p6 = exp2f(__fmaf_rn(b1.x, sc1, neg_m1_p));
                    float p7 = exp2f(__fmaf_rn(b1.y, sc1, neg_m1_p));

                    if (is_tail) {
                        int cA = k_base + ntA * 8 + t4 * 2;
                        int cB = k_base + ntB * 8 + t4 * 2;
                        if (cA     >= S) { p0 = 0.0f; p2 = 0.0f; }
                        if (cA + 1 >= S) { p1 = 0.0f; p3 = 0.0f; }
                        if (cB     >= S) { p4 = 0.0f; p6 = 0.0f; }
                        if (cB + 1 >= S) { p5 = 0.0f; p7 = 0.0f; }
                    }

                    p_sum0 += (p0 + p1) + (p4 + p5);
                    p_sum1 += (p2 + p3) + (p6 + p7);

                    p_reg[kt][half * 2 + 0] = (uint32_t)f32x2_to_e4m3x2(p0, p1)
                                            | ((uint32_t)f32x2_to_e4m3x2(p4, p5) << 16);
                    p_reg[kt][half * 2 + 1] = (uint32_t)f32x2_to_e4m3x2(p2, p3)
                                            | ((uint32_t)f32x2_to_e4m3x2(p6, p7) << 16);
                }
            }

            p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 1);
            p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 2);
            p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 1);
            p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 2);
            l0 += p_sum0;
            l1 += p_sum1;
            m0 = m0_new;
            m1 = m1_new;

            // 3. Hardware FP8 PV (4-wide accumulator groups -> 4 independent QMMA chains in flight, hides latency!)
            #pragma unroll
            for (int dq = 0; dq < D_TILES / 4; ++dq) {
                int dt0 = dq * 4;
                uint32_t t0[4] = {0, 0, 0, 0};
                uint32_t t1[4] = {0, 0, 0, 0};
                int vr0 = dq * 32 + ((mat >> 1) * 8) + r_in_mat;
                int vr1 = vr0 + 16;
                int sw0 = (vr0 >> 1) & 3;
                int sw1 = (vr1 >> 1) & 3;
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    int vu = kt * 2 + (mat & 1);
                    uint32_t vp0_a, vp1_a, vp0_b, vp1_b;
                    uint32_t vp0_c, vp1_c, vp0_d, vp1_d;
                    ldmatrix_x4(vp0_a, vp1_a, vp0_b, vp1_b, &sVt[st][vr0][vu ^ sw0]);
                    ldmatrix_x4(vp0_c, vp1_c, vp0_d, vp1_d, &sVt[st][vr1][vu ^ sw1]);
                    mma_e4m3_f16acc_m16n8k32(t0[0], t1[0], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], vp0_a, vp1_a, t0[0], t1[0]);
                    mma_e4m3_f16acc_m16n8k32(t0[1], t1[1], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], vp0_b, vp1_b, t0[1], t1[1]);
                    mma_e4m3_f16acc_m16n8k32(t0[2], t1[2], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], vp0_c, vp1_c, t0[2], t1[2]);
                    mma_e4m3_f16acc_m16n8k32(t0[3], t1[3], p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], vp0_d, vp1_d, t0[3], t1[3]);
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&t0[u]));
                    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&t1[u]));
                    o_acc[dt0 + u][0] += f0.x; o_acc[dt0 + u][1] += f0.y;
                    o_acc[dt0 + u][2] += f1.x; o_acc[dt0 + u][3] += f1.y;
                }
            }
        }

        st = (st == 2) ? 0 : (st + 1);
    }

    const float* vm_head = v_mean + (size_t)h * D;
    const float* vs_head = v_scale + (size_t)h * D;
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (q_actual0 < S) {
        T* out0 = O + (int64_t)q_actual0 * o_ss + (int64_t)h * o_sh;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int c0 = dt * 8 + t4 * 2;
            out0[c0 + 0] = sa_from_f32<T>(o_acc[dt][0] * inv_l0 * vs_head[c0 + 0] + vm_head[c0 + 0]);
            out0[c0 + 1] = sa_from_f32<T>(o_acc[dt][1] * inv_l0 * vs_head[c0 + 1] + vm_head[c0 + 1]);
        }
    }
    if (q_actual1 < S) {
        T* out1 = O + (int64_t)q_actual1 * o_ss + (int64_t)h * o_sh;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int c0 = dt * 8 + t4 * 2;
            out1[c0 + 0] = sa_from_f32<T>(o_acc[dt][2] * inv_l1 * vs_head[c0 + 0] + vm_head[c0 + 0]);
            out1[c0 + 1] = sa_from_f32<T>(o_acc[dt][3] * inv_l1 * vs_head[c0 + 1] + vm_head[c0 + 1]);
        }
    }
}

// ============================================================================
// C API exports (separate D=128 for DiT and D=64 for Video VAE!)
// ============================================================================
extern "C" {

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
    int enable_pdl,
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
        // Mode 2: mma_fp8.mma_fp8 (SageAttention2++ FP8 QK + FP8 PV with FP16 TensorCore acc + 2-level FP32 acc!)
        uint8_t* q_fp8 = (uint8_t*)q_i8;
        float* q_warp_sc = q_sc;
        uint8_t* k_fp8 = (uint8_t*)k_i8;
        float* k_blk_sc = k_sc;
        uint8_t* v_tile_fp8 = v_slot;
        size_t fp8_bytes = align256((size_t)H * S_pad * D);
        float* v_scale = (float*)(v_slot + fp8_bytes);
        float* v_mean  = (float*)(v_slot + fp8_bytes + align256((size_t)H * D * 4));

        size_t part_bytes = align256((size_t)H * nchunks * D * 4);
        float* v_min_part = (float*)v_slot;
        float* v_max_part = (float*)(v_slot + part_bytes);

        // 1. Deterministic 2-stage K mean + Smooth-V mean & scale (v_fp8_max = 56.0f with P_SCALE=16 -> zero FP16 PV overflow & 16x V range!)
        sage_kv_stats_stage1_kernel<__nv_bfloat16, D><<<dim3(nchunks, H), D, 0, ctx->compute_stream>>>(
            (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            q_pool, k_pool, v_min_part, v_max_part,
            S, H, nchunks, k_ss, k_sh, v_ss, v_sh);
        H3_CUDA_CHECK(cudaGetLastError());
        sage_kv_stats_stage2_kernel<D><<<dim3(H), D, 0, ctx->compute_stream>>>(
            q_pool, k_pool, v_min_part, v_max_part,
            k_mean, v_mean, v_scale, S, H, nchunks, 14.0f);
        H3_CUDA_CHECK(cudaGetLastError());

        // 2. Per-token FP8 Q + Per-16-tok Smooth-K FP8 K + Per-channel Smooth-V Permuted FP8 V
        sage_quant_pack_fp8qk_fp8v_kernel<__nv_bfloat16, D><<<dim3(nblk, H), D, 0, ctx->compute_stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            k_mean, v_mean, v_scale, q_fp8, q_warp_sc, k_fp8, k_blk_sc, v_tile_fp8,
            use_sparse ? q_pool : nullptr,
            use_sparse ? k_pool : nullptr,
            S, S_pad, H, q_ss, q_sh, k_ss, k_sh, v_ss, v_sh);
        H3_CUDA_CHECK(cudaGetLastError());

        // 3. Optional block-sparse + Previz temporal-band mask selection
        if (use_sparse) {
            sage_build_sparse_mask_kernel<D><<<dim3(nqsb, H), 256, 0, ctx->compute_stream>>>(
                q_pool, k_pool, prior_stats, out_stats, blk_meta, act_idx, act_cnt,
                H, nblk, nqsb, nblk_prior, sm_scale, tau, always_dense_head_blocks, previz_band_cs);
            H3_CUDA_CHECK(cudaGetLastError());
        }

        // 4. 3-stage cp.async + ldmatrix.x4 + mma.f16.e4m3.e4m3.f16 QK^T & PV Attention!
        // Request 100 KB SMEM carveout so 2 x 48 KB = 96 KB fits 2 CTAs/SM (16 warps/SM)!
        static bool s_carveout_init = false;
        if (!s_carveout_init) {
            cudaFuncSetAttribute(
                sage_tensorcore_attn_fp8qk_fp8v_f16acc_kernel<__nv_bfloat16, D, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(
                sage_tensorcore_attn_fp8qk_fp8v_f16acc_kernel<__nv_bfloat16, D, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_carveout_init = true;
        }
        if (do_pv_skip) {
            H3_CUDA_CHECK(h3_launch_pdl(
                sage_tensorcore_attn_fp8qk_fp8v_f16acc_kernel<__nv_bfloat16, D, true>,
                dim3(nqsb, H), dim3(256), 0, ctx->compute_stream, enable_pdl != 0,
                q_fp8, q_warp_sc, k_fp8, k_blk_sc, v_tile_fp8, v_mean, v_scale,
                use_sparse ? act_idx : nullptr,
                use_sparse ? act_cnt : nullptr,
                (__nv_bfloat16*)O,
                S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2));
        } else {
            H3_CUDA_CHECK(h3_launch_pdl(
                sage_tensorcore_attn_fp8qk_fp8v_f16acc_kernel<__nv_bfloat16, D, false>,
                dim3(nqsb, H), dim3(256), 0, ctx->compute_stream, enable_pdl != 0,
                q_fp8, q_warp_sc, k_fp8, k_blk_sc, v_tile_fp8, v_mean, v_scale,
                use_sparse ? act_idx : nullptr,
                use_sparse ? act_cnt : nullptr,
                (__nv_bfloat16*)O,
                S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2));
        }
        return 0;
    }

    if (use_fp8_pv) {
        // Place v_tile_fp8 (H*S_pad*D bytes) + v_scale (H*D*4) + v_mean (H*D*4) inside the existing v_slot!
        // During Stage 1a, v_min_partial & v_max_partial safely reuse the head of v_slot (disjoint from v_scale/v_mean).
        uint8_t* v_tile_fp8 = v_slot;
        size_t fp8_bytes = align256((size_t)H * S_pad * D);
        float* v_scale = (float*)(v_slot + fp8_bytes);
        float* v_mean  = (float*)(v_slot + fp8_bytes + align256((size_t)H * D * 4));

        size_t part_bytes = align256((size_t)H * nchunks * D * 4);
        float* v_min_part = (float*)v_slot;
        float* v_max_part = (float*)(v_slot + part_bytes);

        // 1. Deterministic 2-stage K mean + Smooth-V mean & scale (single pass over K & V!)
        sage_kv_stats_stage1_kernel<__nv_bfloat16, D><<<dim3(nchunks, H), D, 0, ctx->compute_stream>>>(
            (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            q_pool, k_pool, v_min_part, v_max_part,
            S, H, nchunks, k_ss, k_sh, v_ss, v_sh);
        H3_CUDA_CHECK(cudaGetLastError());
        sage_kv_stats_stage2_kernel<D><<<dim3(H), D, 0, ctx->compute_stream>>>(
            q_pool, k_pool, v_min_part, v_max_part,
            k_mean, v_mean, v_scale, S, H, nchunks, 448.0f);
        H3_CUDA_CHECK(cudaGetLastError());

        // 2. Quantize Q/K (INT8) + Smooth-V (FP8 E4M3 pre-transposed) + pool blocks
        sage_quant_pack_fp8v_kernel<__nv_bfloat16, D><<<dim3(nblk, H), D, 0, ctx->compute_stream>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            k_mean, v_mean, v_scale, q_i8, q_sc, k_i8, k_sc, v_tile_fp8,
            use_sparse ? q_pool : nullptr,
            use_sparse ? k_pool : nullptr,
            S, S_pad, H, q_ss, q_sh, k_ss, k_sh, v_ss, v_sh);
        H3_CUDA_CHECK(cudaGetLastError());

        // 3. Optional block-sparse + Previz temporal-band mask selection
        if (use_sparse) {
            sage_build_sparse_mask_kernel<D><<<dim3(nqsb, H), 256, 0, ctx->compute_stream>>>(
                q_pool, k_pool, prior_stats, out_stats, blk_meta, act_idx, act_cnt,
                H, nblk, nqsb, nblk_prior, sm_scale, tau, always_dense_head_blocks, previz_band_cs);
            H3_CUDA_CHECK(cudaGetLastError());
        }

        // 4. Pipelined Hardware TensorCore INT8 QK^T + FP8 E4M3 PV Attention (+ Smooth-V + 2-level FP32 acc + PV-Skip)!
        if (do_pv_skip) {
            H3_CUDA_CHECK(h3_launch_pdl(
                sage_tensorcore_attn_fp8v_kernel<__nv_bfloat16, D, true>,
                dim3(nqsb, H), dim3(256), 0, ctx->compute_stream, enable_pdl != 0,
                q_i8, q_sc, k_i8, k_sc, v_tile_fp8, v_mean, v_scale,
                use_sparse ? act_idx : nullptr,
                use_sparse ? act_cnt : nullptr,
                (__nv_bfloat16*)O,
                S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2));
        } else {
            H3_CUDA_CHECK(h3_launch_pdl(
                sage_tensorcore_attn_fp8v_kernel<__nv_bfloat16, D, false>,
                dim3(nqsb, H), dim3(256), 0, ctx->compute_stream, enable_pdl != 0,
                q_i8, q_sc, k_i8, k_sc, v_tile_fp8, v_mean, v_scale,
                use_sparse ? act_idx : nullptr,
                use_sparse ? act_cnt : nullptr,
                (__nv_bfloat16*)O,
                S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2));
        }
        return 0;
    }

    __nv_bfloat16* v_tile = (__nv_bfloat16*)v_slot;

    // 1. Deterministic 2-stage Key Smoothing Mean (reuses q_pool as temporary partial buffer!)
    sage_k_mean_stage1_kernel<__nv_bfloat16, D><<<dim3(nchunks, H), D, 0, ctx->compute_stream>>>(
        (const __nv_bfloat16*)K, q_pool, S, H, nchunks, k_ss, k_sh);
    H3_CUDA_CHECK(cudaGetLastError());
    sage_k_mean_stage2_kernel<D><<<dim3(H), D, 0, ctx->compute_stream>>>(
        q_pool, k_mean, S, H, nchunks);
    H3_CUDA_CHECK(cudaGetLastError());

    // 2. Quantize Q/K to INT8 + pre-transpose V tiles + pool blocks
    sage_quant_pack_kernel<__nv_bfloat16, D><<<dim3(nblk, H), D, 0, ctx->compute_stream>>>(
        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
        k_mean, q_i8, q_sc, k_i8, k_sc, v_tile,
        use_sparse ? q_pool : nullptr,
        use_sparse ? k_pool : nullptr,
        S, S_pad, H, q_ss, q_sh, k_ss, k_sh, v_ss, v_sh);
    H3_CUDA_CHECK(cudaGetLastError());

    // 3. Optional block-sparse + Previz temporal-band mask selection
    if (use_sparse) {
        sage_build_sparse_mask_kernel<D><<<dim3(nqsb, H), 256, 0, ctx->compute_stream>>>(
            q_pool, k_pool, prior_stats, out_stats, blk_meta, act_idx, act_cnt,
            H, nblk, nqsb, nblk_prior, sm_scale, tau, always_dense_head_blocks, previz_band_cs);
        H3_CUDA_CHECK(cudaGetLastError());
    }

    // 4. Pipelined Hardware TensorCore INT8 QK^T + BF16 PV Attention (+ optional PV-Skip)!
    if (do_pv_skip) {
        H3_CUDA_CHECK(h3_launch_pdl(
            sage_tensorcore_attn_kernel<__nv_bfloat16, D, true>,
            dim3(nqsb, H), dim3(256), 0, ctx->compute_stream, enable_pdl != 0,
            q_i8, q_sc, k_i8, k_sc, v_tile,
            use_sparse ? act_idx : nullptr,
            use_sparse ? act_cnt : nullptr,
            (__nv_bfloat16*)O,
            S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2, 0, (int64_t)0));
    } else {
        H3_CUDA_CHECK(h3_launch_pdl(
            sage_tensorcore_attn_kernel<__nv_bfloat16, D, false>,
            dim3(nqsb, H), dim3(256), 0, ctx->compute_stream, enable_pdl != 0,
            q_i8, q_sc, k_i8, k_sc, v_tile,
            use_sparse ? act_idx : nullptr,
            use_sparse ? act_cnt : nullptr,
            (__nv_bfloat16*)O,
            S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, pv_skip_log2, 0, (int64_t)0));
    }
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

    sage_k_mean_single_kernel<__half, D><<<dim3(H), D, 0, ctx->compute_stream>>>(
        (const __half*)K, k_mean, S, H, k_ss, k_sh);
    H3_CUDA_CHECK(cudaGetLastError());

    sage_quant_pack_kernel<__half, D><<<dim3(nblk, H), D, 0, ctx->compute_stream>>>(
        (const __half*)Q, (const __half*)K, (const __half*)V,
        k_mean, q_i8, q_sc, k_i8, k_sc, v_tile,
        nullptr, nullptr,
        S, S_pad, H, q_ss, q_sh, k_ss, k_sh, v_ss, v_sh);
    H3_CUDA_CHECK(cudaGetLastError());

    sage_tensorcore_attn_kernel<__half, D, false><<<dim3(nqsb, H), 256, 0, ctx->compute_stream>>>(
        q_i8, q_sc, k_i8, k_sc, v_tile,
        nullptr, nullptr,
        (__half*)O,
        S, S_pad, H, nblk, nqsb, o_ss, o_sh, sm_scale, -1000.0f);
    H3_CUDA_CHECK(cudaGetLastError());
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

    sage_k_mean_single_kernel<__half, D><<<dim3(bh), D, 0, ctx->compute_stream>>>(
        (const __half*)K, k_mean, S, bh, k_ss, k_sh, H, k_sb);
    H3_CUDA_CHECK(cudaGetLastError());

    sage_quant_pack_kernel<__half, D><<<dim3(nblk, bh), D, 0, ctx->compute_stream>>>(
        (const __half*)Q, (const __half*)K, (const __half*)V,
        k_mean, q_i8, q_sc, k_i8, k_sc, v_tile,
        nullptr, nullptr,
        S, S_pad, bh, q_ss, q_sh, k_ss, k_sh, v_ss, v_sh,
        H, q_sb, k_sb, v_sb);
    H3_CUDA_CHECK(cudaGetLastError());

    sage_tensorcore_attn_kernel<__half, D, false><<<dim3(nqsb, bh), 256, 0, ctx->compute_stream>>>(
        q_i8, q_sc, k_i8, k_sc, v_tile,
        nullptr, nullptr,
        (__half*)O,
        S, S_pad, bh, nblk, nqsb, o_ss, o_sh, sm_scale, -1000.0f,
        H, o_sb);
    H3_CUDA_CHECK(cudaGetLastError());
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
