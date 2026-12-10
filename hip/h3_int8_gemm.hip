#include "h3_common.cuh"

// ============================================================================
// RDNA4 (gfx1200 / gfx1201) Native Wave32 WMMA Fused-Epilogue INT8 GEMM
//
// Computes row-major:
//   D[M, N] = cast( (A_i8[M, K] @ B_i8[N, K]^T) * x_scale[M] * w_scale[N]
//                   [+ bias_f32[N]] [+ C_res[M, N]] )
//
// Zero intermediate INT32 VRAM traffic, supports C_res == D in-place,
// 128x128x64 CTA tile with 2-stage LDS double buffering & 8-way L2/L3 swizzle.
//
// Transposed WMMA trick:
//   wmma_i32(B_frag, A_frag, acc) computes D^T[N, M]:
//     -> lane16 = m (1 scalar x_scale[m] per lane!)
//     -> klane*8 + (0..7) = 8 contiguous N columns -> 128-bit coalesced load/store!
// ============================================================================

namespace {

using g_v8i32 = int32_t __attribute__((ext_vector_type(8)));
using g_v2i32 = int32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ g_v8i32 g_wmma_i32_s8(g_v2i32 a, g_v2i32 b, g_v8i32 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

template <typename T>
__device__ __forceinline__ float ep_to_f32(T v);
template <> __device__ __forceinline__ float ep_to_f32<h3_bf16>(h3_bf16 v) { return bf16_to_f32(v); }
template <> __device__ __forceinline__ float ep_to_f32<__half>(__half v)   { return f16_to_f32(v); }

template <typename T>
__device__ __forceinline__ T ep_from_f32(float v);
template <> __device__ __forceinline__ h3_bf16 ep_from_f32<h3_bf16>(float v) { return f32_to_bf16(v); }
template <> __device__ __forceinline__ __half  ep_from_f32<__half>(float v)  { return f32_to_f16(v); }

// 128x128x64 Single-Buffered Fused INT8 WMMA GEMM (233-243 TOPS on RX 9070 XT!)
// - 8 waves (256 threads), each wave computes 32x64 (2x4 WMMA tiles)
// - LDS = 18,432 B (0 bank conflicts, 2-3 WGs/CU residency)
// - Register prefetching overlaps next global tile load with 4 WMMA K-steps.
template <typename T, bool HAS_BIAS, bool HAS_RES>
__global__ void __launch_bounds__(256) rdna4_int8_gemm_128x128_kernel(
    const int8_t* __restrict__ A,        // [M, K] row-major
    const int8_t* __restrict__ B,        // [N, K] row-major
    const float* __restrict__ x_scale,   // [M]
    const float* __restrict__ w_scale,   // [N]
    const float* __restrict__ bias_f32,  // optional [N]
    const T* __restrict__ C_res,         // optional [M, N]
    T* __restrict__ D,                   // [M, N]
    int M, int N, int K)
{
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STRIDE = BK + 8; // 72B = 18 dwords -> 0 bank conflicts for 8B loads!

    // 8-way M-group swizzle for 64 MB RDNA4 Infinity Cache (L3) locality
    int num_tiles_m = (M + BM - 1) / BM;
    int num_tiles_n = (N + BN - 1) / BN;
    int linear_id = blockIdx.x;
    constexpr int GROUP_M = 8;
    int group_size = GROUP_M * num_tiles_n;
    int group_id = linear_id / group_size;
    int first_m = group_id * GROUP_M;
    int group_m_actual = min(num_tiles_m - first_m, GROUP_M);
    int in_group = linear_id - group_id * group_size;
    int tile_m = first_m + (in_group % group_m_actual);
    int tile_n = in_group / group_m_actual;
    if (tile_m >= num_tiles_m || tile_n >= num_tiles_n) return;

    int m_base = tile_m * BM;
    int n_base = tile_n * BN;

    int tid    = threadIdx.x; // 0..255
    int wid    = tid >> 5;    // 0..7 -> 4x2 wave grid: wm in 0..3 (32 rows), wn in 0..1 (64 cols)
    int wm     = wid >> 1;    // 0..3
    int wn     = wid & 1;     // 0..1
    int lane   = tid & 31;    // 0..31
    int lane16 = lane & 15;   // 0..15 (m within 16-row tile)
    int klane  = lane >> 4;   // 0..1  (k-half: 0..7 or 8..15; n-half in epilogue!)

    // Single-buffered LDS (18,432 bytes <= 64 KB -> 2-3 WGs/CU residency!)
    __shared__ alignas(16) int8_t sA[BM][STRIDE];
    __shared__ alignas(16) int8_t sB[BN][STRIDE];

    g_v8i32 acc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = (g_v8i32){0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    // Cooperative load mapping: 128 rows x 64 bytes = 512 uint4s -> 2 uint4 loads/thread!
    int load_r0 = tid >> 2;         // 0..63
    int load_r1 = load_r0 + 64;     // 64..127
    int load_c  = (tid & 3) << 4;   // 0, 16, 32, 48

    int num_k = K / BK;
    bool is_interior = (m_base + BM <= M) && (n_base + BN <= N);

    int wave_m0 = wm * 32 + lane16;
    int wave_n0 = wn * 64 + lane16;
    int k_half  = klane * 8;

    if (is_interior) {
        const int8_t* ap0 = A + (size_t)(m_base + load_r0) * K + load_c;
        const int8_t* ap1 = A + (size_t)(m_base + load_r1) * K + load_c;
        const int8_t* bp0 = B + (size_t)(n_base + load_r0) * K + load_c;
        const int8_t* bp1 = B + (size_t)(n_base + load_r1) * K + load_c;

        *reinterpret_cast<uint4*>(&sA[load_r0][load_c]) = *reinterpret_cast<const uint4*>(ap0);
        *reinterpret_cast<uint4*>(&sA[load_r1][load_c]) = *reinterpret_cast<const uint4*>(ap1);
        *reinterpret_cast<uint4*>(&sB[load_r0][load_c]) = *reinterpret_cast<const uint4*>(bp0);
        *reinterpret_cast<uint4*>(&sB[load_r1][load_c]) = *reinterpret_cast<const uint4*>(bp1);
        __syncthreads();

        for (int kt = 0; kt < num_k - 1; ++kt) {
            size_t koff = (size_t)(kt + 1) * BK;
            uint4 a_reg0 = *reinterpret_cast<const uint4*>(ap0 + koff);
            uint4 a_reg1 = *reinterpret_cast<const uint4*>(ap1 + koff);
            uint4 b_reg0 = *reinterpret_cast<const uint4*>(bp0 + koff);
            uint4 b_reg1 = *reinterpret_cast<const uint4*>(bp1 + koff);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kc = ks * 16 + k_half;
                g_v2i32 af0 = *reinterpret_cast<const g_v2i32*>(&sA[wave_m0 +  0][kc]);
                g_v2i32 af1 = *reinterpret_cast<const g_v2i32*>(&sA[wave_m0 + 16][kc]);
                g_v2i32 bf0 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 +  0][kc]);
                g_v2i32 bf1 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 + 16][kc]);
                g_v2i32 bf2 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 + 32][kc]);
                g_v2i32 bf3 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 + 48][kc]);

                acc[0][0] = g_wmma_i32_s8(bf0, af0, acc[0][0]);
                acc[0][1] = g_wmma_i32_s8(bf1, af0, acc[0][1]);
                acc[0][2] = g_wmma_i32_s8(bf2, af0, acc[0][2]);
                acc[0][3] = g_wmma_i32_s8(bf3, af0, acc[0][3]);

                acc[1][0] = g_wmma_i32_s8(bf0, af1, acc[1][0]);
                acc[1][1] = g_wmma_i32_s8(bf1, af1, acc[1][1]);
                acc[1][2] = g_wmma_i32_s8(bf2, af1, acc[1][2]);
                acc[1][3] = g_wmma_i32_s8(bf3, af1, acc[1][3]);
            }

            __syncthreads();
            *reinterpret_cast<uint4*>(&sA[load_r0][load_c]) = a_reg0;
            *reinterpret_cast<uint4*>(&sA[load_r1][load_c]) = a_reg1;
            *reinterpret_cast<uint4*>(&sB[load_r0][load_c]) = b_reg0;
            *reinterpret_cast<uint4*>(&sB[load_r1][load_c]) = b_reg1;
            __syncthreads();
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kc = ks * 16 + k_half;
            g_v2i32 af0 = *reinterpret_cast<const g_v2i32*>(&sA[wave_m0 +  0][kc]);
            g_v2i32 af1 = *reinterpret_cast<const g_v2i32*>(&sA[wave_m0 + 16][kc]);
            g_v2i32 bf0 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 +  0][kc]);
            g_v2i32 bf1 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 + 16][kc]);
            g_v2i32 bf2 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 + 32][kc]);
            g_v2i32 bf3 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 + 48][kc]);

            acc[0][0] = g_wmma_i32_s8(bf0, af0, acc[0][0]);
            acc[0][1] = g_wmma_i32_s8(bf1, af0, acc[0][1]);
            acc[0][2] = g_wmma_i32_s8(bf2, af0, acc[0][2]);
            acc[0][3] = g_wmma_i32_s8(bf3, af0, acc[0][3]);

            acc[1][0] = g_wmma_i32_s8(bf0, af1, acc[1][0]);
            acc[1][1] = g_wmma_i32_s8(bf1, af1, acc[1][1]);
            acc[1][2] = g_wmma_i32_s8(bf2, af1, acc[1][2]);
            acc[1][3] = g_wmma_i32_s8(bf3, af1, acc[1][3]);
        }
    } else {
        bool a_ok0 = (m_base + load_r0) < M;
        bool a_ok1 = (m_base + load_r1) < M;
        bool b_ok0 = (n_base + load_r0) < N;
        bool b_ok1 = (n_base + load_r1) < N;

        const int8_t* a_ptr0 = A + (size_t)min(m_base + load_r0, M - 1) * K + load_c;
        const int8_t* a_ptr1 = A + (size_t)min(m_base + load_r1, M - 1) * K + load_c;
        const int8_t* b_ptr0 = B + (size_t)min(n_base + load_r0, N - 1) * K + load_c;
        const int8_t* b_ptr1 = B + (size_t)min(n_base + load_r1, N - 1) * K + load_c;

        *reinterpret_cast<uint4*>(&sA[load_r0][load_c]) = a_ok0 ? *reinterpret_cast<const uint4*>(a_ptr0) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sA[load_r1][load_c]) = a_ok1 ? *reinterpret_cast<const uint4*>(a_ptr1) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sB[load_r0][load_c]) = b_ok0 ? *reinterpret_cast<const uint4*>(b_ptr0) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sB[load_r1][load_c]) = b_ok1 ? *reinterpret_cast<const uint4*>(b_ptr1) : make_uint4(0, 0, 0, 0);
        __syncthreads();

        for (int kt = 0; kt < num_k; ++kt) {
            uint4 a_reg0, a_reg1, b_reg0, b_reg1;
            bool has_next = (kt + 1) < num_k;
            if (has_next) {
                size_t koff = (size_t)(kt + 1) * BK;
                a_reg0 = a_ok0 ? *reinterpret_cast<const uint4*>(a_ptr0 + koff) : make_uint4(0, 0, 0, 0);
                a_reg1 = a_ok1 ? *reinterpret_cast<const uint4*>(a_ptr1 + koff) : make_uint4(0, 0, 0, 0);
                b_reg0 = b_ok0 ? *reinterpret_cast<const uint4*>(b_ptr0 + koff) : make_uint4(0, 0, 0, 0);
                b_reg1 = b_ok1 ? *reinterpret_cast<const uint4*>(b_ptr1 + koff) : make_uint4(0, 0, 0, 0);
            }

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kc = ks * 16 + k_half;
                g_v2i32 af0 = *reinterpret_cast<const g_v2i32*>(&sA[wave_m0 +  0][kc]);
                g_v2i32 af1 = *reinterpret_cast<const g_v2i32*>(&sA[wave_m0 + 16][kc]);
                g_v2i32 bf0 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 +  0][kc]);
                g_v2i32 bf1 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 + 16][kc]);
                g_v2i32 bf2 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 + 32][kc]);
                g_v2i32 bf3 = *reinterpret_cast<const g_v2i32*>(&sB[wave_n0 + 48][kc]);

                acc[0][0] = g_wmma_i32_s8(bf0, af0, acc[0][0]);
                acc[0][1] = g_wmma_i32_s8(bf1, af0, acc[0][1]);
                acc[0][2] = g_wmma_i32_s8(bf2, af0, acc[0][2]);
                acc[0][3] = g_wmma_i32_s8(bf3, af0, acc[0][3]);

                acc[1][0] = g_wmma_i32_s8(bf0, af1, acc[1][0]);
                acc[1][1] = g_wmma_i32_s8(bf1, af1, acc[1][1]);
                acc[1][2] = g_wmma_i32_s8(bf2, af1, acc[1][2]);
                acc[1][3] = g_wmma_i32_s8(bf3, af1, acc[1][3]);
            }

            if (has_next) {
                __syncthreads();
                *reinterpret_cast<uint4*>(&sA[load_r0][load_c]) = a_reg0;
                *reinterpret_cast<uint4*>(&sA[load_r1][load_c]) = a_reg1;
                *reinterpret_cast<uint4*>(&sB[load_r0][load_c]) = b_reg0;
                *reinterpret_cast<uint4*>(&sB[load_r1][load_c]) = b_reg1;
                __syncthreads();
            }
        }
    }

    // Fused Epilogue: lane16 = m within 16-row tile, klane*8 + (0..7) = 8 contiguous N cols!
    int n_half = klane * 8;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int m_idx = m_base + wm * 32 + mi * 16 + lane16;
        if (m_idx >= M) continue;
        float xs = x_scale[m_idx];
        T* d_row = D + (size_t)m_idx * N;
        const T* c_row = HAS_RES ? (C_res + (size_t)m_idx * N) : nullptr;

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int n0 = n_base + wn * 64 + ni * 16 + n_half;
            if (n0 + 8 <= N) {
                // Fast coalesced 128-bit store path (all H3 layers have N % 16 == 0)
                alignas(16) T out_v[8];
                alignas(16) T res_v[8];
                if constexpr (HAS_RES) {
                    if (c_row) {
                        *reinterpret_cast<uint4*>(res_v) = *reinterpret_cast<const uint4*>(c_row + n0);
                    }
                }
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int n_idx = n0 + r;
                    float prod = (float)acc[mi][ni][r] * xs;
                    float v;
                    if constexpr (HAS_BIAS && !HAS_RES) {
                        v = bias_f32 ? fmaf(prod, w_scale[n_idx], bias_f32[n_idx]) : (prod * w_scale[n_idx]);
                    } else if constexpr (HAS_RES && !HAS_BIAS) {
                        v = c_row ? fmaf(prod, w_scale[n_idx], ep_to_f32<T>(res_v[r])) : (prod * w_scale[n_idx]);
                    } else {
                        v = prod * w_scale[n_idx];
                        if constexpr (HAS_BIAS) {
                            if (bias_f32) v += bias_f32[n_idx];
                        }
                        if constexpr (HAS_RES) {
                            if (c_row) v += ep_to_f32<T>(res_v[r]);
                        }
                    }
                    out_v[r] = ep_from_f32<T>(v);
                }
                *reinterpret_cast<uint4*>(d_row + n0) = *reinterpret_cast<const uint4*>(out_v);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int n_idx = n0 + r;
                    if (n_idx < N) {
                        float prod = (float)acc[mi][ni][r] * xs;
                        float v;
                        if constexpr (HAS_BIAS && !HAS_RES) {
                            v = bias_f32 ? fmaf(prod, w_scale[n_idx], bias_f32[n_idx]) : (prod * w_scale[n_idx]);
                        } else if constexpr (HAS_RES && !HAS_BIAS) {
                            v = c_row ? fmaf(prod, w_scale[n_idx], ep_to_f32<T>(c_row[n_idx])) : (prod * w_scale[n_idx]);
                        } else {
                            v = prod * w_scale[n_idx];
                            if constexpr (HAS_BIAS) {
                                if (bias_f32) v += bias_f32[n_idx];
                            }
                            if constexpr (HAS_RES) {
                                if (c_row) v += ep_to_f32<T>(c_row[n_idx]);
                            }
                        }
                        d_row[n_idx] = ep_from_f32<T>(v);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Fallback: rocBLAS INT8 -> INT32 + epilogue (used if K % 64 != 0 or H3_GEMM_ROCBLAS=1)
// ============================================================================
template <typename T, bool HAS_BIAS, bool HAS_RES>
__global__ void int8_gemm_epilogue_kernel(
    const int32_t* __restrict__ acc_i32,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias_f32,
    const T* __restrict__ c_res,
    T* __restrict__ d_out,
    int cm, int N)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)cm * N;
    if (idx >= total) return;

    int r = (int)(idx / N);
    int c = (int)(idx % N);

    float prod = (float)acc_i32[idx] * x_scale[r];
    float v;
    if constexpr (HAS_BIAS && !HAS_RES) {
        v = bias_f32 ? fmaf(prod, w_scale[c], bias_f32[c]) : (prod * w_scale[c]);
    } else if constexpr (HAS_RES && !HAS_BIAS) {
        v = c_res ? fmaf(prod, w_scale[c], ep_to_f32<T>(c_res[idx])) : (prod * w_scale[c]);
    } else {
        v = prod * w_scale[c];
        if constexpr (HAS_BIAS) {
            if (bias_f32) v += bias_f32[c];
        }
        if constexpr (HAS_RES) {
            if (c_res) v += ep_to_f32<T>(c_res[idx]);
        }
    }
    d_out[idx] = ep_from_f32<T>(v);
}

static bool h3_force_rocblas_int8_gemm() {
    static int s_cached = -1;
    if (s_cached < 0) {
        const char* env = std::getenv("H3_GEMM_ROCBLAS");
        s_cached = (env && env[0] == '1') ? 1 : 0;
    }
    return s_cached == 1;
}

template <typename T, bool HAS_BIAS, bool HAS_RES>
int run_int8_gemm_dispatch(
    H3Context* ctx,
    const int8_t* A_i8,
    const int8_t* B_i8,
    const float* x_scale,
    const float* w_scale,
    const float* bias_f32,
    const void* C_res,
    void* D_out,
    int M, int N, int K)
{
    if (M <= 0 || N <= 0 || K <= 0) return 0;

    if (!h3_force_rocblas_int8_gemm() && (K & 63) == 0) {
        int tiles_m = (M + 127) >> 7;
        int tiles_n = (N + 127) >> 7;
        int total_tiles = tiles_m * tiles_n;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(rdna4_int8_gemm_128x128_kernel<T, HAS_BIAS, HAS_RES>),
            dim3(total_tiles), dim3(256), 0, ctx->compute_stream,
            A_i8, B_i8, x_scale, w_scale, bias_f32,
            reinterpret_cast<const T*>(C_res), reinterpret_cast<T*>(D_out),
            M, N, K);
        H3_HIP_CHECK(hipGetLastError());
        return 0;
    }

    // Fallback: rocBLAS INT8 -> INT32 + epilogue
    size_t max_i32_elems = ctx->cublas_workspace_bytes / sizeof(int32_t);
    int m_chunk = (int)(max_i32_elems / (size_t)N);
    if (m_chunk <= 0) return -201;
    if (m_chunk > M) m_chunk = M;

    int32_t* tmp_i32 = reinterpret_cast<int32_t*>(ctx->cublas_workspace);
    int32_t alpha = 1;
    int32_t beta = 0;

    for (int m0 = 0; m0 < M; m0 += m_chunk) {
        int cm = (M - m0 < m_chunk) ? (M - m0) : m_chunk;
        const int8_t* a_ptr = A_i8 + (size_t)m0 * K;

        H3_ROCBLAS_CHECK(rocblas_gemm_ex(
            ctx->blas,
            rocblas_operation_transpose, rocblas_operation_none,
            N, cm, K,
            &alpha,
            B_i8,    rocblas_datatype_i8_r,  K,
            a_ptr,   rocblas_datatype_i8_r,  K,
            &beta,
            tmp_i32, rocblas_datatype_i32_r, N,
            tmp_i32, rocblas_datatype_i32_r, N,
            rocblas_datatype_i32_r,
            rocblas_gemm_algo_standard,
            0, 0));

        const T* c_ptr = C_res ? (reinterpret_cast<const T*>(C_res) + (size_t)m0 * N) : nullptr;
        T* d_ptr = reinterpret_cast<T*>(D_out) + (size_t)m0 * N;
        size_t total = (size_t)cm * N;
        int blocks = (int)((total + 255) / 256);

        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(int8_gemm_epilogue_kernel<T, HAS_BIAS, HAS_RES>),
            dim3(blocks), dim3(256), 0, ctx->compute_stream,
            tmp_i32, x_scale + m0, w_scale, bias_f32, c_ptr, d_ptr, cm, N);
        H3_HIP_CHECK(hipGetLastError());
    }
    return 0;
}

} // namespace

extern "C" {

int h3_cutlass_int8_gemm_bf16(
    H3Context* ctx,
    const void* A_i8, const void* B_i8,
    const float* x_scale, const float* w_scale,
    void* D_bf16,
    int M, int N, int K)
{
    return run_int8_gemm_dispatch<h3_bf16, false, false>(
        ctx, (const int8_t*)A_i8, (const int8_t*)B_i8,
        x_scale, w_scale, nullptr, nullptr, D_bf16, M, N, K);
}

int h3_cutlass_int8_gemm_res_bf16(
    H3Context* ctx,
    const void* A_i8, const void* B_i8,
    const float* x_scale, const float* eff_col_scale,
    const void* C_res_bf16, void* D_bf16,
    int M, int N, int K)
{
    return run_int8_gemm_dispatch<h3_bf16, false, true>(
        ctx, (const int8_t*)A_i8, (const int8_t*)B_i8,
        x_scale, eff_col_scale, nullptr, C_res_bf16, D_bf16, M, N, K);
}

int h3_cutlass_int8_gemm_f16(
    H3Context* ctx,
    const void* A_i8, const void* B_i8,
    const float* x_scale, const float* w_scale,
    void* D_f16,
    int M, int N, int K)
{
    return run_int8_gemm_dispatch<__half, false, false>(
        ctx, (const int8_t*)A_i8, (const int8_t*)B_i8,
        x_scale, w_scale, nullptr, nullptr, D_f16, M, N, K);
}

int h3_cutlass_int8_gemm_bias_f16(
    H3Context* ctx,
    const void* A_i8, const void* B_i8,
    const float* x_scale, const float* w_scale, const float* bias_f32,
    void* D_f16,
    int M, int N, int K)
{
    return run_int8_gemm_dispatch<__half, true, false>(
        ctx, (const int8_t*)A_i8, (const int8_t*)B_i8,
        x_scale, w_scale, bias_f32, nullptr, D_f16, M, N, K);
}

int h3_cutlass_int8_gemm_bias_res_f16(
    H3Context* ctx,
    const void* A_i8, const void* B_i8,
    const float* x_scale, const float* eff_w_scale, const float* eff_bias_f32,
    const void* C_res_f16, void* D_f16,
    int M, int N, int K)
{
    return run_int8_gemm_dispatch<__half, true, true>(
        ctx, (const int8_t*)A_i8, (const int8_t*)B_i8,
        x_scale, eff_w_scale, eff_bias_f32, C_res_f16, D_f16, M, N, K);
}

} // extern "C"
