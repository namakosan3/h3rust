#include "h3_common.cuh"

// ============================================================================
// Warp / Block reductions
// ============================================================================
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += H3_SHFL_DOWN(val, offset);
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

// ============================================================================
// Bias / Residual / Activation kernels (FP16 / BF16 / FP32)
// ============================================================================
template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f32<h3_bf16>(h3_bf16 v) { return bf16_to_f32(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ h3_bf16 from_f32<h3_bf16>(float v) { return f32_to_bf16(v); }

template <typename T>
__global__ void add_bias_kernel(T* __restrict__ y, const T* __restrict__ bias, int rows, int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx < total) {
        int col = (int)(idx % cols);
        y[idx] = from_f32<T>(to_f32(y[idx]) + to_f32(bias[col]));
    }
}

template <typename T>
__global__ void add_scaled_residual_kernel(
    T* __restrict__ x,          // residual (updated in place)
    const T* __restrict__ out,  // branch output
    const T* __restrict__ bias, // optional [cols]
    const T* __restrict__ scale,// optional [cols]
    int rows,
    int cols)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx < total) {
        int col = (int)(idx % cols);
        float v = to_f32(out[idx]);
        if (bias) v += to_f32(bias[col]);
        if (scale) v *= to_f32(scale[col]);
        x[idx] = from_f32<T>(to_f32(x[idx]) + v);
    }
}

template <typename T>
__global__ void rms_norm_kernel(
    T* __restrict__ out,
    const T* __restrict__ x,
    const T* __restrict__ weight, // optional
    int rows,
    int cols,
    float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[32];
    const T* xr = x + (size_t)row * cols;
    T* yr = out + (size_t)row * cols;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = to_f32(xr[c]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    __shared__ float s_inv;
    if (threadIdx.x == 0) {
        s_inv = rsqrtf(sum_sq / (float)cols + eps);
    }
    __syncthreads();
    float inv = s_inv;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = to_f32(xr[c]) * inv;
        if (weight) v *= to_f32(weight[c]);
        yr[c] = from_f32<T>(v);
    }
}

template <typename T>
__global__ void layer_norm_kernel(
    T* __restrict__ out,
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    int rows,
    int cols,
    float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[32];
    const T* xr = x + (size_t)row * cols;
    T* yr = out + (size_t)row * cols;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        sum += to_f32(xr[c]);
    }
    sum = block_reduce_sum(sum, smem);
    __shared__ float s_mean, s_inv;
    if (threadIdx.x == 0) s_mean = sum / (float)cols;
    __syncthreads();
    float mean = s_mean;

    float var = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float d = to_f32(xr[c]) - mean;
        var += d * d;
    }
    var = block_reduce_sum(var, smem);
    if (threadIdx.x == 0) s_inv = rsqrtf(var / (float)cols + eps);
    __syncthreads();
    float inv = s_inv;

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = (to_f32(xr[c]) - mean) * inv;
        if (weight) v *= to_f32(weight[c]);
        if (bias) v += to_f32(bias[c]);
        yr[c] = from_f32<T>(v);
    }
}

// SwiGLU: input [rows, 2*inner] -> [gate | up] -> silu(gate) * up -> [rows, inner]
template <typename T>
__global__ void swiglu_kernel(T* __restrict__ out, const T* __restrict__ in, int rows, int inner) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * inner;
    if (idx < total) {
        int r = (int)(idx / inner);
        int c = (int)(idx % inner);
        const T* row_in = in + (size_t)r * (2 * inner);
        float g = to_f32(row_in[c]);
        float u = to_f32(row_in[inner + c]);
        float silu_g = g / (1.0f + expf(-g));
        out[idx] = from_f32<T>(silu_g * u);
    }
}

// ============================================================================
// Fused Per-Head RMSNorm + Split-Half Partial RoPE (in-place on Q and K)
// Layout for Q/K:
//   interleaved_qkv == 1: QKV buffer is [B, S, H, 3*D] (Video VAE layout)
//   interleaved_qkv == 0: QKV buffer is [B, S, 3, H, D] (DiT layout: [Q_all | K_all | V_all] per token)
// cos_sin: [B, S, rot_half, 2] where [..., 0] = cos, [..., 1] = sin
// ============================================================================
template <typename T>
__global__ void rms_rope_split_half_kernel(
    T* __restrict__ qkv,
    const float* __restrict__ cos_sin, // [B, S, rot_half, 2]
    const T* __restrict__ q_weight,    // optional [D]
    const T* __restrict__ k_weight,    // optional [D]
    int B, int S, int H, int D, int rot_dim,
    float eps,
    int interleaved_qkv)
{
    int idx = blockIdx.x; // 0 .. B*S*H*2 - 1 (first half Q, second half K)
    int is_k = idx & 1;
    int bsh = idx >> 1;
    int h = bsh % H;
    int bs = bsh / H;
    int s = bs % S;
    int b = bs / S;
    if (b >= B) return;

    T* vec;
    if (interleaved_qkv == 2) {
        // [3, B, S, H, D] (contiguous Q [B,S,H,D], K [B,S,H,D], V [B,S,H,D])
        vec = qkv + ((((size_t)is_k * B + b) * S + s) * H + h) * D;
    } else if (interleaved_qkv) {
        // [B, S, H, 3*D]
        vec = qkv + ((((size_t)b * S + s) * H + h) * 3 + is_k) * D;
    } else {
        // [B, S, 3, H, D]
        vec = qkv + ((((size_t)b * S + s) * 3 + is_k) * H + h) * D;
    }
    const T* w = is_k ? k_weight : q_weight;

    // D is 64 or 128; blockDim.x == D (max 128)
    extern __shared__ float sbuf[]; // size D + 8
    float* x_norm = sbuf;
    float* red = sbuf + D;

    int tid = threadIdx.x;
    float v = (tid < D) ? to_f32(vec[tid]) : 0.0f;
    float sq = v * v;
    sq = block_reduce_sum(sq, red);
    __shared__ float s_inv;
    if (tid == 0) s_inv = rsqrtf(sq / (float)D + eps);
    __syncthreads();

    if (tid < D) {
        float xn = v * s_inv;
        if (w) xn *= to_f32(w[tid]);
        x_norm[tid] = xn;
    }
    __syncthreads();

    if (tid < D) {
        int rot_half = rot_dim >> 1;
        float out_v;
        if (tid < rot_half) {
            const float* cs = cos_sin + (((size_t)b * S + s) * rot_half + tid) * 2;
            float c = cs[0];
            float si = cs[1];
            out_v = x_norm[tid] * c - x_norm[tid + rot_half] * si;
        } else if (tid < rot_dim) {
            int p = tid - rot_half;
            const float* cs = cos_sin + (((size_t)b * S + s) * rot_half + p) * 2;
            float c = cs[0];
            float si = cs[1];
            out_v = x_norm[p] * si + x_norm[tid] * c;
        } else {
            out_v = x_norm[tid];
        }
        vec[tid] = from_f32<T>(out_v);
    }
}

// ============================================================================
// Tiled Online-Softmax FlashAttention (Exact FP16 / BF16 / FP32)
// Supports:
//   - arbitrary Q/KV lengths, GQA (q_heads % kv_heads == 0), causal or bidirectional
//   - head_dim <= 128 (64, 72, 128)
//   - Q, K, V layout: [B, S, H, D] with explicit strides (handles direct QKV slices with 0 copy!)
// ============================================================================
template <typename T, int HEAD_DIM, int BLOCK_M, int BLOCK_N>
__global__ void flash_attn_fwd_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    T* __restrict__ O,
    int B, int Sq, int Sk, int Hq, int Hkv,
    int64_t q_stride_b, int64_t q_stride_s, int64_t q_stride_h,
    int64_t k_stride_b, int64_t k_stride_s, int64_t k_stride_h,
    int64_t v_stride_b, int64_t v_stride_s, int64_t v_stride_h,
    int64_t o_stride_b, int64_t o_stride_s, int64_t o_stride_h,
    float scale,
    int is_causal)
{
    // Each block handles BLOCK_M query tokens for one (b, hq)
    // blockDim.x = BLOCK_M (one warp or two warps: 1 thread per query row? No: 32 threads per warp, 4 warps = 128 threads)
    // Better occupancy: 1 warp per query row? No, for simplicity & high speed:
    // Let blockDim.x = BLOCK_M (64), each thread handles 1 query row and iterates over D in registers?
    // Register pressure: HEAD_DIM=64 -> 64 floats = 64 regs (great!). HEAD_DIM=128 -> 128 floats (still fits SM120!).
    // Even cleaner: 4 threads per query row! Each thread holds HEAD_DIM/4 floats (16 or 32 regs!), super fast warp shuffles!
    constexpr int T_PER_ROW = 4;
    constexpr int D_PER_T = HEAD_DIM / T_PER_ROW;

    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int hq = bh % Hq;
    int b = bh / Hq;
    int hkv = hq / (Hq / Hkv);

    int tid = threadIdx.x;
    int row_in_tile = tid / T_PER_ROW;
    int sub = tid % T_PER_ROW;
    int q_pos = q_tile * BLOCK_M + row_in_tile;
    bool valid_q = (q_pos < Sq);

    __shared__ float sK[BLOCK_N][HEAD_DIM];
    __shared__ float sV[BLOCK_N][HEAD_DIM];

    float q_reg[D_PER_T];
    float acc[D_PER_T];
    #pragma unroll
    for (int i = 0; i < D_PER_T; ++i) {
        acc[i] = 0.0f;
        q_reg[i] = 0.0f;
    }

    if (valid_q) {
        const T* q_ptr = Q + (int64_t)b * q_stride_b + (int64_t)q_pos * q_stride_s + (int64_t)hq * q_stride_h;
        #pragma unroll
        for (int i = 0; i < D_PER_T; ++i) {
            q_reg[i] = to_f32(q_ptr[sub * D_PER_T + i]) * scale;
        }
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    int max_k = is_causal ? min(Sk, (q_tile + 1) * BLOCK_M) : Sk;
    int num_k_tiles = (max_k + BLOCK_N - 1) / BLOCK_N;
    int total_threads = BLOCK_M * T_PER_ROW;

    const T* k_base = K + (int64_t)b * k_stride_b + (int64_t)hkv * k_stride_h;
    const T* v_base = V + (int64_t)b * v_stride_b + (int64_t)hkv * v_stride_h;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int k_start = kt * BLOCK_N;
        // Cooperative load of K and V tiles into shared memory
        for (int idx = tid; idx < BLOCK_N * HEAD_DIM; idx += total_threads) {
            int kn = idx / HEAD_DIM;
            int kd = idx % HEAD_DIM;
            int k_pos = k_start + kn;
            if (k_pos < Sk) {
                sK[kn][kd] = to_f32(k_base[(int64_t)k_pos * k_stride_s + kd]);
                sV[kn][kd] = to_f32(v_base[(int64_t)k_pos * v_stride_s + kd]);
            } else {
                sK[kn][kd] = 0.0f;
                sV[kn][kd] = 0.0f;
            }
        }
        __syncthreads();

        int k_end = min(BLOCK_N, Sk - k_start);
        for (int kn = 0; kn < k_end; ++kn) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < D_PER_T; ++i) {
                dot += q_reg[i] * sK[kn][sub * D_PER_T + i];
            }
            // All lanes participate in warp shuffle (no divergent mask deadlock!)
            dot += H3_SHFL_XOR(dot, 1);
            dot += H3_SHFL_XOR(dot, 2);

            if (valid_q && (!is_causal || (k_start + kn) <= q_pos)) {
                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                #pragma unroll
                for (int i = 0; i < D_PER_T; ++i) {
                    acc[i] = acc[i] * alpha + p * sV[kn][sub * D_PER_T + i];
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        T* o_ptr = O + (int64_t)b * o_stride_b + (int64_t)q_pos * o_stride_s + (int64_t)hq * o_stride_h;
        #pragma unroll
        for (int i = 0; i < D_PER_T; ++i) {
            o_ptr[sub * D_PER_T + i] = from_f32<T>(acc[i] * inv_l);
        }
    }
}

// ============================================================================
// RDNA4 (gfx12) Native Wave32 WMMA Exact FlashAttention (BF16 / FP16)
// Supports D = 64, 72, 128, arbitrary Sq/Sk, GQA, causal/bidirectional.
// Set H3_EXACT_SCALAR=1 to fall back to the scalar reference kernel for A/B testing.
// ============================================================================
using fa_v8f32  = float    __attribute__((ext_vector_type(8)));
#if H3_RDNA3_DEVICE
using fa_v16f16  = _Float16 __attribute__((ext_vector_type(16)));
using fa_v16bf16 = short    __attribute__((ext_vector_type(16)));

template <typename T>
struct FaWmmaTraits;

template <>
struct FaWmmaTraits<h3_bf16> {
    using FragT = fa_v16bf16;
    __device__ __forceinline__ static FragT pack16_interleaved(const float p[8], int klane) {
        uint32_t my_u[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t u0 = __float_as_uint(p[2 * i]);
            u0 += 0x7FFFu + ((u0 >> 16) & 1u);
            uint32_t u1 = __float_as_uint(p[2 * i + 1]);
            u1 += 0x7FFFu + ((u1 >> 16) & 1u);
            my_u[i] = __builtin_amdgcn_perm(u1, u0, 0x07060302u);
        }
        union { uint32_t u[8]; FragT v; } pk;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t peer = H3_SHFL_XOR(my_u[i], 16);
            uint32_t ev = (klane == 0) ? my_u[i] : peer;
            uint32_t od = (klane == 0) ? peer    : my_u[i];
            pk.u[2 * i + 0] = __builtin_amdgcn_perm(od, ev, 0x05040100u);
            pk.u[2 * i + 1] = __builtin_amdgcn_perm(od, ev, 0x07060302u);
        }
        return pk.v;
    }
    __device__ __forceinline__ static FragT load16(const h3_bf16* ptr) {
        return *reinterpret_cast<const FragT*>(ptr);
    }
    __device__ __forceinline__ static fa_v8f32 mma(FragT a, FragT b, fa_v8f32 c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
    }
};

template <>
struct FaWmmaTraits<__half> {
    using FragT = fa_v16f16;
    __device__ __forceinline__ static FragT pack16_interleaved(const float p[8], int klane) {
        union { _Float16 h[8]; uint32_t u[4]; } my_p;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            my_p.h[i] = (_Float16)p[i];
        }
        union { uint32_t u[8]; FragT v; } pk;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t peer = H3_SHFL_XOR(my_p.u[i], 16);
            uint32_t ev = (klane == 0) ? my_p.u[i] : peer;
            uint32_t od = (klane == 0) ? peer      : my_p.u[i];
            pk.u[2 * i + 0] = __builtin_amdgcn_perm(od, ev, 0x05040100u);
            pk.u[2 * i + 1] = __builtin_amdgcn_perm(od, ev, 0x07060302u);
        }
        return pk.v;
    }
    __device__ __forceinline__ static FragT load16(const __half* ptr) {
        return *reinterpret_cast<const FragT*>(ptr);
    }
    __device__ __forceinline__ static fa_v8f32 mma(FragT a, FragT b, fa_v8f32 c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
};
#else
using fa_v8f16  = _Float16 __attribute__((ext_vector_type(8)));
using fa_v8bf16 = short    __attribute__((ext_vector_type(8)));

template <typename T>
struct FaWmmaTraits;

template <>
struct FaWmmaTraits<h3_bf16> {
    using FragT = fa_v8bf16;
    __device__ __forceinline__ static FragT pack8(const float p[8]) {
        union { uint32_t u[4]; FragT v; } pk;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t u0 = __float_as_uint(p[2 * i]);
            u0 += 0x7FFFu + ((u0 >> 16) & 1u);
            uint32_t u1 = __float_as_uint(p[2 * i + 1]);
            u1 += 0x7FFFu + ((u1 >> 16) & 1u);
            pk.u[i] = __builtin_amdgcn_perm(u1, u0, 0x07060302u);
        }
        return pk.v;
    }
    __device__ __forceinline__ static FragT load8(const h3_bf16* ptr) {
        return *reinterpret_cast<const FragT*>(ptr);
    }
    __device__ __forceinline__ static fa_v8f32 mma(FragT a, FragT b, fa_v8f32 c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
    }
};

template <>
struct FaWmmaTraits<__half> {
    using FragT = fa_v8f16;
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
    __device__ __forceinline__ static fa_v8f32 mma(FragT a, FragT b, fa_v8f32 c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
};
#endif

template <typename T, int HEAD_DIM>
__global__ void __launch_bounds__(256) flash_attn_wmma_fwd_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    T* __restrict__ O,
    int B, int Sq, int Sk, int Hq, int Hkv,
    int64_t q_stride_b, int64_t q_stride_s, int64_t q_stride_h,
    int64_t k_stride_b, int64_t k_stride_s, int64_t k_stride_h,
    int64_t v_stride_b, int64_t v_stride_s, int64_t v_stride_h,
    int64_t o_stride_b, int64_t o_stride_s, int64_t o_stride_h,
    float scale,
    int is_causal)
{
    constexpr int BLOCK_M   = 128; // 8 waves x 16 query rows
    constexpr int BLOCK_N   = 32;  // 2 x 16-tok subtiles
    constexpr int D_PAD     = ((HEAD_DIM + 15) / 16) * 16; // 64, 80, 128
    constexpr int D_CHUNKS  = D_PAD / 16;
    constexpr int K_STRIDE  = D_PAD + 8;   // bank-conflict-free 128-bit ds_load_b128
    constexpr int VT_STRIDE = BLOCK_N + 8; // 40 elems = 80B -> 0 bank conflicts
    constexpr float LOG2E   = 1.4426950408889634f;

    using Traits = FaWmmaTraits<T>;
    using FragT  = typename Traits::FragT;

    int q_tile = blockIdx.x;
    int bh     = blockIdx.y;
    int hq     = bh % Hq;
    int b      = bh / Hq;
    int hkv    = hq / (Hq / Hkv);

    int tid    = threadIdx.x; // 0..255
    int wid    = tid >> 5;    // 0..7
    int lane   = tid & 31;    // 0..31
    int lane16 = lane & 15;   // 0..15
    int klane  = lane >> 4;   // 0..1

    int q_actual = q_tile * BLOCK_M + wid * 16 + lane16;
    bool valid_q = (q_actual < Sq);
    float scale_log2 = scale * LOG2E;

    // Load Q[q_actual, 0..HEAD_DIM) into wave VGPRs (padded with 0 for D_PAD > HEAD_DIM)
    FragT q_reg[D_CHUNKS];
    {
        const T* q_ptr = valid_q
            ? (Q + (int64_t)b * q_stride_b + (int64_t)q_actual * q_stride_s + (int64_t)hq * q_stride_h)
            : nullptr;
#if H3_RDNA3_DEVICE
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            int d0 = dc * 16;
            T tmp[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (valid_q && (d0 + r) < HEAD_DIM) {
                    tmp[r] = q_ptr[d0 + r];
                } else {
                    tmp[r] = from_f32<T>(0.0f);
                }
            }
            q_reg[dc] = Traits::load16(tmp);
        }
#else
        int d_half = klane * 8;
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            int d0 = dc * 16 + d_half;
            T tmp[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (valid_q && (d0 + r) < HEAD_DIM) {
                    tmp[r] = q_ptr[d0 + r];
                } else {
                    tmp[r] = from_f32<T>(0.0f);
                }
            }
            q_reg[dc] = Traits::load8(tmp);
        }
#endif
    }

    __shared__ alignas(16) T sK[BLOCK_N][K_STRIDE];
    __shared__ alignas(16) T sVt[D_PAD][VT_STRIDE];

    fa_v8f32 o_acc[D_CHUNKS];
    #pragma unroll
    for (int dc = 0; dc < D_CHUNKS; ++dc) {
        o_acc[dc] = (fa_v8f32){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_i = -1e30f;
    float l_i = 0.0f;

    int max_k = is_causal ? min(Sk, (q_tile + 1) * BLOCK_M) : Sk;
    int num_k_tiles = (max_k + BLOCK_N - 1) / BLOCK_N;

    const T* k_base = K + (int64_t)b * k_stride_b + (int64_t)hkv * k_stride_h;
    const T* v_base = V + (int64_t)b * v_stride_b + (int64_t)hkv * v_stride_h;
    T zero_t = from_f32<T>(0.0f);

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int k_start = kt * BLOCK_N;

        // Cooperative load of K[32, HEAD_DIM] and V^T[HEAD_DIM, 32] into LDS
        if constexpr ((HEAD_DIM & 7) == 0 && HEAD_DIM == D_PAD) {
            // Fast 128-bit vectorized path for D=64 and D=128
            constexpr int V8_PER_ROW = HEAD_DIM / 8; // 8 or 16
            constexpr int TOT_V8 = BLOCK_N * V8_PER_ROW; // 256 or 512
            #pragma unroll
            for (int idx = tid; idx < TOT_V8; idx += 256) {
                int kn = idx / V8_PER_ROW;
                int c8 = idx % V8_PER_ROW;
                int k_pos = k_start + kn;
                if (k_pos < Sk) {
                    uint4 kv = *reinterpret_cast<const uint4*>(k_base + (int64_t)k_pos * k_stride_s + c8 * 8);
                    *reinterpret_cast<uint4*>(&sK[kn][c8 * 8]) = kv;
                    uint4 vv = *reinterpret_cast<const uint4*>(v_base + (int64_t)k_pos * v_stride_s + c8 * 8);
                    const T* vh = reinterpret_cast<const T*>(&vv);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        sVt[c8 * 8 + r][kn] = vh[r];
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sK[kn][c8 * 8]) = make_uint4(0, 0, 0, 0);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        sVt[c8 * 8 + r][kn] = zero_t;
                    }
                }
            }
        } else {
            // General path (e.g. D=72 with D_PAD=80)
            for (int idx = tid; idx < BLOCK_N * D_PAD; idx += 256) {
                int kn = idx / D_PAD;
                int d  = idx % D_PAD;
                int k_pos = k_start + kn;
                if (k_pos < Sk && d < HEAD_DIM) {
                    sK[kn][d]  = k_base[(int64_t)k_pos * k_stride_s + d];
                    sVt[d][kn] = v_base[(int64_t)k_pos * v_stride_s + d];
                } else {
                    sK[kn][d]  = zero_t;
                    sVt[d][kn] = zero_t;
                }
            }
        }
        __syncthreads();

        // 1. GEMM1: S^T[32, 16] = K[32, D_PAD] @ Q[16, D_PAD]^T
        fa_v8f32 s_acc[2];
        s_acc[0] = (fa_v8f32){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        s_acc[1] = (fa_v8f32){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#if H3_RDNA3_DEVICE
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            FragT qb = q_reg[dc];
            int k_col = dc * 16;
            FragT ka0 = Traits::load16(&sK[ 0 + lane16][k_col]);
            FragT ka1 = Traits::load16(&sK[16 + lane16][k_col]);
            s_acc[0] = Traits::mma(ka0, qb, s_acc[0]);
            s_acc[1] = Traits::mma(ka1, qb, s_acc[1]);
        }

        // 2. Scale (log2) + causal/OOB mask + Online Softmax (gfx11: kv = r*2 + klane)
        float local_max = -1e30f;
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            int kv_base = k_start + nb * 16;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int kv_abs = kv_base + r * 2 + klane;
                bool ok = (kv_abs < Sk) && (!is_causal || kv_abs <= q_actual);
                float sc = ok ? (s_acc[nb][r] * scale_log2) : -1e30f;
                s_acc[nb][r] = sc;
                local_max = fmaxf(local_max, sc);
            }
        }

        float row_max = fmaxf(local_max, H3_SHFL_XOR(local_max, 16));
        float m_new = fmaxf(m_i, row_max);
        float alpha = (m_i > -1e29f) ? exp2f(m_i - m_new) : 0.0f;

        FragT p_frag[2];
        float local_sum = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            float p_tmp[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = (s_acc[nb][r] > -1e29f) ? exp2f(s_acc[nb][r] - m_new) : 0.0f;
                p_tmp[r] = p;
                local_sum += p;
            }
            p_frag[nb] = Traits::pack16_interleaved(p_tmp, klane);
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

        // 3. GEMM2: O^T[D_PAD, 16] += V^T[D_PAD, 32] @ P^T[32, 16]
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            FragT pb = p_frag[nb];
            int v_col = nb * 16;
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; ++dc) {
                FragT va = Traits::load16(&sVt[dc * 16 + lane16][v_col]);
                o_acc[dc] = Traits::mma(va, pb, o_acc[dc]);
            }
        }
#else
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            FragT qb = q_reg[dc];
            int k_col = dc * 16 + klane * 8;
            FragT ka0 = Traits::load8(&sK[ 0 + lane16][k_col]);
            FragT ka1 = Traits::load8(&sK[16 + lane16][k_col]);
            s_acc[0] = Traits::mma(ka0, qb, s_acc[0]);
            s_acc[1] = Traits::mma(ka1, qb, s_acc[1]);
        }

        // 2. Scale (log2) + causal/OOB mask + Online Softmax
        float local_max = -1e30f;
        int kv_half_off = klane * 8;
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            int kv_base = k_start + nb * 16 + kv_half_off;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int kv_abs = kv_base + r;
                bool ok = (kv_abs < Sk) && (!is_causal || kv_abs <= q_actual);
                float sc = ok ? (s_acc[nb][r] * scale_log2) : -1e30f;
                s_acc[nb][r] = sc;
                local_max = fmaxf(local_max, sc);
            }
        }

        float row_max = fmaxf(local_max, H3_SHFL_XOR(local_max, 16));
        float m_new = fmaxf(m_i, row_max);
        float alpha = (m_i > -1e29f) ? exp2f(m_i - m_new) : 0.0f;

        FragT p_frag[2];
        float local_sum = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            float p_tmp[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = (s_acc[nb][r] > -1e29f) ? exp2f(s_acc[nb][r] - m_new) : 0.0f;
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

        // 3. GEMM2: O^T[D_PAD, 16] += V^T[D_PAD, 32] @ P^T[32, 16]
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            FragT pb = p_frag[nb];
            int v_col = nb * 16 + kv_half_off;
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; ++dc) {
                FragT va = Traits::load8(&sVt[dc * 16 + lane16][v_col]);
                o_acc[dc] = Traits::mma(va, pb, o_acc[dc]);
            }
        }
#endif
        __syncthreads();
    }

    if (valid_q) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        T* o_ptr = O + (int64_t)b * o_stride_b + (int64_t)q_actual * o_stride_s + (int64_t)hq * o_stride_h;
#if H3_RDNA3_DEVICE
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            if constexpr (HEAD_DIM == D_PAD) {
                alignas(16) T out_vec[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    out_vec[r] = from_f32<T>(o_acc[dc][r] * inv_l);
                }
                uint4 ov = *reinterpret_cast<const uint4*>(out_vec);
                uint32_t s0 = (klane == 0) ? ov.z : ov.x;
                uint32_t s1 = (klane == 0) ? ov.w : ov.y;
                uint32_t r0 = H3_SHFL_XOR(s0, 16);
                uint32_t r1 = H3_SHFL_XOR(s1, 16);
                uint32_t ev0 = (klane == 0) ? ov.x : r0;
                uint32_t ev1 = (klane == 0) ? ov.y : r1;
                uint32_t od0 = (klane == 0) ? r0   : ov.z;
                uint32_t od1 = (klane == 0) ? r1   : ov.w;
                uint4 st;
                st.x = __builtin_amdgcn_perm(od0, ev0, 0x05040100u);
                st.y = __builtin_amdgcn_perm(od0, ev0, 0x07060302u);
                st.z = __builtin_amdgcn_perm(od1, ev1, 0x05040100u);
                st.w = __builtin_amdgcn_perm(od1, ev1, 0x07060302u);
                *reinterpret_cast<uint4*>(o_ptr + dc * 16 + klane * 8) = st;
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int d_idx = dc * 16 + r * 2 + klane;
                    if (d_idx < HEAD_DIM) {
                        o_ptr[d_idx] = from_f32<T>(o_acc[dc][r] * inv_l);
                    }
                }
            }
        }
#else
        int d_half = klane * 8;
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            int d0 = dc * 16 + d_half;
            if constexpr (HEAD_DIM == D_PAD) {
                T out_vec[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    out_vec[r] = from_f32<T>(o_acc[dc][r] * inv_l);
                }
                *reinterpret_cast<uint4*>(o_ptr + d0) = *reinterpret_cast<const uint4*>(out_vec);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (d0 + r < HEAD_DIM) {
                        o_ptr[d0 + r] = from_f32<T>(o_acc[dc][r] * inv_l);
                    }
                }
            }
        }
#endif
    }
}

static bool h3_use_scalar_exact_attn() {
    static int s_cached = -1;
    if (s_cached < 0) {
        const char* env = std::getenv("H3_EXACT_SCALAR");
        s_cached = (env && env[0] == '1') ? 1 : 0;
    }
    return s_cached == 1;
}

// ============================================================================
// GPU BT.709 Color Conversion:
// Input: rgb_planar [3, H, W] float32 in [0, 1] (one video frame)
// Outputs (simultaneously):
//   1) yuv444p10le: uint16_t[3 * H * W] (Y, U, V planar, 10-bit TV range: Y in [64..940], UV in [64..960])
//   2) yuv420p:     uint8_t[H * W + (H/2)*(W/2)*2] (8-bit TV range: Y in [16..235], UV in [16..240])
// ============================================================================
__global__ void rgb_to_bt709_dual_kernel(
    const float* __restrict__ rgb_chw, // [3, H, W] float32 in [0, 1]
    uint16_t* __restrict__ yuv444_10,  // [3, H, W] uint16 (0..1023)
    uint8_t* __restrict__ yuv420_8,    // Y[H,W], U[H/2,W/2], V[H/2,W/2]
    int H, int W)
{
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int y = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (x + 1 >= W || y + 1 >= H) return;

    const int HW = H * W;
    const float* R_p = rgb_chw;
    const float* G_p = rgb_chw + HW;
    const float* B_p = rgb_chw + 2 * HW;

    uint16_t* Y10 = yuv444_10;
    uint16_t* U10 = yuv444_10 + HW;
    uint16_t* V10 = yuv444_10 + 2 * HW;

    uint8_t* Y8 = yuv420_8;
    uint8_t* U8 = yuv420_8 + HW;
    uint8_t* V8 = yuv420_8 + HW + (HW >> 2);

    float u_sum = 0.0f;
    float v_sum = 0.0f;

    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            int px = x + dx;
            int py = y + dy;
            int idx = py * W + px;
            float r = fminf(fmaxf(R_p[idx], 0.0f), 1.0f);
            float g = fminf(fmaxf(G_p[idx], 0.0f), 1.0f);
            float b = fminf(fmaxf(B_p[idx], 0.0f), 1.0f);

            // BT.709 matrix: Kr=0.2126, Kg=0.7152, Kb=0.0722
            float y_val =  0.2126f * r + 0.7152f * g + 0.0722f * b;
            float cb    = -0.114572106f * r - 0.385427894f * g + 0.5f * b;
            float cr    =  0.5f * r - 0.454152908f * g - 0.045847092f * b;

            // 10-bit TV range: Y = 64 + 876*y_val, Cb/Cr = 512 + 896*c
            if (yuv444_10) {
                int yi10 = (int)lrintf(64.0f + 876.0f * y_val);
                int ui10 = (int)lrintf(512.0f + 896.0f * cb);
                int vi10 = (int)lrintf(512.0f + 896.0f * cr);
                Y10[idx] = (uint16_t)min(max(yi10, 0), 1023);
                U10[idx] = (uint16_t)min(max(ui10, 0), 1023);
                V10[idx] = (uint16_t)min(max(vi10, 0), 1023);
            }
            // 8-bit TV range: Y = 16 + 219*y_val
            if (yuv420_8) {
                int yi8 = (int)lrintf(16.0f + 219.0f * y_val);
                Y8[idx] = (uint8_t)min(max(yi8, 0), 255);
                u_sum += cb;
                v_sum += cr;
            }
        }
    }

    if (yuv420_8) {
        int cidx = (y >> 1) * (W >> 1) + (x >> 1);
        int ui8 = (int)lrintf(128.0f + 224.0f * (0.25f * u_sum));
        int vi8 = (int)lrintf(128.0f + 224.0f * (0.25f * v_sum));
        U8[cidx] = (uint8_t)min(max(ui8, 0), 255);
        V8[cidx] = (uint8_t)min(max(vi8, 0), 255);
    }
}

// ============================================================================
// C API exports
// ============================================================================
extern "C" {

// Linear: Y[M, N] = X[M, K] @ W[N, K]^T (+ optional bias[N])
// All row-major! In cuBLAS col-major: Y^T[N, M] = W[K, N]^T @ X^T[K, M]
// -> cublasGemmEx(CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, 1, W, K, X, K, 0, Y, N)
int h3_linear_f16(
    H3Context* ctx,
    const void* X, const void* W, const void* bias, void* Y,
    int M, int N, int K)
{
    float alpha = 1.0f, beta = 0.0f;
    H3_ROCBLAS_CHECK(rocblas_gemm_ex(
        ctx->blas,
        rocblas_operation_transpose, rocblas_operation_none,
        N, M, K,
        &alpha,
        W, rocblas_datatype_f16_r, K,
        X, rocblas_datatype_f16_r, K,
        &beta,
        Y, rocblas_datatype_f16_r, N,
        Y, rocblas_datatype_f16_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    if (bias) {
        size_t total = (size_t)M * N;
        int threads = 256;
        int blocks = (int)((total + threads - 1) / threads);
        add_bias_kernel<__half><<<blocks, threads, 0, ctx->compute_stream>>>(
            (__half*)Y, (const __half*)bias, M, N);
        H3_HIP_CHECK(hipGetLastError());
    }
    return 0;
}

int h3_linear_bf16(
    H3Context* ctx,
    const void* X, const void* W, const void* bias, void* Y,
    int M, int N, int K)
{
    float alpha = 1.0f, beta = 0.0f;
    H3_ROCBLAS_CHECK(rocblas_gemm_ex(
        ctx->blas,
        rocblas_operation_transpose, rocblas_operation_none,
        N, M, K,
        &alpha,
        W, rocblas_datatype_bf16_r, K,
        X, rocblas_datatype_bf16_r, K,
        &beta,
        Y, rocblas_datatype_bf16_r, N,
        Y, rocblas_datatype_bf16_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    if (bias) {
        size_t total = (size_t)M * N;
        int threads = 256;
        int blocks = (int)((total + threads - 1) / threads);
        add_bias_kernel<h3_bf16><<<blocks, threads, 0, ctx->compute_stream>>>(
            (h3_bf16*)Y, (const h3_bf16*)bias, M, N);
        H3_HIP_CHECK(hipGetLastError());
    }
    return 0;
}

int h3_linear_bf16_add(
    H3Context* ctx,
    const void* X, const void* W, void* Y,
    int M, int N, int K)
{
    float alpha = 1.0f, beta = 1.0f;
    H3_ROCBLAS_CHECK(rocblas_gemm_ex(
        ctx->blas,
        rocblas_operation_transpose, rocblas_operation_none,
        N, M, K,
        &alpha,
        W, rocblas_datatype_bf16_r, K,
        X, rocblas_datatype_bf16_r, K,
        &beta,
        Y, rocblas_datatype_bf16_r, N,
        Y, rocblas_datatype_bf16_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    return 0;
}

int h3_linear_f32(
    H3Context* ctx,
    const void* X, const void* W, const void* bias, void* Y,
    int M, int N, int K)
{
    float alpha = 1.0f, beta = 0.0f;
    const size_t MAX_ROW_CHUNK = 262144;
    for (size_t r0 = 0; r0 < (size_t)M; r0 += MAX_ROW_CHUNK) {
        int chunk = (int)(((size_t)M - r0 < MAX_ROW_CHUNK) ? ((size_t)M - r0) : MAX_ROW_CHUNK);
        H3_ROCBLAS_CHECK(rocblas_sgemm(
            ctx->blas,
            rocblas_operation_transpose, rocblas_operation_none,
            N, chunk, K,
            &alpha,
            (const float*)W, K,
            (const float*)X + r0 * (size_t)K, K,
            &beta,
            (float*)Y + r0 * (size_t)N, N));
    }
    if (bias) {
        size_t total = (size_t)M * N;
        int threads = 256;
        int blocks = (int)((total + threads - 1) / threads);
        add_bias_kernel<float><<<blocks, threads, 0, ctx->compute_stream>>>(
            (float*)Y, (const float*)bias, M, N);
        H3_HIP_CHECK(hipGetLastError());
    }
    return 0;
}

int h3_add_scaled_residual_f16(
    H3Context* ctx, void* x, const void* out, const void* bias, const void* scale, int rows, int cols)
{
    size_t total = (size_t)rows * cols;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    add_scaled_residual_kernel<__half><<<blocks, threads, 0, ctx->compute_stream>>>(
        (__half*)x, (const __half*)out, (const __half*)bias, (const __half*)scale, rows, cols);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_rms_norm_f16(H3Context* ctx, void* out, const void* x, const void* weight, int rows, int cols, float eps) {
    int threads = (cols <= 256) ? 256 : 512;
    rms_norm_kernel<__half><<<rows, threads, 0, ctx->compute_stream>>>(
        (__half*)out, (const __half*)x, (const __half*)weight, rows, cols, eps);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_rms_norm_bf16(H3Context* ctx, void* out, const void* x, const void* weight, int rows, int cols, float eps) {
    int threads = (cols <= 256) ? 256 : 512;
    rms_norm_kernel<h3_bf16><<<rows, threads, 0, ctx->compute_stream>>>(
        (h3_bf16*)out, (const h3_bf16*)x, (const h3_bf16*)weight, rows, cols, eps);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_layer_norm_f16(H3Context* ctx, void* out, const void* x, const void* weight, const void* bias, int rows, int cols, float eps) {
    int threads = (cols <= 256) ? 256 : 512;
    layer_norm_kernel<__half><<<rows, threads, 0, ctx->compute_stream>>>(
        (__half*)out, (const __half*)x, (const __half*)weight, (const __half*)bias, rows, cols, eps);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_layer_norm_f32(H3Context* ctx, void* out, const void* x, const void* weight, const void* bias, int rows, int cols, float eps) {
    int threads = (cols <= 256) ? 256 : 512;
    layer_norm_kernel<float><<<rows, threads, 0, ctx->compute_stream>>>(
        (float*)out, (const float*)x, (const float*)weight, (const float*)bias, rows, cols, eps);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_swiglu_f16(H3Context* ctx, void* out, const void* in, int rows, int inner) {
    size_t total = (size_t)rows * inner;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    swiglu_kernel<__half><<<blocks, threads, 0, ctx->compute_stream>>>(
        (__half*)out, (const __half*)in, rows, inner);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_swiglu_bf16(H3Context* ctx, void* out, const void* in, int rows, int inner) {
    size_t total = (size_t)rows * inner;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    swiglu_kernel<h3_bf16><<<blocks, threads, 0, ctx->compute_stream>>>(
        (h3_bf16*)out, (const h3_bf16*)in, rows, inner);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_rms_rope_split_half_f16(
    H3Context* ctx, void* qkv, const float* cos_sin,
    const void* q_weight, const void* k_weight,
    int B, int S, int H, int D, int rot_dim, float eps, int interleaved_qkv)
{
    int blocks = B * S * H * 2;
    size_t smem = (size_t)(D + 32) * sizeof(float);
    rms_rope_split_half_kernel<__half><<<blocks, D, smem, ctx->compute_stream>>>(
        (__half*)qkv, cos_sin, (const __half*)q_weight, (const __half*)k_weight,
        B, S, H, D, rot_dim, eps, interleaved_qkv);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_rms_rope_split_half_bf16(
    H3Context* ctx, void* qkv, const float* cos_sin,
    const void* q_weight, const void* k_weight,
    int B, int S, int H, int D, int rot_dim, float eps, int interleaved_qkv)
{
    int blocks = B * S * H * 2;
    size_t smem = (size_t)(D + 32) * sizeof(float);
    rms_rope_split_half_kernel<h3_bf16><<<blocks, D, smem, ctx->compute_stream>>>(
        (h3_bf16*)qkv, cos_sin, (const h3_bf16*)q_weight, (const h3_bf16*)k_weight,
        B, S, H, D, rot_dim, eps, interleaved_qkv);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_flash_attn_f16(
    H3Context* ctx,
    const void* Q, const void* K, const void* V, void* O,
    int B, int Sq, int Sk, int Hq, int Hkv, int D,
    int64_t q_sb, int64_t q_ss, int64_t q_sh,
    int64_t k_sb, int64_t k_ss, int64_t k_sh,
    int64_t v_sb, int64_t v_ss, int64_t v_sh,
    int64_t o_sb, int64_t o_ss, int64_t o_sh,
    float scale, int is_causal)
{
    if (!h3_use_scalar_exact_attn()) {
        constexpr int BM = 128;
        dim3 grid((Sq + BM - 1) / BM, B * Hq);
        dim3 block(256);
        if (D == 64) {
            flash_attn_wmma_fwd_kernel<__half, 64><<<grid, block, 0, ctx->compute_stream>>>(
                (const __half*)Q, (const __half*)K, (const __half*)V, (__half*)O,
                B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
                scale, is_causal);
            H3_HIP_CHECK(hipGetLastError());
            return 0;
        } else if (D == 128) {
            flash_attn_wmma_fwd_kernel<__half, 128><<<grid, block, 0, ctx->compute_stream>>>(
                (const __half*)Q, (const __half*)K, (const __half*)V, (__half*)O,
                B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
                scale, is_causal);
            H3_HIP_CHECK(hipGetLastError());
            return 0;
        }
    }
    if (D == 64) {
        constexpr int BM = 32, BN = 32;
        dim3 grid((Sq + BM - 1) / BM, B * Hq);
        dim3 block(BM * 4);
        flash_attn_fwd_kernel<__half, 64, BM, BN><<<grid, block, 0, ctx->compute_stream>>>(
            (const __half*)Q, (const __half*)K, (const __half*)V, (__half*)O,
            B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
            scale, is_causal);
    } else if (D == 128) {
        constexpr int BM = 32, BN = 16;
        dim3 grid((Sq + BM - 1) / BM, B * Hq);
        dim3 block(BM * 4);
        flash_attn_fwd_kernel<__half, 128, BM, BN><<<grid, block, 0, ctx->compute_stream>>>(
            (const __half*)Q, (const __half*)K, (const __half*)V, (__half*)O,
            B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
            scale, is_causal);
    } else {
        return -1;
    }
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_flash_attn_bf16(
    H3Context* ctx,
    const void* Q, const void* K, const void* V, void* O,
    int B, int Sq, int Sk, int Hq, int Hkv, int D,
    int64_t q_sb, int64_t q_ss, int64_t q_sh,
    int64_t k_sb, int64_t k_ss, int64_t k_sh,
    int64_t v_sb, int64_t v_ss, int64_t v_sh,
    int64_t o_sb, int64_t o_ss, int64_t o_sh,
    float scale, int is_causal)
{
    if (!h3_use_scalar_exact_attn()) {
        constexpr int BM = 128;
        dim3 grid((Sq + BM - 1) / BM, B * Hq);
        dim3 block(256);
        if (D == 64) {
            flash_attn_wmma_fwd_kernel<h3_bf16, 64><<<grid, block, 0, ctx->compute_stream>>>(
                (const h3_bf16*)Q, (const h3_bf16*)K, (const h3_bf16*)V, (h3_bf16*)O,
                B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
                scale, is_causal);
            H3_HIP_CHECK(hipGetLastError());
            return 0;
        } else if (D == 72) {
            flash_attn_wmma_fwd_kernel<h3_bf16, 72><<<grid, block, 0, ctx->compute_stream>>>(
                (const h3_bf16*)Q, (const h3_bf16*)K, (const h3_bf16*)V, (h3_bf16*)O,
                B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
                scale, is_causal);
            H3_HIP_CHECK(hipGetLastError());
            return 0;
        } else if (D == 128) {
            flash_attn_wmma_fwd_kernel<h3_bf16, 128><<<grid, block, 0, ctx->compute_stream>>>(
                (const h3_bf16*)Q, (const h3_bf16*)K, (const h3_bf16*)V, (h3_bf16*)O,
                B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
                scale, is_causal);
            H3_HIP_CHECK(hipGetLastError());
            return 0;
        }
    }
    if (D == 64) {
        constexpr int BM = 32, BN = 32;
        dim3 grid((Sq + BM - 1) / BM, B * Hq);
        dim3 block(BM * 4);
        flash_attn_fwd_kernel<h3_bf16, 64, BM, BN><<<grid, block, 0, ctx->compute_stream>>>(
            (const h3_bf16*)Q, (const h3_bf16*)K, (const h3_bf16*)V, (h3_bf16*)O,
            B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
            scale, is_causal);
    } else if (D == 72) {
        constexpr int BM = 32, BN = 32;
        dim3 grid((Sq + BM - 1) / BM, B * Hq);
        dim3 block(BM * 4);
        flash_attn_fwd_kernel<h3_bf16, 72, BM, BN><<<grid, block, 0, ctx->compute_stream>>>(
            (const h3_bf16*)Q, (const h3_bf16*)K, (const h3_bf16*)V, (h3_bf16*)O,
            B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
            scale, is_causal);
    } else if (D == 128) {
        constexpr int BM = 32, BN = 16;
        dim3 grid((Sq + BM - 1) / BM, B * Hq);
        dim3 block(BM * 4);
        flash_attn_fwd_kernel<h3_bf16, 128, BM, BN><<<grid, block, 0, ctx->compute_stream>>>(
            (const h3_bf16*)Q, (const h3_bf16*)K, (const h3_bf16*)V, (h3_bf16*)O,
            B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
            scale, is_causal);
    } else {
        return -1;
    }
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_flash_attn_f32(
    H3Context* ctx,
    const void* Q, const void* K, const void* V, void* O,
    int B, int Sq, int Sk, int Hq, int Hkv, int D,
    int64_t q_sb, int64_t q_ss, int64_t q_sh,
    int64_t k_sb, int64_t k_ss, int64_t k_sh,
    int64_t v_sb, int64_t v_ss, int64_t v_sh,
    int64_t o_sb, int64_t o_ss, int64_t o_sh,
    float scale, int is_causal)
{
    if (D == 64) {
        constexpr int BM = 32, BN = 32;
        dim3 grid((Sq + BM - 1) / BM, B * Hq);
        dim3 block(BM * 4);
        flash_attn_fwd_kernel<float, 64, BM, BN><<<grid, block, 0, ctx->compute_stream>>>(
            (const float*)Q, (const float*)K, (const float*)V, (float*)O,
            B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
            scale, is_causal);
    } else if (D == 72) {
        constexpr int BM = 32, BN = 32;
        dim3 grid((Sq + BM - 1) / BM, B * Hq);
        dim3 block(BM * 4);
        flash_attn_fwd_kernel<float, 72, BM, BN><<<grid, block, 0, ctx->compute_stream>>>(
            (const float*)Q, (const float*)K, (const float*)V, (float*)O,
            B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
            scale, is_causal);
    } else if (D == 128) {
        constexpr int BM = 32, BN = 16;
        dim3 grid((Sq + BM - 1) / BM, B * Hq);
        dim3 block(BM * 4);
        flash_attn_fwd_kernel<float, 128, BM, BN><<<grid, block, 0, ctx->compute_stream>>>(
            (const float*)Q, (const float*)K, (const float*)V, (float*)O,
            B, Sq, Sk, Hq, Hkv, q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, v_sb, v_ss, v_sh, o_sb, o_ss, o_sh,
            scale, is_causal);
    } else {
        return -1;
    }
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

__global__ void quant_f16_to_i8_vec_kernel(
    const __half* __restrict__ src,
    int8_t* __restrict__ dst,
    float* __restrict__ scale_out,
    int rows, int cols)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;
    const __half* row_in = src + (size_t)r * cols;
    int8_t* row_out = dst + (size_t)r * cols;

    float amax = 0.0f;
    if ((cols & 7) == 0) {
        const uint4* in4 = reinterpret_cast<const uint4*>(row_in);
        int n4 = cols >> 3;
        for (int i = tid; i < n4; i += blockDim.x) {
            uint4 v = in4[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h2[k]);
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    } else {
        for (int c = tid; c < cols; c += blockDim.x) {
            amax = fmaxf(amax, fabsf(__half2float(row_in[c])));
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, H3_SHFL_DOWN(amax, o));
    __shared__ float s_red[8];
    if (lane == 0) s_red[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (tid < 8) ? s_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, H3_SHFL_DOWN(m, o));
        if (tid == 0) {
            float sc = fmaxf(m / 127.0f, 1e-30f);
            s_red[0] = sc;
            scale_out[r] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_red[0];

    if ((cols & 7) == 0) {
        const uint4* in4 = reinterpret_cast<const uint4*>(row_in);
        uint2* out2 = reinterpret_cast<uint2*>(row_out);
        int n4 = cols >> 3;
        for (int i = tid; i < n4; i += blockDim.x) {
            uint4 v = in4[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
            int8_t q[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h2[k]);
                q[k * 2 + 0] = (int8_t)((int)fminf(fmaxf(rintf(f.x * inv_sc), -127.0f), 127.0f));
                q[k * 2 + 1] = (int8_t)((int)fminf(fmaxf(rintf(f.y * inv_sc), -127.0f), 127.0f));
            }
            out2[i] = *reinterpret_cast<const uint2*>(q);
        }
    } else {
        for (int c = tid; c < cols; c += blockDim.x) {
            float qv = rintf(__half2float(row_in[c]) * inv_sc);
            row_out[c] = (int8_t)((int)fminf(fmaxf(qv, -127.0f), 127.0f));
        }
    }
}

int h3_quant_f16_to_i8(
    H3Context* ctx,
    const void* src_f16,
    void* dst_i8,
    float* scale_f32,
    int rows, int cols)
{
    quant_f16_to_i8_vec_kernel<<<rows, 256, 0, ctx->compute_stream>>>(
        (const __half*)src_f16, (int8_t*)dst_i8, scale_f32, rows, cols);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

__global__ void rms_norm_quant_i8_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ scale_out,
    int rows, int cols, float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;
    const __half* xr = x + (size_t)r * cols;
    int8_t* yr = dst_i8 + (size_t)r * cols;
    __shared__ float s_red[8];

    // Fast single-read register path for Video VAE cols == 2048 (8 elems = 1 uint4 per thread!)
    if (cols == 2048) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = weight ? reinterpret_cast<const uint4*>(weight) : nullptr;
        uint4 xv_raw = x4[tid];
        const __half2* xh2 = reinterpret_cast<const __half2*>(&xv_raw);
        float xv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __half22float2(xh2[k]);
            xv[k * 2 + 0] = f.x;
            xv[k * 2 + 1] = f.y;
            sq += f.x * f.x + f.y * f.y;
        }
        sq = block_reduce_sum(sq, s_red);
        __shared__ float s_inv;
        if (tid == 0) s_inv = rsqrtf(sq / 2048.0f + eps);
        __syncthreads();
        float inv = s_inv;

        float amax = 0.0f;
        if (w4) {
            uint4 wv_raw = w4[tid];
            const __half2* wh2 = reinterpret_cast<const __half2*>(&wv_raw);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 wf = __half22float2(wh2[k]);
                xv[k * 2 + 0] = xv[k * 2 + 0] * inv * wf.x;
                xv[k * 2 + 1] = xv[k * 2 + 1] * inv * wf.y;
                amax = fmaxf(amax, fmaxf(fabsf(xv[k * 2 + 0]), fabsf(xv[k * 2 + 1])));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                xv[k] *= inv;
                amax = fmaxf(amax, fabsf(xv[k]));
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, H3_SHFL_DOWN(amax, o));
        if (lane == 0) s_red[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float m = (tid < 8) ? s_red[tid] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, H3_SHFL_DOWN(m, o));
            if (tid == 0) {
                float sc = fmaxf(m / 127.0f, 1e-30f);
                s_red[0] = sc;
                scale_out[r] = sc;
            }
        }
        __syncthreads();
        float inv_sc = 1.0f / s_red[0];
        int8_t q[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = (int8_t)((int)fminf(fmaxf(rintf(xv[k] * inv_sc), -127.0f), 127.0f));
        }
        reinterpret_cast<uint2*>(yr)[tid] = *reinterpret_cast<const uint2*>(q);
        return;
    }

    // General fallback for arbitrary cols
    float sq = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = __half2float(xr[c]);
        sq += v * v;
    }
    sq = block_reduce_sum(sq, s_red);
    __shared__ float s_inv;
    if (tid == 0) s_inv = rsqrtf(sq / (float)cols + eps);
    __syncthreads();
    float inv = s_inv;

    float amax = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = __half2float(xr[c]) * inv;
        if (weight) v *= __half2float(weight[c]);
        amax = fmaxf(amax, fabsf(v));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, H3_SHFL_DOWN(amax, o));
    if (lane == 0) s_red[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (tid < 8) ? s_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, H3_SHFL_DOWN(m, o));
        if (tid == 0) {
            float sc = fmaxf(m / 127.0f, 1e-30f);
            s_red[0] = sc;
            scale_out[r] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_red[0];
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = __half2float(xr[c]) * inv;
        if (weight) v *= __half2float(weight[c]);
        yr[c] = (int8_t)((int)fminf(fmaxf(rintf(v * inv_sc), -127.0f), 127.0f));
    }
}

__global__ void swiglu_quant_i8_f16_kernel(
    const __half* __restrict__ in_f16,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ scale_out,
    int rows, int inner)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int wid = tid >> 5;
    const __half* g_row = in_f16 + (size_t)r * (2 * inner);
    const __half* u_row = g_row + inner;
    int8_t* yr = dst_i8 + (size_t)r * inner;
    __shared__ float s_red[8];

    // Fast single-read register path for Video VAE inner == 8192 (32 elems = 4 uint4 per thread!)
    if (inner == 8192) {
        const uint4* g4 = reinterpret_cast<const uint4*>(g_row);
        const uint4* u4 = reinterpret_cast<const uint4*>(u_row);
        uint2* out2 = reinterpret_cast<uint2*>(yr);
        float yv[32];
        float amax = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int idx = pass * 256 + tid;
            uint4 gv_raw = g4[idx];
            uint4 uv_raw = u4[idx];
            const __half2* gh2 = reinterpret_cast<const __half2*>(&gv_raw);
            const __half2* uh2 = reinterpret_cast<const __half2*>(&uv_raw);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 gf = __half22float2(gh2[k]);
                float2 uf = __half22float2(uh2[k]);
                float y0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
                float y1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
                yv[pass * 8 + k * 2 + 0] = y0;
                yv[pass * 8 + k * 2 + 1] = y1;
                amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, H3_SHFL_DOWN(amax, o));
        if (lane == 0) s_red[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float m = (tid < 8) ? s_red[tid] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, H3_SHFL_DOWN(m, o));
            if (tid == 0) {
                float sc = fmaxf(m / 127.0f, 1e-30f);
                s_red[0] = sc;
                scale_out[r] = sc;
            }
        }
        __syncthreads();
        float inv_sc = 1.0f / s_red[0];
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int idx = pass * 256 + tid;
            int8_t q[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                q[k] = (int8_t)((int)fminf(fmaxf(rintf(yv[pass * 8 + k] * inv_sc), -127.0f), 127.0f));
            }
            out2[idx] = *reinterpret_cast<const uint2*>(q);
        }
        return;
    }

    float amax = 0.0f;
    for (int c = tid; c < inner; c += blockDim.x) {
        float g = __half2float(g_row[c]);
        float u = __half2float(u_row[c]);
        float y = (g / (1.0f + expf(-g))) * u;
        amax = fmaxf(amax, fabsf(y));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, H3_SHFL_DOWN(amax, o));
    if (lane == 0) s_red[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (tid < 8) ? s_red[tid] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, H3_SHFL_DOWN(m, o));
        if (tid == 0) {
            float sc = fmaxf(m / 127.0f, 1e-30f);
            s_red[0] = sc;
            scale_out[r] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_red[0];
    for (int c = tid; c < inner; c += blockDim.x) {
        float g = __half2float(g_row[c]);
        float u = __half2float(u_row[c]);
        float y = (g / (1.0f + expf(-g))) * u;
        yr[c] = (int8_t)((int)fminf(fmaxf(rintf(y * inv_sc), -127.0f), 127.0f));
    }
}

__global__ void prepare_f16_bias_scale_f32_kernel(
    const __half* __restrict__ bias_f16,   // optional [N]
    const __half* __restrict__ res_scale,  // optional [N]
    const float* __restrict__ w_scale_in,  // optional [N]
    float* __restrict__ bias_f32_out,      // [N]
    float* __restrict__ w_scale_out,       // optional [N]
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = res_scale ? __half2float(res_scale[i]) : 1.0f;
    float b = bias_f16 ? __half2float(bias_f16[i]) : 0.0f;
    bias_f32_out[i] = b * s;
    if (w_scale_out && w_scale_in) {
        w_scale_out[i] = w_scale_in[i] * s;
    }
}

int h3_rms_norm_quant_i8_f16(
    H3Context* ctx,
    const void* x_f16,
    const void* weight_f16,
    void* dst_i8,
    float* scale_f32,
    int rows, int cols, float eps)
{
    rms_norm_quant_i8_f16_kernel<<<rows, 256, 0, ctx->compute_stream>>>(
        (const __half*)x_f16, (const __half*)weight_f16,
        (int8_t*)dst_i8, scale_f32, rows, cols, eps);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_swiglu_quant_i8_f16(
    H3Context* ctx,
    const void* in_f16,
    void* dst_i8,
    float* scale_f32,
    int rows, int inner)
{
    swiglu_quant_i8_f16_kernel<<<rows, 256, 0, ctx->compute_stream>>>(
        (const __half*)in_f16, (int8_t*)dst_i8, scale_f32, rows, inner);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_prepare_f16_bias_scale_f32(
    H3Context* ctx,
    const void* bias_f16,
    const void* res_scale_f16,
    const float* w_scale_in,
    float* bias_f32_out,
    float* w_scale_out,
    int n)
{
    int blocks = (n + 255) / 256;
    prepare_f16_bias_scale_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const __half*)bias_f16, (const __half*)res_scale_f16,
        w_scale_in, bias_f32_out, w_scale_out, n);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_add_bias_f16(
    H3Context* ctx,
    void* y_f16,
    const void* bias_f16,
    int M, int N)
{
    if (!bias_f16) return 0;
    size_t total = (size_t)M * N;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    add_bias_kernel<__half><<<blocks, threads, 0, ctx->compute_stream>>>(
        (__half*)y_f16, (const __half*)bias_f16, M, N);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_rgb_to_bt709_dual(
    H3Context* ctx,
    const float* rgb_chw,
    uint16_t* yuv444_10,
    uint8_t* yuv420_8,
    int H, int W)
{
    dim3 block(16, 16);
    dim3 grid(((W / 2) + 15) / 16, ((H / 2) + 15) / 16);
    rgb_to_bt709_dual_kernel<<<grid, block, 0, ctx->compute_stream>>>(
        rgb_chw, yuv444_10, yuv420_8, H, W);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

} // extern "C"
