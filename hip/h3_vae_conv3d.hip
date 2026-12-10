#include "h3_common.cuh"

// ============================================================================
// RDNA4 (gfx1200 / gfx1201) Compact Native Wave32 WMMA FP16 Implicit-GEMM Conv3D
//
// Zero external dependencies (no MIOpen kernel DB required!).
// Computes NDHWC 3x3x3 FP16 cross-correlation with FP32 accumulation and fused
// bias + optional residual:
//   out[n, od, oh, ow, co] = fp16( sum_{kd,kh,kw,ci} x_pad[...] * w[co,kd,kh,kw,ci]
//                                  [+ bias[co]] [+ residual[...]] )
//
// Preconditions (guaranteed by src/vae_video.rs):
//   - x_pad is already padded (pad = 0 here)
//   - Cin and Cout are multiples of 8 (conv_in pads Cin=3 -> 8; all other layers >= 48)
// ============================================================================

namespace {

using c3_v8f32 = float    __attribute__((ext_vector_type(8)));
#if H3_RDNA3_DEVICE
using c3_v16f16 = _Float16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ c3_v8f32 c3_wmma_f32_f16(c3_v16f16 a, c3_v16f16 b, c3_v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ void c3_rdna3_deinterleave_f16(uint4 raw, int klane, __half out_v[8]) {
    uint32_t ev0 = __builtin_amdgcn_perm(raw.y, raw.x, 0x05040100u);
    uint32_t ev1 = __builtin_amdgcn_perm(raw.w, raw.z, 0x05040100u);
    uint32_t od0 = __builtin_amdgcn_perm(raw.y, raw.x, 0x07060302u);
    uint32_t od1 = __builtin_amdgcn_perm(raw.w, raw.z, 0x07060302u);
    uint32_t s0 = (klane == 0) ? od0 : ev0;
    uint32_t s1 = (klane == 0) ? od1 : ev1;
    uint32_t r0 = H3_SHFL_XOR(s0, 16);
    uint32_t r1 = H3_SHFL_XOR(s1, 16);
    uint4 deint;
    deint.x = (klane == 0) ? ev0 : r0;
    deint.y = (klane == 0) ? ev1 : r1;
    deint.z = (klane == 0) ? r0  : od0;
    deint.w = (klane == 0) ? r1  : od1;
    *reinterpret_cast<uint4*>(out_v) = deint;
}

__device__ __forceinline__ uint4 c3_rdna3_interleave_f16(const __half in_v[8], int klane) {
    uint4 ov = *reinterpret_cast<const uint4*>(in_v);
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
    return st;
}
#else
using c3_v8f16 = _Float16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ c3_v8f32 c3_wmma_f32_f16(c3_v8f16 a, c3_v8f16 b, c3_v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#endif

// Fast path when Cin % 16 == 0 (25 of 26 Video VAE Encoder layers: Cin in {128,256,512,1024})
// CTA tile: BM=128 output voxels, BN=64 or 128 output channels, BK=16.
// 8 waves (256 threads): 4x2 wave grid -> wm in 0..3 (32 voxels/wave), wn in 0..1 (BN/2 cols/wave).
template <int BN>
__global__ void __launch_bounds__(256) rdna4_conv3d_ndhwc_f16_cin16_kernel(
    const __half* __restrict__ x_pad,        // [N, Din, Hin, Win, Cin]
    const __half* __restrict__ weight_ktrsc, // [Cout, 27 * Cin]
    const __half* __restrict__ bias,         // optional [Cout]
    const __half* __restrict__ residual,     // optional [M, Cout]
    __half* __restrict__ out,                // [M, Cout]
    int N, int Din, int Hin, int Win, int Cin,
    int Cout, int st, int sh, int sw,
    int Dout, int Hout, int Wout)
{
    constexpr int BM = 128;
    constexpr int BK = 16;
    constexpr int STRIDE = BK + 8; // 24 halves = 48B = 12 dwords -> 0 bank conflicts!
    constexpr int WN_TILES = (BN / 2) / 16; // 2 for BN=64, 4 for BN=128
    constexpr int B_U4_PER_T = (BN * BK / 8) / 256; // 0 (128/256) for BN=64, 1 for BN=128

    int64_t M = (int64_t)N * Dout * Hout * Wout;
    int num_tiles_m = (int)((M + BM - 1) / BM);
    int num_tiles_n = (Cout + BN - 1) / BN;

    // 8-way swizzle for L2/L3 weight reuse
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

    int64_t m_base = (int64_t)tile_m * BM;
    int n_base = tile_n * BN;

    int tid    = threadIdx.x; // 0..255
    int wid    = tid >> 5;    // 0..7
    int wm     = wid >> 1;    // 0..3
    int wn     = wid & 1;     // 0..1
    int lane   = tid & 31;    // 0..31
    int lane16 = lane & 15;   // 0..15
    int klane  = lane >> 4;   // 0..1

    // Double-buffered LDS: 18.4 KB (BN=64) or 24.5 KB (BN=128) -> 2-3 WGs/CU!
    __shared__ alignas(16) __half sA[2][BM][STRIDE];
    __shared__ alignas(16) __half sB[2][BN][STRIDE];

    c3_v8f32 acc[2][WN_TILES];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            acc[mi][ni] = (c3_v8f32){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    // Precompute input voxel base address ONCE outside the K loop!
    // A load: 128 rows x 16 halves = 256 uint4s -> 1 uint4/thread!
    int load_am = tid >> 1;          // 0..127
    int load_ac = (tid & 1) << 3;    // 0 or 8
    int64_t m_load = m_base + load_am;
    bool a_ok = (m_load < M);
    int64_t m_safe = a_ok ? m_load : 0;

    int ow_l = (int)(m_safe % Wout);
    int64_t tmp_l = m_safe / Wout;
    int oh_l = (int)(tmp_l % Hout);
    tmp_l /= Hout;
    int od_l = (int)(tmp_l % Dout);
    int n_l  = (int)(tmp_l / Dout);

    size_t x_base_off = ((((size_t)n_l * Din + (size_t)od_l * st) * Hin + (size_t)oh_l * sh) * Win + (size_t)ow_l * sw) * Cin + load_ac;
    const __half* x_base_ptr = x_pad + x_base_off;

    // B load: BN rows x 16 halves = (BN*2) uint4s -> 128 (BN=64) or 256 (BN=128) uint4s
    int load_bn = tid >> 1;          // 0..127 (for BN=64 only tid<128 active)
    int load_bc = (tid & 1) << 3;    // 0 or 8
    bool b_active = (BN == 128) ? ((n_base + load_bn) < Cout) : (tid < 128 && (n_base + load_bn) < Cout);
    int co_safe = b_active ? (n_base + load_bn) : 0;
    const __half* w_base_ptr = weight_ktrsc + (size_t)co_safe * (27 * Cin) + load_bc;

    int cin_steps = Cin >> 4;
    int total_k_steps = 27 * cin_steps;
    size_t stride_w = (size_t)Cin;
    size_t stride_h = (size_t)Win * Cin;
    size_t stride_d = (size_t)Hin * Win * Cin;

    auto compute_k_offsets = [&](int kt, size_t& x_off, size_t& w_off) {
        int trs = kt / cin_steps;
        int ci0 = (kt - trs * cin_steps) << 4;
        int kd = trs / 9;
        int rem = trs - kd * 9;
        int kh = rem / 3;
        int kw = rem - kh * 3;
        x_off = (size_t)kd * stride_d + (size_t)kh * stride_h + (size_t)kw * stride_w + (size_t)ci0;
        w_off = (size_t)trs * Cin + (size_t)ci0;
    };

    // Prologue: load kt=0 into stage 0
    {
        size_t xo0, wo0;
        compute_k_offsets(0, xo0, wo0);
        *reinterpret_cast<uint4*>(&sA[0][load_am][load_ac]) = a_ok
            ? *reinterpret_cast<const uint4*>(x_base_ptr + xo0)
            : make_uint4(0, 0, 0, 0);
        if (BN == 128 || tid < 128) {
            *reinterpret_cast<uint4*>(&sB[0][load_bn][load_bc]) = b_active
                ? *reinterpret_cast<const uint4*>(w_base_ptr + wo0)
                : make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    int wave_m0 = wm * 32 + lane16;
    int wave_n0 = wn * (BN / 2) + lane16;
    int k_half  = klane * 8;
    int cur = 0;

    for (int kt = 0; kt < total_k_steps; ++kt) {
        int nxt = cur ^ 1;
        uint4 a_reg = make_uint4(0, 0, 0, 0);
        uint4 b_reg = make_uint4(0, 0, 0, 0);
        bool has_next = (kt + 1) < total_k_steps;
        if (has_next) {
            size_t xon, won;
            compute_k_offsets(kt + 1, xon, won);
            if (a_ok) a_reg = *reinterpret_cast<const uint4*>(x_base_ptr + xon);
            if (b_active) b_reg = *reinterpret_cast<const uint4*>(w_base_ptr + won);
        }

        // Compute 2 x WN_TILES WMMA tiles (overlaps with next global fetch!)
#if H3_RDNA3_DEVICE
        c3_v16f16 af0 = *reinterpret_cast<const c3_v16f16*>(&sA[cur][wave_m0 +  0][0]);
        c3_v16f16 af1 = *reinterpret_cast<const c3_v16f16*>(&sA[cur][wave_m0 + 16][0]);
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            c3_v16f16 bf = *reinterpret_cast<const c3_v16f16*>(&sB[cur][wave_n0 + ni * 16][0]);
            acc[0][ni] = c3_wmma_f32_f16(bf, af0, acc[0][ni]);
            acc[1][ni] = c3_wmma_f32_f16(bf, af1, acc[1][ni]);
        }
#else
        c3_v8f16 af0 = *reinterpret_cast<const c3_v8f16*>(&sA[cur][wave_m0 +  0][k_half]);
        c3_v8f16 af1 = *reinterpret_cast<const c3_v8f16*>(&sA[cur][wave_m0 + 16][k_half]);
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            c3_v8f16 bf = *reinterpret_cast<const c3_v8f16*>(&sB[cur][wave_n0 + ni * 16][k_half]);
            acc[0][ni] = c3_wmma_f32_f16(bf, af0, acc[0][ni]);
            acc[1][ni] = c3_wmma_f32_f16(bf, af1, acc[1][ni]);
        }
#endif

        if (has_next) {
            *reinterpret_cast<uint4*>(&sA[nxt][load_am][load_ac]) = a_reg;
            if (BN == 128 || tid < 128) {
                *reinterpret_cast<uint4*>(&sB[nxt][load_bn][load_bc]) = b_reg;
            }
            __syncthreads();
            cur = nxt;
        }
    }

    // Fused Epilogue: + bias + residual -> 128-bit coalesced NDHWC FP16 store!
#if H3_RDNA3_DEVICE
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int64_t m_idx = m_base + wm * 32 + mi * 16 + lane16;
        if (m_idx >= M) continue;
        __half* out_row = out + (size_t)m_idx * Cout;
        const __half* res_row = residual ? (residual + (size_t)m_idx * Cout) : nullptr;

        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            int co_tile = n_base + wn * (BN / 2) + ni * 16;
            if (co_tile + 16 <= Cout) {
                alignas(16) __half out_v[8];
                alignas(16) __half r_v[8];
                if (res_row) {
                    uint4 raw_r = *reinterpret_cast<const uint4*>(res_row + co_tile + klane * 8);
                    c3_rdna3_deinterleave_f16(raw_r, klane, r_v);
                }
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int co = co_tile + r * 2 + klane;
                    float v = acc[mi][ni][r];
                    if (bias) v += __half2float(bias[co]);
                    if (res_row) v += __half2float(r_v[r]);
                    out_v[r] = __float2half_rn(v);
                }
                *reinterpret_cast<uint4*>(out_row + co_tile + klane * 8) = c3_rdna3_interleave_f16(out_v, klane);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int co = co_tile + r * 2 + klane;
                    if (co < Cout) {
                        float v = acc[mi][ni][r];
                        if (bias) v += __half2float(bias[co]);
                        if (res_row) v += __half2float(res_row[co]);
                        out_row[co] = __float2half_rn(v);
                    }
                }
            }
        }
    }
#else
    int n_half = klane * 8;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int64_t m_idx = m_base + wm * 32 + mi * 16 + lane16;
        if (m_idx >= M) continue;
        __half* out_row = out + (size_t)m_idx * Cout;
        const __half* res_row = residual ? (residual + (size_t)m_idx * Cout) : nullptr;

        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            int co0 = n_base + wn * (BN / 2) + ni * 16 + n_half;
            if (co0 + 8 <= Cout) {
                __half out_v[8];
                __half b_v[8];
                __half r_v[8];
                if (bias) *reinterpret_cast<uint4*>(b_v) = *reinterpret_cast<const uint4*>(bias + co0);
                if (res_row) *reinterpret_cast<uint4*>(r_v) = *reinterpret_cast<const uint4*>(res_row + co0);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float v = acc[mi][ni][r];
                    if (bias) v += __half2float(b_v[r]);
                    if (res_row) v += __half2float(r_v[r]);
                    out_v[r] = __float2half_rn(v);
                }
                *reinterpret_cast<uint4*>(out_row + co0) = *reinterpret_cast<const uint4*>(out_v);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int co = co0 + r;
                    if (co < Cout) {
                        float v = acc[mi][ni][r];
                        if (bias) v += __half2float(bias[co]);
                        if (res_row) v += __half2float(res_row[co]);
                        out_row[co] = __float2half_rn(v);
                    }
                }
            }
        }
    }
#endif
}

// Fast path when Cin == 8 (conv_in: RGB padded to 8 channels, K = 27 * 8 = 216 -> 14 WMMA steps!)
__global__ void __launch_bounds__(256) rdna4_conv3d_ndhwc_f16_cin8_kernel(
    const __half* __restrict__ x_pad,        // [N, Din, Hin, Win, 8]
    const __half* __restrict__ weight_ktrsc, // [Cout, 27 * 8]
    const __half* __restrict__ bias,
    const __half* __restrict__ residual,
    __half* __restrict__ out,
    int N, int Din, int Hin, int Win,
    int Cout, int st, int sh, int sw,
    int Dout, int Hout, int Wout)
{
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 16;
    constexpr int STRIDE = BK + 8;
    constexpr int Cin = 8;

    int64_t M = (int64_t)N * Dout * Hout * Wout;
    int num_tiles_m = (int)((M + BM - 1) / BM);
    int num_tiles_n = (Cout + BN - 1) / BN;
    int tile_m = blockIdx.x % num_tiles_m;
    int tile_n = blockIdx.x / num_tiles_m;
    if (tile_m >= num_tiles_m || tile_n >= num_tiles_n) return;

    int64_t m_base = (int64_t)tile_m * BM;
    int n_base = tile_n * BN;

    int tid    = threadIdx.x;
    int wid    = tid >> 5;
    int wm     = wid >> 1;
    int wn     = wid & 1;
    int lane   = tid & 31;
    int lane16 = lane & 15;
    int klane  = lane >> 4;

    __shared__ alignas(16) __half sA[BM][STRIDE];
    __shared__ alignas(16) __half sB[BN][STRIDE];

    c3_v8f32 acc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = (c3_v8f32){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    int load_am = tid >> 1;
    int load_half = tid & 1; // 0 -> even trs, 1 -> odd trs
    int64_t m_load = m_base + load_am;
    bool a_ok = (m_load < M);
    int64_t m_safe = a_ok ? m_load : 0;

    int ow_l = (int)(m_safe % Wout);
    int64_t tmp_l = m_safe / Wout;
    int oh_l = (int)(tmp_l % Hout);
    tmp_l /= Hout;
    int od_l = (int)(tmp_l % Dout);
    int n_l  = (int)(tmp_l / Dout);

    size_t x_base_off = ((((size_t)n_l * Din + (size_t)od_l * st) * Hin + (size_t)oh_l * sh) * Win + (size_t)ow_l * sw) * Cin;
    const __half* x_base_ptr = x_pad + x_base_off;

    int load_bn = tid >> 1;
    bool b_ok = (n_base + load_bn) < Cout;
    const __half* w_base_ptr = weight_ktrsc + (size_t)(b_ok ? (n_base + load_bn) : 0) * (27 * Cin);

    size_t stride_w = Cin;
    size_t stride_h = (size_t)Win * Cin;
    size_t stride_d = (size_t)Hin * Win * Cin;

    int wave_m0 = wm * 32 + lane16;
    int wave_n0 = wn * 64 + lane16;
    int k_half  = klane * 8;

    // 14 steps cover trs = 0..26 (last half trs=27 is zero-padded!)
    for (int step = 0; step < 14; ++step) {
        int trs = step * 2 + load_half;
        if (trs < 27) {
            int kd = trs / 9;
            int rem = trs - kd * 9;
            int kh = rem / 3;
            int kw = rem - kh * 3;
            size_t x_off = (size_t)kd * stride_d + (size_t)kh * stride_h + (size_t)kw * stride_w;
            *reinterpret_cast<uint4*>(&sA[load_am][load_half * 8]) = a_ok
                ? *reinterpret_cast<const uint4*>(x_base_ptr + x_off)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sB[load_bn][load_half * 8]) = b_ok
                ? *reinterpret_cast<const uint4*>(w_base_ptr + (size_t)trs * Cin)
                : make_uint4(0, 0, 0, 0);
        } else {
            *reinterpret_cast<uint4*>(&sA[load_am][load_half * 8]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sB[load_bn][load_half * 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

#if H3_RDNA3_DEVICE
        c3_v16f16 af0 = *reinterpret_cast<const c3_v16f16*>(&sA[wave_m0 +  0][0]);
        c3_v16f16 af1 = *reinterpret_cast<const c3_v16f16*>(&sA[wave_m0 + 16][0]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            c3_v16f16 bf = *reinterpret_cast<const c3_v16f16*>(&sB[wave_n0 + ni * 16][0]);
            acc[0][ni] = c3_wmma_f32_f16(bf, af0, acc[0][ni]);
            acc[1][ni] = c3_wmma_f32_f16(bf, af1, acc[1][ni]);
        }
#else
        c3_v8f16 af0 = *reinterpret_cast<const c3_v8f16*>(&sA[wave_m0 +  0][k_half]);
        c3_v8f16 af1 = *reinterpret_cast<const c3_v8f16*>(&sA[wave_m0 + 16][k_half]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            c3_v8f16 bf = *reinterpret_cast<const c3_v8f16*>(&sB[wave_n0 + ni * 16][k_half]);
            acc[0][ni] = c3_wmma_f32_f16(bf, af0, acc[0][ni]);
            acc[1][ni] = c3_wmma_f32_f16(bf, af1, acc[1][ni]);
        }
#endif
        __syncthreads();
    }

#if H3_RDNA3_DEVICE
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int64_t m_idx = m_base + wm * 32 + mi * 16 + lane16;
        if (m_idx >= M) continue;
        __half* out_row = out + (size_t)m_idx * Cout;
        const __half* res_row = residual ? (residual + (size_t)m_idx * Cout) : nullptr;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int co_tile = n_base + wn * 64 + ni * 16;
            if (co_tile + 16 <= Cout) {
                alignas(16) __half out_v[8], r_v[8];
                if (res_row) {
                    uint4 raw_r = *reinterpret_cast<const uint4*>(res_row + co_tile + klane * 8);
                    c3_rdna3_deinterleave_f16(raw_r, klane, r_v);
                }
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int co = co_tile + r * 2 + klane;
                    float v = acc[mi][ni][r];
                    if (bias) v += __half2float(bias[co]);
                    if (res_row) v += __half2float(r_v[r]);
                    out_v[r] = __float2half_rn(v);
                }
                *reinterpret_cast<uint4*>(out_row + co_tile + klane * 8) = c3_rdna3_interleave_f16(out_v, klane);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int co = co_tile + r * 2 + klane;
                    if (co < Cout) {
                        float v = acc[mi][ni][r];
                        if (bias) v += __half2float(bias[co]);
                        if (res_row) v += __half2float(res_row[co]);
                        out_row[co] = __float2half_rn(v);
                    }
                }
            }
        }
    }
#else
    int n_half = klane * 8;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int64_t m_idx = m_base + wm * 32 + mi * 16 + lane16;
        if (m_idx >= M) continue;
        __half* out_row = out + (size_t)m_idx * Cout;
        const __half* res_row = residual ? (residual + (size_t)m_idx * Cout) : nullptr;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int co0 = n_base + wn * 64 + ni * 16 + n_half;
            if (co0 + 8 <= Cout) {
                __half out_v[8], b_v[8], r_v[8];
                if (bias) *reinterpret_cast<uint4*>(b_v) = *reinterpret_cast<const uint4*>(bias + co0);
                if (res_row) *reinterpret_cast<uint4*>(r_v) = *reinterpret_cast<const uint4*>(res_row + co0);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float v = acc[mi][ni][r];
                    if (bias) v += __half2float(b_v[r]);
                    if (res_row) v += __half2float(r_v[r]);
                    out_v[r] = __float2half_rn(v);
                }
                *reinterpret_cast<uint4*>(out_row + co0) = *reinterpret_cast<const uint4*>(out_v);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int co = co0 + r;
                    if (co < Cout) {
                        float v = acc[mi][ni][r];
                        if (bias) v += __half2float(bias[co]);
                        if (res_row) v += __half2float(res_row[co]);
                        out_row[co] = __float2half_rn(v);
                    }
                }
            }
        }
    }
#endif
}

// Generic scalar fallback if Cin is neither 8 nor a multiple of 16
__global__ void vae_conv3d_ndhwc_f16_naive_kernel(
    const __half* __restrict__ x_pad,
    const __half* __restrict__ weight_ktrsc,
    const __half* __restrict__ bias,
    const __half* __restrict__ residual,
    __half* __restrict__ out,
    int N, int Din, int Hin, int Win, int Cin,
    int Cout, int st, int sh, int sw,
    int Dout, int Hout, int Wout)
{
    size_t total = (size_t)N * Dout * Hout * Wout * Cout;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int co = (int)(idx % Cout);
    size_t tmp = idx / Cout;
    int ow = (int)(tmp % Wout);
    tmp /= Wout;
    int oh = (int)(tmp % Hout);
    tmp /= Hout;
    int od = (int)(tmp % Dout);
    int n  = (int)(tmp / Dout);

    int id0 = od * st;
    int ih0 = oh * sh;
    int iw0 = ow * sw;

    const __half* w_co = weight_ktrsc + (size_t)co * 27 * Cin;
    float acc = 0.0f;
    for (int kd = 0; kd < 3; ++kd) {
        for (int kh = 0; kh < 3; ++kh) {
            for (int kw = 0; kw < 3; ++kw) {
                const __half* x_ptr = x_pad + ((((size_t)n * Din + (id0 + kd)) * Hin + (ih0 + kh)) * Win + (iw0 + kw)) * Cin;
                const __half* w_ptr = w_co + ((kd * 3 + kh) * 3 + kw) * Cin;
                for (int ci = 0; ci < Cin; ++ci) {
                    acc += __half2float(x_ptr[ci]) * __half2float(w_ptr[ci]);
                }
            }
        }
    }
    if (bias) acc += __half2float(bias[co]);
    if (residual) acc += __half2float(residual[idx]);
    out[idx] = __float2half_rn(acc);
}

} // namespace

extern "C" {

int h3_vae_conv3d_ndhwc_f16(
    H3Context* ctx,
    const void* x_pad,
    const void* weight_ktrsc,
    const void* bias,
    const void* residual,
    void* out,
    int N, int Din, int Hin, int Win, int Cin,
    int Cout, int st, int sh, int sw,
    int Dout, int Hout, int Wout)
{
    int64_t M = (int64_t)N * Dout * Hout * Wout;
    if (M <= 0 || Cout <= 0) return 0;

    if (Cin == 8) {
        int tiles_m = (int)((M + 127) >> 7);
        int tiles_n = (Cout + 127) >> 7;
        hipLaunchKernelGGL(
            rdna4_conv3d_ndhwc_f16_cin8_kernel,
            dim3(tiles_m * tiles_n), dim3(256), 0, ctx->compute_stream,
            (const __half*)x_pad, (const __half*)weight_ktrsc,
            (const __half*)bias, (const __half*)residual, (__half*)out,
            N, Din, Hin, Win, Cout, st, sh, sw, Dout, Hout, Wout);
        H3_HIP_CHECK(hipGetLastError());
        return 0;
    }

    if ((Cin & 15) == 0) {
        int tiles_m = (int)((M + 127) >> 7);
        if (Cout >= 128) {
            int tiles_n = (Cout + 127) >> 7;
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(rdna4_conv3d_ndhwc_f16_cin16_kernel<128>),
                dim3(tiles_m * tiles_n), dim3(256), 0, ctx->compute_stream,
                (const __half*)x_pad, (const __half*)weight_ktrsc,
                (const __half*)bias, (const __half*)residual, (__half*)out,
                N, Din, Hin, Win, Cin, Cout, st, sh, sw, Dout, Hout, Wout);
        } else {
            int tiles_n = (Cout + 63) >> 6;
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(rdna4_conv3d_ndhwc_f16_cin16_kernel<64>),
                dim3(tiles_m * tiles_n), dim3(256), 0, ctx->compute_stream,
                (const __half*)x_pad, (const __half*)weight_ktrsc,
                (const __half*)bias, (const __half*)residual, (__half*)out,
                N, Din, Hin, Win, Cin, Cout, st, sh, sw, Dout, Hout, Wout);
        }
        H3_HIP_CHECK(hipGetLastError());
        return 0;
    }

    size_t total = (size_t)M * Cout;
    int blocks = (int)((total + 255) / 256);
    hipLaunchKernelGGL(
        vae_conv3d_ndhwc_f16_naive_kernel,
        dim3(blocks), dim3(256), 0, ctx->compute_stream,
        (const __half*)x_pad, (const __half*)weight_ktrsc,
        (const __half*)bias, (const __half*)residual, (__half*)out,
        N, Din, Hin, Win, Cin, Cout, st, sh, sw, Dout, Hout, Wout);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

} // extern "C"
