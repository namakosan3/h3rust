#include "h3_common.cuh"

// ============================================================================
// Video VAE Helpers (FP16 / FP32)
// ============================================================================

// Latent denorm + transpose [24, T, H, W] (f32) -> [T*H*W, 24] (f16)
__global__ void vae_latent_denorm_to_tokens_kernel(
    const float* __restrict__ z,      // [24, T, H, W]
    const __half* __restrict__ mean,  // [24]
    const __half* __restrict__ std_v, // [24]
    __half* __restrict__ out,         // [T*H*W, 24]
    int C, int THW)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * THW;
    if (idx < total) {
        int tok = idx / C;
        int c = idx % C;
        float v = z[(size_t)c * THW + tok] * __half2float(std_v[c]) + __half2float(mean[c]);
        out[idx] = __float2half_rn(v);
    }
}

// Compute 3D ViT decoder RoPE cos/sin table: [S, rot_half=24, 2] float32
// S = T*H*W + num_suffix (5). Suffix tokens get (cos=1, sin=0).
__global__ void vae_vit3d_rope_table_kernel(
    float* __restrict__ cos_sin, // [S, 24, 2]
    int T, int H, int W, int num_suffix, float rope_theta)
{
    int tok = blockIdx.x * blockDim.x + threadIdx.x;
    int num_patches = T * H * W;
    int S = num_patches + num_suffix;
    if (tok >= S) return;

    float coords[3] = {0.0f, 0.0f, 0.0f};
    if (tok < num_patches) {
        int hw = H * W;
        int t = tok / hw;
        int rem = tok % hw;
        int h = rem / W;
        int w = rem % W;
        coords[0] = 2.0f * ((t + 0.5f) / (float)T) - 1.0f;
        coords[1] = 2.0f * ((h + 0.5f) / (float)H) - 1.0f;
        coords[2] = 2.0f * ((w + 0.5f) / (float)W) - 1.0f;
    }

    const float TWO_PI = 6.28318530717958647692f;
    float* dst = cos_sin + (size_t)tok * 24 * 2;
    #pragma unroll
    for (int ax = 0; ax < 3; ++ax) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float inv_freq = 1.0f / powf(rope_theta, (float)(k) / 8.0f);
            float ang = TWO_PI * coords[ax] * inv_freq;
            int p = ax * 8 + k;
            dst[p * 2 + 0] = cosf(ang);
            dst[p * 2 + 1] = sinf(ang);
        }
    }
}

// Unpatchify ViT3D decoder output:
// in:  [T*H*W, 3 * 4 * 16 * 16] (f16)  where 3072 = (c=3, pt=4, ph=16, pw=16)
// out: [3, T*4, H*16, W*16] (f32) raw (before ImageNet denorm, so tile blending matches ComfyUI!)
__global__ void vae_vit3d_unpatchify_kernel(
    const __half* __restrict__ in,
    float* __restrict__ out,
    int T, int H, int W)
{
    int out_T = T * 4;
    int out_H = H * 16;
    int out_W = W * 16;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)3 * out_T * out_H * out_W;
    if (idx >= total) return;

    int ow = (int)(idx % out_W);
    size_t tmp = idx / out_W;
    int oh = (int)(tmp % out_H);
    tmp /= out_H;
    int ot = (int)(tmp % out_T);
    int c  = (int)(tmp / out_T);

    int t = ot >> 2, pt = ot & 3;
    int h = oh >> 4, ph = oh & 15;
    int w = ow >> 4, pw = ow & 15;

    size_t tok = ((size_t)t * H + h) * W + w;
    int feat = ((c * 4 + pt) * 16 + ph) * 16 + pw;
    out[idx] = __half2float(in[tok * 3072 + feat]);
}

// Finalize pixels: raw [3, T, H, W] -> clamp(raw * IMAGENET_STD + IMAGENET_MEAN, 0, 1)
__global__ void vae_finalize_pixels_kernel(float* __restrict__ img, int T, int H, int W) {
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float std_v[3] = {0.229f, 0.224f, 0.225f};
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t plane = (size_t)T * H * W;
    size_t total = 3 * plane;
    if (idx >= total) return;
    int c = (int)(idx / plane);
    float v = img[idx] * std_v[c] + mean[c];
    img[idx] = fminf(fmaxf(v, 0.0f), 1.0f);
}

// ============================================================================
// Video VAE 3D Causal CNN Encoder Kernels (FP16 compute, FP32 accum)
// Layout: [C, T, H, W] contiguous FP16
// ============================================================================

// TemporalIsolatedGroupNorm(32) + SiLU: per (t, group), normalize over (C/32, H, W)
__global__ void group_norm_3d_silu_f16_kernel(
    const __half* __restrict__ x,      // [C, T, H, W]
    const __half* __restrict__ weight, // [C]
    const __half* __restrict__ bias,   // [C]
    __half* __restrict__ out,          // [C, T, H, W]
    int C, int T, int H, int W, int num_groups, float eps, int apply_silu)
{
    int tg = blockIdx.x; // t * num_groups + g
    int g = tg % num_groups;
    int t = tg / num_groups;
    if (t >= T) return;

    int c_per_g = C / num_groups;
    int c_start = g * c_per_g;
    int HW = H * W;
    int n_elems = c_per_g * HW;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    auto warp_sum = [](float v) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += H3_SHFL_DOWN(v, o);
        return v;
    };

    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int i = threadIdx.x; i < n_elems; i += blockDim.x) {
        int lc = i / HW;
        int hw = i % HW;
        int c = c_start + lc;
        float v = __half2float(x[((size_t)c * T + t) * HW + hw]);
        sum += v;
        sum2 += v * v;
    }

    sum = warp_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    float s_tot = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) s_tot = warp_sum(s_tot);
    __shared__ float s_mean, s_inv;
    if (threadIdx.x == 0) s_mean = s_tot / (float)n_elems;
    __syncthreads();

    sum2 = warp_sum(sum2);
    if (lane == 0) smem[wid] = sum2;
    __syncthreads();
    float s2_tot = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) s2_tot = warp_sum(s2_tot);
    if (threadIdx.x == 0) {
        float var = fmaxf(0.0f, s2_tot / (float)n_elems - s_mean * s_mean);
        s_inv = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean;
    float inv = s_inv;
    for (int i = threadIdx.x; i < n_elems; i += blockDim.x) {
        int lc = i / HW;
        int hw = i % HW;
        int c = c_start + lc;
        size_t pos = ((size_t)c * T + t) * HW + hw;
        float v = (__half2float(x[pos]) - mean) * inv;
        v = v * __half2float(weight[c]) + __half2float(bias[c]);
        if (apply_silu) v = v / (1.0f + expf(-v));
        out[pos] = __float2half_rn(v);
    }
}

__device__ __forceinline__ int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

// im2col for CausalConv3d (k=3x3x3, causal front-zero temporal pad, reflect spatial pad)
// Produces col[T_out * H_out * W_out, Cin * 27] (row-major FP16)
__global__ void im2col_causal_conv3d_f16_kernel(
    const __half* __restrict__ x, // [Cin, Tin, Hin, Win]
    __half* __restrict__ col,     // [Tout*Hout*Wout, Cin*27]
    int Cin, int Tin, int Hin, int Win,
    int Tout, int Hout, int Wout,
    int st, int sh, int sw,
    int pad_front, int pad_top, int pad_left)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t K = (size_t)Cin * 27;
    size_t M = (size_t)Tout * Hout * Wout;
    size_t total = M * K;
    if (idx >= total) return;

    size_t m = idx / K;
    int k = (int)(idx % K);

    int ow = (int)(m % Wout);
    size_t tmp = m / Wout;
    int oh = (int)(tmp % Hout);
    int ot = (int)(tmp / Hout);

    int kw = k % 3;
    int kt_kh = k / 3;
    int kh = kt_kh % 3;
    int c_kt = kt_kh / 3;
    int kt = c_kt % 3;
    int c = c_kt / 3;

    int it = ot * st + kt - pad_front;
    if (it < 0 || it >= Tin) {
        col[idx] = __float2half_rn(0.0f);
        return;
    }
    int ih = reflect_idx(oh * sh + kh - pad_top, Hin);
    int iw = reflect_idx(ow * sw + kw - pad_left, Win);
    col[idx] = x[(((size_t)c * Tin + it) * Hin + ih) * Win + iw];
}

// Transpose [M, Cout] + bias (+ optional residual [Cout, M]) -> [Cout, M]
__global__ void conv_out_transpose_f16_kernel(
    const __half* __restrict__ y_mc,     // [M, Cout]
    const __half* __restrict__ bias,     // [Cout]
    const __half* __restrict__ residual, // optional [Cout, M]
    __half* __restrict__ out_cm,         // [Cout, M]
    int M, int Cout)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * Cout;
    if (idx >= total) return;
    int c = (int)(idx / M);
    int m = (int)(idx % M);
    float v = __half2float(y_mc[(size_t)m * Cout + c]);
    if (bias) v += __half2float(bias[c]);
    if (residual) v += __half2float(residual[idx]);
    out_cm[idx] = __float2half_rn(v);
}

// Transpose [Cin, M] -> [M, Cin] for 1x1x1 conv
__global__ void transpose_cm_to_mc_f16_kernel(
    const __half* __restrict__ in_cm,
    __half* __restrict__ out_mc,
    int C, int M)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C * M;
    if (idx >= total) return;
    int m = (int)(idx / C);
    int c = (int)(idx % C);
    out_mc[idx] = in_cm[(size_t)c * M + m];
}

// ============================================================================
// Audio VAE (BigVGAN Decoder & DAC Encoder, FP32)
// Layout: [B, C, L] contiguous FP32
// ============================================================================

__global__ void snake_beta_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ log_alpha, // [C]
    const float* __restrict__ log_beta,  // [C]
    int B, int C, int L)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * C * L;
    if (idx >= total) return;
    int c = (int)((idx / L) % C);
    float a = expf(log_alpha[c]);
    float b = expf(log_beta[c]);
    float v = x[idx];
    float s = sinf(a * v);
    x[idx] = v + (s * s) / (b + 1e-9f);
}

__global__ void snake1d_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ alpha, // [C]
    int B, int C, int L)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * C * L;
    if (idx >= total) return;
    int c = (int)((idx / L) % C);
    float a = alpha[c];
    float v = x[idx];
    float s = sinf(a * v);
    x[idx] = v + (s * s) / (a + 1e-9f);
}

// UpSample1d (ratio=2, k=12): replicate pad(5,5) -> conv_transpose1d(stride=2) * 2 -> crop [15 : -15]
// Out length = L * 2!
// Let's derive exact mapping:
// Padded input xp has length Lp = L + 10, xp[i] = x[clamp(i - 5, 0, L-1)].
// conv_transpose1d output length = (Lp - 1)*2 + 12 = 2*L + 30.
// After crop [15 : 2*L + 15], output length = 2*L!
// For output index o in [0, 2*L): raw index r = o + 15.
// r = 2*i + k  (0 <= k < 12, 0 <= i < Lp) => i = (r - k) / 2 where (r - k) is even!
__global__ void upsample1d_kaiser_f32_kernel(
    const float* __restrict__ x,      // [B, C, L]
    const float* __restrict__ filter, // [12]
    float* __restrict__ out,          // [B, C, 2*L]
    int B, int C, int L)
{
    int Lout = L * 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * C * Lout;
    if (idx >= total) return;

    int o = (int)(idx % Lout);
    size_t bc = idx / Lout;
    const float* x_row = x + bc * L;

    int r = o + 15;
    int k_start = r & 1; // so (r - k) is even
    float acc = 0.0f;
    #pragma unroll
    for (int k = k_start; k < 12; k += 2) {
        int i = (r - k) >> 1;
        int src = min(max(i - 5, 0), L - 1);
        acc += x_row[src] * filter[k];
    }
    out[idx] = acc * 2.0f;
}

// DownSample1d (ratio=2, k=12): replicate pad(5,6) -> conv1d(stride=2)
// Input length = L (even, = 2*Lout). Output length = L / 2.
// For output index o in [0, L/2): padded start = 2*o, src = clamp(2*o + k - 5, 0, L-1).
__global__ void downsample1d_kaiser_f32_kernel(
    const float* __restrict__ x,      // [B, C, L]
    const float* __restrict__ filter, // [12]
    float* __restrict__ out,          // [B, C, L/2]
    int B, int C, int L)
{
    int Lout = L >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * C * Lout;
    if (idx >= total) return;

    int o = (int)(idx % Lout);
    size_t bc = idx / Lout;
    const float* x_row = x + bc * L;

    float acc = 0.0f;
    int base = o * 2 - 5;
    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        int src = min(max(base + k, 0), L - 1);
        acc += x_row[src] * filter[k];
    }
    out[idx] = acc;
}

// im2col for Conv1d: x[B, Cin, Lin] -> col[B * Lout, Cin * K]
__global__ void im2col_conv1d_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ col,
    int B, int Cin, int Lin, int Lout,
    int K, int stride, int padding, int dilation)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t cols = (size_t)Cin * K;
    size_t rows = (size_t)B * Lout;
    size_t total = rows * cols;
    if (idx >= total) return;

    size_t row = idx / cols;
    int col_i = (int)(idx % cols);
    int b = (int)(row / Lout);
    int o = (int)(row % Lout);
    int c = col_i / K;
    int k = col_i % K;

    int in_pos = o * stride + k * dilation - padding;
    if (in_pos >= 0 && in_pos < Lin) {
        col[idx] = x[((size_t)b * Cin + c) * Lin + in_pos];
    } else {
        col[idx] = 0.0f;
    }
}

// Transpose [B, Lout, Cout] + bias (+ optional add_to) -> [B, Cout, Lout]
__global__ void conv1d_out_f32_kernel(
    const float* __restrict__ y_blc,
    const float* __restrict__ bias,
    float* __restrict__ out_bcl,
    int B, int Cout, int Lout, int accumulate_add, int clamp_pm1)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * Cout * Lout;
    if (idx >= total) return;

    int l = (int)(idx % Lout);
    size_t bc = idx / Lout;
    int c = (int)(bc % Cout);
    int b = (int)(bc / Cout);

    float v = y_blc[((size_t)b * Lout + l) * Cout + c];
    if (bias) v += bias[c];
    if (accumulate_add) v += out_bcl[idx];
    if (clamp_pm1) v = fminf(fmaxf(v, -1.0f), 1.0f);
    out_bcl[idx] = v;
}

// ConvTranspose1d col2im gather (zero race conditions!):
// After GEMM: gemm_out is [B * Lin, Cout * K] = X_blc[B*Lin, Cin] @ W_reshaped[Cin, Cout*K]
// Wait: PyTorch ConvTranspose1d weight is [Cin, Cout, K]!
// So X[b, l_in, cin] @ W[cin, cout*K] -> G[b, l_in, cout, k]!
// Output at (b, cout, l_out): sum over (l_in, k) s.t. l_in * stride + k - padding == l_out!
__global__ void col2im_conv_transpose1d_f32_kernel(
    const float* __restrict__ G,    // [B, Lin, Cout, K]
    const float* __restrict__ bias, // [Cout]
    float* __restrict__ out,        // [B, Cout, Lout]
    int B, int Cout, int Lin, int Lout, int K, int stride, int padding)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * Cout * Lout;
    if (idx >= total) return;

    int l_out = (int)(idx % Lout);
    size_t bc = idx / Lout;
    int cout = (int)(bc % Cout);
    int b = (int)(bc / Cout);

    int r = l_out + padding;
    float acc = bias ? bias[cout] : 0.0f;
    // l_in * stride + k = r => k = r - l_in * stride, 0 <= k < K
    int l_min = (r - (K - 1) + stride - 1) / stride;
    if (l_min < 0) l_min = 0;
    int l_max = r / stride;
    if (l_max >= Lin) l_max = Lin - 1;

    for (int l_in = l_min; l_in <= l_max; ++l_in) {
        int k = r - l_in * stride;
        if (k >= 0 && k < K) {
            acc += G[(((size_t)b * Lin + l_in) * Cout + cout) * K + k];
        }
    }
    out[idx] = acc;
}

__global__ void transpose_bcl_to_blc_f32_kernel(
    const float* __restrict__ in_bcl,
    float* __restrict__ out_blc,
    int B, int C, int L)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * C * L;
    if (idx >= total) return;
    int c = (int)(idx % C);
    size_t bl = idx / C;
    int l = (int)(bl % L);
    int b = (int)(bl / L);
    out_blc[idx] = in_bcl[((size_t)b * C + c) * L + l];
}

__global__ void audio_latent_denorm_f32_kernel(
    const float* __restrict__ z,    // [B=1, 32, 2, T]
    const float* __restrict__ mean, // [32]
    const float* __restrict__ std_v,// [32]
    float* __restrict__ out,        // [2, 32, T]
    int C, int S, int T)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)S * C * T;
    if (idx >= total) return;
    int t = (int)(idx % T);
    int sc = (int)(idx / T);
    int c = sc % C;
    int s = sc / C;
    // z layout: [c, s, t]
    float v = z[((size_t)c * S + s) * T + t] * std_v[c] + mean[c];
    out[idx] = v;
}

__global__ void add_scale_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, float scale, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = dst[idx] + src[idx] * scale;
}

__global__ void scale_inplace_f32_kernel(float* __restrict__ x, float scale, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] *= scale;
}

__global__ void snake1d_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ alpha, // [C]
    float* __restrict__ out,
    int B, int C, int L)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * C * L;
    if (idx >= total) return;
    int c = (int)((idx / L) % C);
    float a = alpha[c];
    float v = x[idx];
    float s = sinf(a * v);
    out[idx] = v + (s * s) / (a + 1e-9f);
}

__global__ void transpose_blc_to_bcl_f32_kernel(
    const float* __restrict__ in_blc,
    float* __restrict__ out_bcl,
    int B, int L, int C)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * C * L;
    if (idx >= total) return;
    int l = (int)(idx % L);
    size_t bc = idx / L;
    int c = (int)(bc % C);
    int b = (int)(bc / C);
    out_bcl[idx] = in_blc[((size_t)b * L + l) * C + c];
}

__global__ void audio_qkv_bias_f32_kernel(
    float* __restrict__ qkv,         // [B*T, 3*C]
    const float* __restrict__ qb,    // [C]
    const float* __restrict__ kb,    // [C]
    const float* __restrict__ vb,    // [C]
    int rows, int C)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * 3 * C;
    if (idx >= total) return;
    int col = (int)(idx % (3 * C));
    int part = col / C;
    int c = col % C;
    float b = (part == 0) ? qb[c] : ((part == 1) ? kb[c] : vb[c]);
    qkv[idx] += b;
}

// Causal Attention + mean over heads + adaptive_avg_pool1d(head_dim -> out_dim)
// qkv: [B, T, 3, H, D] (D=256, H=8, out_dim=32 -> pool_factor = D / out_dim = 8)
// Grid: (T, B), Block: 256 threads (each thread owns 1 dimension d in 0..D-1)
__global__ void audio_causal_attn_pool_f32_kernel(
    const float* __restrict__ qkv, // [B, T, 3, H, D]
    float* __restrict__ out,       // [B, T, out_dim]
    int B, int T, int H, int D, int out_dim)
{
    int tq = blockIdx.x;
    int b  = blockIdx.y;
    int d  = threadIdx.x; // 0..D-1 (D = 256)
    if (tq >= T || b >= B || d >= D) return;

    float scale = rsqrtf((float)D);
    size_t stride_b = (size_t)T * 3 * H * D;
    size_t stride_t = (size_t)3 * H * D;
    size_t stride_qkv = (size_t)H * D;
    const float* base = qkv + (size_t)b * stride_b;

    __shared__ float s_red[8];
    __shared__ float s_head_mean[256];

    float head_sum_d = 0.0f;
    int lane = d & 31;
    int wid  = d >> 5;
    int nwarps = D >> 5;

    for (int h = 0; h < H; ++h) {
        const float* q_ptr = base + (size_t)tq * stride_t + (size_t)h * D;
        float qv = q_ptr[d];

        float m_max = -1e30f;
        float l_sum = 0.0f;
        float o_val = 0.0f;

        for (int tk = 0; tk <= tq; ++tk) {
            const float* k_ptr = base + (size_t)tk * stride_t + stride_qkv + (size_t)h * D;
            const float* v_ptr = base + (size_t)tk * stride_t + 2 * stride_qkv + (size_t)h * D;
            float prod = qv * k_ptr[d];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) prod += H3_SHFL_DOWN(prod, o);
            if (lane == 0) s_red[wid] = prod;
            __syncthreads();
            float dot = (d < nwarps) ? s_red[d] : 0.0f;
            if (wid == 0) {
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) dot += H3_SHFL_DOWN(dot, o);
                if (d == 0) s_red[0] = dot * scale;
            }
            __syncthreads();
            float s = s_red[0];

            float m_new = fmaxf(m_max, s);
            float alpha = expf(m_max - m_new);
            float p = expf(s - m_new);
            l_sum = l_sum * alpha + p;
            o_val = o_val * alpha + p * v_ptr[d];
            m_max = m_new;
        }
        head_sum_d += o_val / fmaxf(l_sum, 1e-30f);
    }

    s_head_mean[d] = head_sum_d / (float)H;
    __syncthreads();

    // Adaptive avg pool1d from D (256) -> out_dim (32): exact contiguous block average
    if (d < out_dim) {
        int start = (d * D) / out_dim;
        int end   = ((d + 1) * D + out_dim - 1) / out_dim;
        float acc = 0.0f;
        for (int j = start; j < end; ++j) acc += s_head_mean[j];
        out[((size_t)b * T + tq) * out_dim + d] = acc / (float)(end - start);
    }
}

__global__ void audio_geglu_f32_kernel(
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    float* __restrict__ out,
    size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = w0[idx];
    const float k = 0.7978845608028654f; // sqrt(2/pi)
    float g = 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
    out[idx] = g * w1[idx];
}

__global__ void audio_latent_norm_f32_kernel(
    const float* __restrict__ z,    // [S=2, C=32, T]
    const float* __restrict__ mean, // [32]
    const float* __restrict__ std_v,// [32]
    float* __restrict__ out,        // [C=32, S=2, T]
    int C, int S, int T)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C * S * T;
    if (idx >= total) return;
    int t = (int)(idx % T);
    int cs = (int)(idx / T);
    int s = cs % S;
    int c = cs / S;
    float v = z[((size_t)s * C + c) * T + t];
    out[idx] = (v - mean[c]) / std_v[c];
}

// ============================================================================
// C API exports
// ============================================================================
extern "C" {

int h3_vae_latent_denorm_to_tokens(
    H3Context* ctx, const float* z, const void* mean, const void* std_v, void* out, int C, int THW)
{
    int total = C * THW;
    int blocks = (total + 255) / 256;
    vae_latent_denorm_to_tokens_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        z, (const __half*)mean, (const __half*)std_v, (__half*)out, C, THW);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_vae_vit3d_rope_table(
    H3Context* ctx, float* cos_sin, int T, int H, int W, int num_suffix, float rope_theta)
{
    int S = T * H * W + num_suffix;
    int blocks = (S + 255) / 256;
    vae_vit3d_rope_table_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        cos_sin, T, H, W, num_suffix, rope_theta);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_vae_vit3d_unpatchify(
    H3Context* ctx, const void* in, float* out, int T, int H, int W)
{
    size_t total = (size_t)3 * (T * 4) * (H * 16) * (W * 16);
    int blocks = (int)((total + 255) / 256);
    vae_vit3d_unpatchify_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const __half*)in, out, T, H, W);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_vae_finalize_pixels(H3Context* ctx, float* img, int T, int H, int W) {
    size_t total = (size_t)3 * T * H * W;
    int blocks = (int)((total + 255) / 256);
    vae_finalize_pixels_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(img, T, H, W);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_vae_group_norm_3d_f16(
    H3Context* ctx, const void* x, const void* w, const void* b, void* out,
    int C, int T, int H, int W, int groups, float eps, int silu)
{
    int blocks = T * groups;
    group_norm_3d_silu_f16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const __half*)x, (const __half*)w, (const __half*)b, (__half*)out,
        C, T, H, W, groups, eps, silu);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

// CausalConv3d 3x3x3 or 1x1x1 using caller-provided workspace buffers (col_buf, gemm_out_buf)
int h3_vae_causal_conv3d_f16(
    H3Context* ctx,
    const void* x, const void* weight, const void* bias, const void* residual, void* out,
    void* col_buf, void* gemm_buf,
    int Cin, int Cout, int Tin, int Hin, int Win,
    int ksize, int st, int sh, int sw,
    int pad_front, int pad_top, int pad_left,
    int Tout, int Hout, int Wout)
{
    int M = Tout * Hout * Wout;
    int K = Cin * ksize * ksize * ksize;

    if (ksize == 1) {
        size_t total = (size_t)Cin * M;
        int blocks = (int)((total + 255) / 256);
        transpose_cm_to_mc_f16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
            (const __half*)x, (__half*)col_buf, Cin, M);
    } else {
        size_t total = (size_t)M * K;
        int blocks = (int)((total + 255) / 256);
        im2col_causal_conv3d_f16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
            (const __half*)x, (__half*)col_buf,
            Cin, Tin, Hin, Win, Tout, Hout, Wout, st, sh, sw, pad_front, pad_top, pad_left);
    }
    H3_HIP_CHECK(hipGetLastError());

    float alpha = 1.0f, beta = 0.0f;
    // Chunk M <= 262144 to avoid rocBLAS/Tensile 16-bit gridDim.y overflow on small-Cout tiles
    // (on gfx1201 ROCm 7.2.1, rocBLAS silently drops rows >= 524288 when MT=8).
    const size_t MAX_M_CHUNK = 262144;
    for (size_t r0 = 0; r0 < (size_t)M; r0 += MAX_M_CHUNK) {
        int chunk = (int)(((size_t)M - r0 < MAX_M_CHUNK) ? ((size_t)M - r0) : MAX_M_CHUNK);
        H3_ROCBLAS_CHECK(rocblas_gemm_ex(
            ctx->blas,
            rocblas_operation_transpose, rocblas_operation_none,
            Cout, chunk, K,
            &alpha,
            weight, rocblas_datatype_f16_r, K,
            (const __half*)col_buf + r0 * (size_t)K, rocblas_datatype_f16_r, K,
            &beta,
            (__half*)gemm_buf + r0 * (size_t)Cout, rocblas_datatype_f16_r, Cout,
            (__half*)gemm_buf + r0 * (size_t)Cout, rocblas_datatype_f16_r, Cout,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    }

    size_t total_out = (size_t)M * Cout;
    int blocks_out = (int)((total_out + 255) / 256);
    conv_out_transpose_f16_kernel<<<blocks_out, 256, 0, ctx->compute_stream>>>(
        (const __half*)gemm_buf, (const __half*)bias, (const __half*)residual, (__half*)out, M, Cout);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

// Audio VAE C API
int h3_audio_latent_denorm(
    H3Context* ctx, const float* z, const float* mean, const float* std_v, float* out, int C, int S, int T)
{
    size_t total = (size_t)S * C * T;
    int blocks = (int)((total + 255) / 256);
    audio_latent_denorm_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(z, mean, std_v, out, C, S, T);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_snake_beta(H3Context* ctx, float* x, const float* log_a, const float* log_b, int B, int C, int L) {
    size_t total = (size_t)B * C * L;
    int blocks = (int)((total + 255) / 256);
    snake_beta_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(x, log_a, log_b, B, C, L);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_upsample1d_kaiser(H3Context* ctx, const float* x, const float* filter, float* out, int B, int C, int L) {
    size_t total = (size_t)B * C * (L * 2);
    int blocks = (int)((total + 255) / 256);
    upsample1d_kaiser_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(x, filter, out, B, C, L);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_downsample1d_kaiser(H3Context* ctx, const float* x, const float* filter, float* out, int B, int C, int L) {
    size_t total = (size_t)B * C * (L / 2);
    int blocks = (int)((total + 255) / 256);
    downsample1d_kaiser_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(x, filter, out, B, C, L);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_conv1d_f32(
    H3Context* ctx,
    const float* x, const float* weight, const float* bias, float* out,
    float* col_buf, float* gemm_buf,
    int B, int Cin, int Cout, int Lin, int Lout,
    int K, int stride, int padding, int dilation,
    int accumulate_add, int clamp_pm1)
{
    size_t rows = (size_t)B * Lout;
    size_t cols = (size_t)Cin * K;
    size_t total = rows * cols;
    int blocks = (int)((total + 255) / 256);
    im2col_conv1d_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        x, col_buf, B, Cin, Lin, Lout, K, stride, padding, dilation);
    H3_HIP_CHECK(hipGetLastError());

    float alpha = 1.0f, beta = 0.0f;
    // Chunk rows <= 262144 to avoid rocBLAS/Tensile 16-bit gridDim.y overflow on gfx1201
    // (ROCm 7.2.1 rocblas_sgemm silently corrupts rows >= 524288 for Cout <= 64, e.g. >8.19s stereo audio).
    const size_t MAX_ROW_CHUNK = 262144;
    for (size_t r0 = 0; r0 < rows; r0 += MAX_ROW_CHUNK) {
        int chunk = (int)((rows - r0 < MAX_ROW_CHUNK) ? (rows - r0) : MAX_ROW_CHUNK);
        H3_ROCBLAS_CHECK(rocblas_sgemm(
            ctx->blas,
            rocblas_operation_transpose, rocblas_operation_none,
            Cout, chunk, (int)cols,
            &alpha,
            weight, (int)cols,
            col_buf + r0 * cols, (int)cols,
            &beta,
            gemm_buf + r0 * (size_t)Cout, Cout));
    }

    size_t total_out = (size_t)B * Cout * Lout;
    int blocks_out = (int)((total_out + 255) / 256);
    conv1d_out_f32_kernel<<<blocks_out, 256, 0, ctx->compute_stream>>>(
        gemm_buf, bias, out, B, Cout, Lout, accumulate_add, clamp_pm1);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_conv_transpose1d_f32(
    H3Context* ctx,
    const float* x, const float* weight, const float* bias, float* out,
    float* x_blc_buf, float* gemm_buf,
    int B, int Cin, int Cout, int Lin, int Lout,
    int K, int stride, int padding)
{
    size_t total_in = (size_t)B * Cin * Lin;
    int blocks_in = (int)((total_in + 255) / 256);
    transpose_bcl_to_blc_f32_kernel<<<blocks_in, 256, 0, ctx->compute_stream>>>(
        x, x_blc_buf, B, Cin, Lin);
    H3_HIP_CHECK(hipGetLastError());

    // weight is [Cin, Cout * K] row-major!
    // gemm_buf[B*Lin, Cout*K] = x_blc[B*Lin, Cin] @ weight[Cin, Cout*K]
    // In col-major: G^T[Cout*K, B*Lin] = W^T[Cout*K, Cin] @ X^T[Cin, B*Lin]
    // Both non-transposed in col-major!
    size_t M = (size_t)B * Lin;
    int N = Cout * K;
    float alpha = 1.0f, beta = 0.0f;
    const size_t MAX_ROW_CHUNK = 262144;
    for (size_t r0 = 0; r0 < M; r0 += MAX_ROW_CHUNK) {
        int chunk = (int)((M - r0 < MAX_ROW_CHUNK) ? (M - r0) : MAX_ROW_CHUNK);
        H3_ROCBLAS_CHECK(rocblas_sgemm(
            ctx->blas,
            rocblas_operation_none, rocblas_operation_none,
            N, chunk, Cin,
            &alpha,
            weight, N,
            x_blc_buf + r0 * (size_t)Cin, Cin,
            &beta,
            gemm_buf + r0 * (size_t)N, N));
    }

    size_t total_out = (size_t)B * Cout * Lout;
    int blocks_out = (int)((total_out + 255) / 256);
    col2im_conv_transpose1d_f32_kernel<<<blocks_out, 256, 0, ctx->compute_stream>>>(
        gemm_buf, bias, out, B, Cout, Lin, Lout, K, stride, padding);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_add_scale_f32(H3Context* ctx, float* dst, const float* src, float scale, size_t n) {
    int blocks = (int)((n + 255) / 256);
    add_scale_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(dst, src, scale, n);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_scale_inplace_f32(H3Context* ctx, float* x, float scale, size_t n) {
    int blocks = (int)((n + 255) / 256);
    scale_inplace_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(x, scale, n);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_snake1d(H3Context* ctx, const float* x, const float* alpha, float* out, int B, int C, int L) {
    size_t total = (size_t)B * C * L;
    int blocks = (int)((total + 255) / 256);
    snake1d_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(x, alpha, out, B, C, L);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_transpose_bcl_to_blc(H3Context* ctx, const float* in_bcl, float* out_blc, int B, int C, int L) {
    size_t total = (size_t)B * C * L;
    int blocks = (int)((total + 255) / 256);
    transpose_bcl_to_blc_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(in_bcl, out_blc, B, C, L);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_transpose_blc_to_bcl(H3Context* ctx, const float* in_blc, float* out_bcl, int B, int L, int C) {
    size_t total = (size_t)B * C * L;
    int blocks = (int)((total + 255) / 256);
    transpose_blc_to_bcl_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(in_blc, out_bcl, B, L, C);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_qkv_bias_f32(H3Context* ctx, float* qkv, const float* qb, const float* kb, const float* vb, int rows, int C) {
    size_t total = (size_t)rows * 3 * C;
    int blocks = (int)((total + 255) / 256);
    audio_qkv_bias_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(qkv, qb, kb, vb, rows, C);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_causal_attn_pool_f32(H3Context* ctx, const float* qkv, float* out, int B, int T, int H, int D, int out_dim) {
    audio_causal_attn_pool_f32_kernel<<<dim3(T, B), D, 0, ctx->compute_stream>>>(qkv, out, B, T, H, D, out_dim);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_geglu_f32(H3Context* ctx, const float* w0, const float* w1, float* out, size_t n) {
    int blocks = (int)((n + 255) / 256);
    audio_geglu_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(w0, w1, out, n);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_audio_latent_norm(H3Context* ctx, const float* z, const float* mean, const float* std_v, float* out, int C, int S, int T) {
    size_t total = (size_t)C * S * T;
    int blocks = (int)((total + 255) / 256);
    audio_latent_norm_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(z, mean, std_v, out, C, S, T);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

} // extern "C"

// ============================================================================
// Fast Video VAE Encoder Kernels (NDHWC layout + Fused GroupNorm/SiLU/Pad)
// ============================================================================

struct H3TileCoords32 {
    int y0[32];
    int x0[32];
};

// Permute Conv3d weight [Cout, Cin_src, 3, 3, 3] -> [Cout, 3, 3, 3, Cin_dst] (zero-padding c >= Cin_src)
__global__ void vae_weight_kcdrs_to_ktrsc_f16_kernel(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int Cout, int Cin_src, int Cin_dst)
{
    size_t total = (size_t)Cout * 27 * Cin_dst;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = (int)(idx % Cin_dst);
    size_t tmp = idx / Cin_dst;
    int trs = (int)(tmp % 27);
    int k = (int)(tmp / 27);
    if (c < Cin_src) {
        dst[idx] = src[((size_t)k * Cin_src + c) * 27 + trs];
    } else {
        dst[idx] = __float2half_rn(0.0f);
    }
}

// Fused RGB f32 [T_src, H_full, W_full, 3] -> batched padded tiles [N, T_clip+2, tile_h+2, tile_w+2, 8] f16
// Applies ImageNet normalization, temporal replication to T_clip, causal front-zero pad (2),
// spatial reflect pad (1,1,1,1), and zero-pads C=3 -> C=8 for 128-bit Tensor Core alignment.
__global__ void vae_rgb_f32_to_tiles_pad_ndhwc_f16_kernel(
    const float* __restrict__ rgb_f32,
    __half* __restrict__ out_ndhwc8,
    H3TileCoords32 coords,
    int N, int T_src, int T_clip,
    int H_full, int W_full,
    int tile_h, int tile_w)
{
    int T_pad = T_clip + 2;
    int H_pad = tile_h + 2;
    int W_pad = tile_w + 2;
    size_t total = (size_t)N * T_pad * H_pad * W_pad;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int wp = (int)(idx % W_pad);
    size_t tmp = idx / W_pad;
    int hp = (int)(tmp % H_pad);
    tmp /= H_pad;
    int dp = (int)(tmp % T_pad);
    int n  = (int)(tmp / T_pad);

    int4* out_v8 = reinterpret_cast<int4*>(out_ndhwc8);
    if (dp < 2) {
        out_v8[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    int tt = dp - 2;
    int src_t = (tt < T_src) ? tt : (T_src - 1);
    int ih = reflect_idx(hp - 1, tile_h);
    int iw = reflect_idx(wp - 1, tile_w);
    int fy = coords.y0[n] + ih;
    int fx = coords.x0[n] + iw;
    size_t base = (((size_t)src_t * H_full + fy) * W_full + fx) * 3;

    float r = (rgb_f32[base + 0] - 0.485f) / 0.229f;
    float g = (rgb_f32[base + 1] - 0.456f) / 0.224f;
    float b = (rgb_f32[base + 2] - 0.406f) / 0.225f;

    __half vals[8];
    vals[0] = __float2half_rn(r);
    vals[1] = __float2half_rn(g);
    vals[2] = __float2half_rn(b);
    vals[3] = __float2half_rn(0.0f);
    vals[4] = __float2half_rn(0.0f);
    vals[5] = __float2half_rn(0.0f);
    vals[6] = __float2half_rn(0.0f);
    vals[7] = __float2half_rn(0.0f);
    out_v8[idx] = *reinterpret_cast<int4*>(vals);
}

// Deterministic coalesced partial stats for TemporalIsolatedGroupNorm(32) on NDHWC [N, T, H, W, C]
// Requires C in {128, 256, 512, 1024} (so C/4 in {32, 64, 128, 256} divides blockDim.x=256).
__global__ void gn_stats_partial_ndhwc_f16_kernel(
    const __half* __restrict__ x,
    float2* __restrict__ partials, // [N*T, tiles_hw, 32]
    int HW, int C, int tiles_hw)
{
    const int tile_id = blockIdx.x;
    const int nt = blockIdx.y;
    const int tid = threadIdx.x; // 0..255

    const int c4_stride = C >> 2;         // 32, 64, 128, 256
    const int c4_per_g  = c4_stride >> 5; // 1, 2, 4, 8
    const int px_per_step = 256 / c4_stride; // 8, 4, 2, 1

    const int px_lane = tid / c4_stride;
    const int c4      = tid % c4_stride;

    const int hw_start = (int)(((int64_t)HW * tile_id) / tiles_hw);
    const int hw_end   = (int)(((int64_t)HW * (tile_id + 1)) / tiles_hw);

    const uint2* x_nt = reinterpret_cast<const uint2*>(x + (size_t)nt * HW * C);

    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int hw = hw_start + px_lane; hw < hw_end; hw += px_per_step) {
        uint2 raw = x_nt[(size_t)hw * c4_stride + c4];
        __half2 h01 = *reinterpret_cast<__half2*>(&raw.x);
        __half2 h23 = *reinterpret_cast<__half2*>(&raw.y);
        float2 f01 = __half22float2(h01);
        float2 f23 = __half22float2(h23);
        sum  += f01.x + f01.y + f23.x + f23.y;
        sum2 += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
    }

    __shared__ float s_sum[256];
    __shared__ float s_sum2[256];
    s_sum[tid] = sum;
    s_sum2[tid] = sum2;
    __syncthreads();

    if (tid < 32) {
        float gs = 0.0f;
        float gs2 = 0.0f;
        int g_base = tid * c4_per_g;
        for (int px = 0; px < px_per_step; ++px) {
            int row = px * c4_stride + g_base;
            for (int lc = 0; lc < c4_per_g; ++lc) {
                gs  += s_sum[row + lc];
                gs2 += s_sum2[row + lc];
            }
        }
        partials[((size_t)nt * tiles_hw + tile_id) * 32 + tid] = make_float2(gs, gs2);
    }
}

__global__ void gn_stats_finalize_ndhwc_kernel(
    const float2* __restrict__ partials, // [NT, tiles_hw, 32]
    float2* __restrict__ stats,          // [NT, 32] -> (mean, inv_std)
    int NT, int tiles_hw, float inv_n_elems, float eps)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = NT * 32;
    if (idx >= total) return;
    int nt = idx >> 5;
    int g  = idx & 31;

    float s = 0.0f;
    float s2 = 0.0f;
    const float2* base = partials + (size_t)nt * tiles_hw * 32 + g;
    for (int t = 0; t < tiles_hw; ++t) {
        float2 p = base[(size_t)t * 32];
        s  += p.x;
        s2 += p.y;
    }
    float mean = s * inv_n_elems;
    float var  = fmaxf(0.0f, s2 * inv_n_elems - mean * mean);
    stats[idx] = make_float2(mean, rsqrtf(var + eps));
}

// Vectorized GroupNorm apply + SiLU + Causal front-zero + Spatial reflect pad in NDHWC.
__global__ void gn_apply_silu_pad_ndhwc_f16_kernel(
    const __half* __restrict__ x,      // [N, Tin, Hin, Win, C]
    const float2* __restrict__ stats,  // [N*Tin, 32] (mean, inv_std)
    const __half* __restrict__ weight, // [C]
    const __half* __restrict__ bias,   // [C]
    __half* __restrict__ out,          // [N, Tin+pad_front, Hin+pad_top+pad_bot, Win+pad_left+pad_right, C]
    int N, int Tin, int Hin, int Win, int C,
    int pad_front, int pad_top, int pad_bottom, int pad_left, int pad_right,
    int apply_silu)
{
    const int C8 = C >> 3;
    const int D_pad = Tin + pad_front;
    const int H_pad = Hin + pad_top + pad_bottom;
    const int W_pad = Win + pad_left + pad_right;
    const size_t total = (size_t)N * D_pad * H_pad * W_pad * C8;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int4* out_v8 = reinterpret_cast<int4*>(out);

    int c8 = (int)(idx % C8);
    size_t tmp = idx / C8;
    int wp = (int)(tmp % W_pad);
    tmp /= W_pad;
    int hp = (int)(tmp % H_pad);
    tmp /= H_pad;
    int dp = (int)(tmp % D_pad);
    int n  = (int)(tmp / D_pad);

    if (dp < pad_front) {
        out_v8[idx] = make_int4(0, 0, 0, 0);
        return;
    }

    int t  = dp - pad_front;
    int ih = reflect_idx(hp - pad_top, Hin);
    int iw = reflect_idx(wp - pad_left, Win);

    const int4* x_v8 = reinterpret_cast<const int4*>(x);
    const int4* w_v8 = reinterpret_cast<const int4*>(weight);
    const int4* b_v8 = reinterpret_cast<const int4*>(bias);

    size_t x_idx = ((((size_t)n * Tin + t) * Hin + ih) * Win + iw) * C8 + c8;
    int4 xr = x_v8[x_idx];
    int4 wr = w_v8[c8];
    int4 br = b_v8[c8];

    const __half* xh = reinterpret_cast<const __half*>(&xr);
    const __half* wh = reinterpret_cast<const __half*>(&wr);
    const __half* bh = reinterpret_cast<const __half*>(&br);

    int c_per_g = C >> 5; // 4, 8, 16, 32
    int c0 = c8 << 3;
    int nt = n * Tin + t;
    float2 st0 = stats[(size_t)nt * 32 + (c0 / c_per_g)];
    float2 st1 = (c_per_g == 4) ? stats[(size_t)nt * 32 + ((c0 + 4) / c_per_g)] : st0;

    __half yh[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float2 st = (k < 4) ? st0 : st1;
        float v = (__half2float(xh[k]) - st.x) * st.y;
        v = v * __half2float(wh[k]) + __half2float(bh[k]);
        if (apply_silu) v = v / (1.0f + expf(-v));
        yh[k] = __float2half_rn(v);
    }
    out_v8[idx] = *reinterpret_cast<int4*>(yh);
}

// Vectorized Causal front-zero + Spatial reflect pad in NDHWC (for downsample convs)
__global__ void vae_pad_ndhwc_f16_kernel(
    const __half* __restrict__ x,
    __half* __restrict__ out,
    int N, int Tin, int Hin, int Win, int C,
    int pad_front, int pad_top, int pad_bottom, int pad_left, int pad_right)
{
    const int C8 = C >> 3;
    const int D_pad = Tin + pad_front;
    const int H_pad = Hin + pad_top + pad_bottom;
    const int W_pad = Win + pad_left + pad_right;
    const size_t total = (size_t)N * D_pad * H_pad * W_pad * C8;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int4* out_v8 = reinterpret_cast<int4*>(out);
    int c8 = (int)(idx % C8);
    size_t tmp = idx / C8;
    int wp = (int)(tmp % W_pad);
    tmp /= W_pad;
    int hp = (int)(tmp % H_pad);
    tmp /= H_pad;
    int dp = (int)(tmp % D_pad);
    int n  = (int)(tmp / D_pad);

    if (dp < pad_front) {
        out_v8[idx] = make_int4(0, 0, 0, 0);
        return;
    }
    int t  = dp - pad_front;
    int ih = reflect_idx(hp - pad_top, Hin);
    int iw = reflect_idx(wp - pad_left, Win);
    const int4* x_v8 = reinterpret_cast<const int4*>(x);
    size_t x_idx = ((((size_t)n * Tin + t) * Hin + ih) * Win + iw) * C8 + c8;
    out_v8[idx] = x_v8[x_idx];
}

// Extract first 24 channels (mean) from moments [N, T, H, W, 48] f16 -> [N, 24, T, H, W] f32
__global__ void vae_extract_mean_ndhwc_to_ncthw_f32_kernel(
    const __half* __restrict__ moments,
    float* __restrict__ out_mean,
    int N, int T, int H, int W)
{
    size_t total = (size_t)N * 24 * T * H * W;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int w = (int)(idx % W);
    size_t tmp = idx / W;
    int h = (int)(tmp % H);
    tmp /= H;
    int t = (int)(tmp % T);
    tmp /= T;
    int c = (int)(tmp % 24);
    int n = (int)(tmp / 24);

    out_mean[idx] = __half2float(moments[((((size_t)n * T + t) * H + h) * W + w) * 48 + c]);
}

extern "C" {

int h3_vae_weight_kcdrs_to_ktrsc_f16(
    H3Context* ctx, const void* src, void* dst, int Cout, int Cin_src, int Cin_dst)
{
    size_t total = (size_t)Cout * 27 * Cin_dst;
    int blocks = (int)((total + 255) / 256);
    vae_weight_kcdrs_to_ktrsc_f16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const __half*)src, (__half*)dst, Cout, Cin_src, Cin_dst);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_vae_rgb_f32_to_tiles_pad_ndhwc_f16(
    H3Context* ctx,
    const float* rgb_f32,
    void* out_ndhwc8,
    const int* y0_host,
    const int* x0_host,
    int N, int T_src, int T_clip,
    int H_full, int W_full,
    int tile_h, int tile_w)
{
    if (N <= 0 || N > 32) return -1;
    H3TileCoords32 coords;
    for (int i = 0; i < N; ++i) {
        coords.y0[i] = y0_host[i];
        coords.x0[i] = x0_host[i];
    }
    size_t total = (size_t)N * (T_clip + 2) * (tile_h + 2) * (tile_w + 2);
    int blocks = (int)((total + 255) / 256);
    vae_rgb_f32_to_tiles_pad_ndhwc_f16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        rgb_f32, (__half*)out_ndhwc8, coords, N, T_src, T_clip, H_full, W_full, tile_h, tile_w);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_vae_group_norm_silu_pad_ndhwc_f16(
    H3Context* ctx,
    const void* x, const void* w, const void* b, void* out,
    int N, int Tin, int Hin, int Win, int C,
    int pad_front, int pad_top, int pad_bottom, int pad_left, int pad_right,
    float eps, int silu)
{
    int HW = Hin * Win;
    int NT = N * Tin;
    int tiles_hw = (HW >= 16384) ? 16 : (HW >= 1024 ? 8 : (HW >= 256 ? 4 : 1));

    size_t partials_bytes = (size_t)NT * tiles_hw * 32 * sizeof(float2);
    size_t stats_bytes = (size_t)NT * 32 * sizeof(float2);
    size_t partials_aligned = (partials_bytes + 255) & ~(size_t)255;
    if (partials_aligned + stats_bytes > ctx->cublas_workspace_bytes) {
        return -201;
    }
    float2* partials = reinterpret_cast<float2*>(ctx->cublas_workspace);
    float2* stats = reinterpret_cast<float2*>(reinterpret_cast<char*>(ctx->cublas_workspace) + partials_aligned);

    gn_stats_partial_ndhwc_f16_kernel<<<dim3(tiles_hw, NT), 256, 0, ctx->compute_stream>>>(
        (const __half*)x, partials, HW, C, tiles_hw);
    H3_HIP_CHECK(hipGetLastError());

    int fin_blocks = (NT * 32 + 255) / 256;
    float inv_n = 1.0f / (float)((size_t)(C / 32) * HW);
    gn_stats_finalize_ndhwc_kernel<<<fin_blocks, 256, 0, ctx->compute_stream>>>(
        partials, stats, NT, tiles_hw, inv_n, eps);
    H3_HIP_CHECK(hipGetLastError());

    size_t total_v8 = (size_t)N * (Tin + pad_front) * (Hin + pad_top + pad_bottom) * (Win + pad_left + pad_right) * (C >> 3);
    int apply_blocks = (int)((total_v8 + 255) / 256);
    gn_apply_silu_pad_ndhwc_f16_kernel<<<apply_blocks, 256, 0, ctx->compute_stream>>>(
        (const __half*)x, stats, (const __half*)w, (const __half*)b, (__half*)out,
        N, Tin, Hin, Win, C, pad_front, pad_top, pad_bottom, pad_left, pad_right, silu);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_vae_pad_ndhwc_f16(
    H3Context* ctx,
    const void* x, void* out,
    int N, int Tin, int Hin, int Win, int C,
    int pad_front, int pad_top, int pad_bottom, int pad_left, int pad_right)
{
    size_t total_v8 = (size_t)N * (Tin + pad_front) * (Hin + pad_top + pad_bottom) * (Win + pad_left + pad_right) * (C >> 3);
    int blocks = (int)((total_v8 + 255) / 256);
    vae_pad_ndhwc_f16_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const __half*)x, (__half*)out,
        N, Tin, Hin, Win, C, pad_front, pad_top, pad_bottom, pad_left, pad_right);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

int h3_vae_extract_mean_ndhwc_to_ncthw_f32(
    H3Context* ctx,
    const void* moments, float* out_mean,
    int N, int T, int H, int W)
{
    size_t total = (size_t)N * 24 * T * H * W;
    int blocks = (int)((total + 255) / 256);
    vae_extract_mean_ndhwc_to_ncthw_f32_kernel<<<blocks, 256, 0, ctx->compute_stream>>>(
        (const __half*)moments, out_mean, N, T, H, W);
    H3_HIP_CHECK(hipGetLastError());
    return 0;
}

} // extern "C"
