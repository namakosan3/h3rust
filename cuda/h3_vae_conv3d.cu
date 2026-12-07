#include "h3_common.cuh"

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/tensor_ref.h"
#include "cutlass/layout/tensor.h"
#include "cutlass/conv/convolution.h"
#include "cutlass/conv/conv3d_problem_size.h"
#include "cutlass/epilogue/thread/linear_combination_bias_elementwise.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/conv/kernel/default_conv3d_fprop_with_broadcast.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"

namespace {

using ElementA           = cutlass::half_t;
using ElementB           = cutlass::half_t;
using ElementC           = cutlass::half_t;
using ElementAccumulator = float;
using ElementCompute     = float;

using LayoutNDHWC = cutlass::layout::TensorNDHWC;

// Fused epilogue:
//   residual == nullptr (beta=0): D = half(acc + bias[c])
//   residual != nullptr (beta=1): D = half(acc + residual + bias[c])
// All arithmetic in FP32, vectorized 128-bit (8x half), StoreT=false.
using EpilogueBiasRes = cutlass::epilogue::thread::LinearCombinationBiasElementwise<
    ElementC,                                   // ElementC (residual)
    ElementAccumulator,                         // ElementAccumulator (FP32)
    ElementCompute,                             // ElementCompute (FP32)
    ElementC,                                   // ElementZ (output D)
    ElementC,                                   // ElementT (unused, StoreT=false)
    8,                                          // ElementsPerAccess
    cutlass::epilogue::thread::Identity<float>, // ElementwiseOp
    cutlass::plus<float>,                       // BinaryOp (+ bias)
    false,                                      // StoreT
    ElementC                                    // ElementVector (bias)
>;

template <typename TbShape, typename WarpShape, int Stages>
using Conv3dFpropOp = cutlass::conv::device::ImplicitGemmConvolution<
    typename cutlass::conv::kernel::DefaultConv3dFpropWithBroadcast<
        ElementA, LayoutNDHWC,
        ElementB, LayoutNDHWC,
        ElementC, LayoutNDHWC,
        ElementAccumulator,
        cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80,
        TbShape,
        WarpShape,
        cutlass::gemm::GemmShape<16, 8, 16>,
        EpilogueBiasRes,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        Stages,
        cutlass::arch::OpMultiplyAdd,
        cutlass::conv::IteratorAlgorithm::kOptimized,
        cutlass::conv::StrideSupport::kStrided
    >::Kernel
>;

// Level 0 / conv_in / ds0: Cout == 128, huge M -> 256x128x32 (8 warps, 72 KB SMEM)
using Conv3d_256x128 = Conv3dFpropOp<
    cutlass::gemm::GemmShape<256, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    3
>;

// Level 1..5: Cout in {256, 512, 1024} -> 128x256x32 (8 warps, 72 KB SMEM)
using Conv3d_128x256 = Conv3dFpropOp<
    cutlass::gemm::GemmShape<128, 256, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    3
>;

// conv_out (Cout == 48) and small-M fallback -> 128x64x32 (4 warps, 36 KB SMEM, 2 CTAs/SM)
using Conv3d_128x64 = Conv3dFpropOp<
    cutlass::gemm::GemmShape<128, 64, 32>,
    cutlass::gemm::GemmShape<64, 32, 32>,
    3
>;

template <typename ConvOp>
static int launch_conv3d_op(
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
    cutlass::conv::Conv3dProblemSize problem_size(
        cutlass::Tensor5DCoord(N, Din, Hin, Win, Cin),
        cutlass::Tensor5DCoord(Cout, 3, 3, 3, Cin),
        cutlass::make_Coord(0, 0, 0),
        cutlass::make_Coord(st, sh, sw),
        cutlass::make_Coord(1, 1, 1),
        cutlass::Tensor5DCoord(N, Dout, Hout, Wout, Cout),
        cutlass::conv::Mode::kCrossCorrelation,
        1,
        1
    );

    auto layout_a = LayoutNDHWC::packed({N, Din, Hin, Win, Cin});
    auto layout_b = LayoutNDHWC::packed({Cout, 3, 3, 3, Cin});
    auto layout_c = LayoutNDHWC::packed({N, Dout, Hout, Wout, Cout});

    auto* ptr_a = const_cast<cutlass::half_t*>(reinterpret_cast<const cutlass::half_t*>(x_pad));
    auto* ptr_b = const_cast<cutlass::half_t*>(reinterpret_cast<const cutlass::half_t*>(weight_ktrsc));
    auto* ptr_d = reinterpret_cast<cutlass::half_t*>(out);
    auto* ptr_c = residual
        ? const_cast<cutlass::half_t*>(reinterpret_cast<const cutlass::half_t*>(residual))
        : ptr_d;
    void* ptr_bias = const_cast<void*>(bias);

    float alpha = 1.0f;
    float beta  = residual ? 1.0f : 0.0f;

    typename ConvOp::Arguments args(
        problem_size,
        {ptr_a, layout_a},
        {ptr_b, layout_b},
        {ptr_c, layout_c},
        {ptr_d, layout_c},
        {alpha, beta},
        cutlass::conv::SplitKMode::kSerial,
        ptr_bias,
        nullptr,
        0,
        0
    );

    ConvOp conv_op;
    cutlass::Status status = conv_op.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "CUTLASS Conv3d can_implement failed (%d) for N=%d D=%d H=%d W=%d C=%d K=%d\n",
                (int)status, N, Din, Hin, Win, Cin, Cout);
        return -100 - (int)status;
    }

    size_t ws_bytes = ConvOp::get_workspace_size(args);
    void* ws = nullptr;
    if (ws_bytes > 0) {
        if (ws_bytes > ctx->cublas_workspace_bytes) {
            fprintf(stderr, "CUTLASS Conv3d workspace too large: %zu > %zu\n",
                    ws_bytes, ctx->cublas_workspace_bytes);
            return -200;
        }
        ws = ctx->cublas_workspace;
    }

    status = conv_op.initialize(args, ws, ctx->compute_stream);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "CUTLASS Conv3d initialize failed (%d)\n", (int)status);
        return -300 - (int)status;
    }

    status = conv_op.run(ctx->compute_stream);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "CUTLASS Conv3d run failed (%d)\n", (int)status);
        return -400 - (int)status;
    }

    H3_CUDA_CHECK(cudaGetLastError());
    return 0;
}

} // anonymous namespace

extern "C" {

// CUTLASS Implicit-GEMM 3x3x3 Conv3d Fprop in NDHWC with fused bias + optional residual.
// Input x_pad must already have causal front-zero + spatial reflect padding applied (pad=0 here).
// Cin and Cout must be multiples of 8 (for conv_in, Cin=3 is zero-padded to Cin=8).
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
    if (Cout == 128 && M >= 8192) {
        return launch_conv3d_op<Conv3d_256x128>(
            ctx, x_pad, weight_ktrsc, bias, residual, out,
            N, Din, Hin, Win, Cin, Cout, st, sh, sw, Dout, Hout, Wout);
    }
    if (Cout >= 256 && M >= 2048) {
        return launch_conv3d_op<Conv3d_128x256>(
            ctx, x_pad, weight_ktrsc, bias, residual, out,
            N, Din, Hin, Win, Cin, Cout, st, sh, sw, Dout, Hout, Wout);
    }
    return launch_conv3d_op<Conv3d_128x64>(
        ctx, x_pad, weight_ktrsc, bias, residual, out,
        N, Din, Hin, Win, Cin, Cout, st, sh, sw, Dout, Hout, Wout);
}

} // extern "C"
