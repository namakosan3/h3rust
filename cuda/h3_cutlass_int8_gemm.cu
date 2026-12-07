#include "h3_common.cuh"

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"

using namespace cute;

namespace {

using ElementA = int8_t;
using LayoutA  = cutlass::layout::RowMajor;
using ElementB = int8_t;
using LayoutB  = cutlass::layout::ColumnMajor; // Weight stored [N, K] row-major = [K, N] col-major!
using ElementC = cutlass::bfloat16_t;
using LayoutC  = cutlass::layout::RowMajor;
using ElementD = cutlass::bfloat16_t;
using ElementAccumulator = int32_t;
using ElementCompute     = float;

static constexpr int AlignmentA = 16;
static constexpr int AlignmentB = 16;
static constexpr int AlignmentC = 8;
static constexpr int EVTEpilogueStages = 1;

// Tile 128x256x64 (high arithmetic intensity for big M, N on RTX 5090 SM120!)
using TbShapeLarge   = cutlass::gemm::GemmShape<128, 256, 64>;
using WarpShapeLarge = cutlass::gemm::GemmShape<64, 64, 64>;
using InstShape      = cutlass::gemm::GemmShape<16, 8, 32>;
static constexpr int StagesLarge = 3;

// Tile 128x128x64 (better SM occupancy when M or N is medium/smaller)
using TbShapeMed   = cutlass::gemm::GemmShape<128, 128, 64>;
using WarpShapeMed = cutlass::gemm::GemmShape<64, 64, 64>;
static constexpr int StagesMed = 4;

// Helper template defining BOTH Scaled (D = Acc * row_scale * col_scale)
// and Scaled+Residual (D = C + Acc * row_scale * col_scale) EVT GEMM kernels!
template <typename TbShape, typename WarpShape, int NumStages, typename ElementOut = cutlass::bfloat16_t>
struct Int8EvtFamily {
    using ElementC = ElementOut;
    using ElementD = ElementOut;

    using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
        TbShape, WarpShape, ElementC, AlignmentC, EVTEpilogueStages>;

    using Acc = cutlass::epilogue::threadblock::VisitorAccFetch;

    using RowScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
        ThreadMap, float, cute::Stride<_1, _0, int32_t>>;

    using ColScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
        ThreadMap, float, cute::Stride<_0, _1, int32_t>>;

    using MulOp = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;

    using AddOp = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::plus, float, float, cutlass::FloatRoundStyle::round_to_nearest>;

    using MulRow = cutlass::epilogue::threadblock::Sm80EVT<MulOp, Acc, RowScale>;
    using MulBoth = cutlass::epilogue::threadblock::Sm80EVT<MulOp, MulRow, ColScale>;

    using StoreD = cutlass::epilogue::threadblock::VisitorAuxStore<
        ThreadMap, ElementD, cutlass::FloatRoundStyle::round_to_nearest,
        cute::Stride<int64_t, _1, int64_t>>;

    // Mode 0: D = bf16(Acc * x_scale[m] * w_scale[n])
    using EVTScaled = cutlass::epilogue::threadblock::Sm80EVT<StoreD, MulBoth>;

    using KernelScaled = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, AlignmentA,
        ElementB, LayoutB, cutlass::ComplexTransform::kNone, AlignmentB,
        ElementC, LayoutC, AlignmentC,
        ElementAccumulator, ElementCompute,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        TbShape, WarpShape, InstShape,
        EVTScaled,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
        NumStages,
        cutlass::arch::OpMultiplyAddSaturate,
        EVTEpilogueStages
    >::GemmKernel;
    using DeviceScaled = cutlass::gemm::device::GemmUniversalAdapter<KernelScaled>;

    // Mode 1: D = out(C + Acc * x_scale[m] * eff_col_scale[n])
    using LoadC = cutlass::epilogue::threadblock::VisitorAuxLoad<
        ThreadMap, ElementC, cute::Stride<int64_t, _1, int64_t>>;
    using AddC = cutlass::epilogue::threadblock::Sm80EVT<AddOp, MulBoth, LoadC>;
    using EVTScaledRes = cutlass::epilogue::threadblock::Sm80EVT<StoreD, AddC>;

    using KernelScaledRes = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, AlignmentA,
        ElementB, LayoutB, cutlass::ComplexTransform::kNone, AlignmentB,
        ElementC, LayoutC, AlignmentC,
        ElementAccumulator, ElementCompute,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        TbShape, WarpShape, InstShape,
        EVTScaledRes,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
        NumStages,
        cutlass::arch::OpMultiplyAddSaturate,
        EVTEpilogueStages
    >::GemmKernel;
    using DeviceScaledRes = cutlass::gemm::device::GemmUniversalAdapter<KernelScaledRes>;

    // Mode 2: D = out(Acc * x_scale[m] * w_scale[n] + bias_f32[n])
    using AddBias = cutlass::epilogue::threadblock::Sm80EVT<AddOp, MulBoth, ColScale>;
    using EVTScaledBias = cutlass::epilogue::threadblock::Sm80EVT<StoreD, AddBias>;
    using KernelScaledBias = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, AlignmentA,
        ElementB, LayoutB, cutlass::ComplexTransform::kNone, AlignmentB,
        ElementC, LayoutC, AlignmentC,
        ElementAccumulator, ElementCompute,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        TbShape, WarpShape, InstShape,
        EVTScaledBias,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
        NumStages,
        cutlass::arch::OpMultiplyAddSaturate,
        EVTEpilogueStages
    >::GemmKernel;
    using DeviceScaledBias = cutlass::gemm::device::GemmUniversalAdapter<KernelScaledBias>;

    // Mode 3: D = out(C + Acc * x_scale[m] * eff_w_scale[n] + eff_bias_f32[n])
    using AddBiasC = cutlass::epilogue::threadblock::Sm80EVT<AddOp, AddBias, LoadC>;
    using EVTScaledBiasRes = cutlass::epilogue::threadblock::Sm80EVT<StoreD, AddBiasC>;
    using KernelScaledBiasRes = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, AlignmentA,
        ElementB, LayoutB, cutlass::ComplexTransform::kNone, AlignmentB,
        ElementC, LayoutC, AlignmentC,
        ElementAccumulator, ElementCompute,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        TbShape, WarpShape, InstShape,
        EVTScaledBiasRes,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
        NumStages,
        cutlass::arch::OpMultiplyAddSaturate,
        EVTEpilogueStages
    >::GemmKernel;
    using DeviceScaledBiasRes = cutlass::gemm::device::GemmUniversalAdapter<KernelScaledBiasRes>;
};

using FamLarge    = Int8EvtFamily<TbShapeLarge, WarpShapeLarge, StagesLarge, cutlass::bfloat16_t>;
using FamMed      = Int8EvtFamily<TbShapeMed,   WarpShapeMed,   StagesMed,   cutlass::bfloat16_t>;
using FamLargeF16 = Int8EvtFamily<TbShapeLarge, WarpShapeLarge, StagesLarge, cutlass::half_t>;
using FamMedF16   = Int8EvtFamily<TbShapeMed,   WarpShapeMed,   StagesMed,   cutlass::half_t>;

template <typename Fam>
int run_scaled(
    H3Context* ctx,
    const int8_t* A, const int8_t* B,
    const float* x_scale, const float* w_scale,
    void* D, int M, int N, int K)
{
    cutlass::gemm::GemmCoord problem_size(M, N, K);
    typename Fam::EVTScaled::Arguments cb_args{
        {
            {
                {},                                                 // Acc
                {x_scale, 0.0f, {_1{}, _0{}, int32_t(M)}},         // RowScale
                {}                                                  // MulOp
            },
            {w_scale, 0.0f, {_0{}, _1{}, int32_t(N)}},             // ColScale
            {}                                                      // MulOp
        },
        {reinterpret_cast<typename Fam::ElementD*>(D), {int64_t(N), _1{}, int64_t(M) * N}}
    };

    typename Fam::DeviceScaled::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        problem_size,
        1,
        cb_args,
        A, B, nullptr, nullptr,
        int64_t(M) * K, int64_t(N) * K, 0, 0,
        K, K, 0, 0);

    typename Fam::DeviceScaled gemm;
    cutlass::Status st = gemm.can_implement(args);
    if (st != cutlass::Status::kSuccess) return 2000 + (int)st;
    st = gemm.initialize(args, ctx->cublas_workspace, ctx->compute_stream);
    if (st != cutlass::Status::kSuccess) return 2100 + (int)st;
    st = gemm.run(ctx->compute_stream);
    if (st != cutlass::Status::kSuccess) return 2200 + (int)st;
    return 0;
}

template <typename Fam>
int run_scaled_res(
    H3Context* ctx,
    const int8_t* A, const int8_t* B,
    const float* x_scale, const float* eff_col_scale,
    const void* C_res, void* D, int M, int N, int K)
{
    cutlass::gemm::GemmCoord problem_size(M, N, K);
    typename Fam::EVTScaledRes::Arguments cb_args{
        {
            {
                {
                    {},                                                 // Acc
                    {x_scale, 0.0f, {_1{}, _0{}, int32_t(M)}},         // RowScale
                    {}                                                  // MulOp
                },
                {eff_col_scale, 0.0f, {_0{}, _1{}, int32_t(N)}},       // ColScale
                {}                                                      // MulOp
            },
            {reinterpret_cast<typename Fam::ElementC*>(const_cast<void*>(C_res)), typename Fam::ElementC(0), {int64_t(N), _1{}, int64_t(M) * N}},
            {}                                                          // AddOp
        },
        {reinterpret_cast<typename Fam::ElementD*>(D), {int64_t(N), _1{}, int64_t(M) * N}}
    };

    typename Fam::DeviceScaledRes::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        problem_size,
        1,
        cb_args,
        A, B, nullptr, nullptr,
        int64_t(M) * K, int64_t(N) * K, 0, 0,
        K, K, 0, 0);

    typename Fam::DeviceScaledRes gemm;
    cutlass::Status st = gemm.can_implement(args);
    if (st != cutlass::Status::kSuccess) return 2000 + (int)st;
    st = gemm.initialize(args, ctx->cublas_workspace, ctx->compute_stream);
    if (st != cutlass::Status::kSuccess) return 2100 + (int)st;
    st = gemm.run(ctx->compute_stream);
    if (st != cutlass::Status::kSuccess) return 2200 + (int)st;
    return 0;
}

template <typename Fam>
int run_scaled_bias(
    H3Context* ctx,
    const int8_t* A, const int8_t* B,
    const float* x_scale, const float* w_scale, const float* bias_f32,
    void* D, int M, int N, int K)
{
    cutlass::gemm::GemmCoord problem_size(M, N, K);
    typename Fam::EVTScaledBias::Arguments cb_args{
        {
            {
                {
                    {},
                    {x_scale, 0.0f, {_1{}, _0{}, int32_t(M)}},
                    {}
                },
                {w_scale, 0.0f, {_0{}, _1{}, int32_t(N)}},
                {}
            },
            {bias_f32, 0.0f, {_0{}, _1{}, int32_t(N)}},
            {}
        },
        {reinterpret_cast<typename Fam::ElementD*>(D), {int64_t(N), _1{}, int64_t(M) * N}}
    };

    typename Fam::DeviceScaledBias::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        problem_size,
        1,
        cb_args,
        A, B, nullptr, nullptr,
        int64_t(M) * K, int64_t(N) * K, 0, 0,
        K, K, 0, 0);

    typename Fam::DeviceScaledBias gemm;
    cutlass::Status st = gemm.can_implement(args);
    if (st != cutlass::Status::kSuccess) return 2000 + (int)st;
    st = gemm.initialize(args, ctx->cublas_workspace, ctx->compute_stream);
    if (st != cutlass::Status::kSuccess) return 2100 + (int)st;
    st = gemm.run(ctx->compute_stream);
    if (st != cutlass::Status::kSuccess) return 2200 + (int)st;
    return 0;
}

template <typename Fam>
int run_scaled_bias_res(
    H3Context* ctx,
    const int8_t* A, const int8_t* B,
    const float* x_scale, const float* eff_w_scale, const float* eff_bias_f32,
    const void* C_res, void* D, int M, int N, int K)
{
    cutlass::gemm::GemmCoord problem_size(M, N, K);
    typename Fam::EVTScaledBiasRes::Arguments cb_args{
        {
            {
                {
                    {
                        {},
                        {x_scale, 0.0f, {_1{}, _0{}, int32_t(M)}},
                        {}
                    },
                    {eff_w_scale, 0.0f, {_0{}, _1{}, int32_t(N)}},
                    {}
                },
                {eff_bias_f32, 0.0f, {_0{}, _1{}, int32_t(N)}},
                {}
            },
            {reinterpret_cast<typename Fam::ElementC*>(const_cast<void*>(C_res)), typename Fam::ElementC(0), {int64_t(N), _1{}, int64_t(M) * N}},
            {}
        },
        {reinterpret_cast<typename Fam::ElementD*>(D), {int64_t(N), _1{}, int64_t(M) * N}}
    };

    typename Fam::DeviceScaledBiasRes::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        problem_size,
        1,
        cb_args,
        A, B, nullptr, nullptr,
        int64_t(M) * K, int64_t(N) * K, 0, 0,
        K, K, 0, 0);

    typename Fam::DeviceScaledBiasRes gemm;
    cutlass::Status st = gemm.can_implement(args);
    if (st != cutlass::Status::kSuccess) return 2000 + (int)st;
    st = gemm.initialize(args, ctx->cublas_workspace, ctx->compute_stream);
    if (st != cutlass::Status::kSuccess) return 2100 + (int)st;
    st = gemm.run(ctx->compute_stream);
    if (st != cutlass::Status::kSuccess) return 2200 + (int)st;
    return 0;
}

} // namespace

extern "C" {

// D[M, N] (bf16) = (A_i8[M, K] @ B_i8[N, K]^T) * x_scale[M] * w_scale[N]
int h3_cutlass_int8_gemm_bf16(
    H3Context* ctx,
    const void* A_i8, const void* B_i8,
    const float* x_scale, const float* w_scale,
    void* D_bf16,
    int M, int N, int K)
{
    if (M >= 512 && N >= 2048) {
        return run_scaled<FamLarge>(ctx, (const int8_t*)A_i8, (const int8_t*)B_i8, x_scale, w_scale, D_bf16, M, N, K);
    } else {
        return run_scaled<FamMed>(ctx, (const int8_t*)A_i8, (const int8_t*)B_i8, x_scale, w_scale, D_bf16, M, N, K);
    }
}

// D[M, N] (bf16) = C_res[M, N] + (A_i8[M, K] @ B_i8[N, K]^T) * x_scale[M] * eff_col_scale[N]
// Supports C_res == D_bf16 for zero-allocation in-place gated residual accumulation!
int h3_cutlass_int8_gemm_res_bf16(
    H3Context* ctx,
    const void* A_i8, const void* B_i8,
    const float* x_scale, const float* eff_col_scale,
    const void* C_res_bf16, void* D_bf16,
    int M, int N, int K)
{
    if (M >= 512 && N >= 2048) {
        return run_scaled_res<FamLarge>(ctx, (const int8_t*)A_i8, (const int8_t*)B_i8, x_scale, eff_col_scale, C_res_bf16, D_bf16, M, N, K);
    } else {
        return run_scaled_res<FamMed>(ctx, (const int8_t*)A_i8, (const int8_t*)B_i8, x_scale, eff_col_scale, C_res_bf16, D_bf16, M, N, K);
    }
}

// D[M, N] (f16) = (A_i8[M, K] @ B_i8[N, K]^T) * x_scale[M] * w_scale[N]
int h3_cutlass_int8_gemm_f16(
    H3Context* ctx,
    const void* A_i8, const void* B_i8,
    const float* x_scale, const float* w_scale,
    void* D_f16,
    int M, int N, int K)
{
    if (M >= 512 && N >= 2048) {
        return run_scaled<FamLargeF16>(ctx, (const int8_t*)A_i8, (const int8_t*)B_i8, x_scale, w_scale, D_f16, M, N, K);
    } else {
        return run_scaled<FamMedF16>(ctx, (const int8_t*)A_i8, (const int8_t*)B_i8, x_scale, w_scale, D_f16, M, N, K);
    }
}

// D[M, N] (f16) = (A_i8[M, K] @ B_i8[N, K]^T) * x_scale[M] * w_scale[N] + bias_f32[N]
int h3_cutlass_int8_gemm_bias_f16(
    H3Context* ctx,
    const void* A_i8, const void* B_i8,
    const float* x_scale, const float* w_scale, const float* bias_f32,
    void* D_f16,
    int M, int N, int K)
{
    if (M >= 512 && N >= 2048) {
        return run_scaled_bias<FamLargeF16>(ctx, (const int8_t*)A_i8, (const int8_t*)B_i8, x_scale, w_scale, bias_f32, D_f16, M, N, K);
    } else {
        return run_scaled_bias<FamMedF16>(ctx, (const int8_t*)A_i8, (const int8_t*)B_i8, x_scale, w_scale, bias_f32, D_f16, M, N, K);
    }
}

// D[M, N] (f16) = C_res[M, N] + (A_i8[M, K] @ B_i8[N, K]^T) * x_scale[M] * eff_w_scale[N] + eff_bias_f32[N]
int h3_cutlass_int8_gemm_bias_res_f16(
    H3Context* ctx,
    const void* A_i8, const void* B_i8,
    const float* x_scale, const float* eff_w_scale, const float* eff_bias_f32,
    const void* C_res_f16, void* D_f16,
    int M, int N, int K)
{
    if (M >= 512 && N >= 2048) {
        return run_scaled_bias_res<FamLargeF16>(ctx, (const int8_t*)A_i8, (const int8_t*)B_i8, x_scale, eff_w_scale, eff_bias_f32, C_res_f16, D_f16, M, N, K);
    } else {
        return run_scaled_bias_res<FamMedF16>(ctx, (const int8_t*)A_i8, (const int8_t*)B_i8, x_scale, eff_w_scale, eff_bias_f32, C_res_f16, D_f16, M, N, K);
    }
}

} // extern "C"
