#include "fattn-ck.cuh"

#if defined(GGML_HIP_CK_FA)

#ifdef RDNA
#undef RDNA
#endif

#include "ck_tile/ops/fmha/block/variants.hpp"
#include "fmha_fwd.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

using ck_fmha_dtype = FmhaFwdFp16;
using ck_fmha_block_tile = ck_tile::sequence<128, 128, 64, 128, 128, 128>;
using ck_fmha_shape = ck_tile::TileFmhaShape<
    ck_fmha_block_tile,
    ck_tile::sequence<8, 1, 1>,
    ck_tile::sequence<16, 16, 16>,
    ck_tile::sequence<8, 1, 1>,
    ck_tile::sequence<16, 16, 16>,
    true,
    false>;
using ck_fmha_traits = ck_tile::TileFmhaTraits<
    true,
    true,
    true,
    true,
    false,
    ck_tile::BlockAttentionBiasEnum::NO_BIAS,
    false,
    false,
    false,
    ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
    4,
    false,
    false>;
using ck_fmha_variant = ck_tile::ComposedAttention<false, CK_TILE_FMHA_FWD_FAST_EXP2>;
using ck_fmha_mask = ck_tile::SimplifiedGenericAttentionMask<false>;
using ck_fmha_problem = ck_tile::BlockFmhaPipelineProblem<
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::QDataType,
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::KDataType,
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::VDataType,
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::SaccDataType,
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::SMPLComputeDataType,
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::BiasDataType,
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::RandValOutputDataType,
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::LSEDataType,
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::PDataType,
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::OaccDataType,
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::ODataType,
    ck_fmha_shape,
    false,
    ck_fmha_variant,
    ck_fmha_mask,
    false,
    ck_fmha_traits,
    false,
    false>;
using ck_fmha_pipeline = ck_tile::BlockFmhaPipelineQRKSVSHpad<ck_fmha_problem>;
using ck_fmha_epilogue = ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::OaccDataType,
    typename FmhaFwdTypeConfig<ck_fmha_dtype>::ODataType,
    true,
    true>>;
using ck_fmha_kernel = ck_tile::FmhaFwdKernel<ck_fmha_pipeline, ck_fmha_epilogue>;

__global__ void ck_fa_convert_f32_to_f16(const float * src, half * dst, size_t count) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        dst[index] = __float2half_rn(src[index]);
    }
}

__global__ void ck_fa_convert_f16_to_f32(const half * src, float * dst, size_t count) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        dst[index] = __half2float(src[index]);
    }
}

bool ck_fa_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_HIP_CK_FA");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool ck_fa_matches(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    if (q == nullptr || k == nullptr || v == nullptr || dst->src[3] != nullptr || dst->src[4] != nullptr || dst->src[5] != nullptr) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (q->ne[0] != 72 || q->ne[1] != 4096 || q->ne[2] != 16 || q->ne[3] != 1 ||
        k->ne[0] != 72 || k->ne[1] != 4096 || k->ne[2] != 16 || k->ne[3] != 1 ||
        v->ne[0] != 72 || v->ne[1] != 4096 || v->ne[2] != 16 || v->ne[3] != 1 ||
        dst->ne[0] != 72 || dst->ne[1] != 16 || dst->ne[2] != 4096 || dst->ne[3] != 1) {
        return false;
    }

    const auto has_supported_kv_layout = [](const ggml_tensor * tensor) {
        return tensor->nb[0] == sizeof(half) &&
            ((tensor->nb[1] == 72 * sizeof(half) && tensor->nb[2] == 4096 * 72 * sizeof(half)) ||
             (tensor->nb[1] == 16 * 72 * sizeof(half) && tensor->nb[2] == 72 * sizeof(half)));
    };

    if (q->nb[0] != sizeof(float) || q->nb[1] != 16 * 72 * sizeof(float) || q->nb[2] != 72 * sizeof(float) ||
        !has_supported_kv_layout(k) || !has_supported_kv_layout(v) ||
        dst->nb[0] != sizeof(float) || dst->nb[1] != 72 * sizeof(float) || dst->nb[2] != 16 * 72 * sizeof(float)) {
        return false;
    }

    float scale = 0.0f;
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    std::memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    return std::fabs(scale - 1.0f / std::sqrt(72.0f)) < 1.0e-6f && max_bias == 0.0f && logit_softcap == 0.0f;
}

} // namespace

bool ggml_cuda_flash_attn_ext_ck(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ck_fa_enabled() || !ck_fa_matches(dst)) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return false;
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        std::fprintf(stderr, "ggml_hip: using CK Flash Attention for Qwen vision D72/S4096/H16\n");
    }

    constexpr size_t count = size_t(72) * 4096 * 16;
    constexpr int threads = 256;
    constexpr int blocks = int((count + threads - 1) / threads);
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<half> q_f16(ctx.pool(), count);
    ggml_cuda_pool_alloc<half> o_f16(ctx.pool(), count);

    ck_fa_convert_f32_to_f16<<<blocks, threads, 0, stream>>>(
        (const float *) dst->src[0]->data, q_f16.get(), count);
    CUDA_CHECK(cudaGetLastError());

    fmha_fwd_args args{};
    args.q_ptr = q_f16.get();
    args.k_ptr = dst->src[1]->data;
    args.v_ptr = dst->src[2]->data;
    args.o_ptr = o_f16.get();
    args.seqlen_q = 4096;
    args.seqlen_k = 4096;
    args.batch = 1;
    args.max_seqlen_q = 4096;
    args.hdim_q = 72;
    args.hdim_v = 72;
    args.nhead_q = 16;
    args.nhead_k = 16;
    args.num_head_q_total = 16;
    args.scale_s = 1.0f / std::sqrt(72.0f);
    args.stride_q = 16 * 72;
    args.nhead_stride_q = 72;
    args.batch_stride_q = 16 * 4096 * 72;
    args.stride_k = dst->src[1]->nb[1] / sizeof(half);
    args.nhead_stride_k = dst->src[1]->nb[2] / sizeof(half);
    args.batch_stride_k = dst->src[1]->nb[3] / sizeof(half);
    args.stride_v = dst->src[2]->nb[1] / sizeof(half);
    args.nhead_stride_v = dst->src[2]->nb[2] / sizeof(half);
    args.batch_stride_v = dst->src[2]->nb[3] / sizeof(half);
    args.stride_o = 16 * 72;
    args.nhead_stride_o = 72;
    args.batch_stride_o = 16 * 4096 * 72;
    args.window_size_left = -1;
    args.window_size_right = -1;
    args.drop_seed_offset = std::make_pair(uint64_t(0), uint64_t(0));

    auto [kargs, grids] = fmha_fwd_create_kargs_and_grids<ck_fmha_kernel>(args);
    if (!ck_fmha_kernel::IsSupportedArgument(kargs)) {
        return false;
    }
    const dim3 block = ck_fmha_kernel::BlockSize();
    const ck_tile::stream_config config{stream, false};
    ck_tile::launch_kernel(config,
        ck_tile::make_kernel<ck_fmha_kernel::kBlockPerCu, ck_tile::gfx117_t>(ck_fmha_kernel{}, grids, block, 0, kargs));

    ck_fa_convert_f16_to_f32<<<blocks, threads, 0, stream>>>(
        o_f16.get(), (float *) dst->data, count);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else

bool ggml_cuda_flash_attn_ext_ck(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

#endif
