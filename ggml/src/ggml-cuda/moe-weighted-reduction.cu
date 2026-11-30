#include "moe-weighted-reduction.cuh"

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used,
                                                  block_q8_1 * __restrict__ dst_q8_1) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;

    if (dst_q8_1) {
        // MMVQ's q8_1 copy of dst as quantize_q8_1 makes it, one 32-value block per warp
        const float amax = warp_reduce_max<QK8_1>(fabsf(sum));
        const float d    = amax / 127.0f;
        const int8_t q   = amax == 0.0f ? 0 : roundf(sum / d);
        const int    s   = warp_reduce_sum<QK8_1>((int) q);
        block_q8_1 * y = dst_q8_1 + (token * n_embd + col) / QK8_1;
        y->qs[col % QK8_1] = q;
        if (col % QK8_1 == 0) {
            y->ds = make_half2(d, d * s);
        }
    }
}

// 4 consecutive values of an expert's row: F32, or BF16 (the MoE down products of a prompt batch)
template <typename T>
static __device__ __forceinline__ float4 moe_reduce_load4(const T * row, const int64_t col);

template <>
__device__ __forceinline__ float4 moe_reduce_load4<float>(const float * row, const int64_t col) {
    return *(const float4 *) (row + col);
}

template <>
__device__ __forceinline__ float4 moe_reduce_load4<uint16_t>(const uint16_t * row, const int64_t col) {
    const uint2 u = *(const uint2 *) (row + col);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                       __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}

// Prompt batches: 4 columns per thread, the rows of all N experts loaded before the sum. The sum is that of
// moe_weighted_reduction_f32, bit for bit: (e * s) * w rounded twice for the first expert, then fma(e * s, w, sum),
// written out because the compiler is free to contract the scalar loop differently here.
template <typename T, int N>
static __global__ void __launch_bounds__(128) moe_weighted_reduction_x4(const T * __restrict__ experts,
                                                                       const float * __restrict__ expert_scale,
                                                                       const float * __restrict__ weights,
                                                                       float * __restrict__ dst,
                                                                       const int64_t n_embd) {
    const int64_t token = blockIdx.y;
    const int64_t col   = 4 * ((int64_t) blockIdx.x * blockDim.x + threadIdx.x);
    if (col >= n_embd) {
        return;
    }
    const uint64_t row0 = (uint64_t) token * N;

    float4 e[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        e[i] = moe_reduce_load4<T>(experts + (row0 + i) * n_embd, col);
    }
    float s[N], w[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        s[i] = expert_scale != nullptr ? expert_scale[row0 + i] : 1.0f;
        w[i] = weights[row0 + i];
    }

    float4 sum;
    sum.x = __fmul_rn(__fmul_rn(e[0].x, s[0]), w[0]);
    sum.y = __fmul_rn(__fmul_rn(e[0].y, s[0]), w[0]);
    sum.z = __fmul_rn(__fmul_rn(e[0].z, s[0]), w[0]);
    sum.w = __fmul_rn(__fmul_rn(e[0].w, s[0]), w[0]);
#pragma unroll
    for (int i = 1; i < N; ++i) {
        sum.x = fmaf(__fmul_rn(e[i].x, s[i]), w[i], sum.x);
        sum.y = fmaf(__fmul_rn(e[i].y, s[i]), w[i], sum.y);
        sum.z = fmaf(__fmul_rn(e[i].z, s[i]), w[i], sum.z);
        sum.w = fmaf(__fmul_rn(e[i].w, s[i]), w[i], sum.w);
    }
    *(float4 *) (dst + token * n_embd + col) = sum;
}

// the most experts per token that the x4 kernel is instantiated for
#define MOE_WEIGHTED_REDUCTION_MAX_EXPERTS_X4 15

template <typename T, int N = MOE_WEIGHTED_REDUCTION_MAX_EXPERTS_X4>
static void launch_moe_weighted_reduction_x4(const T * experts, const float * expert_scale, const float * weights,
                                             float * dst, const int64_t n_embd, const int64_t n_tokens,
                                             const int n_expert_used, cudaStream_t stream) {
    if constexpr (N > 1) {
        if (n_expert_used < N) {
            launch_moe_weighted_reduction_x4<T, N - 1>(experts, expert_scale, weights, dst, n_embd, n_tokens,
                                                       n_expert_used, stream);
            return;
        }
        constexpr int threads = 128;
        const dim3 blocks((n_embd / 4 + threads - 1) / threads, n_tokens, 1);
        moe_weighted_reduction_x4<T, N><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd);
    } else {
        GGML_ABORT("the x4 MoE reduction needs at least 2 experts");
    }
}

// the x4 kernel takes it: a prompt batch of 2..15 experts per token, whole aligned 4-column groups
static bool moe_weighted_reduction_x4_shape(const ggml_tensor * experts, const ggml_tensor * dst) {
    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    return n_tokens >= 16 && n_embd % 4 == 0 && n_expert_used >= 2 && n_expert_used <= MOE_WEIGHTED_REDUCTION_MAX_EXPERTS_X4 &&
        ggml_is_contiguous(experts) && (uintptr_t) experts->data % 16 == 0 && (dst == nullptr || (uintptr_t) dst->data % 16 == 0);
}

bool ggml_cuda_moe_weighted_reduction_bf16_supported(const ggml_tensor * experts) {
    return moe_weighted_reduction_x4_shape(experts, nullptr);
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          block_q8_1 *  dst_q8_1,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used, dst_q8_1);
}

bool ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst,
                                         block_q8_1 *                dst_q8_1,
                                         const bool                  experts_bf16) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    // the q8_1 copy needs whole, unpadded 32-value blocks per row and 32-lane warps
    const bool q8_1 = dst_q8_1 && n_embd % MATRIX_ROW_PADDING == 0 && ggml_cuda_info().devices[ctx.device].warp_size == QK8_1;

    if (experts_bf16) {
        // the experts' rows as BF16, see ggml_cuda_moe_weighted_reduction_bf16_supported
        GGML_ASSERT(moe_weighted_reduction_x4_shape(experts, dst));
        launch_moe_weighted_reduction_x4<uint16_t>((const uint16_t *) experts->data,
            expert_scale ? (const float *) expert_scale->data : nullptr, (const float *) weights->data, (float *) dst->data,
            n_embd, n_tokens, (int) n_expert_used, stream);
        CUDA_CHECK(cudaGetLastError());
        return false;
    }

    // RDNA3.5 prompt batches without the q8_1 copy: 4 columns per thread (GGML_HIP_MOE_REDUCE_X4=0 turns it off)
    static const int env_x4 = ggml_cuda_env_switch("GGML_HIP_MOE_REDUCE_X4");
    if (!q8_1 && moe_weighted_reduction_x4_shape(experts, dst) &&
            ggml_cuda_switch_or_rdna3_5(env_x4, ggml_cuda_info().devices[ctx.device].cc)) {
        launch_moe_weighted_reduction_x4<float>((const float *) experts->data,
            expert_scale ? (const float *) expert_scale->data : nullptr, (const float *) weights->data, (float *) dst->data,
            n_embd, n_tokens, (int) n_expert_used, stream);
        CUDA_CHECK(cudaGetLastError());
        return false;
    }

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, q8_1 ? dst_q8_1 : nullptr, stream);
    CUDA_CHECK(cudaGetLastError());
    return q8_1;
}
