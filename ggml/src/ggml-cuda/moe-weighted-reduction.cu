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

// the same sums for 4 columns per thread, in the same order, the rows read 2 at a time
static __global__ void moe_weighted_reduction_f32_x4(const float4 * __restrict__ experts,
                                                     const float * __restrict__ expert_scale,
                                                     const float * __restrict__ weights,
                                                     float4 * __restrict__ dst,
                                                     const int64_t n_embd4,
                                                     const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd4) {
        return;
    }

    const uint64_t first_row = (uint64_t) token * n_expert_used;
    auto term = [&](const uint64_t row, const float4 e) {
        const float s = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float w = weights[row];
        return make_float4((e.x * s) * w, (e.y * s) * w, (e.z * s) * w, (e.w * s) * w);
    };
    float4 sum = term(first_row, experts[first_row * n_embd4 + col]);
    int expert = 1;
    for (; expert + 1 < n_expert_used; expert += 2) {
        const float4 e0 = experts[(first_row + expert)     * n_embd4 + col];
        const float4 e1 = experts[(first_row + expert + 1) * n_embd4 + col];
        const float4 t0 = term(first_row + expert, e0);
        sum.x += t0.x; sum.y += t0.y; sum.z += t0.z; sum.w += t0.w;
        const float4 t1 = term(first_row + expert + 1, e1);
        sum.x += t1.x; sum.y += t1.y; sum.z += t1.z; sum.w += t1.w;
    }
    if (expert < n_expert_used) {
        const float4 t = term(first_row + expert, experts[(first_row + expert) * n_embd4 + col]);
        sum.x += t.x; sum.y += t.y; sum.z += t.z; sum.w += t.w;
    }
    dst[token * n_embd4 + col] = sum;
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
    if (dst_q8_1 == nullptr && n_embd % 4 == 0 && (uintptr_t) experts % 16 == 0 && (uintptr_t) dst % 16 == 0) {
        constexpr int threads = 128;
        const int64_t n_embd4 = n_embd / 4;
        const dim3 blocks(n_tokens, (n_embd4 + threads - 1) / threads, 1);
        moe_weighted_reduction_f32_x4<<<blocks, threads, 0, stream>>>(
            (const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4, n_expert_used);
        return;
    }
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
                                         block_q8_1 *                dst_q8_1) {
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

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, q8_1 ? dst_q8_1 : nullptr, stream);
    CUDA_CHECK(cudaGetLastError());
    return q8_1;
}
