#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

#if GGML_HIP_RDNA4M_SSM_CONV
template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t, bool multi_slot = false>
static __global__ void ssm_conv_dual_reg_f32(
        const char * __restrict__ s_ptr, const size_t s_nb0, const size_t s_nb1, const size_t s_nb2,
        const char * __restrict__ x_ptr, const size_t x_nb0, const size_t x_nb1, const size_t x_nb2,
        const char * __restrict__ w_ptr, const size_t w_nb1,
        const float * __restrict__ bias,
        char * __restrict__ dst_ptr, const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2,
        char * __restrict__ cell_ptr, const size_t cell_nb1,
        const int64_t n_t,
        const int64_t n_state_slots = 0, const size_t state_slot_nb1 = 0, const size_t state_chan_nb2 = 0) {
    const int     tid       = threadIdx.x;
    const int     bidx      = blockIdx.x;
    const int     bidy      = blockIdx.y;
    const int     bidz      = blockIdx.z;
    const size_t  ch        = (size_t)bidy * split_d_inner + (size_t)tid;
    const int64_t t0        = (int64_t)bidz * split_n_t;
    const int64_t local_n_t = min(split_n_t, n_t - t0);
    if (local_n_t <= 0) {
        return;
    }

    const char *  s_ch  = s_ptr   + (size_t)bidx * s_nb2   + ch * s_nb1;
    const char *  x_ch  = x_ptr   + (size_t)bidx * x_nb2   + ch * x_nb1;
    const float * w_row = (const float *)(w_ptr + ch * w_nb1);
    char *        y_ch  = dst_ptr + (size_t)bidx * dst_nb2 + ch * dst_nb0;

    float w[d_conv];
#pragma unroll
    for (size_t j = 0; j < d_conv; ++j) {
        w[j] = w_row[j];
    }
    const float b = bias != nullptr ? bias[ch] : 0.0f;

    constexpr int64_t n_hist = (int64_t)(d_conv - 1);
    float hist[d_conv - 1];
#pragma unroll
    for (size_t k = 0; k < d_conv - 1; ++k) {
        const int64_t idx = t0 + (int64_t)k;
        hist[k] = (idx < n_hist)
            ? *(const float *)(s_ch + (size_t)idx * s_nb0)
            : *(const float *)(x_ch + (size_t)(idx - n_hist) * x_nb0);
    }

    if constexpr (multi_slot) {
        char * slot_base = cell_ptr + (size_t)bidx * cell_nb1 + ch * state_chan_nb2;
#pragma unroll 1
        for (int64_t i = 0; i < local_n_t; ++i) {
            const int64_t t   = t0 + i;
            const float   cur = *(const float *)(x_ch + (size_t)t * x_nb0);
            float sumf = b;
#pragma unroll
            for (size_t k = 0; k < d_conv - 1; ++k) {
                sumf = fmaf(hist[k], w[k], sumf);
            }
            sumf = fmaf(cur, w[d_conv - 1], sumf);
            *(float *)(y_ch + (size_t)t * dst_nb1) =
                apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
#pragma unroll
            for (size_t k = 0; k + 1 < d_conv - 1; ++k) {
                hist[k] = hist[k + 1];
            }
            hist[d_conv - 2] = cur;
            if (cell_ptr != nullptr && t >= n_t - n_state_slots) {
                const size_t slot = (size_t)((n_t - 1) - t);
                float * slot_out  = (float *)(slot_base + slot * state_slot_nb1);
#pragma unroll
                for (size_t k = 0; k < d_conv - 1; ++k) {
                    slot_out[k] = hist[k];
                }
            }
        }
        return;
    }

    int64_t i = 0;
#pragma unroll 1
    for (; i + 4 <= local_n_t; i += 4) {
        const float c0 = *(const float *)(x_ch + (size_t)(t0 + i + 0) * x_nb0);
        const float c1 = *(const float *)(x_ch + (size_t)(t0 + i + 1) * x_nb0);
        const float c2 = *(const float *)(x_ch + (size_t)(t0 + i + 2) * x_nb0);
        const float c3 = *(const float *)(x_ch + (size_t)(t0 + i + 3) * x_nb0);
        const float cs[4] = { c0, c1, c2, c3 };
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float sumf = b;
#pragma unroll
            for (size_t k = 0; k < d_conv - 1; ++k) {
                sumf = fmaf(hist[k], w[k], sumf);
            }
            sumf = fmaf(cs[u], w[d_conv - 1], sumf);
            *(float *)(y_ch + (size_t)(t0 + i + u) * dst_nb1) =
                apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
#pragma unroll
            for (size_t k = 0; k + 1 < d_conv - 1; ++k) {
                hist[k] = hist[k + 1];
            }
            hist[d_conv - 2] = cs[u];
        }
    }
#pragma unroll 1
    for (; i < local_n_t; ++i) {
        const float cur = *(const float *)(x_ch + (size_t)(t0 + i) * x_nb0);
        float sumf = b;
#pragma unroll
        for (size_t k = 0; k < d_conv - 1; ++k) {
            sumf = fmaf(hist[k], w[k], sumf);
        }
        sumf = fmaf(cur, w[d_conv - 1], sumf);
        *(float *)(y_ch + (size_t)(t0 + i) * dst_nb1) =
            apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
#pragma unroll
        for (size_t k = 0; k + 1 < d_conv - 1; ++k) {
            hist[k] = hist[k + 1];
        }
        hist[d_conv - 2] = cur;
    }

    if (cell_ptr != nullptr && (t0 + local_n_t == n_t)) {
        float * cell_out = (float *)(cell_ptr + (size_t)bidx * cell_nb1) + ch * (d_conv - 1);
#pragma unroll
        for (size_t k = 0; k < d_conv - 1; ++k) {
            cell_out[k] = hist[k];
        }
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_dual_smem_f32(
        const char * __restrict__ s_ptr, const size_t s_nb0, const size_t s_nb1, const size_t s_nb2,
        const char * __restrict__ x_ptr, const size_t x_nb0, const size_t x_nb1, const size_t x_nb2,
        const char * __restrict__ w_ptr, const size_t w_nb1,
        const float * __restrict__ bias,
        char * __restrict__ dst_ptr, const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2,
        char * __restrict__ cell_ptr, const size_t cell_nb1,
        const int64_t n_t) {
    const int     tid       = threadIdx.x;
    const int     bidx      = blockIdx.x;
    const int     bidy      = blockIdx.y;
    const int     bidz      = blockIdx.z;
    const int64_t t0        = (int64_t)bidz * split_n_t;
    const int64_t local_n_t = min(split_n_t, n_t - t0);
    if (local_n_t <= 0) {
        return;
    }

    constexpr int64_t n_hist      = (int64_t)(d_conv - 1);
    constexpr int     load_cols   = (int)(d_conv - 1 + split_n_t);
    constexpr int     total_elems = (int)split_d_inner * load_cols;
    const int         valid_cols  = (int)(n_hist + local_n_t);

    extern __shared__ float smem[];
    const char * s_blk = s_ptr + (size_t)bidx * s_nb2 + (size_t)bidy * split_d_inner * s_nb1;
    const char * x_blk = x_ptr + (size_t)bidx * x_nb2 + (size_t)bidy * split_d_inner * x_nb1;

    int row = tid / load_cols;
    int col = tid % load_cols;
    for (int idx = 0; idx < total_elems; idx += (int)split_d_inner) {
        if (row < (int)split_d_inner) {
            float val = 0.0f;
            if (col < valid_cols) {
                const int64_t gcol = t0 + col;
                val = (gcol < n_hist)
                    ? *(const float *)(s_blk + (size_t)row * s_nb1 + (size_t)gcol * s_nb0)
                    : *(const float *)(x_blk + (size_t)row * x_nb1 + (size_t)(gcol - n_hist) * x_nb0);
            }
            smem[row * load_cols + col] = val;
        }
        col += (int)split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - (int)split_d_inner) {
            break;
        }
    }
    __syncthreads();

    const size_t  ch    = (size_t)bidy * split_d_inner + (size_t)tid;
    const float * w_row = (const float *)(w_ptr + ch * w_nb1);
    float w[d_conv];
#pragma unroll
    for (size_t j = 0; j < d_conv; ++j) {
        w[j] = w_row[j];
    }
    const float b = bias != nullptr ? bias[ch] : 0.0f;
    char * y_ch = dst_ptr + (size_t)bidx * dst_nb2 + ch * dst_nb0;

#pragma unroll 1
    for (int64_t i = 0; i < local_n_t; ++i) {
        float sumf = b;
#pragma unroll
        for (size_t j = 0; j < d_conv; ++j) {
            sumf = fmaf(smem[tid * load_cols + i + j], w[j], sumf);
        }
        *(float *)(y_ch + (size_t)(t0 + i) * dst_nb1) =
            apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }

    if (cell_ptr != nullptr && (t0 + local_n_t == n_t)) {
        float * cell_out = (float *)(cell_ptr + (size_t)bidx * cell_nb1) + ch * (d_conv - 1);
#pragma unroll
        for (size_t k = 0; k < d_conv - 1; ++k) {
            cell_out[k] = smem[tid * load_cols + local_n_t + k];
        }
    }
}

template <bool apply_silu>
static void ssm_conv_dual_f32_cuda(
        const ggml_tensor * s_in, const ggml_tensor * x_in, const ggml_tensor * src1,
        const ggml_tensor * bias, const ggml_tensor * out,
        const ggml_cuda_ssm_conv_concat_args & concat_args, cudaStream_t stream) {
    constexpr int threads = 128;
    const int64_t nc  = src1->ne[0];
    const int64_t nr  = out->ne[0];
    const int64_t n_t = out->ne[1];
    const int64_t n_s = out->ne[2];
    GGML_ASSERT(nr % threads == 0);

    const ggml_tensor * state_dst = concat_args.state_dst;
    const bool use_multi_slot     = state_dst != nullptr && (concat_args.n_state_slots > 1 || concat_args.state_slot_nb1 != 0 ||
                                     concat_args.state_chan_nb2 != (size_t)(nc - 1) * sizeof(float));

    const char *  s_d    = (const char *)  s_in->data;
    const char *  x_d    = (const char *)  x_in->data;
    const char *  w_d    = (const char *)  src1->data;
    const float * bias_d = bias      ? (const float *) bias->data  : nullptr;
    char *        dst_d  = (char *)        out->data;
    char *        cell_d = state_dst ? (char *)        state_dst->data : nullptr;
    const size_t  cell_nb1 = state_dst ? (concat_args.state_seq_nb3 ? concat_args.state_seq_nb3 : state_dst->nb[1]) : 0;

    const bool x_chan_contig = (x_in->nb[1] == sizeof(float));

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (use_multi_slot) {
            GGML_ASSERT(n_t <= 32);
            constexpr int64_t split_n_t = 32;
            const dim3 blocks(n_s, nr / threads, 1);
            ssm_conv_dual_reg_f32<apply_silu, threads, kNC, split_n_t, true><<<blocks, threads, 0, stream>>>(
                s_d, s_in->nb[0], s_in->nb[1], s_in->nb[2],
                x_d, x_in->nb[0], x_in->nb[1], x_in->nb[2],
                w_d, src1->nb[1], bias_d,
                dst_d, out->nb[0], out->nb[1], out->nb[2],
                cell_d, cell_nb1, n_t,
                concat_args.n_state_slots, concat_args.state_slot_nb1, concat_args.state_chan_nb2);
        } else if (n_t <= 32) {
            constexpr int64_t split_n_t = 32;
            const dim3 blocks(n_s, nr / threads, 1);
            ssm_conv_dual_reg_f32<apply_silu, threads, kNC, split_n_t, false><<<blocks, threads, 0, stream>>>(
                s_d, s_in->nb[0], s_in->nb[1], s_in->nb[2],
                x_d, x_in->nb[0], x_in->nb[1], x_in->nb[2],
                w_d, src1->nb[1], bias_d,
                dst_d, out->nb[0], out->nb[1], out->nb[2],
                cell_d, cell_nb1, n_t);
        } else if (x_chan_contig) {
            constexpr int64_t split_n_t = 64;
            const dim3 blocks(n_s, nr / threads, (n_t + split_n_t - 1) / split_n_t);
            ssm_conv_dual_reg_f32<apply_silu, threads, kNC, split_n_t, false><<<blocks, threads, 0, stream>>>(
                s_d, s_in->nb[0], s_in->nb[1], s_in->nb[2],
                x_d, x_in->nb[0], x_in->nb[1], x_in->nb[2],
                w_d, src1->nb[1], bias_d,
                dst_d, out->nb[0], out->nb[1], out->nb[2],
                cell_d, cell_nb1, n_t);
        } else {
            constexpr int64_t split_n_t = 32;
            const dim3   blocks(n_s, nr / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t smem_size = (size_t)threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_dual_smem_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                s_d, s_in->nb[0], s_in->nb[1], s_in->nb[2],
                x_d, x_in->nb[0], x_in->nb[1], x_in->nb[2],
                w_d, src1->nb[1], bias_d,
                dst_d, out->nb[0], out->nb[1], out->nb[2],
                cell_d, cell_nb1, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv_fused_concat(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const ggml_cuda_ssm_conv_concat_args & concat_args,
        ggml_tensor * bias_add_node,
        ggml_tensor * silu_dst) {
    const ggml_tensor * s_in = concat_args.s_in;
    const ggml_tensor * x_in = concat_args.x_in;
    const ggml_tensor * src1 = dst->src[1];
    const bool fuse_bias     = bias_add_node != nullptr;
    const bool fuse_silu     = silu_dst != nullptr;
    GGML_ASSERT(!fuse_bias || fuse_silu);

    const ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;
    const ggml_tensor * out  = fuse_silu ? silu_dst : dst;

    GGML_ASSERT(s_in && x_in && src1 && out);
    GGML_ASSERT(s_in->type == GGML_TYPE_F32 && x_in->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) && ggml_nelements(bias) == out->ne[0]);
    }

    cudaStream_t stream = ctx.stream();
    if (fuse_silu) {
        ssm_conv_dual_f32_cuda<true>(s_in, x_in, src1, bias, out, concat_args, stream);
    } else {
        ssm_conv_dual_f32_cuda<false>(s_in, x_in, src1, bias, out, concat_args, stream);
    }
}
#endif // GGML_HIP_RDNA4M_SSM_CONV
