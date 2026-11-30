#include "norm.cuh"
#include <cstdint>

template <int block_size>
static __global__ void norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = (xc[col] - mean) * inv_std;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

// MMVQ's q8_1 copy of 4 values as quantize_q8_1 makes it: 8 lanes hold a 32-value block, all must be active
static __device__ __forceinline__ void rms_norm_store_q8_1(block_q8_1 * y, const int i, const float4 v) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = warp_reduce_max<8>(amax);
    const float d = amax / 127.0f;
    char4 q;
    q.x = amax == 0.0f ? 0 : roundf(v.x / d);
    q.y = amax == 0.0f ? 0 : roundf(v.y / d);
    q.z = amax == 0.0f ? 0 : roundf(v.z / d);
    q.w = amax == 0.0f ? 0 : roundf(v.w / d);
    // The integer reduction ignores the width on Ampere and newer GPUs.
    const float sum = warp_reduce_sum<8>(float(q.x + q.y + q.z + q.w));
    ((char4 *) y[i/8].qs)[i % 8] = q;
    if (i % 8 == 0) {
        y[i/8].ds = make_half2(d, d * sum);
    }
}

// The identity-comb hyper-connection combine of one token, gated (see dsv4_hc_post_f32), followed by the RMS norm of
// each stream times mul with MMVQ's q8_1 copy: block row combines stream row and normalizes it as
// rms_norm_f32<block_size, 1, true, true, false, false, true> does, from the combined values instead of loading them.
// Thread tid reads and writes the values 4*tid ... 4*tid + 3 of its stream only, so dst may be residual.
template <int block_size>
static __global__ void hc_post_rms_norm_f32(
        const float * x, const float * residual, const float * post, float * post_dst, float * dst,
        const float * mul, block_q8_1 * q8_1, const int ncols, const int64_t sr1, const int64_t sp0,
        const int64_t sd1, const int64_t mul_stride_row, const float gate_scale_in, const float gate_scale_out,
        const float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    float p = post[row*sp0];
    p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));

    const int ncols4 = ncols / 4;
    float4    xs     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float     tmp    = 0.0f;
    if (tid < ncols4) {
        const float4 xv = ((const float4 *) x)[tid];
        const float4 rv = ((const float4 *) (residual + row*sr1))[tid];
        xs.x = xv.x * p;
        xs.x += rv.x;
        xs.y = xv.y * p;
        xs.y += rv.y;
        xs.z = xv.z * p;
        xs.z += rv.z;
        xs.w = xv.w * p;
        xs.w += rv.w;
        ((float4 *) (post_dst + row*sd1))[tid] = xs;
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    if (tid < ncols4) {
        float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = ((const float4 *) (mul + row*mul_stride_row))[tid];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        ((float4 *) (dst + row*ncols))[tid] = r;
        rms_norm_store_q8_1(q8_1 + row*(ncols/QK8_1), tid, r);
    }
}

template <int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false,
          bool do_q8_1 = false>
static __global__ void rms_norm_f32(const float * x,
                                    float *       dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f,
                                    block_q8_1 *  q8_1                 = nullptr) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");
    static_assert(!do_q8_1 || (do_vec && block_size % 8 == 0), "the q8_1 copy needs 8 lanes per 32-value block");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const float * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                const float4 * x4     = (const float4 *) xc;
                const float4 * mul4   = (const float4 *) mulc;
                const float4 * add4   = (const float4 *) addc;
                float4 *       dst4   = (float4 *) dstc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = x4[i];
                        tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                        if constexpr (do_multiply) {
                            const float4 m = mul4[i];
                            r.x *= m.x;
                            r.y *= m.y;
                            r.z *= m.z;
                            r.w *= m.w;
                        }
                        if constexpr (do_add) {
                            const float4 a = add4[i];
                            r.x += a.x;
                            r.y += a.y;
                            r.z += a.z;
                            r.w += a.w;
                        }
                        if constexpr (do_scale) {
                            r.x *= scale_out;
                            r.y *= scale_out;
                            r.z *= scale_out;
                            r.w *= scale_out;
                        }
                        dst4[i] = r;

                        if constexpr (do_q8_1) {
                            // ncols is a multiple of MATRIX_ROW_PADDING: every block is whole and unpadded
                            rms_norm_store_q8_1(q8_1 + ((sample*nchannels + channel)*nrows + row)*(ncols/QK8_1), i, r);
                        }
                    }
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = xc[col];
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        dstc[col]         = scale * xc[col] * mulc[mul_col] + addc[add_col];
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        dstc[col]         = scale * xc[col] * mulc[mul_col];
                    } else if constexpr (do_scale) {
                        dstc[col] = scale_out * (scale * xc[col]);
                    } else {
                        dstc[col] = scale * xc[col];
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// rms_norm(x)*w1 + res -> dst_add, then rms_norm(dst_add)*w2 -> dst_out, one block per row (contiguous F32, ncols % 4 == 0)
template <int block_size, int vpt, bool do_q8_1 = false>
static __global__ void rms_norm_add_rms_f32(const float * x,  const float * w1, const float * res, const float * w2,
                                            float * dst_add, float * dst_out,
                                            const int ncols, const int64_t stride_x, const int64_t stride_res,
                                            const float eps1, const float eps2, block_q8_1 * q8_1 = nullptr) {
    static_assert(!do_q8_1 || block_size % 8 == 0, "the q8_1 copy needs 8 lanes per 32-value block");
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const int      ncols4 = ncols / 4;
    const float4 * x4     = (const float4 *) (x   + row*stride_x);
    const float4 * res4   = (const float4 *) (res + row*stride_res);
    const float4 * w14    = (const float4 *) w1;
    const float4 * w24    = (const float4 *) w2;
    float4 *       add4   = (float4 *) (dst_add + (int64_t) row*ncols);
    float4 *       out4   = (float4 *) (dst_out + (int64_t) row*ncols);

    float4 xs[vpt];
    float  tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            xs[k] = x4[i];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale1 = rsqrtf(tmp / ncols + eps1);

    float tmp2 = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            const float4 m = w14[i];
            const float4 a = res4[i];
            float4 r = make_float4(scale1*xs[k].x*m.x + a.x, scale1*xs[k].y*m.y + a.y,
                                   scale1*xs[k].z*m.z + a.z, scale1*xs[k].w*m.w + a.w);
            add4[i]  = r;
            xs[k]    = r;
            tmp2    += r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
        }
    }

    if constexpr (block_size > WARP_SIZE) {
        // s_sum is reused by the second reduction
        __syncthreads();
    }
    tmp2 = block_reduce<block_reduce_method::SUM, block_size>(tmp2, s_sum);
    const float scale2 = rsqrtf(tmp2 / ncols + eps2);

#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            const float4 m = w24[i];
            const float4 r = make_float4(scale2*xs[k].x*m.x, scale2*xs[k].y*m.y, scale2*xs[k].z*m.z, scale2*xs[k].w*m.w);
            out4[i] = r;
            if constexpr (do_q8_1) {
                // ncols is a multiple of MATRIX_ROW_PADDING: every block is whole and unpadded
                rms_norm_store_q8_1(q8_1 + (int64_t) row*(ncols/QK8_1), i, r);
            }
        }
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum(sum_xx);
    sum_xg = warp_reduce_sum(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

static void norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float2): 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

#define RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_f32<BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, DO_Q8_1>, launch_params, \
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out, q8_1); \
    } while (0)

template <bool do_multiply, bool do_add, bool do_scale>
static bool rms_norm_f32_dispatch(
        const dim3     blocks_num,
        const ggml_tensor * x_t,   float * dst,   const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const float scale_out = 1.0f, block_q8_1 * q8_1 = nullptr) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    const float * x   = (const float *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const float * add = add_t ? (const float *) add_t->data : nullptr;

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    bool vec = ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst & 15) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 16);
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 16);
    }

    const int n4 = ncols / 4;
    if constexpr (do_multiply && !do_add && !do_scale) {
        // also write MMVQ's q8_1 copy of dst: whole 32-value blocks without padding, 8 lanes each
        if (q8_1 && vec && ncols % MATRIX_ROW_PADDING == 0 && n4 <= 4096) {
#define DO_Q8_1 true
            if (n4 <= 128) {
                RMS_NORM_LAUNCH(128,  1, true);
            } else if (n4 <= 256) {
                RMS_NORM_LAUNCH(256,  1, true);
            } else if (n4 <= 512) {
                RMS_NORM_LAUNCH(512,  1, true);
            } else if (n4 <= 1024) {
                RMS_NORM_LAUNCH(1024, 1, true);
            } else {
                RMS_NORM_LAUNCH(1024, 4, true);
            }
#undef DO_Q8_1
            return true;
        }
    }
#define DO_Q8_1 false
    if (vec) {
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            RMS_NORM_LAUNCH(1024, 1, true);
        } else if (n4 <= 4096) {
            RMS_NORM_LAUNCH(1024, 4, true);
        } else {
            RMS_NORM_LAUNCH(1024, 1, false);
        }
    } else if (ncols < 1024) {
        RMS_NORM_LAUNCH(256,  1, false);
    } else {
        RMS_NORM_LAUNCH(1024, 1, false);
    }
#undef DO_Q8_1
    return false;
}
#undef RMS_NORM_LAUNCH

template <bool do_scale = false>
static void rms_norm_f32_cuda(
        const ggml_tensor * x_t, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out);
}

static bool rms_norm_mul_f32_cuda(const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  float             * dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream,
                                  block_q8_1 *   q8_1 = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        rms_norm_f32_cuda(x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return false;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (add_t == nullptr) {
        return rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream, 1.0f, q8_1);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            add_t, add_stride_row, add_stride_channel, add_stride_sample,
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
    }
    return false;
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

bool ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
                                 block_q8_1 * q8_1) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_d = (float *) mul_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    return rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                                 ne00, ne01, ne02, ne03,
                                 /*s00*/ s01, s02, s03,
                                 /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                                 mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                                 /*add_s00*/ 0, 0, 0,
                                 0, 0, 0, 0,
                                 eps, stream, q8_1);
}

static bool ggml_cuda_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

bool ggml_cuda_hc_post_rms_norm_supported(const ggml_tensor * post, const ggml_tensor * gate_scale_in,
                                          const float * post_data, const ggml_tensor * rms, const ggml_tensor * mul) {
    if (gate_scale_in == nullptr || post->src[3] != nullptr || rms->src[0] != post) {
        return false;
    }
    const ggml_tensor * x        = post->src[0];
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * p        = gate_scale_in->src[0];
    const ggml_tensor * mul_src  = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t ncols = post->ne[0];
    const int64_t hc    = residual->ne[1];
    if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || p->type != GGML_TYPE_F32 ||
            post->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || mul_src->type != GGML_TYPE_F32) {
        return false;
    }
    // one token, contiguous rows, the shapes of the separate ops
    if (x->ne[1] != 1 || residual->ne[2] != 1 || post->ne[1] != hc || ggml_nrows(post) != hc ||
            x->nb[0] != sizeof(float) || residual->nb[0] != sizeof(float) || post->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, post) || ggml_nrows(rms) != hc) {
        return false;
    }
    if (mul_src->ne[0] != ncols || (mul_src->ne[1] != hc && mul_src->ne[1] != 1) || ggml_nrows(mul_src) != mul_src->ne[1] ||
            mul_src->nb[0] != sizeof(float)) {
        return false;
    }
    // the configuration rms_norm_f32_dispatch picks for the RMS_NORM + MUL fusion with the q8_1 copy
    const int64_t n4 = ncols / 4;
    if (ncols % MATRIX_ROW_PADDING != 0 || n4 <= 512 || n4 > 1024 || ((uintptr_t) mul->data & 15) != 0 ||
            !ggml_cuda_is_aligned(post, 16) || !ggml_cuda_is_aligned(mul_src, 16) || !ggml_cuda_is_aligned(x, 16) ||
            !ggml_cuda_is_aligned(residual, 16) || residual->nb[1] % 16 != 0 || post->nb[1] % 16 != 0) {
        return false;
    }
    // the norm is written while other blocks still read the inputs of the combine (post_data in place of p), except
    // where each block reads it, the same stream of residual
    const bool on_residual = mul->data == residual->data && residual->nb[1] == ncols*sizeof(float);
    return !ggml_cuda_ranges_overlap(mul, x) && (on_residual || !ggml_cuda_ranges_overlap(mul, residual)) &&
        (post_data != nullptr || !ggml_cuda_ranges_overlap(mul, p)) && !ggml_cuda_ranges_overlap(mul, post);
}

void ggml_cuda_op_hc_post_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * post,
                                   const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out,
                                   const float * post_data, const ggml_tensor * rms, ggml_tensor * mul,
                                   block_q8_1 * q8_1) {
    const ggml_tensor * x        = post->src[0];
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * p        = gate_scale_in->src[0];
    const ggml_tensor * mul_src  = mul->src[0] == rms ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));

    const int     ncols = post->ne[0];
    const int64_t hc    = residual->ne[1];

    const int64_t mul_stride_row = mul_src->ne[1] == 1 ? 0 : mul_src->nb[1] / sizeof(float);
    constexpr int block_size = 1024;
    hc_post_rms_norm_f32<block_size><<<hc, block_size, (block_size/WARP_SIZE)*sizeof(float), ctx.stream()>>>(
        (const float *) x->data, (const float *) residual->data, post_data ? post_data : (const float *) p->data,
        (float *) post->data, (float *) mul->data, (const float *) mul_src->data, q8_1, ncols,
        residual->nb[1] / sizeof(float), p->nb[0] / sizeof(float), post->nb[1] / sizeof(float), mul_stride_row,
        ggml_get_op_params_f32(gate_scale_in, 0), ggml_get_op_params_f32(gate_scale_out, 0), eps);
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float *      dst_d  = (float *) add_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_mul_f32_cuda(rms_norm_src, mul_src,add_src,dst_d,
                          ne00,ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ add_s01, add_s02, add_s03,
                          add_ncols, add_nrows, add_nchannels, add_nsamples,
                          eps, stream);
}

bool ggml_cuda_op_rms_norm_fused_add_rms(ggml_backend_cuda_context & ctx,
                                         ggml_tensor *               rms1,
                                         ggml_tensor *               mul1,
                                         ggml_tensor *               add,
                                         ggml_tensor *               rms2,
                                         ggml_tensor *               mul2,
                                         block_q8_1 *                q8_1) {
    const ggml_tensor * x = rms1->src[0];
    const ggml_tensor * w1 = mul1->src[0] == rms1 ? mul1->src[1] : mul1->src[0];
    const ggml_tensor * res = add->src[0] == mul1 ? add->src[1] : add->src[0];
    const ggml_tensor * w2 = mul2->src[0] == rms2 ? mul2->src[1] : mul2->src[0];

    float eps1 = 0.0f;
    float eps2 = 0.0f;
    memcpy(&eps1, rms1->op_params, sizeof(float));
    memcpy(&eps2, rms2->op_params, sizeof(float));

    GGML_ASSERT(x->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 && w1->type == GGML_TYPE_F32 && w2->type == GGML_TYPE_F32);

    const int     ncols = x->ne[0];
    const int64_t nrows = ggml_nrows(x);
    GGML_ASSERT(ncols % 4 == 0 && x->nb[0] == sizeof(float) && res->nb[0] == sizeof(float));

    const int64_t stride_x   = x->nb[1]   / sizeof(float);
    const int64_t stride_res = res->nb[1] / sizeof(float);

    cudaStream_t stream = ctx.stream();

    const int n4 = ncols / 4;
    const dim3 blocks_num(nrows, 1, 1);

#define RMS_ADD_RMS_LAUNCH(BLOCK_SIZE, VPT) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_add_rms_f32<BLOCK_SIZE, VPT, DO_Q8_1>, launch_params, \
            (const float *) x->data, (const float *) w1->data, (const float *) res->data, (const float *) w2->data, \
            (float *) add->data, (float *) mul2->data, ncols, stride_x, stride_res, eps1, eps2, q8_1); \
    } while (0)

    // also write MMVQ's q8_1 copy of mul2: whole 32-value blocks without padding, 8 lanes each
    if (q8_1 && ncols % MATRIX_ROW_PADDING == 0 && n4 <= 4096) {
#define DO_Q8_1 true
        if (n4 <= 128) {
            RMS_ADD_RMS_LAUNCH(128, 1);
        } else if (n4 <= 256) {
            RMS_ADD_RMS_LAUNCH(256, 1);
        } else if (n4 <= 512) {
            RMS_ADD_RMS_LAUNCH(512, 1);
        } else if (n4 <= 1024) {
            RMS_ADD_RMS_LAUNCH(1024, 1);
        } else {
            RMS_ADD_RMS_LAUNCH(1024, 4);
        }
#undef DO_Q8_1
        return true;
    }

#define DO_Q8_1 false

    if (n4 <= 32) {
        RMS_ADD_RMS_LAUNCH(32, 1);
    } else if (n4 <= 128) {
        RMS_ADD_RMS_LAUNCH(128, 1);
    } else if (n4 <= 256) {
        RMS_ADD_RMS_LAUNCH(256, 1);
    } else if (n4 <= 512) {
        RMS_ADD_RMS_LAUNCH(512, 1);
    } else if (n4 <= 1024) {
        RMS_ADD_RMS_LAUNCH(1024, 1);
    } else {
        GGML_ASSERT(n4 <= 4096);
        RMS_ADD_RMS_LAUNCH(1024, 4);
    }
#undef DO_Q8_1
#undef RMS_ADD_RMS_LAUNCH
    return false;
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

// block_q8_1_mmq with the D4 layout
struct rms_norm_q8_1_mmq_d4 {
    float  d4[4];
    int8_t qs[128];
};
static_assert(sizeof(rms_norm_q8_1_mmq_d4) == 144, "unexpected block_q8_1_mmq size");

// One token of the Qwen HC norm: 4 streams of 2560. The normalized values stay in shared memory
// for the 4-row inject dot, so that matmul does not read the 84 MB activation again.
// q8, if not null: also the MMQ q8_1 copy of xn with the D4 layout, as quantize_mmq_q8_1 writes it.
static __global__ void rms_norm_hc_inject_f32(
        const float * __restrict__ x,
        const float * __restrict__ gamma,
        const float * __restrict__ w,
        float * __restrict__ xn,
        float * __restrict__ inj,
        rms_norm_q8_1_mmq_d4 * __restrict__ q8,
        int n_tokens, float eps, float scale_s, float scale_b) {
    constexpr int n_embd = 2560;
    constexpr int hc     = 4;
    constexpr int k      = n_embd * hc;
    constexpr int nth    = 256;

    __shared__ float vals[k];
    __shared__ float red[nth];

    const int token = blockIdx.x;
    const int tid   = threadIdx.x;
    if (token >= n_tokens) {
        return;
    }

    const float * x_t = x + (int64_t) token * k;
    float *       y_t = xn + (int64_t) token * k;

    for (int s = 0; s < hc; ++s) {
        float ss = 0.0f;
        for (int i = tid; i < n_embd; i += nth) {
            const float v = x_t[s * n_embd + i];
            ss += v * v;
        }
        red[tid] = ss;
        __syncthreads();
        for (int off = nth / 2; off > 0; off >>= 1) {
            if (tid < off) {
                red[tid] += red[tid + off];
            }
            __syncthreads();
        }
        const float inv = rsqrtf(red[0] / n_embd + eps);
        for (int i = tid; i < n_embd; i += nth) {
            const float y = inv * x_t[s * n_embd + i] * gamma[s * n_embd + i];
            vals[s * n_embd + i] = y;
            y_t[s * n_embd + i]  = y;
        }
        __syncthreads();
    }

    if (q8 != nullptr) {
        // 4 values per thread, the 8 threads of 32 values share their scale
        static_assert(k % (4*nth) == 0, "every thread must take part in each shuffle");
        for (int i0 = 4*tid; i0 < k; i0 += 4*nth) {
            const float4 v = make_float4(vals[i0 + 0], vals[i0 + 1], vals[i0 + 2], vals[i0 + 3]);
            float amax = fabsf(v.x);
            amax = fmaxf(amax, fabsf(v.y));
            amax = fmaxf(amax, fabsf(v.z));
            amax = fmaxf(amax, fabsf(v.w));
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
            }
            const float d_inv = 127.0f / amax;
            char4 q;
            q.x = roundf(v.x*d_inv);
            q.y = roundf(v.y*d_inv);
            q.z = roundf(v.z*d_inv);
            q.w = roundf(v.w*d_inv);

            rms_norm_q8_1_mmq_d4 & yb = q8[(int64_t) (i0/128)*n_tokens + token];
            const int iqs = i0 % 128;
            ((char4 *) yb.qs)[iqs/4] = q;
            if (iqs % 32 == 0) {
                yb.d4[iqs/32] = 1.0f / d_inv;
            }
        }
    }

    float dot[hc] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = tid; i < k; i += nth) {
        const float y = vals[i];
#pragma unroll
        for (int r = 0; r < hc; ++r) {
            dot[r] += y * w[r * k + i];
        }
    }
#pragma unroll
    for (int r = 0; r < hc; ++r) {
        red[tid] = dot[r];
        __syncthreads();
        for (int off = nth / 2; off > 0; off >>= 1) {
            if (tid < off) {
                red[tid] += red[tid + off];
            }
            __syncthreads();
        }
        if (tid == 0) {
            inj[(int64_t) token * hc + r] = scale_s * red[0] + scale_b;
        }
        __syncthreads();
    }
}

void ggml_cuda_op_rms_norm_hc_inject(ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms, const ggml_tensor * mul, const ggml_tensor * mm, const ggml_tensor * scale, void * q8_1) {
    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    const float scale_s = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    const float scale_b = scale ? ggml_get_op_params_f32(scale, 1) : 0.0f;
    const ggml_tensor * dst_inj = scale ? scale : mm;

    const int n_tokens = (int) rms->ne[2];
    const dim3 block(256, 1, 1);
    const dim3 grid(n_tokens, 1, 1);
    const ggml_cuda_kernel_launch_params launch = ggml_cuda_kernel_launch_params(grid, block, 0, ctx.stream());
    ggml_cuda_kernel_launch(rms_norm_hc_inject_f32, launch,
            (const float *) rms->src[0]->data, (const float *) mul->src[1]->data, (const float *) mm->src[0]->data,
            (float *) mul->data, (float *) dst_inj->data, (rms_norm_q8_1_mmq_d4 *) q8_1,
            n_tokens, eps, scale_s, scale_b);
}
