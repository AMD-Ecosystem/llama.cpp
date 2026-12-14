#include "norm.cuh"
#include "convert.cuh"
#include "unary.cuh"
#include <cstdint>

template <int block_size, bool do_multiply = false, bool do_add = false>
static __global__ void norm_f32(const float * x,
                                float *       dst,
                                const int     ncols,
                                const int     nchannels,
                                const int     nsamples,
                                const int64_t stride_row,
                                const int64_t stride_channel,
                                const int64_t stride_sample,
                                const float   eps,
                                const float * mul,
                                const float * add) {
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
                float v = (xc[col] - mean) * inv_std;
                if constexpr (do_multiply) {
                    v *= mul[col];
                }
                if constexpr (do_add) {
                    v += add[col];
                }
                dstc[col] = v;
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

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

template <typename T>
static __device__ __forceinline__ void rms_norm_store4(T * dst, const int i, const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const __align__(8) nv_bfloat16 v[4] = {
            ggml_cuda_cast<nv_bfloat16>(r.x), ggml_cuda_cast<nv_bfloat16>(r.y), ggml_cuda_cast<nv_bfloat16>(r.z), ggml_cuda_cast<nv_bfloat16>(r.w) };
        ggml_cuda_memcpy_1<sizeof(v)>(dst + 4*i, v);
    } else {
        ((float4 *) dst)[i] = r;
    }
}

// x and dst are float or nv_bfloat16, mul is float, add is float or the type of x
template <typename T, int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false, typename T_add = float, typename dst_t = T>
static __global__ void rms_norm_f32(const T *     x,
                                    dst_t *       dst,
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
                                    const T_add * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            dst_t   * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const T_add * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                const float4 * mul4   = (const float4 *) mulc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = rms_norm_load4(xc, i);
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
                            const float4 a = rms_norm_load4(addc, i);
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
                        if constexpr (std::is_same_v<dst_t, T>) {
                            rms_norm_store4(dstc, i, r);
                        } else {
#if defined(GGML_USE_HIP)
                            asm volatile("" : "+v"(r.x), "+v"(r.y), "+v"(r.z), "+v"(r.w));
#else
                            asm volatile("" : "+f"(r.x), "+f"(r.y), "+f"(r.z), "+f"(r.w));
#endif
                            dstc[4*i + 0] = ggml_cuda_cast<dst_t>(r.x);
                            dstc[4*i + 1] = ggml_cuda_cast<dst_t>(r.y);
                            dstc[4*i + 2] = ggml_cuda_cast<dst_t>(r.z);
                            dstc[4*i + 3] = ggml_cuda_cast<dst_t>(r.w);
                        }
                    }
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<dst_t>(scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]));
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        float value = scale * xi * mulc[mul_col];
                        if constexpr (!std::is_same_v<dst_t, T>) {
#if defined(GGML_USE_HIP)
                            asm volatile("" : "+v"(value));
#else
                            asm volatile("" : "+f"(value));
#endif
                        }
                        dstc[col] = ggml_cuda_cast<dst_t>(value);
                    } else if constexpr (do_scale) {
                        dstc[col] = ggml_cuda_cast<dst_t>(scale_out * (scale * xi));
                    } else {
                        dstc[col] = ggml_cuda_cast<dst_t>(scale * xi);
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

template <typename T>
static __device__ __forceinline__ float4 rms_norm_round_t4(const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        return make_float4(
            ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(r.x)),
            ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(r.y)),
            ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(r.z)),
            ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(r.w)));
    } else {
        return r;
    }
}

// Fused RMS_NORM(x) * mul * silu(gate) for gated RMSNorm layers (e.g. Gated Delta Net).
template <typename T, int block_size, int vpt, bool do_vec>
static __global__ void rms_norm_mul_silu_f32(const T *     x,
                                             const T *     gate,
                                             T *           dst,
                                             const int     ncols,
                                             const int     nchannels,
                                             const int     nsamples,
                                             const int64_t x_stride_row,
                                             const int64_t x_stride_channel,
                                             const int64_t x_stride_sample,
                                             const int64_t gate_stride_row,
                                             const int64_t gate_stride_channel,
                                             const int64_t gate_stride_sample,
                                             const float   eps,
                                             const float * mul,
                                             const int64_t mul_stride_row,
                                             const int64_t mul_stride_channel,
                                             const int64_t mul_stride_sample,
                                             const uint3   mul_ncols_packed,
                                             const uint3   mul_nrows_packed,
                                             const uint3   mul_nchannels_packed,
                                             const uint3   mul_nsamples_packed) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc    = x    + sample*x_stride_sample    + channel*x_stride_channel    + row*x_stride_row;
            const T * gatec = gate + sample*gate_stride_sample + channel*gate_stride_channel + row*gate_stride_row;
            T *       dstc  = dst  + ((int64_t(sample)*nchannels + channel)*nrows + row)*ncols;

            const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
            const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
            const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
            const float *  mulc        = mul + mul_sample*mul_stride_sample + mul_channel*mul_stride_channel + mul_row*mul_stride_row;

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                const float4 * mul4   = (const float4 *) mulc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = rms_norm_load4(xc, i);
                        tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        const float4 m = mul4[i];
                        const float4 g = rms_norm_load4(gatec, i);
                        const float4 r = make_float4(
                            scale*xs[k].x*m.x*ggml_cuda_op_silu_single(g.x),
                            scale*xs[k].y*m.y*ggml_cuda_op_silu_single(g.y),
                            scale*xs[k].z*m.z*ggml_cuda_op_silu_single(g.z),
                            scale*xs[k].w*m.w*ggml_cuda_op_silu_single(g.w));
                        rms_norm_store4(dstc, i, r);
                    }
                }
            } else {
                float tmp = 0.0f;

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    tmp += xi * xi;
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi      = ggml_cuda_cast<float>(xc[col]);
                    const float gi      = ggml_cuda_cast<float>(gatec[col]);
                    const int   mul_col = fastmodulo(col, mul_ncols_packed);
                    dstc[col]           = ggml_cuda_cast<T>(scale * xi * mulc[mul_col] * ggml_cuda_op_silu_single(gi));
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

// Fused [ADD(x, x_add) ->] RMS_NORM -> MUL(w1) -> ADD(res) [-> MUL(scalar)] -> RMS_NORM -> MUL(w2)
// with optional materialized residual output dst_res.
template <typename T, int block_size, int vpt, bool do_vec, typename T_add = float>
static __global__ void rms_norm_mul_add_rms_norm_mul_f32(const T *     x,
                                                         const T *     x_add,
                                                         T *           dst_res,
                                                         T *           dst_norm,
                                                         const int     ncols,
                                                         const int     nchannels,
                                                         const int     nsamples,
                                                         const int64_t x_stride_row,
                                                         const int64_t x_stride_channel,
                                                         const int64_t x_stride_sample,
                                                         const int64_t x_add_stride_row,
                                                         const int64_t x_add_stride_channel,
                                                         const int64_t x_add_stride_sample,
                                                         const float   eps1,
                                                         const float   eps2,
                                                         const float * mul1,
                                                         const int64_t mul1_stride_row,
                                                         const int64_t mul1_stride_channel,
                                                         const int64_t mul1_stride_sample,
                                                         const uint3   mul1_ncols_packed,
                                                         const uint3   mul1_nrows_packed,
                                                         const uint3   mul1_nchannels_packed,
                                                         const uint3   mul1_nsamples_packed,
                                                         const T_add * add,
                                                         const int64_t add_stride_row,
                                                         const int64_t add_stride_channel,
                                                         const int64_t add_stride_sample,
                                                         const uint3   add_ncols_packed,
                                                         const uint3   add_nrows_packed,
                                                         const uint3   add_nchannels_packed,
                                                         const uint3   add_nsamples_packed,
                                                         const float * post_scale,
                                                         const float * mul2,
                                                         const int64_t mul2_stride_row,
                                                         const int64_t mul2_stride_channel,
                                                         const int64_t mul2_stride_sample,
                                                         const uint3   mul2_ncols_packed,
                                                         const uint3   mul2_nrows_packed,
                                                         const uint3   mul2_nchannels_packed,
                                                         const uint3   mul2_nsamples_packed,
                                                         const float   scale2_out) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const float post_scale_val = post_scale ? post_scale[0] : 1.0f;

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T *     xc         = x     + sample*x_stride_sample     + channel*x_stride_channel     + row*x_stride_row;
            const T *     x_add_c    = x_add ? x_add + sample*x_add_stride_sample + channel*x_add_stride_channel + row*x_add_stride_row : nullptr;
            const int64_t dst_off    = ((int64_t(sample)*nchannels + channel)*nrows + row)*ncols;
            T *           dst_res_c  = dst_res ? dst_res + dst_off : nullptr;
            T *           dst_norm_c = dst_norm + dst_off;

            const uint32_t mul1_row     = fastmodulo(row, mul1_nrows_packed);
            const uint32_t mul1_channel = fastmodulo(channel, mul1_nchannels_packed);
            const uint32_t mul1_sample  = fastmodulo(sample, mul1_nsamples_packed);
            const float *  mul1c        = mul1 + mul1_sample*mul1_stride_sample + mul1_channel*mul1_stride_channel + mul1_row*mul1_stride_row;

            const uint32_t add_row     = fastmodulo(row, add_nrows_packed);
            const uint32_t add_channel = fastmodulo(channel, add_nchannels_packed);
            const uint32_t add_sample  = fastmodulo(sample, add_nsamples_packed);
            const T_add *  addc        = add + add_sample*add_stride_sample + add_channel*add_stride_channel + add_row*add_stride_row;

            const uint32_t mul2_row     = fastmodulo(row, mul2_nrows_packed);
            const uint32_t mul2_channel = fastmodulo(channel, mul2_nchannels_packed);
            const uint32_t mul2_sample  = fastmodulo(sample, mul2_nsamples_packed);
            const float *  mul2c        = mul2 + mul2_sample*mul2_stride_sample + mul2_channel*mul2_stride_channel + mul2_row*mul2_stride_row;

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                const float4 * mul1_4 = (const float4 *) mul1c;
                const float4 * mul2_4 = (const float4 *) mul2c;

                float4 xs[vpt];
                float  tmp1 = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 v = rms_norm_load4(xc, i);
                        if (x_add_c) {
                            const float4 vb = rms_norm_load4(x_add_c, i);
                            v = rms_norm_round_t4<T>(make_float4(v.x + vb.x, v.y + vb.y, v.z + vb.z, v.w + vb.w));
                        }
                        xs[k] = v;
                        tmp1 += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
                    }
                }
                tmp1 = block_reduce<block_reduce_method::SUM, block_size>(tmp1, s_sum);
                const float scale1 = rsqrtf(tmp1 / ncols + eps1);

                if constexpr (block_size > WARP_SIZE) {
                    __syncthreads();
                }

                float tmp2 = 0.0f;
#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        const float4 m1 = mul1_4[i];
                        const float4 a  = rms_norm_load4(addc, i);
                        float4       r  = make_float4(
                            scale1*xs[k].x*m1.x + a.x,
                            scale1*xs[k].y*m1.y + a.y,
                            scale1*xs[k].z*m1.z + a.z,
                            scale1*xs[k].w*m1.w + a.w);
                        if (post_scale) {
                            r.x *= post_scale_val;
                            r.y *= post_scale_val;
                            r.z *= post_scale_val;
                            r.w *= post_scale_val;
                        }
                        r     = rms_norm_round_t4<T>(r);
                        xs[k] = r;
                        tmp2 += r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
                    }
                }
                tmp2 = block_reduce<block_reduce_method::SUM, block_size>(tmp2, s_sum);
                const float scale2 = rsqrtf(tmp2 / ncols + eps2) * scale2_out;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        if (dst_res_c) {
                            rms_norm_store4(dst_res_c, i, xs[k]);
                        }
                        const float4 m2 = mul2_4[i];
                        const float4 o  = make_float4(
                            scale2*xs[k].x*m2.x,
                            scale2*xs[k].y*m2.y,
                            scale2*xs[k].z*m2.z,
                            scale2*xs[k].w*m2.w);
                        rms_norm_store4(dst_norm_c, i, o);
                    }
                }
            } else {
                float tmp1 = 0.0f;

                for (int col = tid; col < ncols; col += block_size) {
                    float xi = ggml_cuda_cast<float>(xc[col]);
                    if (x_add_c) {
                        xi = ggml_cuda_cast<float>(ggml_cuda_cast<T>(xi + ggml_cuda_cast<float>(x_add_c[col])));
                    }
                    tmp1 += xi * xi;
                }
                tmp1 = block_reduce<block_reduce_method::SUM, block_size>(tmp1, s_sum);
                const float scale1 = rsqrtf(tmp1 / ncols + eps1);

                if constexpr (block_size > WARP_SIZE) {
                    __syncthreads();
                }

                // When dst_res is not materialized, stage the intermediate residual in dst_norm
                // (safe because mul2 is disjoint from dst_norm).
                T *   res_buf = dst_res_c ? dst_res_c : dst_norm_c;
                float tmp2    = 0.0f;

                for (int col = tid; col < ncols; col += block_size) {
                    float xi = ggml_cuda_cast<float>(xc[col]);
                    if (x_add_c) {
                        xi = ggml_cuda_cast<float>(ggml_cuda_cast<T>(xi + ggml_cuda_cast<float>(x_add_c[col])));
                    }
                    const int mul1_col = fastmodulo(col, mul1_ncols_packed);
                    const int add_col  = fastmodulo(col, add_ncols_packed);
                    float     v        = scale1 * xi * mul1c[mul1_col] + ggml_cuda_cast<float>(addc[add_col]);
                    if (post_scale) {
                        v *= post_scale_val;
                    }
                    const T     vt = ggml_cuda_cast<T>(v);
                    const float vr = ggml_cuda_cast<float>(vt);
                    res_buf[col]   = vt;
                    tmp2 += vr * vr;
                }
                tmp2 = block_reduce<block_reduce_method::SUM, block_size>(tmp2, s_sum);
                const float scale2 = rsqrtf(tmp2 / ncols + eps2) * scale2_out;

                for (int col = tid; col < ncols; col += block_size) {
                    const float vr       = ggml_cuda_cast<float>(res_buf[col]);
                    const int   mul2_col = fastmodulo(col, mul2_ncols_packed);
                    dst_norm_c[col]      = ggml_cuda_cast<T>(scale2 * vr * mul2c[mul2_col]);
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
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
    sum_xx = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xx);
    sum_xg = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xg);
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

// l2_norm with an optional per-column weight before it and SCALE (+ an optional MUL by a per-channel/sample factor) after it,
// with the reduction of l2_norm_f32
template <int block_size, bool has_w, bool has_f>
static __global__ void l2_clip_f32(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const float * wc   = has_w ? w + sample*w_stride_sample + channel*w_stride_channel + row*w_stride_row : nullptr;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float l2 = rsqrtf(fmaxf(tmp, eps * eps));
            const float fc = has_f ? f[sample*f_stride_sample + channel*f_stride_channel] : 1.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                const float yi = scale*(l2*xi) + bias;
                dstc[col] = has_f ? yi*fc : yi;
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

template <bool do_multiply = false, bool do_add = false>
static void norm_f32_cuda(const float * x,
                          float *       dst,
                          const int     ncols,
                          const int     nrows,
                          const int     nchannels,
                          const int     nsamples,
                          const int64_t stride_row,
                          const int64_t stride_channel,
                          const int64_t stride_sample,
                          const float   eps,
                          cudaStream_t  stream,
                          const float * mul = nullptr,
                          const float * add = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (do_multiply && ncols <= 2048) {
        const dim3 block_dims(256, 1, 1);
        norm_f32<256, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else if (!do_multiply && ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE, do_multiply, do_add><<<blocks_num, block_dims, 0, stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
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
        ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add, dst_t>, launch_params, \
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out); \
    } while (0)

template <bool do_multiply, bool do_add, bool do_scale, typename T_add = float, typename dst_t, typename T = dst_t>
static void rms_norm_f32_dispatch(
        const dim3     blocks_num,
        const ggml_tensor * x_t,   dst_t * dst,   const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const float scale_out = 1.0f) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    const T     * x   = (const T *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const T_add * add = add_t ? (const T_add *) add_t->data : nullptr;

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    bool vec = ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst % (4*sizeof(dst_t))) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 4*sizeof(T));
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add));
    }

    const int n4 = ncols / 4;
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
}
#undef RMS_NORM_LAUNCH

#define RMS_NORM_DISPATCH_CONFIG(LAUNCH_MACRO) \
    do { \
        const int n4 = ncols / 4; \
        if (vec) { \
            if (n4 <= 32) { \
                LAUNCH_MACRO(32,   1, true); \
            } else if (n4 <= 128) { \
                LAUNCH_MACRO(128,  1, true); \
            } else if (n4 <= 256) { \
                LAUNCH_MACRO(256,  1, true); \
            } else if (n4 <= 512) { \
                LAUNCH_MACRO(512,  1, true); \
            } else if (n4 <= 1024) { \
                LAUNCH_MACRO(1024, 1, true); \
            } else if (n4 <= 4096) { \
                LAUNCH_MACRO(1024, 4, true); \
            } else { \
                LAUNCH_MACRO(1024, 1, false); \
            } \
        } else if (ncols < 1024) { \
            LAUNCH_MACRO(256,  1, false); \
        } else { \
            LAUNCH_MACRO(1024, 1, false); \
        } \
    } while (0)

#define DUAL_RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_mul_add_rms_norm_mul_f32<T, BLOCK_SIZE, VPT, VEC, T_add>, launch_params, \
            x, x_add, dst_res, dst_norm, ncols, nchannels, nsamples, \
            x_stride_row, x_stride_channel, x_stride_sample, \
            x_add_stride_row, x_add_stride_channel, x_add_stride_sample, eps1, eps2, \
            mul1, mul1_stride_row, mul1_stride_channel, mul1_stride_sample, \
            mul1_ncols_packed, mul1_nrows_packed, mul1_nchannels_packed, mul1_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, \
            post_scale, \
            mul2, mul2_stride_row, mul2_stride_channel, mul2_stride_sample, \
            mul2_ncols_packed, mul2_nrows_packed, mul2_nchannels_packed, mul2_nsamples_packed, scale2_out); \
    } while (0)

template <typename T, typename T_add>
static void rms_norm_mul_add_rms_norm_mul_f32_dispatch(
        const ggml_tensor * x_t, const ggml_tensor * x_add_t,
        const ggml_tensor * mul1_t, const ggml_tensor * add_t, const float * post_scale, const ggml_tensor * mul2_t,
        T * dst_res, T * dst_norm,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t x_stride_row, const int64_t x_stride_channel, const int64_t x_stride_sample,
        const int64_t x_add_stride_row, const int64_t x_add_stride_channel, const int64_t x_add_stride_sample,
        const int64_t mul1_stride_row, const int64_t mul1_stride_channel, const int64_t mul1_stride_sample,
        const uint3 mul1_ncols_packed, const uint3 mul1_nrows_packed, const uint3 mul1_nchannels_packed, const uint3 mul1_nsamples_packed,
        const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3 add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        const int64_t mul2_stride_row, const int64_t mul2_stride_channel, const int64_t mul2_stride_sample,
        const uint3 mul2_ncols_packed, const uint3 mul2_nrows_packed, const uint3 mul2_nchannels_packed, const uint3 mul2_nsamples_packed,
        const float eps1, const float eps2, const float scale2_out, cudaStream_t stream) {
    const dim3    blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    const T *     x     = (const T *) x_t->data;
    const T *     x_add = x_add_t ? (const T *) x_add_t->data : nullptr;
    const float * mul1  = (const float *) mul1_t->data;
    const T_add * add   = (const T_add *) add_t->data;
    const float * mul2  = (const float *) mul2_t->data;

    bool vec = ncols % 4 == 0 && ncols > 0
        && ggml_cuda_is_aligned(x_t, 4*sizeof(T))
        && (!x_add_t || ggml_cuda_is_aligned(x_add_t, 4*sizeof(T)))
        && mul1_ncols_packed.z == (uint32_t) ncols && ggml_cuda_is_aligned(mul1_t, 16)
        && add_ncols_packed.z  == (uint32_t) ncols && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add))
        && mul2_ncols_packed.z == (uint32_t) ncols && ggml_cuda_is_aligned(mul2_t, 16)
        && (!dst_res || ((uintptr_t) dst_res % (4*sizeof(T))) == 0)
        && ((uintptr_t) dst_norm % (4*sizeof(T))) == 0;

    RMS_NORM_DISPATCH_CONFIG(DUAL_RMS_NORM_LAUNCH);
}
#undef DUAL_RMS_NORM_LAUNCH

#define RMS_NORM_MUL_SILU_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_mul_silu_f32<T, BLOCK_SIZE, VPT, VEC>, launch_params, \
            x, gate, dst, ncols, nchannels, nsamples, \
            x_stride_row, x_stride_channel, x_stride_sample, \
            gate_stride_row, gate_stride_channel, gate_stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed); \
    } while (0)

template <typename T>
static void rms_norm_mul_silu_f32_cuda(
        const ggml_tensor * x_t, const ggml_tensor * mul_t, const ggml_tensor * gate_t, T * dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t x_stride_row, const int64_t x_stride_channel, const int64_t x_stride_sample,
        const int64_t gate_stride_row, const int64_t gate_stride_channel, const int64_t gate_stride_sample,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint32_t mul_ncols, const uint32_t mul_nrows, const uint32_t mul_nchannels, const uint32_t mul_nsamples,
        const float eps, cudaStream_t stream) {
    const dim3    blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    const T *     x    = (const T *) x_t->data;
    const T *     gate = (const T *) gate_t->data;
    const float * mul  = (const float *) mul_t->data;

    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

    bool vec = ncols % 4 == 0 && ncols > 0
        && ggml_cuda_is_aligned(x_t, 4*sizeof(T))
        && ggml_cuda_is_aligned(gate_t, 4*sizeof(T))
        && ((uintptr_t) dst % (4*sizeof(T))) == 0
        && mul_ncols_packed.z == (uint32_t) ncols
        && ggml_cuda_is_aligned(mul_t, 16);

    RMS_NORM_DISPATCH_CONFIG(RMS_NORM_MUL_SILU_LAUNCH);
}
#undef RMS_NORM_MUL_SILU_LAUNCH
#undef RMS_NORM_DISPATCH_CONFIG

template <typename T>
void ggml_cuda_rms_norm_mul_to_16bit(const ggml_tensor * x, const ggml_tensor * weight, T * dst, float eps, cudaStream_t stream) {
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    const uint3 one = init_fastdiv_values(1);
    const uint3 zero = make_uint3(0, 0, 0);
    rms_norm_f32_dispatch<true, false, false, float, T, float>(
        dim3(x->ne[1]), x, dst, x->ne[0], 1, 1, x->nb[1]/sizeof(float), 0, 0, eps,
        weight, 0, 0, 0, init_fastdiv_values(x->ne[0]), one, one, one,
        nullptr, 0, 0, 0, zero, zero, zero, zero, stream);
}

template void ggml_cuda_rms_norm_mul_to_16bit<half>(const ggml_tensor *, const ggml_tensor *, half *, float, cudaStream_t);
template void ggml_cuda_rms_norm_mul_to_16bit<nv_bfloat16>(const ggml_tensor *, const ggml_tensor *, nv_bfloat16 *, float, cudaStream_t);

template <bool do_scale = false, typename T>
static void rms_norm_f32_cuda(
        const ggml_tensor * x_t, T * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out);
}

template <typename T>
static void rms_norm_mul_f32_cuda(const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  T                 * dst,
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
                                  cudaStream_t   stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        rms_norm_f32_cuda(x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (add_t == nullptr) {
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t->type == GGML_TYPE_F32) {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        } else {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, T>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        }
    }
}

// calls launch with the data of dst as float * or nv_bfloat16 *, the output types of the RMS_NORM kernels
template <typename F>
static void rms_norm_launch_typed(ggml_tensor * dst, const F & launch) {
    if (dst->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) dst->data);
    } else {
        launch((float *) dst->data);
    }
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

template <bool has_w, bool has_f>
static void l2_clip_f32_cuda(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(l2_clip_f32<WARP_SIZE, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    } else {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), stream);
        ggml_cuda_kernel_launch(l2_clip_f32<1024, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    }
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, x, ne);
    GGML_TENSOR_LOCALS(size_t,  nb0, x, nb);

    // broadcast dimensions of w and f have a stride of 0
    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim]/sizeof(float));
    };

    const int64_t ws1 = w ? bcast_stride(w, 1) : 0;
    const int64_t ws2 = w ? bcast_stride(w, 2) : 0;
    const int64_t ws3 = w ? bcast_stride(w, 3) : 0;
    const int64_t fs2 = f ? bcast_stride(f, 2) : 0;
    const int64_t fs3 = f ? bcast_stride(f, 3) : 0;

    const float * x_d = (const float *) x->data;
    const float * w_d = w ? (const float *) w->data : nullptr;
    const float * f_d = f ? (const float *) f->data : nullptr;
    float       * d_d = (float *) dst->data;

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);

    cudaStream_t stream = ctx.stream();

    if (w && f) {
        l2_clip_f32_cuda<true,  true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w) {
        l2_clip_f32_cuda<true,  false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f) {
        l2_clip_f32_cuda<false, true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2_clip_f32_cuda<false, false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) (add ? add : mul ? mul : dst)->data;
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

    if (mul) {
        const ggml_tensor * weight   = mul->src[0] == dst ? mul->src[1] : mul->src[0];
        const float *       weight_d = (const float *) weight->data;
        if (add) {
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            norm_f32_cuda<true, true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d,
                                      (const float *) bias->data);
        } else {
            norm_f32_cuda<true, false>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d);
        }
    } else {
        norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    }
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
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_launch_typed(dst, [&](auto * dst_d) {
        rms_norm_f32_cuda(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    });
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

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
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

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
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

    rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ 0, 0, 0,
                              0, 0, 0, 0,
                              eps, stream);
    });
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

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(add_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type);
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

    rms_norm_launch_typed(add_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, add_src, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ add_s01, add_s02, add_s03,
                              add_ncols, add_nrows, add_nchannels, add_nsamples,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_mul_add_rms_norm_mul_fused(ggml_backend_cuda_context & ctx,
                                                      ggml_tensor *               pre_add_tensor,
                                                      ggml_tensor *               rms1_tensor,
                                                      ggml_tensor *               mul1_tensor,
                                                      ggml_tensor *               add_tensor,
                                                      ggml_tensor *               post_mul_tensor,
                                                      ggml_tensor *               rms2_tensor,
                                                      ggml_tensor *               scale2_tensor,
                                                      ggml_tensor *               mul2_tensor,
                                                      bool                        write_res) {
    const ggml_tensor * x       = pre_add_tensor ? pre_add_tensor->src[0] : rms1_tensor->src[0];
    const ggml_tensor * x_add   = pre_add_tensor ? pre_add_tensor->src[1] : nullptr;
    const ggml_tensor * mul1_s  = (mul1_tensor->src[0] == rms1_tensor) ? mul1_tensor->src[1] : mul1_tensor->src[0];
    const ggml_tensor * add_s   = (add_tensor->src[0] == mul1_tensor)  ? add_tensor->src[1]  : add_tensor->src[0];
    ggml_tensor *       res_t   = post_mul_tensor ? post_mul_tensor : add_tensor;
    const ggml_tensor * mul2_in = scale2_tensor ? scale2_tensor : rms2_tensor;
    const ggml_tensor * mul2_s  = (mul2_tensor->src[0] == mul2_in) ? mul2_tensor->src[1] : mul2_tensor->src[0];
    float               scale2_out = 1.0f;
    if (scale2_tensor) {
        memcpy(&scale2_out, (const float *) scale2_tensor->op_params + 0, sizeof(float));
    }

    const float * post_scale = nullptr;
    if (post_mul_tensor) {
        const ggml_tensor * ps = (post_mul_tensor->src[0] == add_tensor) ? post_mul_tensor->src[1] : post_mul_tensor->src[0];
        GGML_ASSERT(ps->type == GGML_TYPE_F32 && ggml_nelements(ps) == 1);
        post_scale = (const float *) ps->data;
    }

    float eps1 = 0.0f;
    float eps2 = 0.0f;
    memcpy(&eps1, rms1_tensor->op_params, sizeof(float));
    memcpy(&eps2, rms2_tensor->op_params, sizeof(float));

    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16);
    GGML_ASSERT(!x_add || x_add->type == x->type);
    GGML_ASSERT(rms1_tensor->type == x->type && mul1_tensor->type == x->type && add_tensor->type == x->type);
    GGML_ASSERT(res_t->type == x->type && rms2_tensor->type == x->type && mul2_tensor->type == x->type);
    GGML_ASSERT(mul1_s->type == GGML_TYPE_F32 && mul2_s->type == GGML_TYPE_F32);
    GGML_ASSERT(add_s->type == GGML_TYPE_F32 || add_s->type == x->type);
    GGML_ASSERT(eps1 >= 0.0f && eps2 >= 0.0f);

    const size_t  ts = ggml_type_size(x->type);
    GGML_ASSERT(x->nb[0] == ts);
    const int64_t x_s01 = x->nb[1] / ts;
    const int64_t x_s02 = x->nb[2] / ts;
    const int64_t x_s03 = x->nb[3] / ts;

    int64_t x_add_s01 = 0, x_add_s02 = 0, x_add_s03 = 0;
    if (x_add) {
        GGML_ASSERT(x_add->nb[0] == ts);
        x_add_s01 = x_add->nb[1] / ts;
        x_add_s02 = x_add->nb[2] / ts;
        x_add_s03 = x_add->nb[3] / ts;
    }

    const size_t  ts_m1  = ggml_type_size(mul1_s->type);
    GGML_ASSERT(mul1_s->nb[0] == ts_m1);
    const int64_t m1_s01 = mul1_s->nb[1] / ts_m1;
    const int64_t m1_s02 = mul1_s->nb[2] / ts_m1;
    const int64_t m1_s03 = mul1_s->nb[3] / ts_m1;

    const size_t  ts_add  = ggml_type_size(add_s->type);
    GGML_ASSERT(add_s->nb[0] == ts_add);
    const int64_t add_s01 = add_s->nb[1] / ts_add;
    const int64_t add_s02 = add_s->nb[2] / ts_add;
    const int64_t add_s03 = add_s->nb[3] / ts_add;

    const size_t  ts_m2  = ggml_type_size(mul2_s->type);
    GGML_ASSERT(mul2_s->nb[0] == ts_m2);
    const int64_t m2_s01 = mul2_s->nb[1] / ts_m2;
    const int64_t m2_s02 = mul2_s->nb[2] / ts_m2;
    const int64_t m2_s03 = mul2_s->nb[3] / ts_m2;

    const uint3 m1_nc = init_fastdiv_values(mul1_s->ne[0]);
    const uint3 m1_nr = init_fastdiv_values(mul1_s->ne[1]);
    const uint3 m1_ch = init_fastdiv_values(mul1_s->ne[2]);
    const uint3 m1_sp = init_fastdiv_values(mul1_s->ne[3]);

    const uint3 a_nc = init_fastdiv_values(add_s->ne[0]);
    const uint3 a_nr = init_fastdiv_values(add_s->ne[1]);
    const uint3 a_ch = init_fastdiv_values(add_s->ne[2]);
    const uint3 a_sp = init_fastdiv_values(add_s->ne[3]);

    const uint3 m2_nc = init_fastdiv_values(mul2_s->ne[0]);
    const uint3 m2_nr = init_fastdiv_values(mul2_s->ne[1]);
    const uint3 m2_ch = init_fastdiv_values(mul2_s->ne[2]);
    const uint3 m2_sp = init_fastdiv_values(mul2_s->ne[3]);

    cudaStream_t stream = ctx.stream();

    rms_norm_launch_typed(mul2_tensor, [&](auto * dst_norm_d) {
        using dst_t = std::remove_pointer_t<decltype(dst_norm_d)>;
        dst_t * dst_res_d = write_res ? (dst_t *) res_t->data : nullptr;
        if (add_s->type == GGML_TYPE_F32) {
            rms_norm_mul_add_rms_norm_mul_f32_dispatch<dst_t, float>(
                x, x_add, mul1_s, add_s, post_scale, mul2_s, dst_res_d, dst_norm_d,
                x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                x_s01, x_s02, x_s03, x_add_s01, x_add_s02, x_add_s03,
                m1_s01, m1_s02, m1_s03, m1_nc, m1_nr, m1_ch, m1_sp,
                add_s01, add_s02, add_s03, a_nc, a_nr, a_ch, a_sp,
                m2_s01, m2_s02, m2_s03, m2_nc, m2_nr, m2_ch, m2_sp,
                eps1, eps2, scale2_out, stream);
        } else {
            rms_norm_mul_add_rms_norm_mul_f32_dispatch<dst_t, dst_t>(
                x, x_add, mul1_s, add_s, post_scale, mul2_s, dst_res_d, dst_norm_d,
                x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                x_s01, x_s02, x_s03, x_add_s01, x_add_s02, x_add_s03,
                m1_s01, m1_s02, m1_s03, m1_nc, m1_nr, m1_ch, m1_sp,
                add_s01, add_s02, add_s03, a_nc, a_nr, a_ch, a_sp,
                m2_s01, m2_s02, m2_s03, m2_nc, m2_nr, m2_ch, m2_sp,
                eps1, eps2, scale2_out, stream);
        }
    });
}

void ggml_cuda_op_rms_norm_mul_silu_fused(ggml_backend_cuda_context & ctx,
                                          ggml_tensor *               rms_tensor,
                                          ggml_tensor *               mul1_tensor,
                                          ggml_tensor *               silu_tensor,
                                          ggml_tensor *               mul2_tensor) {
    const ggml_tensor * x     = rms_tensor->src[0];
    const ggml_tensor * mul_s = (mul1_tensor->src[0] == rms_tensor) ? mul1_tensor->src[1] : mul1_tensor->src[0];
    const ggml_tensor * gate  = silu_tensor->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_tensor->op_params, sizeof(float));

    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16);
    GGML_ASSERT(rms_tensor->type == x->type && mul1_tensor->type == x->type);
    GGML_ASSERT(gate->type == x->type && silu_tensor->type == x->type && mul2_tensor->type == x->type);
    GGML_ASSERT(mul_s->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const size_t  ts = ggml_type_size(x->type);
    GGML_ASSERT(x->nb[0] == ts && gate->nb[0] == ts);
    const int64_t x_s01    = x->nb[1] / ts;
    const int64_t x_s02    = x->nb[2] / ts;
    const int64_t x_s03    = x->nb[3] / ts;
    const int64_t gate_s01 = gate->nb[1] / ts;
    const int64_t gate_s02 = gate->nb[2] / ts;
    const int64_t gate_s03 = gate->nb[3] / ts;

    const size_t  ts_mul  = ggml_type_size(mul_s->type);
    GGML_ASSERT(mul_s->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_s->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_s->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_s->nb[3] / ts_mul;

    cudaStream_t stream = ctx.stream();

    rms_norm_launch_typed(mul2_tensor, [&](auto * dst_d) {
        rms_norm_mul_silu_f32_cuda(
            x, mul_s, gate, dst_d,
            x->ne[0], x->ne[1], x->ne[2], x->ne[3],
            x_s01, x_s02, x_s03, gate_s01, gate_s02, gate_s03,
            mul_s01, mul_s02, mul_s03,
            mul_s->ne[0], mul_s->ne[1], mul_s->ne[2], mul_s->ne[3],
            eps, stream);
    });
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
