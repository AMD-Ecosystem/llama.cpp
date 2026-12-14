#include "unary.cuh"
#include "convert.cuh"

static __device__ __forceinline__ float op_abs(float x) {
    return fabsf(x);
}

static __device__ __forceinline__ float op_sgn(float x) {
    return (x > 0.f ? 1.f : ((x < 0.f ? -1.f : 0.f)));
}

static __device__ __forceinline__ float op_neg(float x) {
    return -x;
}

static __device__ __forceinline__ float op_step(float x) {
    return x > 0.0f;
}

static __device__ __forceinline__ float op_gelu(float x) {
    return ggml_cuda_op_gelu_single(x);
}

static __device__ __forceinline__ float op_gelu_erf(float x) {
    const float SQRT_2_INV = 0.70710678118654752440084436210484f;

    return 0.5f*x*(1.0f + erff(x*SQRT_2_INV));
}

static __device__ __forceinline__ float op_gelu_quick(float x) {
    const float GELU_QUICK_COEF = -1.702f;

    return x * (1.0f / (1.0f + expf(GELU_QUICK_COEF * x)));
}

static __device__ __forceinline__ float op_silu(float x) {
    return ggml_cuda_op_silu_single(x);
}

static __device__ __forceinline__ float op_tanh(float x) {
    return tanhf(x);
}

static __device__ __forceinline__ float op_relu(float x) {
    return fmaxf(x, 0);
}

static __device__ __forceinline__ float op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float op_hardsigmoid(float x) {
    return fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_hardswish(float x) {
    return x * fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_exp(float x) {
    return expf(x);
}

static __device__ __forceinline__ float op_sqr(float x) {
    return x * x;
}

static __device__ __forceinline__ float op_relu_sqr(float x) {
    const float r = fmaxf(x, 0.0f);
    return r * r;
}

static __device__ __forceinline__ float op_sqrt(float x) {
    return sqrtf(x);
}

static __device__ __forceinline__ float op_sin(float x) {
    return sinf(x);
}

static __device__ __forceinline__ float op_cos(float x) {
    return cosf(x);
}

static __device__ __forceinline__ float op_log(float x) {
    return logf(x);
}

static __device__ __forceinline__ float op_expm1(float x) {
    return expm1f(x);
}

static __device__ __forceinline__ float op_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float op_elu(float x) {
    return (x > 0.f) ? x : expm1f(x);
}

static __device__ __forceinline__ float op_floor(float x) {
    return floorf(x);
}

static __device__ __forceinline__ float op_ceil(float x) {
    return ceilf(x);
}

static __device__ __forceinline__ float op_round(float x) {
    return roundf(x);
}

static __device__ __forceinline__ float op_trunc(float x) {
    return trunc(x);
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel(const T * x, T * dst, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(x[i])));
}

template <float (*op)(float), typename T>
static void unary_cuda(const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel<op, T>, launch_params, x, dst, k);
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel_strided(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    int64_t rem = i;
    const int64_t i0 = rem % ne00; rem /= ne00;
    const int64_t i1 = rem % ne01; rem /= ne01;
    const int64_t i2 = rem % ne02;
    const int64_t i3 = rem / ne02;
    const size_t src_byte_offset = i0 * nb00 + i1 * nb01 + i2 * nb02 + i3 * nb03;
    const size_t dst_byte_offset = i0 * nb0  + i1 * nb1  + i2 * nb2  + i3 * nb3;
    const T * src_ptr = (const T *)((const char *)x   + src_byte_offset);
          T * dst_ptr = (      T *)((      char *)dst + dst_byte_offset);

    ggml_cuda_pdl_sync();
    *dst_ptr = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(*src_ptr)));
}

template <float (*op)(float), typename T>
static void unary_cuda_strided(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        cudaStream_t stream) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel_strided<op, T>, launch_params,
        x, dst, k, ne00, ne01, ne02, nb00, nb01, nb02, nb03, nb0, nb1, nb2, nb3);
}

template <float (*op)(float)>
void ggml_cuda_op_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0), stream);
        } else {
            unary_cuda<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), stream);
        }
    } else {
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda_strided<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda_strided<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        } else {
            unary_cuda_strided<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        }
    }
}

void ggml_cuda_op_abs(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_abs>(ctx, dst);
}

void ggml_cuda_op_sgn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sgn>(ctx, dst);
}

void ggml_cuda_op_neg(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_neg>(ctx, dst);
}

void ggml_cuda_op_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_step>(ctx, dst);
}

void ggml_cuda_op_gelu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu>(ctx, dst);
}

void ggml_cuda_op_gelu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_gelu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_quick>(ctx, dst);
}

void ggml_cuda_op_silu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_silu>(ctx, dst);
}

void ggml_cuda_op_tanh(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_tanh>(ctx, dst);
}

void ggml_cuda_op_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_relu>(ctx, dst);
}

void ggml_cuda_op_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sigmoid>(ctx, dst);
}

void ggml_cuda_op_hardsigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardsigmoid>(ctx, dst);
}

void ggml_cuda_op_hardswish(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardswish>(ctx, dst);
}

void ggml_cuda_op_exp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_exp>(ctx, dst);
}

void ggml_cuda_op_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqr>(ctx, dst);
}

void ggml_cuda_op_sqrt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqrt>(ctx, dst);
}

void ggml_cuda_op_sin(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sin>(ctx, dst);
}

void ggml_cuda_op_cos(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_cos>(ctx, dst);
}

void ggml_cuda_op_log(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_log>(ctx, dst);
}

void ggml_cuda_op_elu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_elu>(ctx, dst);
}

void ggml_cuda_op_floor(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_floor>(ctx, dst);
}

void ggml_cuda_op_ceil(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_ceil>(ctx, dst);
}

void ggml_cuda_op_round(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_round>(ctx, dst);
}

void ggml_cuda_op_trunc(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_trunc>(ctx, dst);
}

void ggml_cuda_op_expm1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_expm1>(ctx, dst);
}

void ggml_cuda_op_softplus(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_softplus>(ctx, dst);
}
/* gated ops */

template <float (*op)(float), typename T, typename dst_t = T>
static __global__ void unary_gated_op_kernel(const T * x, const T * g, dst_t * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    ggml_cuda_pdl_sync();
    float value = op(ggml_cuda_cast<float>(x[j0])) * ggml_cuda_cast<float>(g[j1]);
    if constexpr (!std::is_same_v<T, dst_t>) {
#if defined(GGML_USE_HIP)
        asm volatile("" : "+v"(value));
#else
        asm volatile("" : "+f"(value));
#endif
    }
    dst[i] = ggml_cuda_cast<dst_t>(value);
}

template <float (*op)(float), typename T, typename dst_t = T>
static __global__ void unary_gated_op_flat_kernel(const T * x, const T * g, dst_t * dst, const int64_t k) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    ggml_cuda_pdl_sync();
    float value = op(ggml_cuda_cast<float>(x[i])) * ggml_cuda_cast<float>(g[i]);
    if constexpr (!std::is_same_v<T, dst_t>) {
#if defined(GGML_USE_HIP)
        asm volatile("" : "+v"(value));
#else
        asm volatile("" : "+f"(value));
#endif
    }
    dst[i] = ggml_cuda_cast<dst_t>(value);
}

template <float (*op)(float)>
static __global__ void unary_gated_op_vec4_f32_kernel(const float4 * x, const float4 * g, float4 * dst, const int64_t k4) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (i >= k4) {
        return;
    }
    ggml_cuda_pdl_sync();
    const float4 vx = x[i];
    const float4 vg = g[i];
    dst[i] = make_float4(op(vx.x) * vg.x, op(vx.y) * vg.y, op(vx.z) * vg.z, op(vx.w) * vg.w);
}

template <float (*op)(float), typename T, typename dst_t = T>
static __global__ void unary_gated_op_fastdiv_kernel(const T * x, const T * g, dst_t * dst, const int64_t k, const uint3 n_fd, const int64_t o0, const int64_t o1) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const uint2   dm = fast_div_modulo((uint32_t) i, n_fd);
    const int64_t j0 = int64_t(dm.x) * o0 + dm.y;
    const int64_t j1 = o0 == o1 ? j0 : int64_t(dm.x) * o1 + dm.y;
    ggml_cuda_pdl_sync();
    float value = op(ggml_cuda_cast<float>(x[j0])) * ggml_cuda_cast<float>(g[j1]);
    if constexpr (!std::is_same_v<T, dst_t>) {
#if defined(GGML_USE_HIP)
        asm volatile("" : "+v"(value));
#else
        asm volatile("" : "+f"(value));
#endif
    }
    dst[i] = ggml_cuda_cast<dst_t>(value);
}

template <float (*op)(float)>
static __global__ void unary_gated_op_fastdiv_vec4_f32_kernel(
        const float4 * x, const float4 * g, float4 * dst,
        const int64_t k4, const uint3 n4_fd, const int64_t o0_4, const int64_t o1_4) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (i >= k4) {
        return;
    }
    const uint2   dm = fast_div_modulo((uint32_t) i, n4_fd);
    const int64_t j0 = int64_t(dm.x) * o0_4 + dm.y;
    const int64_t j1 = o0_4 == o1_4 ? j0 : int64_t(dm.x) * o1_4 + dm.y;
    ggml_cuda_pdl_sync();
    const float4 vx = x[j0];
    const float4 vg = g[j1];
    dst[i] = make_float4(op(vx.x) * vg.x, op(vx.y) * vg.y, op(vx.z) * vg.z, op(vx.w) * vg.w);
}

template <float (*op)(float), typename T, typename dst_t = T>
static void unary_gated_cuda(const T * x, const T * g, dst_t * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, cudaStream_t stream) {
    if (o0 == n && o1 == n) {
        if constexpr (std::is_same_v<T, float> && std::is_same_v<dst_t, float>) {
            if (k % 4 == 0 &&
                ((uintptr_t) x % 16) == 0 && ((uintptr_t) g % 16) == 0 && ((uintptr_t) dst % 16) == 0) {
                const int64_t k4         = k / 4;
                const int64_t num_blocks = (k4 + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
                const ggml_cuda_kernel_launch_params launch_params((dim3) num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);
                ggml_cuda_kernel_launch(unary_gated_op_vec4_f32_kernel<op>, launch_params,
                    (const float4 *) x, (const float4 *) g, (float4 *) dst, k4);
                return;
            }
        }
        const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
        const ggml_cuda_kernel_launch_params launch_params((dim3) num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(unary_gated_op_flat_kernel<op, T, dst_t>, launch_params, x, g, dst, k);
        return;
    }
    if constexpr (std::is_same_v<T, float> && std::is_same_v<dst_t, float>) {
        if (k % 4 == 0 && n > 0 && n % 4 == 0 && o0 % 4 == 0 && o1 % 4 == 0 &&
            (k / 4) < ((int64_t) 1 << 31) && (n / 4) <= ((int64_t) 1 << 31) &&
            ((uintptr_t) x % 16) == 0 && ((uintptr_t) g % 16) == 0 && ((uintptr_t) dst % 16) == 0) {
            const int64_t k4         = k / 4;
            const uint3   n4_fd      = init_fastdiv_values((uint64_t) (n / 4));
            const int64_t num_blocks = (k4 + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
            const ggml_cuda_kernel_launch_params launch_params((dim3) num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);
            ggml_cuda_kernel_launch(unary_gated_op_fastdiv_vec4_f32_kernel<op>, launch_params,
                (const float4 *) x, (const float4 *) g, (float4 *) dst, k4, n4_fd, o0 / 4, o1 / 4);
            return;
        }
    }
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);
    if (k < ((int64_t) 1 << 31) && n > 0 && n <= ((int64_t) 1 << 31)) {
        const uint3 n_fd = init_fastdiv_values((uint64_t) n);
        ggml_cuda_kernel_launch(unary_gated_op_fastdiv_kernel<op, T, dst_t>, launch_params, x, g, dst, k, n_fd, o0, o1);
        return;
    }
    ggml_cuda_kernel_launch(unary_gated_op_kernel<op, T, dst_t>, launch_params, x, g, dst, k, n, o0, o1);
}

template <float (*op)(float)>
void ggml_cuda_op_unary_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ((const int32_t *) dst->op_params)[1];

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (half *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), stream);
    } else if (src0->type == GGML_TYPE_BF16) {
        nv_bfloat16 * src0_p = (nv_bfloat16 *) src0_d;
        nv_bfloat16 * src1_p = (nv_bfloat16 *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (nv_bfloat16 *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(nv_bfloat16), src1_o / sizeof(nv_bfloat16), stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), stream);
    }
}

void ggml_cuda_op_reglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_relu>(ctx, dst);
}

template <typename T>
void ggml_cuda_glu_to_16bit(const float * x, const float * gate, T * dst, int64_t n, ggml_glu_op op, cudaStream_t stream) {
    switch (op) {
        case GGML_GLU_OP_GEGLU:
            unary_gated_cuda<op_gelu>(x, gate, dst, n, n, n, n, stream);
            break;
        case GGML_GLU_OP_SWIGLU:
            unary_gated_cuda<op_silu>(x, gate, dst, n, n, n, n, stream);
            break;
        default:
            GGML_ABORT("unsupported GLU conversion operation");
    }
}

template <float (*op)(float), typename T, bool gated = true, bool clamped = false>
static __global__ void glu_bias_to_16bit(const T * x, const T * gate, const float * x_bias, const float * gate_bias,
        T * dst, int64_t ncols, int64_t nrows, float2 x_bounds = {}, float2 gate_bounds = {}, float2 dst_bounds = {}) {
    const int64_t col = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (col >= ncols) {
        return;
    }
    const float bx = clamped ? 0.0f : x_bias[col];
    const float bg = gated && !clamped ? gate_bias[col] : 0.0f;
    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t i = row*ncols + col;
        float a = ggml_cuda_cast<float>(x[i]);
        float b = gated ? ggml_cuda_cast<float>(gate[i]) : 1.0f;
        if constexpr (clamped) {
#if defined(GGML_USE_HIP)
            asm volatile("" : "+v"(a), "+v"(b));
#else
            asm volatile("" : "+f"(a), "+f"(b));
#endif
            a = fminf(fmaxf(a, x_bounds.x), x_bounds.y);
            b = fminf(fmaxf(b, gate_bounds.x), gate_bounds.y);
        } else {
            a += bx;
            if constexpr (gated) {
                b += bg;
            }
        }
#if defined(GGML_USE_HIP)
        // Retain the FP32 bias rounding before the activation.
        asm volatile("" : "+v"(a), "+v"(b));
#else
        asm volatile("" : "+f"(a), "+f"(b));
#endif
        float v = op(a)*b;
#if defined(GGML_USE_HIP)
        asm volatile("" : "+v"(v));
#else
        asm volatile("" : "+f"(v));
#endif
        if constexpr (clamped) {
            v = fminf(fmaxf(v, dst_bounds.x), dst_bounds.y);
        }
        dst[i] = ggml_cuda_cast<T>(v);
    }
}

template <typename T>
void ggml_cuda_glu_clamp_to_16bit(const T * x, const T * gate, T * dst, int64_t ncols, int64_t nrows,
        ggml_glu_op op, float2 x_bounds, float2 gate_bounds, float2 dst_bounds, cudaStream_t stream) {
    const dim3 blocks((ncols + CUDA_GLU_BLOCK_SIZE - 1)/CUDA_GLU_BLOCK_SIZE, std::min(nrows, int64_t(65535)));
    switch (op) {
        case GGML_GLU_OP_GEGLU_QUICK:
            glu_bias_to_16bit<op_gelu_quick, T, true, true><<<blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, gate, nullptr, nullptr, dst, ncols, nrows, x_bounds, gate_bounds, dst_bounds);
            break;
        case GGML_GLU_OP_GEGLU:
            glu_bias_to_16bit<op_gelu, T, true, true><<<blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, gate, nullptr, nullptr, dst, ncols, nrows, x_bounds, gate_bounds, dst_bounds);
            break;
        case GGML_GLU_OP_SWIGLU:
            glu_bias_to_16bit<op_silu, T, true, true><<<blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, gate, nullptr, nullptr, dst, ncols, nrows, x_bounds, gate_bounds, dst_bounds);
            break;
        default:
            GGML_ABORT("unsupported GLU clamp operation");
    }
}

template <typename T>
void ggml_cuda_glu_bias_to_16bit(const T * x, const T * gate, const float * x_bias, const float * gate_bias,
        T * dst, int64_t ncols, int64_t nrows, ggml_glu_op op, cudaStream_t stream) {
    const dim3 blocks((ncols + CUDA_GLU_BLOCK_SIZE - 1)/CUDA_GLU_BLOCK_SIZE, std::min(nrows, int64_t(65535)));
    switch (op) {
        case GGML_GLU_OP_GEGLU:
            glu_bias_to_16bit<op_gelu><<<blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, gate, x_bias, gate_bias, dst, ncols, nrows);
            break;
        case GGML_GLU_OP_SWIGLU:
            glu_bias_to_16bit<op_silu><<<blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, gate, x_bias, gate_bias, dst, ncols, nrows);
            break;
        default:
            GGML_ABORT("unsupported GLU bias operation");
    }
}


template <typename T>
struct alignas(2*sizeof(T)) glu_pair {
    T v[2];
};

template <typename T>
static __global__ void gelu_bias_to_16bit_vec2(const glu_pair<T> * x, const float2 * bias, glu_pair<T> * dst,
        int64_t ncols, int64_t nrows) {
    const int64_t col = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (col >= ncols) {
        return;
    }
    const float2 b = bias[col];
    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t i = row*ncols + col;
        const auto in = x[i];
        float a0 = ggml_cuda_cast<float>(in.v[0]) + b.x;
        float a1 = ggml_cuda_cast<float>(in.v[1]) + b.y;
#if defined(GGML_USE_HIP)
        asm volatile("" : "+v"(a0), "+v"(a1));
#else
        asm volatile("" : "+f"(a0), "+f"(a1));
#endif
        float v0 = op_gelu(a0);
        float v1 = op_gelu(a1);
#if defined(GGML_USE_HIP)
        asm volatile("" : "+v"(v0), "+v"(v1));
#else
        asm volatile("" : "+f"(v0), "+f"(v1));
#endif
        dst[i] = {{ggml_cuda_cast<T>(v0), ggml_cuda_cast<T>(v1)}};
    }
}

template <typename T>
void ggml_cuda_gelu_bias_to_16bit(const T * x, const float * bias, T * dst, int64_t ncols, int64_t nrows, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (GGML_CUDA_OPT_ENABLED(GGML_CUDA_GELU_BIAS_VEC, true) && GGML_CUDA_CC_IS_RDNA3_5(cc) && ncols % 2 == 0 &&
        reinterpret_cast<uintptr_t>(x) % alignof(glu_pair<T>) == 0 &&
        reinterpret_cast<uintptr_t>(bias) % alignof(float2) == 0 &&
        reinterpret_cast<uintptr_t>(dst) % alignof(glu_pair<T>) == 0) {
        const dim3 blocks((ncols/2 + CUDA_GLU_BLOCK_SIZE - 1)/CUDA_GLU_BLOCK_SIZE, std::min(nrows, int64_t(65535)));
        gelu_bias_to_16bit_vec2<T><<<blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(
            reinterpret_cast<const glu_pair<T> *>(x), reinterpret_cast<const float2 *>(bias),
            reinterpret_cast<glu_pair<T> *>(dst), ncols/2, nrows);
        return;
    }
#endif
    const dim3 blocks((ncols + CUDA_GLU_BLOCK_SIZE - 1)/CUDA_GLU_BLOCK_SIZE, std::min(nrows, int64_t(65535)));
    glu_bias_to_16bit<op_gelu, T, false><<<blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, nullptr, bias, nullptr, dst, ncols, nrows);
}

template void ggml_cuda_glu_clamp_to_16bit<half>(const half *, const half *, half *, int64_t, int64_t, ggml_glu_op, float2, float2, float2, cudaStream_t);
template void ggml_cuda_glu_clamp_to_16bit<nv_bfloat16>(const nv_bfloat16 *, const nv_bfloat16 *, nv_bfloat16 *, int64_t, int64_t, ggml_glu_op, float2, float2, float2, cudaStream_t);

template void ggml_cuda_gelu_bias_to_16bit<half>(const half *, const float *, half *, int64_t, int64_t, cudaStream_t);
template void ggml_cuda_gelu_bias_to_16bit<nv_bfloat16>(const nv_bfloat16 *, const float *, nv_bfloat16 *, int64_t, int64_t, cudaStream_t);

template void ggml_cuda_glu_to_16bit<half>(const float *, const float *, half *, int64_t, ggml_glu_op, cudaStream_t);
template void ggml_cuda_glu_bias_to_16bit<half>(const half *, const half *, const float *, const float *, half *, int64_t, int64_t, ggml_glu_op, cudaStream_t);
template void ggml_cuda_glu_to_16bit<nv_bfloat16>(const float *, const float *, nv_bfloat16 *, int64_t, ggml_glu_op, cudaStream_t);
template void ggml_cuda_glu_bias_to_16bit<nv_bfloat16>(const nv_bfloat16 *, const nv_bfloat16 *, const float *, const float *, nv_bfloat16 *, int64_t, int64_t, ggml_glu_op, cudaStream_t);

void ggml_cuda_op_geglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu>(ctx, dst);
}

void ggml_cuda_op_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_silu>(ctx, dst);
}

void ggml_cuda_op_geglu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_geglu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_quick>(ctx, dst);
}

// swiglu_oai

template <typename T>
static __global__ void swiglu_oai_kernel(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float alpha, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    float xi = x[j0];
    float gi = g[j1];

    dst[i] = ggml_cuda_op_swiglu_oai_single(xi, gi, alpha, limit);
}

template <typename T>
static void swiglu_oai_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float alpha, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_oai_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, g, dst, k, n, o0, o1, alpha, limit);
}

void ggml_cuda_op_swiglu_oai(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    //const int32_t swapped = ((const int32_t *) dst->op_params)[1];
    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    float * src0_p = (float *) src0_d;
    float * src1_p = (float *) src1_d;

    if (!src1) {
        src0_p += swapped ? nc : 0;
        src1_p += swapped ? 0 : nc;
    }

    swiglu_oai_cuda(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), alpha, limit, stream);
}

// swiglu_clamp

template <typename T>
static __global__ void swiglu_clamp_kernel(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    dst[i] = (T) ggml_cuda_op_swiglu_clamp_single((float) gate[j0], (float) up[j1], limit);
}

template <typename T>
static void swiglu_clamp_cuda(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_clamp_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(gate, up, dst, k, n, o0, o1, limit);
}

void ggml_cuda_op_swiglu_clamp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float limit = ggml_get_op_params_f32(dst, 3);

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (half *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), limit, stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (float *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), limit, stream);
    }
}

/* CUDA kernel + launcher for xIELU */

template <typename T>
static __global__ void xielu_kernel(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const float xi = ggml_cuda_cast<float>(x[i]);

    const float gate_pos = (xi > 0.0f);
    const float y_pos = alpha_p * xi * xi + beta * xi;
    const float min_v_eps = fminf(xi, eps);
    const float y_neg = (expm1f(min_v_eps) - xi) * alpha_n + beta * xi;
    const float out = gate_pos * y_pos + (1.0f - gate_pos) * y_neg;

    dst[i] = ggml_cuda_cast<T>(out);
}

template <typename T>
static void xielu_cuda(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_XIELU_BLOCK_SIZE) / CUDA_XIELU_BLOCK_SIZE;
    xielu_kernel<<<num_blocks, CUDA_XIELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, alpha_n, alpha_p, beta, eps);
}

void ggml_cuda_op_xielu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16 ||  dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);

    const float alpha_n = ggml_get_op_params_f32(dst, 1);
    const float alpha_p = ggml_get_op_params_f32(dst, 2);
    const float beta    = ggml_get_op_params_f32(dst, 3);
    const float eps     = ggml_get_op_params_f32(dst, 4);

    if (src0->type == GGML_TYPE_F16) {
        xielu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    } else if (src0->type == GGML_TYPE_BF16) {
        xielu_cuda((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    } else {
        xielu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    }
}



/* silu_back */

static __device__ __forceinline__ float op_silu_back(float grad, float x) {
    const float s = 1.0f / (1.0f + expf(-x));
    return grad * s * (1.0f + x * (1.0f - s));
}

template <class T>
static __global__ void silu_back_kernel(const T * grad, const T * xf, T * dst, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_silu_back((float)grad[i], (float)xf[i]);
}

template <class T>
static void silu_back_cuda(const T * grad, const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SILU_BACK_BLOCK_SIZE - 1) / CUDA_SILU_BLOCK_SIZE;
    silu_back_kernel<<<num_blocks, CUDA_SILU_BACK_BLOCK_SIZE, 0, stream>>>(grad, x, dst, k);
}

void ggml_cuda_op_silu_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // input from forward pass
    const ggml_tensor * src1 = dst->src[1]; // grads of forward pass output

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    if (src0->type == GGML_TYPE_F16) {
        silu_back_cuda((const half *)src0_d, (const half *)src1_d, (half *)dst_d, ggml_nelements(src0), stream);
    } else {
        silu_back_cuda((const float*)src0_d, (const float*)src1_d, (float *)dst_d, ggml_nelements(src0), stream);
    }
}

/* leaky relu */

static __device__ __forceinline__ float op_leaky_relu(float x, const float negative_slope) {
    return fmaxf(x, 0) + fminf(x, 0.0f) * negative_slope;
}

template <class T>
static __global__ void leaky_relu_kernel(const T * x, T * dst, const int k, const float negative_slope) {
    const int i  = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_leaky_relu((float)x[i], negative_slope);
}

template <class T>
static void leaky_relu_cuda(const T * x, T * dst, const int k, const float negative_slope, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_RELU_BLOCK_SIZE - 1) / CUDA_RELU_BLOCK_SIZE;
    leaky_relu_kernel<<<num_blocks, CUDA_RELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, negative_slope);
}

void ggml_cuda_op_leaky_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    if (src0->type == GGML_TYPE_F16) {
        leaky_relu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), negative_slope, stream);
    } else {
        leaky_relu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), negative_slope, stream);
    }
}

/* fused unary + mul */

template <float (*op)(float)>
static void ggml_cuda_op_unary_mul_impl(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node) {
    // unary_node: UNARY op applied to unary_node->src[0]
    // mul_node:   MUL(a, b) where one of a/b is unary_node
    // Output goes to mul_node->data

    const ggml_tensor * unary_src = unary_node->src[0];  // input to the unary op
    const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    GGML_ASSERT(ggml_is_contiguous_1(unary_src));
    GGML_ASSERT(unary_src->nb[0] == ggml_element_size(unary_src));
    GGML_ASSERT(ggml_is_contiguous_1(other_src));
    GGML_ASSERT(other_src->nb[0] == ggml_element_size(other_src));
    GGML_ASSERT(ggml_are_same_shape(unary_src, other_src));

    GGML_ASSERT(unary_src->type == GGML_TYPE_F32 || unary_src->type == GGML_TYPE_F16 || unary_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(unary_src->type == other_src->type);
    GGML_ASSERT(unary_src->type == mul_node->type);

    cudaStream_t stream = ctx.stream();

    const int64_t k  = ggml_nelements(mul_node);
    const int64_t nc = unary_src->ne[0];
    const int64_t unary_stride = unary_src->nb[1];
    const int64_t other_stride = other_src->nb[1];

    if (unary_src->type == GGML_TYPE_F16) {
        unary_gated_cuda<op>((const half *) unary_src->data, (const half *) other_src->data,
                             (half *) mul_node->data, k, nc,
                             unary_stride / sizeof(half), other_stride / sizeof(half), stream);
    } else if (unary_src->type == GGML_TYPE_BF16) {
        unary_gated_cuda<op>((const nv_bfloat16 *) unary_src->data, (const nv_bfloat16 *) other_src->data,
                             (nv_bfloat16 *) mul_node->data, k, nc,
                             unary_stride / sizeof(nv_bfloat16), other_stride / sizeof(nv_bfloat16), stream);
    } else {
        unary_gated_cuda<op>((const float *) unary_src->data, (const float *) other_src->data,
                             (float *) mul_node->data, k, nc,
                             unary_stride / sizeof(float), other_stride / sizeof(float), stream);
    }
}

void ggml_cuda_op_unary_mul(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node) {
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_GELU:
            ggml_cuda_op_unary_mul_impl<op_gelu>(ctx, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_RELU:
            ggml_cuda_op_unary_mul_impl<op_relu>(ctx, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_SILU:
            ggml_cuda_op_unary_mul_impl<op_silu>(ctx, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_SIGMOID:
            ggml_cuda_op_unary_mul_impl<op_sigmoid>(ctx, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_SOFTPLUS:
            ggml_cuda_op_unary_mul_impl<op_softplus>(ctx, unary_node, mul_node);
            break;
        default:
            GGML_ABORT("Unsupported unary op for fused unary+mul");
    }
}

/* fused add + unary + mul (e.g. Gated Delta Net alpha gate: softplus(alpha + dt_bias) * ssm_a) */

template <float (*op)(float)>
static __global__ void add_unary_mul_flat_f32_kernel(
        const float * a, const float * bias, const float * scale, float * dst, const int64_t k) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    ggml_cuda_pdl_sync();
    dst[i] = op(a[i] + bias[i]) * scale[i];
}

template <float (*op)(float)>
static __global__ void add_unary_mul_bcast_f32_kernel(
        const float * a, const float * bias, const float * scale, float * dst,
        const int64_t k, const int64_t a_stride, const uint3 ne0_fd) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const uint2   dm    = fast_div_modulo((uint32_t) i, ne0_fd);
    const int64_t a_idx = int64_t(dm.x) * a_stride + dm.y;
    ggml_cuda_pdl_sync();
    dst[i] = op(a[a_idx] + bias[dm.y]) * scale[dm.y];
}

template <float (*op)(float)>
static void ggml_cuda_op_add_unary_mul_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * add_node, ggml_tensor * unary_node, ggml_tensor * mul_node) {
    const ggml_tensor * a     = add_node->src[0];
    const ggml_tensor * bias  = add_node->src[1];
    const ggml_tensor * scale = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    GGML_ASSERT(scale != unary_node);
    GGML_ASSERT(a->type == GGML_TYPE_F32 && bias->type == GGML_TYPE_F32 &&
                scale->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_1(a) && a->nb[0] == sizeof(float) && ggml_is_contiguous(mul_node));
    GGML_ASSERT(ggml_are_same_shape(a, mul_node));
    GGML_ASSERT(bias->ne[0] == a->ne[0] && scale->ne[0] == a->ne[0] &&
                ggml_nrows(bias) == 1 && ggml_nrows(scale) == 1 &&
                ggml_is_contiguous(bias) && ggml_is_contiguous(scale));

    const int64_t k          = ggml_nelements(mul_node);
    const int64_t ne0        = a->ne[0];
    const int64_t a_stride   = a->nb[1] / sizeof(float);
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    cudaStream_t  stream     = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params((dim3) num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);

    if (k == ne0) {
        ggml_cuda_kernel_launch(add_unary_mul_flat_f32_kernel<op>, launch_params,
            (const float *) a->data, (const float *) bias->data, (const float *) scale->data, (float *) mul_node->data, k);
        return;
    }

    GGML_ASSERT(k < ((int64_t) 1 << 31));
    const uint3 ne0_fd = init_fastdiv_values((uint64_t) ne0);
    ggml_cuda_kernel_launch(add_unary_mul_bcast_f32_kernel<op>, launch_params,
        (const float *) a->data, (const float *) bias->data, (const float *) scale->data, (float *) mul_node->data,
        k, a_stride, ne0_fd);
}

void ggml_cuda_op_add_unary_mul(ggml_backend_cuda_context & ctx,
                                ggml_tensor *               add_node,
                                ggml_tensor *               unary_node,
                                ggml_tensor *               mul_node) {
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
            ggml_cuda_op_add_unary_mul_impl<op_silu>(ctx, add_node, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_SIGMOID:
            ggml_cuda_op_add_unary_mul_impl<op_sigmoid>(ctx, add_node, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_SOFTPLUS:
            ggml_cuda_op_add_unary_mul_impl<op_softplus>(ctx, add_node, unary_node, mul_node);
            break;
        default:
            GGML_ABORT("Unsupported unary op for fused add+unary+mul");
    }
}

/* fused relu + sqr */

void ggml_cuda_op_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * relu_node, ggml_tensor * sqr_node) {
    const ggml_tensor * src = relu_node->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);
    GGML_ASSERT(src->type == sqr_node->type);

    const int k = ggml_nelements(src);
    if (src->type == GGML_TYPE_F16) {
        unary_cuda<op_relu_sqr>((const half *)src->data, (half *)sqr_node->data, k, stream);
    } else {
        unary_cuda<op_relu_sqr>((const float *)src->data, (float *)sqr_node->data, k, stream);
    }
}
