#include "gdn-conv.cuh"
#include "unary.cuh"

static constexpr int GDN_CONV_HEAD = 128; // channels of a head, threads of a block
static constexpr int GDN_CONV_T    = 32;  // tokens of a block

// A block per head (a thread per channel) and GDN_CONV_T tokens: the d_conv columns of a token are those of the conv
// state before the first token, the convolution and the SiLU are those of ssm_conv (the zero bias included). For the
// q and k heads the outputs go through the LDS, and each wave normalizes tokens as rms_norm_f32 does a row of 128
// (32 threads with 4 values each, do_vec) before the scale.
template <int d_conv>
static __global__ void __launch_bounds__(GDN_CONV_HEAD) gdn_conv_kernel(
        const float * __restrict__ x, const int64_t sx1, const int64_t sx2,
        const float * __restrict__ cs, const int64_t cs1, const int64_t cs2,
        const float * __restrict__ w, const int64_t w1,
        float * __restrict__ silu, const int64_t ss1, const int64_t ss2,
        float * __restrict__ q, float * __restrict__ k, const int64_t sn1, const int64_t sn2,
        const int q_head0, const int k_head0, const int n_qk_heads, const int n_tokens, const float eps, const float l2_scale) {
    __shared__ __attribute__((aligned(16))) float buf[GDN_CONV_T][GDN_CONV_HEAD];

    // the heads vary fastest, so that the blocks running together read whole rows of the raw input
    const int     tid  = threadIdx.x;
    const int     head = blockIdx.x;
    const int64_t seq  = blockIdx.z;
    const int     t0   = blockIdx.y * GDN_CONV_T;
    const int64_t ch   = (int64_t) head * GDN_CONV_HEAD + tid;

    constexpr int n_cols = GDN_CONV_T + d_conv - 1;
    float xv[n_cols];
#pragma unroll
    for (int j = 0; j < n_cols; ++j) {
        const int t = t0 + j - (d_conv - 1);
        xv[j] = t < 0 ? cs[seq * cs2 + ch * cs1 + t + d_conv - 1] :
                t < n_tokens ? x[seq * sx2 + t * sx1 + ch] : 0.0f;
    }
    float wv[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        wv[j] = w[ch * w1 + j];
    }

    const int  qk     = head >= q_head0 && head < q_head0 + n_qk_heads ? 0 : head >= k_head0 && head < k_head0 + n_qk_heads ? 1 : -1;
    const bool norm   = qk >= 0;
#pragma unroll
    for (int i = 0; i < GDN_CONV_T; ++i) {
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            sumf += xv[i + j] * wv[j];
        }
        sumf += 0.0f;
        const float y = ggml_cuda_op_silu_single(sumf);
        if (norm) {
            buf[i][tid] = y;
        } else if (t0 + i < n_tokens) {
            silu[seq * ss2 + (int64_t) (t0 + i) * ss1 + ch] = y;
        }
    }
    if (!norm) {
        return;
    }
    __syncthreads();

    const int lane = tid % WARP_SIZE, wave = tid / WARP_SIZE;
    float * dst = (qk == 0 ? q : k) + seq * sn2 + (int64_t) (head - (qk == 0 ? q_head0 : k_head0)) * GDN_CONV_HEAD + 4 * lane;
    constexpr int ncols = GDN_CONV_HEAD;
    for (int i = wave; i < GDN_CONV_T && t0 + i < n_tokens; i += GDN_CONV_HEAD / WARP_SIZE) {
        const float4 xs = *(const float4 *) &buf[i][4 * lane];
        float tmp = 0.0f;
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
        tmp = warp_reduce_sum<WARP_SIZE>(tmp);
        const float scale = rsqrtf(tmp / ncols + eps);
        float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        r.x *= l2_scale;
        r.y *= l2_scale;
        r.z *= l2_scale;
        r.w *= l2_scale;
        *(float4 *) (dst + (int64_t) (t0 + i) * sn1) = r;
    }
}

// the head of the channels a view of the silu output starts at, or -1
static int gdn_conv_head(const ggml_tensor * view, const ggml_tensor * silu) {
    if (view->view_src != silu || view->type != GGML_TYPE_F32 || view->ne[0] != GDN_CONV_HEAD ||
            view->nb[0] != sizeof(float) || view->nb[1] != GDN_CONV_HEAD * sizeof(float) || view->nb[2] != silu->nb[1] ||
            view->view_offs % (GDN_CONV_HEAD * sizeof(float)) != 0) {
        return -1;
    }
    return view->view_offs / (GDN_CONV_HEAD * sizeof(float));
}

bool ggml_cuda_gdn_conv_supported(const ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_nodes & n) {
    static const bool off = getenv("GGML_CUDA_NO_GDN_CONV") != nullptr;
    GGML_UNUSED(ctx);
    if (off) {
        return false;
    }
    const ggml_tensor * a = n.concat->src[0]; // conv state [d_conv - 1, channels, n_seqs]
    const ggml_tensor * x = n.concat->src[1]; // transposed raw input [tokens, channels, n_seqs]
    const ggml_tensor * w = n.conv->src[1];   // [d_conv, channels]
    const int64_t channels = n.silu->ne[0], n_tokens = n.silu->ne[1];
    bool ok = n.concat->op == GGML_OP_CONCAT && ggml_get_op_params_i32(n.concat, 0) == 0 &&
        a->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && n.silu->type == GGML_TYPE_F32 &&
        w->ne[0] == 4 && a->ne[0] == w->ne[0] - 1 && a->ne[1] == channels && w->ne[1] == channels && x->ne[1] == channels &&
        x->ne[0] == n_tokens && x->ne[2] == n.silu->ne[2] && a->ne[2] == n.silu->ne[2] && x->ne[3] == 1 &&
        channels % GDN_CONV_HEAD == 0 && a->nb[0] == sizeof(float) && x->nb[1] == sizeof(float) && w->nb[0] == sizeof(float) &&
        ggml_is_contiguous(n.silu) && n_tokens >= 64;
    for (int s = 0; s < 2 && ok; ++s) {
        const ggml_tensor * view = n.rms[s]->src[0];
        const ggml_tensor * sc   = n.scale[s];
        ok = gdn_conv_head(view, n.silu) >= 0 && n.scale[s]->src[0] == n.rms[s] && sc->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(sc) && ggml_are_same_shape(sc, view) && ggml_get_op_params_f32(sc, 1) == 0.0f &&
            ((uintptr_t) sc->data & 15) == 0 && view->ne[1] == n.rms[0]->src[0]->ne[1] &&
            ggml_get_op_params_f32(n.rms[s], 0) == ggml_get_op_params_f32(n.rms[0], 0) &&
            ggml_get_op_params_f32(sc, 0) == ggml_get_op_params_f32(n.scale[0], 0);
    }
    return ok;
}

void ggml_cuda_op_gdn_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_nodes & n) {
    const ggml_tensor * a = n.concat->src[0];
    const ggml_tensor * x = n.concat->src[1];
    const ggml_tensor * w = n.conv->src[1];
    const int64_t channels = n.silu->ne[0], n_tokens = n.silu->ne[1], n_seqs = n.silu->ne[2];
    const ggml_tensor * vq = n.rms[0]->src[0];
    const ggml_tensor * vk = n.rms[1]->src[0];
    GGML_ASSERT(n.scale[0]->nb[2] == n.scale[1]->nb[2] && n.scale[0]->nb[3] == n.scale[1]->nb[3]);

    const dim3 grid(channels / GDN_CONV_HEAD, (n_tokens + GDN_CONV_T - 1) / GDN_CONV_T, n_seqs);
    gdn_conv_kernel<4><<<grid, GDN_CONV_HEAD, 0, ctx.stream()>>>(
        (const float *) x->data, x->nb[0] / sizeof(float), x->nb[2] / sizeof(float),
        (const float *) a->data, a->nb[1] / sizeof(float), a->nb[2] / sizeof(float),
        (const float *) w->data, w->nb[1] / sizeof(float),
        (float *) n.silu->data, n.silu->nb[1] / sizeof(float), n.silu->nb[2] / sizeof(float),
        (float *) n.scale[0]->data, (float *) n.scale[1]->data, n.scale[0]->nb[2] / sizeof(float), n.scale[0]->nb[3] / sizeof(float),
        gdn_conv_head(vq, n.silu), gdn_conv_head(vk, n.silu), (int) vq->ne[1], (int) n_tokens,
        ggml_get_op_params_f32(n.rms[0], 0), ggml_get_op_params_f32(n.scale[0], 0));
    CUDA_CHECK(cudaGetLastError());
}
