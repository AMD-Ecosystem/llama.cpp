// Hyper-connection up product + gated pre-mix for a prompt batch with BF16 WMMA (RDNA3).
//
// gate[s*n_embd + e, t] = w_up[s*n_embd + e, :] . lo[:, t] for the HC_N streams s, then
// pre[e, t] = scale * sum_s x[e, s, t] * sigmoid(gate[s*n_embd + e, t]).
// A block computes the gates of HC_EB embedding positions of all streams for HC_TILE tokens: wave w the 16 rows
// e0 + 16*(w % 2) + .. of stream w / 2, with the w_up blocks dequantized to BF16 in registers (lanes 0..15 the first
// 16 values of a Q8_0 block, lanes 16..31 the others, swapped with permlanex16) against the BF16 lo tile in LDS. The
// sigmoids go through LDS so that the pre-mix reads x and writes pre with whole cache lines.

#include "hc-wmma.cuh"

#if defined(GGML_USE_HIP)

static constexpr int HC_N    = 4;
static constexpr int HC_EB   = 32;            // embedding positions per block
static constexpr int HC_TILE = 64;            // tokens per block
static constexpr int HC_NW   = HC_N * HC_EB / 16;
static constexpr int HC_KMAX = 640;           // the lo tile holds all of K

typedef short hc_short16 __attribute__((ext_vector_type(16)));
typedef float hc_float8  __attribute__((ext_vector_type(8)));

// two values exact in BF16 (integers of 8 bits): the high halves of their floats
static __device__ __forceinline__ uint32_t hc_pack_bf16_exact(const float lo, const float hi) {
    return __builtin_amdgcn_perm(__float_as_uint(hi), __float_as_uint(lo), 0x07060302u);
}

static __device__ __forceinline__ uint32_t hc_pack_bf16(const float lo, const float hi) {
    const uint32_t ul = __float_as_uint(lo), uh = __float_as_uint(hi);
    return ((uh + 0x7FFFu + ((uh >> 16) & 1u)) & 0xFFFF0000u) | ((ul + 0x7FFFu + ((ul >> 16) & 1u)) >> 16);
}

// barrier for the LDS only: __syncthreads also waits for the global loads in flight (prefetched values)
static __device__ __forceinline__ void hc_lds_sync() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

static __global__ void __launch_bounds__(32 * HC_NW) hc_up_pre_kernel(
        const uint8_t * __restrict__ w, const int64_t w_row, const int K,
        const float * __restrict__ lo, const int64_t s_lo,
        const float * __restrict__ x, const int64_t sx1, const int64_t sx2,
        const float * __restrict__ rstd, const float * __restrict__ gamma,
        float * __restrict__ dst, const int64_t sd1, uint16_t * __restrict__ dst16,
        const int n_embd, const int n_tokens, const float scale) {
    // with rstd the normalized streams are x * rstd[stream of token] * gamma[position of stream];
    // dst16: the result also as BF16 (rounded to nearest even), contiguous
#if defined(AMD_WMMA_256B_AVAILABLE)
    extern __shared__ uint4 hc_smem[];
    uint16_t * ys = (uint16_t *) hc_smem;            // [HC_TILE][K + 8] BF16
    float    * gs = (float *) hc_smem;               // [HC_N][HC_TILE][HC_EB + 1] sigmoids, after the products
    const int ystride = K + 8;

    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int e0  = blockIdx.x * HC_EB;
    const int t0  = blockIdx.y * HC_TILE;

    // the lo tile, BF16
    for (int i = tid; i < HC_TILE * (K / 4); i += 32 * HC_NW) {
        const int t = i / (K / 4), k = 4 * (i % (K / 4));
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t0 + t < n_tokens) {
            v = *(const float4 *) (lo + (int64_t) (t0 + t) * s_lo + k);
        }
        *(uint2 *) (ys + t * ystride + k) = make_uint2(hc_pack_bf16(v.x, v.y), hc_pack_bf16(v.z, v.w));
    }
    // the streams the pre-mix of this thread reads, loaded during the products
    constexpr int XT = HC_TILE / (32 * HC_NW / HC_EB);
    const int e = tid % HC_EB;
    float xp[XT][HC_N];
#pragma unroll
    for (int it = 0; it < XT; ++it) {
        const int t = tid / HC_EB + it * (32 * HC_NW / HC_EB);
#pragma unroll
        for (int ih = 0; ih < HC_N; ++ih) {
            xp[it][ih] = t0 + t < n_tokens ? x[(int64_t) (t0 + t) * sx2 + ih * sx1 + e0 + e] : 0.0f;
        }
    }
    hc_lds_sync();

    const int lane = threadIdx.x, hw = lane / 16, r16 = lane % 16;
    const int s    = threadIdx.y / (HC_EB / 16);
    const int el   = 16 * (threadIdx.y % (HC_EB / 16));
    const uint16_t * wr = (const uint16_t *) (w + (int64_t) (s * n_embd + e0 + el + r16) * w_row);

    // half hw of Q8_0 block b of this lane's row: d at 0, the quants at 2, 2 byte aligned; the next block's is loaded
    // during the products of a block
    // two blocks ahead
    uint16_t wn[9], wn2[9];
    auto load_w = [&](const int b, uint16_t (&w9)[9]) {
        const uint16_t * p = wr + b * (sizeof(block_q8_0) / 2);
        w9[0] = p[0];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w9[1 + j] = p[1 + 8 * hw + j];
        }
    };
    load_w(0, wn);
    if (K / QK8_0 > 1) {
        load_w(1, wn2);
    }

    hc_float8 acc[HC_TILE / 16] = {};
    const hc_float8 zero = {};
    for (int b = 0; b < K / QK8_0; ++b) {
        // the quants are exact in BF16, d scales the products of the block
        uint16_t wc[9];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            wc[j] = wn[j];
            wn[j] = wn2[j];
        }
        if (b + 2 < K / QK8_0) {
            load_w(b + 2, wn2);
        }
        const float d = __half2float(__ushort_as_half(wc[0]));
        uint32_t own[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t q2 = wc[1 + j];
            own[j] = hc_pack_bf16_exact((float) (int8_t) (q2 & 0xFF), (float) (int8_t) (q2 >> 8));
        }
        uint32_t fr[2][8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t o = __builtin_amdgcn_permlanex16(own[j], own[j], 0x76543210u, 0xFEDCBA98u, false, false);
            fr[0][j] = hw == 0 ? own[j] : o;
            fr[1][j] = hw == 0 ? o : own[j];
        }
        hc_float8 part[HC_TILE / 16];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            hc_short16 av;
            __builtin_memcpy(&av, fr[hh], sizeof(av));
#pragma unroll
            for (int c = 0; c < HC_TILE / 16; ++c) {
                const hc_short16 bv = *(const hc_short16 *) (ys + (16 * c + r16) * ystride + b * QK8_0 + hh * 16);
                part[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av, bv, hh == 0 ? zero : part[c]);
            }
        }
        // D holds rows 2*i + lane / 16, whose scales lanes 2*i + lane / 16 have
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dr = __shfl(d, 2 * i + hw, 32);
#pragma unroll
            for (int c = 0; c < HC_TILE / 16; ++c) {
                acc[c][i] = fmaf(dr, part[c][i], acc[c][i]);
            }
        }
    }
    hc_lds_sync(); // the lo tile is no longer read

    // D: lane holds token 16*c + lane % 16 and rows 2*i + lane / 16
#pragma unroll
    for (int c = 0; c < HC_TILE / 16; ++c) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = acc[c][i];
            gs[(s * HC_TILE + 16 * c + r16) * (HC_EB + 1) + el + 2 * i + hw] = 1.0f / (1.0f + expf(-g));
        }
    }
    hc_lds_sync();

    // as dsv4_hc_pre_f32: the streams in order, then the scale
#pragma unroll
    for (int it = 0; it < XT; ++it) {
        const int t = tid / HC_EB + it * (32 * HC_NW / HC_EB);
        if (t0 + t >= n_tokens) {
            break;
        }
        float sum = 0.0f;
#pragma unroll
        for (int ih = 0; ih < HC_N; ++ih) {
            float xv = xp[it][ih];
            if (rstd != nullptr) {
                xv = xv * rstd[(int64_t) (t0 + t) * HC_N + ih] * gamma[ih * n_embd + e0 + e];
            }
            sum += xv * gs[(ih * HC_TILE + t) * (HC_EB + 1) + e];
        }
        const float v = scale * sum;
        dst[(int64_t) (t0 + t) * sd1 + e0 + e] = v;
        if (dst16 != nullptr) {
            const uint32_t u = __float_as_uint(v);
            dst16[(int64_t) (t0 + t) * n_embd + e0 + e] = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
        }
    }
#else
    GGML_UNUSED_VARS(w, w_row, K, lo, s_lo, x, sx1, sx2, rstd, gamma, dst, sd1, dst16, n_embd, n_tokens, scale);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

bool ggml_cuda_hc_up_pre_supported(const ggml_tensor * mm, const ggml_tensor * pre) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3(cc) || getenv("GGML_CUDA_NO_HC_WMMA")) {
        return false;
    }
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];
    const ggml_tensor * x  = pre->src[0];
    const int64_t K = w->ne[0];
    return w->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(w) && w->ne[2] == 1 && w->ne[3] == 1 &&
        K % QK8_0 == 0 && K % 4 == 0 && K <= HC_KMAX &&
        lo->type == GGML_TYPE_F32 && lo->nb[0] == sizeof(float) && lo->nb[1] % 16 == 0 && lo->ne[2] == 1 && lo->ne[3] == 1 &&
        lo->ne[1] >= 32 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[1] == HC_N && x->ne[0] % HC_EB == 0 &&
        x->ne[0] * HC_N == w->ne[1] && x->ne[2] == lo->ne[1] && x->ne[3] == 1 &&
        pre->type == GGML_TYPE_F32 && ggml_is_contiguous(pre) && ggml_get_op_params_i32(pre, 1) != 0;
}

// x: the normalized streams, or with rstd the streams before the norm
static void hc_up_pre_run(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre, const ggml_tensor * x,
        const float * rstd, const float * gamma) {
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];
    const int K        = w->ne[0];
    const int n_embd   = x->ne[0];
    const int n_tokens = x->ne[2];

    // the pre-mix may take the memory of lo (dead after the up product) or of x (in place), which other blocks of this
    // kernel may still read: the result goes to a scratch buffer then
    auto overlaps = [&](const ggml_tensor * t) {
        const char * a = (const char *) t->data;
        const char * b = (const char *) pre->data;
        return a < b + ggml_nbytes(pre) && b < a + ggml_nbytes(t);
    };
    ggml_cuda_pool_alloc<char> scratch(ctx.pool());
    float * out = (float *) pre->data;
    if (overlaps(lo) || overlaps(x)) {
        out = (float *) scratch.alloc(ggml_nbytes(pre));
    }
    // the products of the dense and expert weights read the pre-mix as BF16 (see ggml_cuda_dense_wmma, moe_wmma_run)
    uint16_t * out16 = ggml_cuda_hc_bf16_reserve(ctx, (size_t) n_embd * n_tokens);
    const size_t nbytes_shared = std::max((size_t) HC_TILE * (K + 8) * sizeof(uint16_t),
                                          (size_t) HC_N * HC_TILE * (HC_EB + 1) * sizeof(float));
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    GGML_ASSERT(nbytes_shared <= smpbo);
    CUDA_SET_SHARED_MEMORY_LIMIT(hc_up_pre_kernel, smpbo);
    const dim3 grid(n_embd / HC_EB, (n_tokens + HC_TILE - 1) / HC_TILE, 1);
    const dim3 block(32, HC_NW, 1);
    hc_up_pre_kernel<<<grid, block, nbytes_shared, ctx.stream()>>>(
        (const uint8_t *) w->data, w->nb[1], K, (const float *) lo->data, lo->nb[1] / sizeof(float),
        (const float *) x->data, x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), rstd, gamma,
        out, pre->nb[1] / sizeof(float), out16, n_embd, n_tokens, ggml_get_op_params_f32(pre, 0));
    CUDA_CHECK(cudaGetLastError());
    ctx.hc_bf16_src = pre;
    if (out != pre->data) {
        CUDA_CHECK(cudaMemcpyAsync(pre->data, out, ggml_nbytes(pre), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
}

void ggml_cuda_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre) {
    hc_up_pre_run(ctx, mm, pre, pre->src[0], nullptr, nullptr);
}

// ---------------------------------------------------------------------------------------------------------------
// The whole mix of a prompt batch from the streams x [n_embd, HC_N, T], see ggml_cuda_hc_mix_match: the RMS norm is not
// written, its scale per stream and token goes to the down product and the pre-mix, which read x.

static constexpr int HC_DOWN_TILE = 32;       // tokens per block of the down product
static constexpr int HC_DOWN_ROWS = 320;      // rows of w_dn, 16 per wave
static constexpr int HC_DOWN_NW   = HC_DOWN_ROWS / 16 + 1; // and one wave for the HC_N rows of w_inj
static constexpr int HC_DOWN_KC   = 512;      // K per chunk in LDS, within one stream

// Block (token tile, stream s) of the down product and the injection over the K range of stream s, where
// xn = x * rstd[t, s] * gamma: the products of x * gamma (BF16 in LDS) times the rstd of the block's own sums of squares.
// The partial sums per stream go to part and part_inj; the last block of a token tile adds them in stream order:
// lo[t, r] = silu(scale * sum_s part[s, t, r]), inject[t, j] = inj_scale * sum_s part_inj[s, t, j].
// With POST the streams are first the combine of the previous block, x = res + out * p[stream] as dsv4_hc_post_f32,
// written to x_new. The blocks of a token tile are consecutive (they read the same out).
struct hc_post_args {
    const float * res;   // [n_embd, HC_N, T] contiguous, possibly x_new itself
    const float * out;   // [n_embd, T], token stride so1
    int64_t       so1;
    const float * p;     // p[stream * sp0 + token * sp1]
    int64_t       sp0, sp1;
    float *       x_new; // [n_embd, HC_N, T] contiguous
};

template <bool POST>
static __global__ void __launch_bounds__(32 * HC_DOWN_NW) hc_down_kernel(
        const uint8_t * __restrict__ w, const int64_t w_row, const float * __restrict__ w_inj,
        const float * __restrict__ x, const float * __restrict__ gamma, float * __restrict__ rstd,
        float * __restrict__ part, float * __restrict__ part_inj, int * __restrict__ done,
        float * __restrict__ lo, float * __restrict__ inject,
        const int n_embd, const int n_tokens, const float eps, const float scale, const float inj_scale, const hc_post_args pa) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    constexpr int ystride = HC_DOWN_KC + 8;
    __shared__ uint16_t ys[HC_DOWN_TILE * ystride];
    __shared__ float ss[HC_DOWN_TILE];
    __shared__ float ssp[HC_DOWN_TILE][HC_DOWN_KC / 128];
    __shared__ int last;
    const int K   = HC_N * n_embd;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int t0  = blockIdx.y * HC_DOWN_TILE;
    const int s   = blockIdx.x;

    const int lane = threadIdx.x, hw = lane / 16, r16 = lane % 16;
    const bool is_inj = threadIdx.y == HC_DOWN_ROWS / 16;
    const uint8_t * wr = w + (int64_t) (16 * threadIdx.y + r16) * w_row;
    const float   * wi = w_inj + (int64_t) (r16 < HC_N ? r16 : 0) * K;

    // half hw of Q8_0 block kb of this lane's row, the next block's loaded during the products of a block (macros, not
    // lambdas: the arrays a lambda captures stay in scratch memory)
    uint16_t wn[9];
#define HC_DOWN_LOAD_W(kb) {                                                        \
        const uint16_t * p = (const uint16_t *) (wr + (kb) * sizeof(block_q8_0)); \
        wn[0] = p[0];                                                              \
        _Pragma("unroll") for (int j = 0; j < 8; ++j) {                            \
            wn[1 + j] = p[1 + 8 * hw + j];                                         \
        }                                                                          \
    }
    if (!is_inj) {
        HC_DOWN_LOAD_W(s * n_embd / QK8_0);
    }

    if (tid < HC_DOWN_TILE) {
        ss[tid] = 0.0f;
    }
    hc_float8 acc[HC_DOWN_TILE / 16] = {};
    for (int k0 = s * n_embd; k0 < (s + 1) * n_embd; k0 += HC_DOWN_KC) {
        hc_lds_sync();
        // the KC / 4 items of a token are whole waves
        for (int i = tid; i < HC_DOWN_TILE * (HC_DOWN_KC / 4); i += 32 * HC_DOWN_NW) {
            const int t = i / (HC_DOWN_KC / 4), k = 4 * (i % (HC_DOWN_KC / 4));
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t0 + t < n_tokens) {
                const int64_t o = (int64_t) (t0 + t) * K + k0 + k;
                if constexpr (POST) {
                    const float4 r  = *(const float4 *) (pa.res + o);
                    const float4 b  = *(const float4 *) (pa.out + (int64_t) (t0 + t) * pa.so1 + k0 + k - s * n_embd);
                    const float  pw = pa.p[s * pa.sp0 + (int64_t) (t0 + t) * pa.sp1];
                    v = make_float4(b.x * pw + r.x, b.y * pw + r.y, b.z * pw + r.z, b.w * pw + r.w);
                    *(float4 *) (pa.x_new + o) = v;
                } else {
                    v = *(const float4 *) (x + o);
                }
            }
            const float sq = warp_reduce_sum<32>(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
            if (lane == 0) {
                ssp[t][(i % (HC_DOWN_KC / 4)) / 32] = sq;
            }
            const float4 g = *(const float4 *) (gamma + k0 + k);
            *(uint2 *) (ys + t * ystride + k) = make_uint2(hc_pack_bf16(v.x * g.x, v.y * g.y), hc_pack_bf16(v.z * g.z, v.w * g.w));
        }
        hc_lds_sync();
        // the sums of squares in a fixed order, the results are the same in every run
        if (tid < HC_DOWN_TILE) {
#pragma unroll
            for (int q = 0; q < HC_DOWN_KC / 128; ++q) {
                ss[tid] += ssp[tid][q];
            }
        }
        for (int b = 0; b < HC_DOWN_KC / QK8_0; ++b) {
            // half hw of the 32 values of block b of this lane's row: Q8_0 with d folded in, or F32 w_inj
            uint32_t own[8];
            if (!is_inj) {
                uint16_t wc[9];
#pragma unroll
                for (int j = 0; j < 9; ++j) {
                    wc[j] = wn[j];
                }
                const int kb = (k0 + b * QK8_0) / QK8_0;
                if (kb + 1 < (s + 1) * n_embd / QK8_0) {
                    HC_DOWN_LOAD_W(kb + 1);
                }
                const float d = __half2float(__ushort_as_half(wc[0]));
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint16_t q2 = wc[1 + j];
                    own[j] = hc_pack_bf16(d * (float) (int8_t) (q2 & 0xFF), d * (float) (int8_t) (q2 >> 8));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 v = *(const float2 *) (wi + k0 + b * QK8_0 + 16 * hw + 2 * j);
                    own[j] = r16 < HC_N ? hc_pack_bf16(v.x, v.y) : 0u;
                }
            }
            uint32_t fr[2][8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t o = __builtin_amdgcn_permlanex16(own[j], own[j], 0x76543210u, 0xFEDCBA98u, false, false);
                fr[0][j] = hw == 0 ? own[j] : o;
                fr[1][j] = hw == 0 ? o : own[j];
            }
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                hc_short16 av;
                __builtin_memcpy(&av, fr[hh], sizeof(av));
#pragma unroll
                for (int c = 0; c < HC_DOWN_TILE / 16; ++c) {
                    const hc_short16 bv = *(const hc_short16 *) (ys + (16 * c + r16) * ystride + b * QK8_0 + hh * 16);
                    acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av, bv, acc[c]);
                }
            }
        }
    }

    hc_lds_sync();
    // D: lane holds token 16*c + lane % 16 and rows 2*i + lane / 16
    if (tid < HC_DOWN_TILE && t0 + tid < n_tokens) {
        rstd[(int64_t) (t0 + tid) * HC_N + s] = rsqrtf(ss[tid] / n_embd + eps);
    }
#pragma unroll
    for (int c = 0; c < HC_DOWN_TILE / 16; ++c) {
        const int t = t0 + 16 * c + r16;
        const float r = rsqrtf(ss[16 * c + r16] / n_embd + eps);
        if (is_inj) {
#pragma unroll
            for (int i = 0; i < HC_N / 2; ++i) {
                if (t < n_tokens) {
                    part_inj[((int64_t) s * n_tokens + t) * HC_N + 2 * i + hw] = r * acc[c][i];
                }
            }
            continue;
        }
        const int r0 = 16 * threadIdx.y;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v  = r * acc[c][i];
            const float vo = __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xFEDCBA98u, false, false));
            if ((hw == 0) == (i < 4) && t < n_tokens) {
                *(float2 *) (part + ((int64_t) s * n_tokens + t) * HC_DOWN_ROWS + r0 + 2 * i) = hw == 0 ? make_float2(v, vo) : make_float2(vo, v);
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = atomicAdd(&done[blockIdx.y], 1) == HC_N - 1;
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();
    const int nt = min(HC_DOWN_TILE, n_tokens - t0);
    for (int i = tid; i < nt * HC_DOWN_ROWS; i += 32 * HC_DOWN_NW) {
        const int64_t o = (int64_t) t0 * HC_DOWN_ROWS + i;
        float sum = 0.0f;
#pragma unroll
        for (int ih = 0; ih < HC_N; ++ih) {
            sum += part[(int64_t) ih * n_tokens * HC_DOWN_ROWS + o];
        }
        const float v = scale * sum;
        lo[o] = v / (1.0f + expf(-v));
    }
    if (tid < nt * HC_N) {
        const int64_t o = (int64_t) t0 * HC_N + tid;
        float sum = 0.0f;
#pragma unroll
        for (int ih = 0; ih < HC_N; ++ih) {
            sum += part_inj[(int64_t) ih * n_tokens * HC_N + o];
        }
        inject[o] = inj_scale * sum;
    }
#undef HC_DOWN_LOAD_W
#else
    GGML_UNUSED_VARS(w, w_row, w_inj, x, gamma, rstd, part, part_inj, done, lo, inject, n_embd, n_tokens, eps, scale, inj_scale, pa);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

int ggml_cuda_hc_mix_match(const ggml_cgraph * cgraph, int i, ggml_cuda_hc_mix_nodes & m) {
    static const bool off = getenv("GGML_CUDA_NO_HC_WMMA") != nullptr || getenv("GGML_CUDA_NO_HC_MIX") != nullptr;
    static const bool dbg = getenv("GGML_CUDA_HC_MIX_DEBUG") != nullptr;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (off || !GGML_CUDA_CC_IS_RDNA3(cc) || i + 2 >= cgraph->n_nodes) {
        return -1;
    }
#define HC_MIX_FAIL(why) do { if (dbg) { fprintf(stderr, "hc_mix %d %s: %s\n", i, cgraph->nodes[i]->name, why); } return -1; } while (0)
    m = {};
    m.rms = cgraph->nodes[i];
    ggml_tensor * mul = cgraph->nodes[i + 1];
    if (m.rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || mul->src[0] != m.rms || m.rms->ne[2] < 32) {
        return -1;
    }
    // the roles of the nodes after the norm, in any order: the mix ends with the last of them
    int last = -1;
    for (int j = i + 2; j < std::min(cgraph->n_nodes, i + 24); ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        bool known = true;
        if (!m.xn && t->op == GGML_OP_RESHAPE && t->src[0] == mul) {
            m.xn = t;
        } else if (m.xn && !m.xn3 && t->op == GGML_OP_RESHAPE && t->src[0] == m.xn) {
            m.xn3 = t;
        } else if (m.xn && !m.inj_mm && t->op == GGML_OP_MUL_MAT && t->src[1] == m.xn && t->src[0]->type == GGML_TYPE_F32) {
            m.inj_mm = t;
        } else if (m.inj_mm && !m.inject && t->op == GGML_OP_SCALE && t->src[0] == m.inj_mm) {
            m.inject = t;
        } else if (m.xn && !m.dn_mm && t->op == GGML_OP_MUL_MAT && t->src[1] == m.xn && t->src[0]->type == GGML_TYPE_Q8_0) {
            m.dn_mm = t;
        } else if (m.dn_mm && !m.dn_scale && t->op == GGML_OP_SCALE && t->src[0] == m.dn_mm) {
            m.dn_scale = t;
        } else if (m.dn_scale && !m.lo && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU && t->src[0] == m.dn_scale) {
            m.lo = t;
        } else if (m.lo && !m.up_mm && t->op == GGML_OP_MUL_MAT && t->src[1] == m.lo) {
            m.up_mm = t;
        } else if (m.up_mm && !m.gate && t->op == GGML_OP_RESHAPE && t->src[0] == m.up_mm) {
            m.gate = t;
        } else if (m.xn3 && m.gate && !m.pre && t->op == GGML_OP_DSV4_HC_PRE && t->src[0] == m.xn3 && t->src[1] == m.gate) {
            m.pre = t;
        } else {
            known = false;
        }
        if (!known) {
            if (dbg) {
                fprintf(stderr, "hc_mix %d: unknown %d %s %s (src0 %s src1 %s), have xn %d xn3 %d inj %d %d dn %d %d lo %d up %d gate %d\n", i, j,
                    ggml_op_desc(t), t->name, t->src[0] ? t->src[0]->name : "-", t->src[1] ? t->src[1]->name : "-",
                    !!m.xn, !!m.xn3, !!m.inj_mm, !!m.inject, !!m.dn_mm, !!m.dn_scale, !!m.lo, !!m.up_mm, !!m.gate);
            }
            return -1;
        }
        if (m.xn && m.xn3 && m.inj_mm && m.inject && m.dn_mm && m.dn_scale && m.lo && m.up_mm && m.gate && m.pre) {
            last = j;
            break;
        }
    }
    if (last < 0) {
        HC_MIX_FAIL("incomplete");
    }
    // the intermediate nodes are read only by the mix (views by their use count, their sources have one use each)
    for (int j = i; j < last; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t == m.inject || t == m.pre) {
            continue;
        }
        const int want = t == m.xn ? 3 : 1;
        if (ggml_node_get_use_count(cgraph, j) != want || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            HC_MIX_FAIL("uses");
        }
    }
    const ggml_tensor * x     = m.rms->src[0];
    const ggml_tensor * gamma = mul->src[1];
    const ggml_tensor * w_inj = m.inj_mm->src[0];
    const ggml_tensor * w_dn  = m.dn_mm->src[0];
    const int64_t n_embd = x->ne[0], T = x->ne[2];
    const bool shapes =
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[1] == HC_N && x->ne[3] == 1 && T >= 32 &&
        n_embd % HC_DOWN_KC == 0 && n_embd % HC_EB == 0 &&
        gamma->type == GGML_TYPE_F32 && ggml_is_contiguous(gamma) && gamma->ne[0] == n_embd && gamma->ne[1] == HC_N && ggml_nrows(gamma) == HC_N &&
        w_inj->type == GGML_TYPE_F32 && ggml_is_contiguous(w_inj) && w_inj->ne[0] == HC_N * n_embd && w_inj->ne[1] == HC_N && w_inj->ne[2] == 1 &&
        w_dn->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(w_dn) && w_dn->ne[0] == HC_N * n_embd && w_dn->ne[1] == HC_DOWN_ROWS && w_dn->ne[2] == 1 &&
        m.inject->type == GGML_TYPE_F32 && ggml_is_contiguous(m.inject) && m.lo->type == GGML_TYPE_F32 && ggml_is_contiguous(m.lo) &&
        ggml_get_op_params_f32(m.inject, 1) == 0.0f && ggml_get_op_params_f32(m.dn_scale, 1) == 0.0f &&
        ggml_get_op_params_i32(m.pre, 1) != 0 && ggml_cuda_hc_up_pre_supported(m.up_mm, m.pre) && m.up_mm->src[0]->ne[0] == HC_DOWN_ROWS;
    if (!shapes) {
        HC_MIX_FAIL("shapes");
    }
#undef HC_MIX_FAIL
    if (dbg) {
        fprintf(stderr, "hc_mix %d: match %d\n", i, last);
    }
    return last;
}

bool ggml_cuda_hc_post_mix_supported(const ggml_tensor * post, const ggml_cuda_hc_mix_nodes & m) {
    static const bool off = getenv("GGML_CUDA_NO_HC_POST_MIX") != nullptr;
    if (off || post->op != GGML_OP_DSV4_HC_POST || m.rms->src[0] != post || post->src[3] != nullptr) {
        return false;
    }
    const ggml_tensor * out = post->src[0];
    const ggml_tensor * res = post->src[1];
    const ggml_tensor * pw  = post->src[2];
    // the blocks of a tile read out while the others write x_new
    const char * a = (const char *) out->data, * b = (const char *) post->data;
    const bool overlap = a < b + ggml_nbytes(post) && b < a + ggml_nbytes(out);
    return !overlap && post->type == GGML_TYPE_F32 && ggml_is_contiguous(post) &&
        res->type == GGML_TYPE_F32 && ggml_is_contiguous(res) && ggml_are_same_shape(res, post) &&
        out->type == GGML_TYPE_F32 && out->nb[0] == sizeof(float) && out->ne[0] == post->ne[0] && out->ne[1] == post->ne[2] &&
        out->nb[1] % 16 == 0 && ((uintptr_t) out->data) % 16 == 0 &&
        pw->type == GGML_TYPE_F32 && pw->ne[0] == HC_N && pw->ne[1] == post->ne[2];
}

void ggml_cuda_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_nodes & m, const ggml_tensor * post) {
    const ggml_tensor * x     = m.rms->src[0];
    const ggml_tensor * gamma = m.xn->src[0]->src[1];
    const ggml_tensor * w_inj = m.inj_mm->src[0];
    const ggml_tensor * w_dn  = m.dn_mm->src[0];
    const int n_embd = x->ne[0], T = x->ne[2];
    cudaStream_t stream = ctx.stream();

    const int n_tiles = (T + HC_DOWN_TILE - 1) / HC_DOWN_TILE;
    ggml_cuda_pool_alloc<float> rstd(ctx.pool(), (size_t) HC_N * T);
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) HC_N * T * HC_DOWN_ROWS);
    ggml_cuda_pool_alloc<float> part_inj(ctx.pool(), (size_t) HC_N * T * HC_N);
    ggml_cuda_pool_alloc<int>   done(ctx.pool(), n_tiles);
    CUDA_CHECK(cudaMemsetAsync(done.get(), 0, n_tiles * sizeof(int), stream));
    hc_post_args pa = {};
    float * lo     = (float *) m.lo->data;
    float * inject = (float *) m.inject->data;
    ggml_cuda_pool_alloc<float> lo_tmp(ctx.pool()), inject_tmp(ctx.pool());
    if (post != nullptr) {
        const ggml_tensor * out = post->src[0];
        const ggml_tensor * pw  = post->src[2];
        pa = { (const float *) post->src[1]->data, (const float *) out->data, (int64_t) (out->nb[1] / sizeof(float)),
               (const float *) pw->data, (int64_t) (pw->nb[0] / sizeof(float)), (int64_t) (pw->nb[1] / sizeof(float)), (float *) post->data };
        // lo and inject may take the memory of the inputs of the combine (dead after it), which other blocks still read
        auto overlaps = [&](const ggml_tensor * t) {
            for (const ggml_tensor * in : { out, (const ggml_tensor *) post->src[1], pw }) {
                const char * a = (const char *) t->data, * b = (const char *) in->data;
                if (a < b + ggml_nbytes(in) && b < a + ggml_nbytes(t)) {
                    return true;
                }
            }
            return false;
        };
        if (overlaps(m.lo)) {
            lo = lo_tmp.alloc(ggml_nelements(m.lo));
        }
        if (overlaps(m.inject)) {
            inject = inject_tmp.alloc(ggml_nelements(m.inject));
        }
    }
    auto kernel = post != nullptr ? hc_down_kernel<true> : hc_down_kernel<false>;
    kernel<<<dim3(HC_N, n_tiles, 1), dim3(32, HC_DOWN_NW, 1), 0, stream>>>(
        (const uint8_t *) w_dn->data, w_dn->nb[1], (const float *) w_inj->data, (const float *) x->data, (const float *) gamma->data,
        rstd.get(), part.get(), part_inj.get(), done.get(), lo, inject,
        n_embd, T, ggml_get_op_params_f32(m.rms, 0), ggml_get_op_params_f32(m.dn_scale, 0), ggml_get_op_params_f32(m.inject, 0), pa);
    CUDA_CHECK(cudaGetLastError());
    if (lo != m.lo->data) {
        CUDA_CHECK(cudaMemcpyAsync(m.lo->data, lo, ggml_nbytes(m.lo), cudaMemcpyDeviceToDevice, stream));
    }
    if (inject != m.inject->data) {
        CUDA_CHECK(cudaMemcpyAsync(m.inject->data, inject, ggml_nbytes(m.inject), cudaMemcpyDeviceToDevice, stream));
    }

    hc_up_pre_run(ctx, m.up_mm, m.pre, x, rstd.get(), (const float *) gamma->data);
}

#else

bool ggml_cuda_hc_up_pre_supported(const ggml_tensor *, const ggml_tensor *) {
    return false;
}

void ggml_cuda_hc_up_pre(ggml_backend_cuda_context &, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("fatal error");
}

int ggml_cuda_hc_mix_match(const ggml_cgraph *, int, ggml_cuda_hc_mix_nodes &) {
    return -1;
}

bool ggml_cuda_hc_post_mix_supported(const ggml_tensor *, const ggml_cuda_hc_mix_nodes &) {
    return false;
}

void ggml_cuda_hc_mix(ggml_backend_cuda_context &, const ggml_cuda_hc_mix_nodes &, const ggml_tensor *) {
    GGML_ABORT("fatal error");
}

#endif // defined(GGML_USE_HIP)
