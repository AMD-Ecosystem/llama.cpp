#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

template <int S_v, bool KDA, bool keep_rs_t, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const int32_t * state_rows,
                                     int64_t       state_row_stride) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v, or the cache rows that
    // state_rows index when the state is read in place (see ggml_cuda_gdn_state_rows).
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t seq_in_offset        = state_rows ? state_rows[sequence] * state_row_stride : sequence * H * S_v * S_v;
    const int64_t state_in_offset      = seq_in_offset + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// Prompt batches on RDNA3 (S_v 128, scalar gate, no snapshots), chunks of GDN_CH_C tokens with BF16 WMMA, each product as
// hi*hi + lo*hi + hi*lo of the BF16 high/residual parts of the FP32 operands. Per chunk with prefix log decays gamma:
//   A = strict_tril(beta_i k_i.k_j e^(gamma_i - gamma_j)), T = (I + A)^-1, P = tril(q_i.k_j e^(gamma_i - gamma_j)),
//   delta = beta (v - e^gamma K S), U = T delta, out = e^gamma Q S + P U, S = e^gamma_last S + K^T (e^(gamma_last - gamma) U).
// A block per half of the value columns of a head (both blocks compute the k and q side), wave w holds 16 value columns
// of the state in WMMA accumulators and turns them (and its delta and U) into B operands in registers; q, k, K^T, P and T
// go through LDS, small enough for all blocks to be resident: each block runs through all chunks.
constexpr int GDN_CH_C     = 16;
constexpr int GDN_CH_NW    = 8;
constexpr int GDN_CH_SPLIT = 128 / (16 * GDN_CH_NW);

typedef short    gdn_short16 __attribute__((ext_vector_type(16)));
typedef float    gdn_float8  __attribute__((ext_vector_type(8)));
typedef uint32_t gdn_uint8   __attribute__((ext_vector_type(8)));

// after the products with q and k, their memory holds the partial products k.k (first half of the waves) and q.k (second half)
// over a part of the d-tiles each, A, P and T
struct gdn_ch_late {
    float    part[GDN_CH_NW][GDN_CH_C * GDN_CH_C];
    float    lower[GDN_CH_C * GDN_CH_C];
    uint16_t ph[GDN_CH_C * GDN_CH_C], pl[GDN_CH_C * GDN_CH_C], th[GDN_CH_C * GDN_CH_C], tl[GDN_CH_C * GDN_CH_C];
};

struct gdn_ch_smem {
    union {
        struct {
            uint16_t qh[GDN_CH_C * 128], ql[GDN_CH_C * 128]; // [t][d], 16-value groups of row t xor-swizzled by t % 8
            uint16_t kh[GDN_CH_C * 128], kl[GDN_CH_C * 128];
        };
        gdn_ch_late late;
    };
    uint16_t kth[128 * GDN_CH_C], ktl[128 * GDN_CH_C];      // [d][t]
    float    gamma[GDN_CH_C], egamma[GDN_CH_C], beta[GDN_CH_C];
};
static_assert(sizeof(gdn_ch_late) <= 4 * GDN_CH_C * 128 * sizeof(uint16_t), "GDN chunk LDS overlap");

static __device__ __forceinline__ int gdn_ch_swz(const int t, const int d) {
    return t * 128 + (((d >> 4) ^ (t & 7)) << 4) + (d & 15);
}

// x = h + l to about 2^-15 relative: h rounded to BF16 (the residual is exact in FP32), l the truncated residual
static __device__ __forceinline__ void gdn_ch_split(const float x, uint32_t & h, uint32_t & l) {
    const uint32_t hb = (__float_as_uint(x) + 0x8000u) & 0xFFFF0000u;
    h = hb >> 16;
    l = __float_as_uint(x - __uint_as_float(hb)) >> 16;
}

// as gdn_ch_split for a pair, packed with a in the low halves
static __device__ __forceinline__ void gdn_ch_split2(const float a, const float b, uint32_t & h, uint32_t & l) {
    const uint32_t ha = (__float_as_uint(a) + 0x8000u) & 0xFFFF0000u;
    const uint32_t hb = (__float_as_uint(b) + 0x8000u) & 0xFFFF0000u;
    h = __builtin_amdgcn_perm(hb, ha, 0x07060302u);
    l = __builtin_amdgcn_perm(__float_as_uint(b - __uint_as_float(hb)), __float_as_uint(a - __uint_as_float(ha)), 0x07060302u);
}

// B operand (k = rows of the tile, n = lane % 16) from an accumulator tile, which holds rows 2*i + lane / 16
static __device__ __forceinline__ void gdn_ch_frag(const gdn_float8 & x, gdn_short16 & fh, gdn_short16 & fl, const int hw) {
    uint32_t h[8], l[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float own = x[i];
        const float oth = __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(own), __float_as_uint(own), 0x76543210u, 0xFEDCBA98u, false, false));
        gdn_ch_split2(hw == 0 ? own : oth, hw == 0 ? oth : own, h[i], l[i]);
    }
    fh = __builtin_bit_cast(gdn_short16, gdn_uint8{h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]});
    fl = __builtin_bit_cast(gdn_short16, gdn_uint8{l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7]});
}

// barrier for the LDS only: __syncthreads also waits for the global loads in flight, here the prefetched inputs
static __device__ __forceinline__ void gdn_ch_sync() {
#if defined(GGML_USE_HIP)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif // defined(GGML_USE_HIP)
}

static __device__ __forceinline__ gdn_short16 gdn_ch_ld(const uint16_t * p) {
    const uint4 a = ((const uint4 *) p)[0], b = ((const uint4 *) p)[1];
    return __builtin_bit_cast(gdn_short16, gdn_uint8{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w});
}

static __device__ __forceinline__ void gdn_ch_mma(gdn_float8 & c, const gdn_short16 & ah, const gdn_short16 & al,
        const gdn_short16 & bh, const gdn_short16 & bl) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(al, bh, c);
    c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bl, c);
    c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bh, c);
#else
    GGML_UNUSED_VARS(c, ah, al, bh, bl);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

static __global__ void __launch_bounds__(32 * GDN_CH_NW, 1) gated_delta_net_chunk_cuda(
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ g, const float * __restrict__ beta, const float * __restrict__ curr_state,
        float * __restrict__ dst, float * __restrict__ state, const int64_t H, const int64_t n_tokens,
        const int64_t sq1, const int64_t sq2, const int64_t sq3, const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sb1, const int64_t sb2, const int64_t sb3, const uint3 neqk1_magic, const uint3 rq3_magic, const float scale) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    constexpr int S = 128, C = GDN_CH_C;
    __shared__ gdn_ch_smem sm;

    const int lane = threadIdx.x, w = threadIdx.y, tid = w * 32 + lane, hw = lane / 16, r16 = lane % 16;
    const uint32_t h_idx = blockIdx.x / GDN_CH_SPLIT, sequence = blockIdx.y;
    const int      col   = (blockIdx.x % GDN_CH_SPLIT) * 16 * GDN_CH_NW + 16 * w + r16;
    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);
    const float * qh_ptr = q + iq3 * sq3 + iq1 * sq1;
    const float * kh_ptr = k + iq3 * sq3 + iq1 * sq1;
    const float * v_col  = v + sequence * sv3 + h_idx * sv1 + col;
    const int64_t gb0    = sequence * sb3 + h_idx * sb1;
    float * out = dst + (sequence * n_tokens * H + h_idx) * S + col;

    // state tile j: S[d][v] with v = col, d = 16 j + 2 i + lane / 16; the state tensors are [v][d]
    gdn_float8 st[S / 16];
    {
        const float * s_in = curr_state + (sequence * H + h_idx) * S * S + col * S;
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                st[j][i] = s_in[16 * j + 2 * i + hw];
            }
        }
    }

    constexpr int NQK = C * (S / 4) / (32 * GDN_CH_NW); // float4 of q and of k per thread
    float4 qn[NQK], kn[NQK];
    float  vn[8], gbn;
    // a macro, not a lambda: the arrays a lambda captures stay in scratch memory
#define GDN_CH_LOAD_CHUNK(t0)                                                                              \
    _Pragma("unroll") for (int m = 0; m < NQK; ++m) {                                                       \
        const int j = tid + 32 * GDN_CH_NW * m, t = j % C, c4 = j / C;                                      \
        qn[m] = kn[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);                                               \
        if ((t0) + t < n_tokens) {                                                                          \
            qn[m] = *(const float4 *) (qh_ptr + ((t0) + t) * sq2 + 4 * c4);                                 \
            kn[m] = *(const float4 *) (kh_ptr + ((t0) + t) * sq2 + 4 * c4);                                 \
        }                                                                                                   \
    }                                                                                                       \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {                                                         \
        const int64_t t = (t0) + 2 * i + hw;                                                                \
        vn[i] = t < n_tokens ? v_col[t * sv2] : 0.0f;                                                       \
    }                                                                                                       \
    gbn = 0.0f;                                                                                             \
    if (tid < 2 * C && (t0) + tid % C < n_tokens) {                                                         \
        gbn = (tid < C ? g : beta)[gb0 + ((t0) + tid % C) * sb2];                                           \
    }
    GDN_CH_LOAD_CHUNK(0);

    for (int64_t t0 = 0; t0 < n_tokens; t0 += C) {
        const int valid = (int) min((int64_t) C, n_tokens - t0);
        // the chunk's q (scaled), k and K^T as BF16 high/residual parts, the prefix log decays and beta
#pragma unroll
        for (int m = 0; m < NQK; ++m) {
            const int j = tid + 32 * GDN_CH_NW * m, t = j % C, d = 4 * (j / C); // lanes along t: conflict-free K^T stores
            const float qv[4] = { qn[m].x * scale, qn[m].y * scale, qn[m].z * scale, qn[m].w * scale };
            const float kv[4] = { kn[m].x, kn[m].y, kn[m].z, kn[m].w };
            uint32_t qhv[2], qlv[2], khv[2], klv[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                gdn_ch_split2(qv[2 * e], qv[2 * e + 1], qhv[e], qlv[e]);
                gdn_ch_split2(kv[2 * e], kv[2 * e + 1], khv[e], klv[e]);
                sm.kth[(d + 2 * e + 0) * C + t] = khv[e] & 0xFFFFu;
                sm.kth[(d + 2 * e + 1) * C + t] = khv[e] >> 16;
                sm.ktl[(d + 2 * e + 0) * C + t] = klv[e] & 0xFFFFu;
                sm.ktl[(d + 2 * e + 1) * C + t] = klv[e] >> 16;
            }
            const int o = gdn_ch_swz(t, d);
            *(uint2 *) (sm.qh + o) = make_uint2(qhv[0], qhv[1]);
            *(uint2 *) (sm.ql + o) = make_uint2(qlv[0], qlv[1]);
            *(uint2 *) (sm.kh + o) = make_uint2(khv[0], khv[1]);
            *(uint2 *) (sm.kl + o) = make_uint2(klv[0], klv[1]);
        }
        float v_cur[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v_cur[i] = vn[i];
        }
        if (w == 0) {
            // lanes 0-15 the log decays (summed), lanes 16-31 beta
            float x = gbn;
#pragma unroll
            for (int off = 1; off < C; off *= 2) {
                const float y = __shfl_up_sync(0xffffffff, x, off, C);
                if (r16 >= off) {
                    x += y;
                }
            }
            if (hw == 0) {
                sm.gamma[r16]  = x;
                sm.egamma[r16] = expf(x);
            } else {
                sm.beta[r16] = gbn;
            }
        }
        gdn_ch_sync();
        if (t0 + C < n_tokens) {
            GDN_CH_LOAD_CHUNK(t0 + C);
        }

        // K S and Q S for this wave's columns
        gdn_float8 ks = {}, qs = {};
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            gdn_short16 sh, sl;
            gdn_ch_frag(st[j], sh, sl, hw);
            const int o = gdn_ch_swz(r16, 16 * j);
            gdn_ch_mma(ks, gdn_ch_ld(sm.kh + o), gdn_ch_ld(sm.kl + o), sh, sl);
            gdn_ch_mma(qs, gdn_ch_ld(sm.qh + o), gdn_ch_ld(sm.ql + o), sh, sl);
        }
        // partial k.k (first half of the waves) and q.k (second half) over a part of the d-tiles each
        constexpr int JP = (S / 16) / (GDN_CH_NW / 2);
        gdn_float8 x = {};
#pragma unroll
        for (int jj = 0; jj < JP; ++jj) {
            const int o = gdn_ch_swz(r16, 16 * (JP * (w % (GDN_CH_NW / 2)) + jj));
            const gdn_short16 bh = gdn_ch_ld(sm.kh + o), bl = gdn_ch_ld(sm.kl + o);
            if (w < GDN_CH_NW / 2) {
                gdn_ch_mma(x, bh, bl, bh, bl);
            } else {
                gdn_ch_mma(x, gdn_ch_ld(sm.qh + o), gdn_ch_ld(sm.ql + o), bh, bl);
            }
        }
        gdn_float8 delta;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = 2 * i + hw;
            delta[i] = sm.beta[t] * (v_cur[i] - sm.egamma[t] * ks[i]);
        }
        gdn_ch_sync(); // q and k are no longer read
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm.late.part[w][(2 * i + hw) * C + r16] = x[i];
        }
        gdn_ch_sync();

        // A (for the inverse) and P, the partial sums in a fixed order
        for (int e = tid; e < C * C; e += 32 * GDN_CH_NW) {
            const int i = e / C, j = e % C;
            float a = 0.0f, p = 0.0f;
#pragma unroll
            for (int ww = 0; ww < GDN_CH_NW / 2; ++ww) {
                a += sm.late.part[ww][e];
                p += sm.late.part[GDN_CH_NW / 2 + ww][e];
            }
            sm.late.lower[e] = j < i ? a * sm.beta[i] * expf(sm.gamma[i] - sm.gamma[j]) : 0.0f;
            uint32_t h, l;
            gdn_ch_split(j <= i ? p * expf(sm.gamma[i] - sm.gamma[j]) : 0.0f, h, l);
            sm.late.ph[e] = h;
            sm.late.pl[e] = l;
        }
        gdn_ch_sync();

        // T = (I + A)^-1 by forward substitution, the rows w, w + NW, .. of a wave interleaved
        {
            constexpr int NR = C / GDN_CH_NW;
            float xr[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int row = w + r * GDN_CH_NW;
                xr[r] = lane == row ? 1.0f : (lane < row ? -sm.late.lower[row * C + lane] : 0.0f);
            }
            for (int pivot = C - 2; pivot > 0; --pivot) {
                const float lp = lane < pivot ? sm.late.lower[pivot * C + lane] : 0.0f;
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const float xp = __shfl_sync(0xffffffff, xr[r], pivot, 32);
                    if (pivot < w + r * GDN_CH_NW) {
                        xr[r] -= xp * lp;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int row = w + r * GDN_CH_NW;
                if (lane < C) {
                    uint32_t h, l;
                    gdn_ch_split(xr[r], h, l);
                    sm.late.th[row * C + lane] = h;
                    sm.late.tl[row * C + lane] = l;
                }
            }
        }
        gdn_ch_sync();

        // U = T delta, out = e^gamma Q S + P U
        gdn_short16 bh, bl;
        gdn_ch_frag(delta, bh, bl, hw);
        gdn_float8 u = {};
        gdn_ch_mma(u, gdn_ch_ld(sm.late.th + r16 * C), gdn_ch_ld(sm.late.tl + r16 * C), bh, bl);
        gdn_ch_frag(u, bh, bl, hw);
        gdn_float8 pu = {};
        gdn_ch_mma(pu, gdn_ch_ld(sm.late.ph + r16 * C), gdn_ch_ld(sm.late.pl + r16 * C), bh, bl);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = 2 * i + hw;
            if (t < valid) {
                out[(t0 + t) * S * H] = sm.egamma[t] * qs[i] + pu[i];
            }
        }

        // S = e^gamma_last S + K^T (e^(gamma_last - gamma) U); the tokens past the end have no decay and no update
        const float glast = sm.gamma[C - 1];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            u[i] *= expf(glast - sm.gamma[2 * i + hw]);
        }
        gdn_ch_frag(u, bh, bl, hw);
        const float dc = sm.egamma[C - 1];
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                st[j][i] *= dc;
            }
            gdn_ch_mma(st[j], gdn_ch_ld(sm.kth + (16 * j + r16) * C), gdn_ch_ld(sm.ktl + (16 * j + r16) * C), bh, bl);
        }
        gdn_ch_sync();
    }

#undef GDN_CH_LOAD_CHUNK
    float * s_out = state + (sequence * H + h_idx) * S * S + col * S;
#pragma unroll
    for (int j = 0; j < S / 16; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_out[16 * j + 2 * i + hw] = st[j][i];
        }
    }
#else
    GGML_UNUSED_VARS(q, k, v, g, beta, curr_state, dst, state, H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
        neqk1_magic, rq3_magic, scale);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

template <bool KDA, bool keep_rs_t>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const int32_t * state_rows, int64_t state_row_stride,
        cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_rows, state_row_stride);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_rows, state_row_stride);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_rows, state_row_stride);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_rows, state_row_stride);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

const ggml_tensor * ggml_cuda_gdn_state_rows(const ggml_tensor * gdn) {
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return nullptr;
    }
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * state = gdn->src[5];
    const ggml_tensor * rows  = state->view_src ? state->view_src : state;
    if (rows->op != GGML_OP_GET_ROWS || state->view_offs != 0 || ggml_nbytes(state) != ggml_nbytes(rows)) {
        return nullptr;
    }
    const ggml_tensor * src  = rows->src[0];
    const ggml_tensor * idxs = rows->src[1];

    // One sequence: with several, a block writing its snapshot into the cache could overwrite the row another block
    // still reads. Fewer than 64 tokens keeps out the MMA kernel, which reads the gathered copy (see
    // select_gdn_mma_path).
    const bool in_place = v->ne[3] == 1 && v->ne[2] < 64 && ggml_nelements(idxs) == 1 && idxs->type == GGML_TYPE_I32 &&
        rows->type == GGML_TYPE_F32 && src->type == GGML_TYPE_F32 && ggml_nrows(rows) == 1 &&
        rows->ne[0] == v->ne[0]*v->ne[0]*v->ne[1] && src->ne[0] == rows->ne[0] && src->ne[2] == 1 && src->ne[3] == 1 &&
        src->nb[0] == sizeof(float) && src->nb[1] % sizeof(float) == 0;
    return in_place ? rows : nullptr;
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    // the state read in place through the row indices of the GET_ROWS that gathers it, see ggml_cuda_gdn_state_rows
    const int32_t * state_rows       = nullptr;
    int64_t         state_row_stride = 0;
    if (const ggml_tensor * rows = ggml_cuda_gdn_state_rows(dst)) {
        s_d              = (const float *) rows->src[0]->data;
        state_rows       = (const int32_t *) rows->src[1]->data;
        state_row_stride = rows->src[0]->nb[1] / sizeof(float);
    }

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    }
    const int  cc      = ggml_cuda_info().devices[ctx.device].cc;
    const bool aligned = (((uintptr_t) q_d | (uintptr_t) k_d) & 15) == 0 && sq1 % 4 == 0 && sq2 % 4 == 0 && sq3 % 4 == 0;
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) && !kda && !keep_rs && S_v == 128 && neq0 == 128 && state_rows == nullptr && n_tokens >= 64 &&
            aligned) {
        const uint3 neqk1_magic = init_fastdiv_values(neqk1);
        const uint3 rq3_magic   = init_fastdiv_values(rq3);
        gated_delta_net_chunk_cuda<<<dim3(H * GDN_CH_SPLIT, n_seqs, 1), dim3(32, GDN_CH_NW, 1), 0, stream>>>(q_d, k_d, v_d, g_d, b_d, s_d,
            dst_d, state_d, H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_rows, state_row_stride, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_rows, state_row_stride, stream);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_rows, state_row_stride, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_rows, state_row_stride, stream);
        }
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
