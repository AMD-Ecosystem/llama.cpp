#include "gated_delta_net_chunked.cuh"

// Chunked delta rule (WY representation / UT transform) for the scalar-gate gated delta net.
//
// The sequence is cut into chunks of GDN_CHUNK tokens and the rank-1 state updates inside a chunk
// are folded into (I + A)^-1, so the recurrence's inner loops become dense matmuls over LDS. One
// block walks the chunks of one (head, sequence), which keeps the per-chunk intermediates in LDS
// and the state in registers.
//
// Per head and chunk, rows are tokens and indices are (row, col):
//   g_cs        = inclusive cumsum of the log decay within the chunk, g_last = g_cs[GDN_CHUNK-1]
//   A[i][j]     = beta[i] * dot(K_i, K_j) * exp(g_cs[i] - g_cs[j])          for j <  i, else 0
//   Tinv        = (I + A)^-1, unit lower triangular
//   qk[i][j]    = dot(Q_i, K_j) * exp(g_cs[i] - g_cs[j])                    for j <= i, else 0
//   Y[r][c]     = V[r][c]*beta[r] - sum_a K[r][a]*beta[r]*exp(g_cs[r]) * S[a][c]
//   v_new[t][c] = sum_{r<=t} Tinv[t][r] * Y[r][c]
//   out[i][c]   = sum_a S[a][c]*Q[i][a]*exp(g_cs[i]) + sum_t v_new[t][c]*qk[i][t]
//   S[a][c]     = S[a][c]*exp(g_last) + sum_t K[t][a]*exp(g_last-g_cs[t]) * v_new[t][c]
//
// Everything after Tinv is independent per state column, which is what lets the state live in
// registers spread across the block.
//
// Two constraints keep a whole chunk inside the 64 KB LDS budget:
//   - GDN_CHUNK is 32. At 64 the chunk's U, W and qk alone need 80 KB.
//   - U and W are never materialised. v_new = U - W S, with U = Tinv (V beta) and
//     W = Tinv (K beta exp(g_cs)), is rewritten as v_new = Tinv (V beta - (K beta exp(g_cs)) S),
//     so one [GDN_CHUNK][GDN_HEAD_DIM] buffer holds V beta, becomes Y, then becomes v_new in place.

static constexpr int GDN_CHUNK      = 32;
static constexpr int GDN_HEAD_DIM   = 128;   // the only head size this path handles
static constexpr int GDN_BLOCK_SIZE = 1024;

// +1 breaks the power-of-two stride so that a column walk spreads over the LDS banks
static constexpr int GDN_HEAD_PITCH  = GDN_HEAD_DIM + 1;
static constexpr int GDN_CHUNK_PITCH = GDN_CHUNK + 1;

// Lanes cooperating on one adjacent pair of state columns. Sixteen of them fit inside a wave32, so
// their reductions stay cross-lane with no LDS traffic and no barrier, and holding a pair rather
// than a single column lets every staged K/Q element feed two FMAs.
static constexpr int GDN_COL_LANES     = 16;
static constexpr int GDN_ROWS_PER_LANE = GDN_HEAD_DIM / GDN_COL_LANES;

#if defined(GGML_USE_HIP) && defined(RDNA3_5)
template <int N>
static __device__ __forceinline__ float gdn_dpp_shl_add(float x) {
    // row_shl:N makes lane i read lane i+N within its row of 16, and the move folds into the add
    const int y = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), 0x100 | N, 0xf, 0xf, true);
    return x + __builtin_bit_cast(float, y);
}
#endif

// Sum x across the GDN_COL_LANES lanes of a column pair; only lane 0 of the group ends up with the
// result, and the callers write from that lane. On RDNA the DPP form keeps the reduction on the
// VALU, where the cross-lane move is a free modifier on the add, while the portable shuffle lowers
// to ds_bpermute_b32 and would contend with the staged tiles for the LDS pipe.
static __device__ __forceinline__ float gdn_sum_to_lane0(float x) {
#if defined(GGML_USE_HIP) && defined(RDNA3_5)
    static_assert(GDN_COL_LANES == 16, "the row_shl chain below covers exactly 16 lanes");
    x = gdn_dpp_shl_add<1>(x);
    x = gdn_dpp_shl_add<2>(x);
    x = gdn_dpp_shl_add<4>(x);
    x = gdn_dpp_shl_add<8>(x);
    return x;
#else
#pragma unroll
    for (int mask = 1; mask < GDN_COL_LANES; mask <<= 1) {
        x += ggml_cuda_shfl_xor(x, mask, WARP_SIZE);
    }
    return x;
#endif
}

// The decay cumsum is converted to base 2 once per chunk, so every decay afterwards is a single
// v_exp_f32 with no scaling multiply. The raw instruction also skips the denormal rescue that OCML
// wraps around expf, which costs nothing here: an exponent that far negative means a fully decayed
// state, and flushing it to zero is the intended result.
static constexpr float GDN_LOG2E = 1.44269504088896340736f;

static __device__ __forceinline__ float gdn_exp2(float x) {
#if defined(GGML_USE_HIP)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

bool ggml_cuda_gdn_chunked_supported(bool kda, bool keep_rs, int64_t S_v, int64_t n_tokens) {
    static const bool enabled = []() {
        const char * env = getenv("GGML_CUDA_GDN_CHUNKED");
        return env == nullptr || std::atoi(env) != 0;
    }();

    if (!enabled || kda || keep_rs || S_v != GDN_HEAD_DIM || n_tokens <= GDN_CHUNK) {
        return false;
    }

    // The chunk size, the lane mapping, the 16-lane reduction, the LDS pitches and the occupancy
    // target are all sized for RDNA3.5: wave32, 64 LDS banks and 1536 VGPRs per SIMD.
    return GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}

// On RDNA3.5 a block of GDN_BLOCK_SIZE threads is 32 waves, and two blocks per WGP come to 16 waves
// per SIMD; requesting that caps the register allocation at 1536/16 = 96, which is what keeps both
// blocks resident. The kernel is still compiled for every target in the build, and on those the
// request would be unreachable and -Wpass-failed would turn it into a build error.
#if defined(RDNA3_5)
#define GDN_MIN_WAVES_PER_SIMD 16
#else
#define GDN_MIN_WAVES_PER_SIMD 1
#endif

// CU mode confines a block to one CU, which halves the LDS contention domain. It costs no residency:
// a WGP holds floor(128 KB / 57.25 KB) = 2 of these blocks in WGP mode and 2*floor(64 KB / 57.25 KB)
// = 2 in CU mode. It only pays once every CU has a block to run, hence the launch-time choice below.
#if defined(GGML_USE_HIP) && defined(RDNA3_5)
#define GDN_CU_MODE __attribute__((target("cumode")))
#else
#define GDN_CU_MODE
#endif

// The work-group processor mode is a function attribute, so it cannot be a template parameter: the
// two entry points below share this body and differ only in that attribute.
#define GDN_CHUNKED_PARAMS                                                       \
    const float * __restrict__ q,        const float * __restrict__ k,           \
    const float * __restrict__ v,        const float * __restrict__ g,           \
    const float * __restrict__ beta,     const float * state_in,                 \
    float       * __restrict__ dst,      float       * state_out,                \
    const int64_t n_tokens,              const int64_t n_heads,                  \
    const int64_t sq1, const int64_t sq2, const int64_t sq3,                     \
    const int64_t sv1, const int64_t sv2, const int64_t sv3,                     \
    const int64_t sb1, const int64_t sb2, const int64_t sb3,                     \
    const uint3   neqk1_magic,           const uint3   rq3_magic,                \
    const float   scale

#define GDN_CHUNKED_ARGS                                                         \
    q, k, v, g, beta, state_in, dst, state_out, n_tokens, n_heads,               \
    sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale

static __device__ __forceinline__ void gdn_chunked_body(GDN_CHUNKED_PARAMS) {
    constexpr int CHUNK     = GDN_CHUNK;
    constexpr int HEAD_DIM  = GDN_HEAD_DIM;
    constexpr int COL_LANES = GDN_COL_LANES;
    constexpr int ROWS      = GDN_ROWS_PER_LANE;

    const int head     = blockIdx.x;
    const int sequence = blockIdx.y;
    const int tid      = threadIdx.x;

    const uint32_t head_qk = fastmodulo(head, neqk1_magic);
    const uint32_t seq_qk  = fastdiv(sequence, rq3_magic);

    const int col_pair = tid / COL_LANES;
    const int col_lane = tid - col_pair * COL_LANES;
    const int col0     = col_pair * 2;
    const int col1     = col0 + 1;

    __shared__ float s_k     [CHUNK][GDN_HEAD_PITCH];
    __shared__ float s_q     [CHUNK][GDN_HEAD_PITCH];
    __shared__ float s_y     [CHUNK][GDN_HEAD_PITCH];    // V*beta, then Y, then v_new
    __shared__ float s_tinv  [CHUNK][GDN_CHUNK_PITCH];   // A, then Tinv
    __shared__ float s_qk    [CHUNK][GDN_CHUNK_PITCH];
    __shared__ float s_g_cs  [CHUNK];
    __shared__ float s_beta  [CHUNK];
    __shared__ float s_beta_decay[CHUNK];                // beta[r] * exp(g_cs[r])
    __shared__ float s_decay     [CHUNK];                // exp(g_cs[i])
    __shared__ float s_decay_end [CHUNK];                // exp(g_last - g_cs[t])

    // state rows owned by this thread: row = u*COL_LANES + col_lane, which keeps the lanes of a
    // reduction on consecutive LDS banks
    float state0[ROWS];
    float state1[ROWS];

    const int64_t state_in_off = ((int64_t) sequence * n_heads + head) * HEAD_DIM * HEAD_DIM;
#pragma unroll
    for (int u = 0; u < ROWS; u++) {
        state0[u] = state_in[state_in_off + (int64_t) col0 * HEAD_DIM + u * COL_LANES + col_lane];
        state1[u] = state_in[state_in_off + (int64_t) col1 * HEAD_DIM + u * COL_LANES + col_lane];
    }

    // Only the lower triangles are written below: the packed loop covers j <= i and the inversion
    // stores zeros above the diagonal, so one clear here holds for every chunk.
    for (int idx = tid; idx < CHUNK * GDN_CHUNK_PITCH; idx += GDN_BLOCK_SIZE) {
        s_tinv[idx / GDN_CHUNK_PITCH][idx % GDN_CHUNK_PITCH] = 0.0f;
        s_qk  [idx / GDN_CHUNK_PITCH][idx % GDN_CHUNK_PITCH] = 0.0f;
    }

    const int64_t n_chunks = (n_tokens + CHUNK - 1) / CHUNK;

    for (int64_t chunk = 0; chunk < n_chunks; chunk++) {
        const int64_t tok0    = chunk * CHUNK;
        const int     n_valid = (int) (n_tokens - tok0 < CHUNK ? n_tokens - tok0 : CHUNK);

        __syncthreads();

        if (tid < CHUNK) {
            const int64_t gb_off = sequence * sb3 + (tok0 + tid) * sb2 + head * sb1;
            s_g_cs[tid] = tid < n_valid ? g[gb_off]    : 0.0f;
            s_beta[tid] = tid < n_valid ? beta[gb_off] : 0.0f;
        }
        __syncthreads();

        // CHUNK == WARP_SIZE, so the cumsum is one shuffle scan in wave 0, overlapped with the
        // K/Q/V staging done by the rest of the block. The scan result is still in registers here,
        // so the per-token decay tables cost no extra barrier.
        if (tid < WARP_SIZE) {
            float g_cs = s_g_cs[tid] * GDN_LOG2E;
#pragma unroll
            for (int off = 1; off < CHUNK; off <<= 1) {
                const float prev = ggml_cuda_shfl_up(g_cs, off, WARP_SIZE);
                if (tid >= off) {
                    g_cs += prev;
                }
            }
            const float g_last = ggml_cuda_shfl(g_cs, CHUNK - 1, WARP_SIZE);

            s_g_cs      [tid] = g_cs;
            s_beta_decay[tid] = s_beta[tid] * gdn_exp2(g_cs);
            s_decay     [tid] = gdn_exp2(g_cs);
            s_decay_end [tid] = gdn_exp2(g_last - g_cs);
        }

        for (int idx = tid; idx < CHUNK * HEAD_DIM; idx += GDN_BLOCK_SIZE) {
            const int  t     = idx / HEAD_DIM;
            const int  s     = idx - t * HEAD_DIM;
            const bool valid = t < n_valid;

            s_k[t][s] = valid ? k[seq_qk * sq3 + (tok0 + t) * sq2 + head_qk * sq1 + s] : 0.0f;
            s_q[t][s] = valid ? q[seq_qk * sq3 + (tok0 + t) * sq2 + head_qk * sq1 + s] : 0.0f;
            s_y[t][s] = valid ? v[sequence * sv3 + (tok0 + t) * sv2 + head * sv1 + s] : 0.0f;
        }
        __syncthreads();

        const float g_last = s_g_cs[CHUNK - 1];

        // A and qk, both triangular. Mapping (i,j) to (tid/CHUNK, tid%CHUNK) would leave half the
        // machine idle: a wave covers one row i and still issues the whole dot product with only
        // its j < i lanes unmasked. The two triangles hold 496 + 496 + 32 entries, exactly the
        // block size, so a triangle-to-rectangle fold gives every lane one entry to compute.
        {
            constexpr int n_strict = CHUNK * (CHUNK - 1) / 2;

            int  row_i, col_j;
            bool is_qk;
            if (tid < 2 * n_strict) {
                const int tri = tid < n_strict ? tid : tid - n_strict;

                is_qk = tid >= n_strict;

                const int blk = tri / (CHUNK / 2);
                const int off = tri - blk * (CHUNK / 2);
                if (off <= blk) {
                    row_i = blk + 1;
                    col_j = off;
                } else {
                    row_i = CHUNK - 1 - blk;
                    col_j = CHUNK - 1 - off;
                }
            } else {
                row_i = col_j = tid - 2 * n_strict;
                is_qk = true;
            }

            const float * __restrict__ lhs = is_qk ? &s_q[row_i][0] : &s_k[row_i][0];

            // Prescale Q for the FP32 QK dot to avoid overflow. Keep s_q unscaled for QS.
            const float lhs_scale = is_qk ? scale : 1.0f;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (int s = 0; s < HEAD_DIM; s += 2) {
                acc0 += (lhs[s]     * lhs_scale) * s_k[col_j][s];
                acc1 += (lhs[s + 1] * lhs_scale) * s_k[col_j][s + 1];
            }
            const float dot_decayed = (acc0 + acc1) * gdn_exp2(s_g_cs[row_i] - s_g_cs[col_j]);

            if (is_qk) {
                s_qk[row_i][col_j] = dot_decayed;
            } else {
                s_tinv[row_i][col_j] = s_beta[row_i] * dot_decayed;
            }
        }
        __syncthreads();

        // Tinv = (I+A)^-1 by right-looking forward substitution: once x[i] is final, subtract
        // A[r][i]*x[i] from the rows below it. Lane r owns row r, so the update is a plain FMA with
        // no cross-lane reduction. One column per wave, and A is read-only until the store.
        {
            const int lane = tid & (WARP_SIZE - 1);
            const int col  = tid / WARP_SIZE;

            float x = lane == col ? 1.0f : 0.0f;
            for (int i = col; i < CHUNK; i++) {
                const float x_i = ggml_cuda_shfl(x, i, WARP_SIZE);
                if (lane > i) {
                    x -= s_tinv[lane][i] * x_i;
                }
            }
            __syncthreads();
            s_tinv[lane][col] = x;
        }
        __syncthreads();

        // Y[r][c] = V[r][c]*beta[r] - sum_a K[r][a]*beta[r]*exp(g_cs[r]) * S[a][c]
        for (int r = 0; r < CHUNK; r++) {
            float ks0 = 0.0f;
            float ks1 = 0.0f;
#pragma unroll
            for (int u = 0; u < ROWS; u++) {
                const float k_ra = s_k[r][u * COL_LANES + col_lane];
                ks0 += k_ra * state0[u];
                ks1 += k_ra * state1[u];
            }
            ks0 = gdn_sum_to_lane0(ks0);
            ks1 = gdn_sum_to_lane0(ks1);
            if (col_lane == 0) {
                s_y[r][col0] = s_y[r][col0] * s_beta[r] - s_beta_decay[r] * ks0;
                s_y[r][col1] = s_y[r][col1] * s_beta[r] - s_beta_decay[r] * ks1;
            }
        }
        __syncthreads();

        // v_new = Tinv * Y, in place. Tinv is lower triangular, so row t only reads Y[0..t]:
        // accumulating the upper half into registers before storing it leaves the lower half
        // untouched for the second pass, and no second [CHUNK][HEAD_DIM] buffer is needed.
        {
            const int row_hi = CHUNK / 2 + col_lane;
            float     hi0    = 0.0f;
            float     hi1    = 0.0f;
            for (int r = 0; r <= row_hi; r++) {
                const float tinv = s_tinv[row_hi][r];
                hi0 += tinv * s_y[r][col0];
                hi1 += tinv * s_y[r][col1];
            }
            __syncthreads();
            s_y[row_hi][col0] = hi0;
            s_y[row_hi][col1] = hi1;

            const int row_lo = col_lane;
            float     lo0    = 0.0f;
            float     lo1    = 0.0f;
            for (int r = 0; r <= row_lo; r++) {
                const float tinv = s_tinv[row_lo][r];
                lo0 += tinv * s_y[r][col0];
                lo1 += tinv * s_y[r][col1];
            }
            __syncthreads();
            s_y[row_lo][col0] = lo0;
            s_y[row_lo][col1] = lo1;
        }
        __syncthreads();

        // out[i][c] = sum_a S[a][c]*Q[i][a]*exp(g_cs[i]) + sum_t v_new[t][c]*qk[i][t]
        for (int i = 0; i < n_valid; i++) {
            // Keep enough precision for cancellation both within and across lanes.
            double qs0 = 0.0;
            double qs1 = 0.0;
#pragma unroll
            for (int u = 0; u < ROWS; u++) {
                const double q_ia = s_q[i][u * COL_LANES + col_lane];
                qs0 += q_ia * state0[u];
                qs1 += q_ia * state1[u];
            }
#pragma unroll
            for (int mask = 1; mask < COL_LANES; mask <<= 1) {
                qs0 += ggml_cuda_shfl_xor(qs0, mask, WARP_SIZE);
                qs1 += ggml_cuda_shfl_xor(qs1, mask, WARP_SIZE);
            }

            float vk0 = 0.0f;
            float vk1 = 0.0f;
#pragma unroll
            for (int w = 0; w < CHUNK / COL_LANES; w++) {
                const int   t     = col_lane * (CHUNK / COL_LANES) + w;
                const float qk_it = s_qk[i][t];
                vk0 += s_y[t][col0] * qk_it;
                vk1 += s_y[t][col1] * qk_it;
            }

            vk0 = gdn_sum_to_lane0(vk0);
            vk1 = gdn_sum_to_lane0(vk1);

            if (col_lane == 0) {
                const int64_t dst_off = ((int64_t) sequence * n_tokens + tok0 + i) * n_heads * HEAD_DIM
                                      + (int64_t) head * HEAD_DIM;
                // col0 is even and HEAD_DIM is even, so the pair is 8-byte aligned
                const float out0 = qs0 * s_decay[i] * scale + vk0;
                const float out1 = qs1 * s_decay[i] * scale + vk1;
                *(float2 *) &dst[dst_off + col0] = make_float2(out0, out1);
            }
        }

        // S[a][c] = S[a][c]*exp(g_last) + sum_t K[t][a]*exp(g_last-g_cs[t]) * v_new[t][c]
        const float chunk_decay = gdn_exp2(g_last);
#pragma unroll
        for (int u = 0; u < ROWS; u++) {
            state0[u] *= chunk_decay;
            state1[u] *= chunk_decay;
        }

#pragma unroll 1
        for (int t = 0; t < CHUNK; t++) {
            const float decayed0 = s_decay_end[t] * s_y[t][col0];
            const float decayed1 = s_decay_end[t] * s_y[t][col1];
#pragma unroll
            for (int u = 0; u < ROWS; u++) {
                const float k_ta = s_k[t][u * COL_LANES + col_lane];
                state0[u] += k_ta * decayed0;
                state1[u] += k_ta * decayed1;
            }
        }
    }

    const int64_t state_out_off = ((int64_t) sequence * n_heads + head) * HEAD_DIM * HEAD_DIM;
#pragma unroll
    for (int u = 0; u < ROWS; u++) {
        state_out[state_out_off + (int64_t) col0 * HEAD_DIM + u * COL_LANES + col_lane] = state0[u];
        state_out[state_out_off + (int64_t) col1 * HEAD_DIM + u * COL_LANES + col_lane] = state1[u];
    }
}

__global__ void __launch_bounds__(GDN_BLOCK_SIZE, GDN_MIN_WAVES_PER_SIMD)
gdn_chunked_f32_wgp(GDN_CHUNKED_PARAMS, const int * replay) {
    if (!replay || replay[blockIdx.y * n_heads + blockIdx.x]) {
        gdn_chunked_body(GDN_CHUNKED_ARGS);
    }
}

__global__ void GDN_CU_MODE __launch_bounds__(GDN_BLOCK_SIZE, GDN_MIN_WAVES_PER_SIMD)
gdn_chunked_f32_cu(GDN_CHUNKED_PARAMS, const int * replay) {
    if (!replay || replay[blockIdx.y * n_heads + blockIdx.x]) {
        gdn_chunked_body(GDN_CHUNKED_ARGS);
    }
}

// Split-FP16 WMMA variant (default on RDNA3.5, GGML_CUDA_GDN_WMMA=0 to disable): the same chunked recurrence using
// RDNA3.5 fp16 WMMA with fp32 accumulation, splitting each operand into hi + 2^-10 * lo targeting
// ~22-bit mantissa accuracy (A_hi*B_hi + 2^-10*(A_hi*B_lo + A_lo*B_hi)) and
// scaling register tiles (S, Y, v_new) by an exact per-wave power of two to reduce fp16 overflow
// or subnormal loss. One block of 8 waves per (head, sequence); wave w owns the 16 state columns
// [16w, 16w + 16) in registers, as 8 accumulator tiles.
static constexpr int GDN_W_THREADS = 256;

#if defined(RDNA3_5)
#define GDN_W_MIN_WAVES_PER_SIMD_WGP 6
#define GDN_W_MIN_WAVES_PER_SIMD_CU  4
#else
#define GDN_W_MIN_WAVES_PER_SIMD_WGP 1
#define GDN_W_MIN_WAVES_PER_SIMD_CU  1
#endif

#if defined(GGML_USE_HIP) && defined(RDNA3_5)
typedef _Float16 gdn_half4_t  __attribute__((ext_vector_type(4)));
typedef _Float16 gdn_half16_t __attribute__((ext_vector_type(16)));
typedef float    gdn_float8_t __attribute__((ext_vector_type(8)));

static constexpr int   GDN_W_KP           = GDN_HEAD_DIM + 8; // row pitch in halfs, rows stay 16 byte aligned
static constexpr int   GDN_W_CP           = GDN_CHUNK + 8;
static constexpr float GDN_W_LO_SCALE     = 1024.0f;          // 2^10 keeps the residual in the same exponent range
static constexpr float GDN_W_INV_LO_SCALE = 1.0f / 1024.0f;

static __device__ __forceinline__ int gdn_w_pow2_shift(float max_abs) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        max_abs = fmaxf(max_abs, ggml_cuda_shfl_xor(max_abs, mask, WARP_SIZE));
    }
    if (!isfinite(max_abs)) {
        return 0;
    }
    // Target [16, 32). Zero tiles use the maximum shift to keep the split bound negligible.
    const int exp = (int) ((__float_as_uint(max_abs) >> 23) & 0xFFu) - 127;
    return max(-120, min(120, 4 - exp));
}

static __device__ __forceinline__ float gdn_w_pow2(int shift) {
    return __uint_as_float((uint32_t) (shift + 127) << 23);
}

// lane m: elements [k0, k0 + 16) of row row0 + m % 16
static __device__ __forceinline__ gdn_half16_t gdn_w_load(const half * base, const int pitch, const int row0, const int k0, const int lane) {
    const half * src = base + (row0 + lane % 16)*pitch + k0;
    // LDS rows are 16-byte aligned, not necessarily aligned to the 32-byte vector type.
    gdn_half16_t tile;
    __builtin_memcpy(&tile, __builtin_assume_aligned(src, 16), sizeof(tile));
    return tile;
}

// accumulator tile (element l of a lane: row 2*l + lane/16, column lane % 16) as a split-fp16
// second WMMA operand (lane n: rows 0..15 of column n), scaled by an exact power of two.
static __device__ __forceinline__ void gdn_w_operand_hilo(
        const gdn_float8_t x, const float scale, const int lane, gdn_half16_t & hi, gdn_half16_t & lo) {
    const bool lo_half = lane < 16;
#pragma unroll
    for (int l = 0; l < 8; l++) {
        const float own = x[l] * scale;
        const float oth = ggml_cuda_shfl_xor(own, 16, WARP_SIZE);
        const float v0  = lo_half ? own : oth;
        const float v1  = lo_half ? oth : own;
        const _Float16 h0 = (_Float16) v0;
        const _Float16 h1 = (_Float16) v1;
        hi[2*l + 0] = h0;
        hi[2*l + 1] = h1;
        lo[2*l + 0] = (_Float16) ((v0 - (float) h0) * GDN_W_LO_SCALE);
        lo[2*l + 1] = (_Float16) ((v1 - (float) h1) * GDN_W_LO_SCALE);
    }
}

static __device__ __forceinline__ gdn_float8_t gdn_w_mma(const gdn_half16_t a, const gdn_half16_t b, const gdn_float8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

static __device__ __forceinline__ float gdn_w_tile_max_abs(const gdn_float8_t x, float m) {
#pragma unroll
    for (int l = 0; l < 8; l++) {
        m = fmaxf(m, fabsf(x[l]));
    }
    return m;
}
#endif // defined(GGML_USE_HIP) && defined(RDNA3_5)

static __device__ __forceinline__ void gdn_chunked_wmma_body(GDN_CHUNKED_PARAMS, int * replay) {
#if defined(GGML_USE_HIP) && defined(RDNA3_5)
    constexpr int CHUNK    = GDN_CHUNK;
    constexpr int HEAD_DIM = GDN_HEAD_DIM;
    constexpr int KP       = GDN_W_KP;
    constexpr int CP       = GDN_W_CP;

    const int head     = blockIdx.x;
    const int sequence = blockIdx.y;
    const int tid      = threadIdx.x;
    const int lane     = tid % 32;
    const int wave     = tid / 32;
    const int ln       = lane % 16;
    const int hf       = lane / 16;
    const int col      = wave*16 + ln;

    const uint32_t head_qk = fastmodulo(head, neqk1_magic);
    const uint32_t seq_qk  = fastdiv(sequence, rq3_magic);

    // Empirical limits for normalized Q/K and nonexpanding updates. Large partners can
    // amplify coefficients lost in the split even when all conversions stay finite.
    constexpr float max_partner = 64.0f;
    bool range_bad = false;
    float v_abs_sum = 0.0f;

    // Staged LDS layout and block vote use 40 KB (3 blocks per 128 KB WGP).
    __shared__ __align__(16) half s_k_hi[CHUNK*KP];
    __shared__ __align__(16) half s_k_lo[CHUNK*KP];
    __shared__ __align__(16) union {
        struct {
            union {
                struct {
                    half q_hi[CHUNK*KP];
                    half q_lo[CHUNK*KP];
                } q;
                struct {
                    float a[CHUNK][GDN_CHUNK_PITCH];
                    union {
                        float a_tmp[CHUNK][CHUNK];
                        struct {
                            half tinv_hi[CHUNK*CP]; // Tinv - I
                            half tinv_lo[CHUNK*CP];
                        } tinv;
                    } tu;
                } at;
            } qt;
            union {
                float qk_tmp[CHUNK][CHUNK];
                struct {
                    half qk_hi[CHUNK*CP]; // strictly lower triangle of Q K^T * decay (unscaled)
                    half qk_lo[CHUNK*CP];
                } qk;
            } qku;
        } s12;
        struct {
            half kt_hi[HEAD_DIM*CP];
            half kt_lo[HEAD_DIM*CP];
        } kt;
    } u_work;
    __shared__ float s_qs_error  [CHUNK]; // split error bound per Q row, before undoing the state scale
    __shared__ float3 s_ks_error [CHUNK]; // K residual norm, rounding norm and peak magnitude
    __shared__ float s_qk_diag   [CHUNK]; // fp32 accumulator for the diagonal of Q K^T (unscaled)
    __shared__ float s_g_cs      [CHUNK];
    __shared__ float s_beta      [CHUNK];
    __shared__ float s_beta_decay[CHUNK]; // beta[r] * exp(g_cs[r])
    __shared__ float s_decay     [CHUNK]; // exp(g_cs[i])
    __shared__ float s_decay_end [CHUNK]; // exp(g_last - g_cs[t])

    // S0..S7: state rows ab*16 + 2*l + hf, column col (unscaled fp32, explicit regs avoid allocas)
    const int64_t state_off = ((int64_t) sequence * n_heads + head) * HEAD_DIM * HEAD_DIM + (int64_t) col * HEAD_DIM;
    gdn_float8_t S0, S1, S2, S3, S4, S5, S6, S7;
#define GDN_LOAD_S(ab_, dst_) do { \
        for (int l = 0; l < 8; l++) { (dst_)[l] = state_in[state_off + (ab_)*16 + 2*l + hf]; } \
    } while (0)
    GDN_LOAD_S(0, S0); GDN_LOAD_S(1, S1); GDN_LOAD_S(2, S2); GDN_LOAD_S(3, S3);
    GDN_LOAD_S(4, S4); GDN_LOAD_S(5, S5); GDN_LOAD_S(6, S6); GDN_LOAD_S(7, S7);
#undef GDN_LOAD_S

    const gdn_float8_t zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t n_chunks = (n_tokens + CHUNK - 1) / CHUNK;

    for (int64_t chunk = 0; chunk < n_chunks; chunk++) {
        // opaque, so that the per-lane addresses of this chunk are not kept as induction variables
        int tok0_lane = (int) (chunk * CHUNK);
        int tid_l     = threadIdx.x;
        asm volatile("" : "+v"(tok0_lane), "+v"(tid_l));
        const int64_t tok0    = tok0_lane;
        const int     n_valid = (int) (n_tokens - chunk * CHUNK < CHUNK ? n_tokens - chunk * CHUNK : CHUNK);
        const int     tid     = tid_l;
        const int     lane    = tid & 31;
        const int     wave    = tid >> 5;
        const int     ln      = lane & 15;
        const int     hf      = lane >> 4;
        const int     col     = wave*16 + ln;

        __syncthreads();

        if (wave == 0) {
            const int64_t gb_off = sequence * sb3 + (tok0 + lane) * sb2 + head * sb1;
            const float   b      = lane < n_valid ? beta[gb_off] : 0.0f;
            range_bad |= !(b >= 0.0f && b <= 1.0f);
            range_bad |= lane < n_valid && !(g[gb_off] >= -512.0f && g[gb_off] <= 0.0f);
            // Keep the multiply inside the select to avoid contracting it with the first scan add.
            float g_cs = lane < n_valid ? g[gb_off] * GDN_LOG2E : 0.0f;
#pragma unroll
            for (int off = 1; off < CHUNK; off <<= 1) {
                const float prev = ggml_cuda_shfl_up(g_cs, off, WARP_SIZE);
                if (lane >= off) {
                    g_cs += prev;
                }
            }
            const float g_last = ggml_cuda_shfl(g_cs, CHUNK - 1, WARP_SIZE);
            const float dec    = gdn_exp2(g_cs);

            s_g_cs      [lane] = g_cs;
            s_beta      [lane] = b;
            s_beta_decay[lane] = b * dec;
            s_decay     [lane] = dec;
            s_decay_end [lane] = gdn_exp2(g_last - g_cs);
        }
        __syncthreads();

        // Load K and Q rows as split fp16 (hi + 2^-10 * lo); q is kept unscaled until final store
#pragma unroll 1
        for (int i = 0; i < CHUNK * HEAD_DIM / 4 / GDN_W_THREADS; i++) {
            const int  idx   = tid + i * GDN_W_THREADS;
            const int  t     = idx / (HEAD_DIM / 4);
            const int  s     = (idx - t * (HEAD_DIM / 4)) * 4;
            const bool valid = t < n_valid;

            const int64_t off = seq_qk * sq3 + (tok0 + t) * sq2 + head_qk * sq1 + s;
            gdn_half4_t kh, kl, qh, ql;
            float qs_error = 0.0f;
            float2 k_err2 = make_float2(0.0f, 0.0f);
            float k_max = 0.0f;
            // In scaled S units: |S| <= 32, |S - S_hi| <= 2^-7, and the
            // rounding error of S_lo is <= 2^-19. For Q_lo, use relative
            // rounding 2^-11 plus the subnormal allowance below. Combining
            // with the omitted low-low term yields the residual weight 3*2^-7.
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float kv = valid ? k[off + j] : 0.0f;
                const float qv = valid ? q[off + j] : 0.0f;
                range_bad |= !(fabsf(kv) <= 1.0f && fabsf(qv) <= 1.0f);
                const _Float16 kvh = (_Float16) kv;
                const _Float16 qvh = (_Float16) qv;
                const float k_residual = kv - (float) kvh;
                kh[j] = kvh;
                kl[j] = (_Float16) (k_residual * GDN_W_LO_SCALE);
                const float k_round = k_residual - (float) kl[j] * GDN_W_INV_LO_SCALE;
                k_err2.x += k_residual * k_residual;
                k_err2.y += k_round * k_round;
                k_max = fmaxf(k_max, fabsf(kv));
                qh[j] = qvh;
                const float q_residual = qv - (float) qvh;
                ql[j] = (_Float16) (q_residual * GDN_W_LO_SCALE);
                qs_error += fabsf((float) qvh) * 0x1p-19f + fabsf(q_residual) * 0x1.8p-6f;
            }
            static_assert(HEAD_DIM / 4 == WARP_SIZE, "one Q/K row per wave");
            const float row_error = warp_reduce_sum(qs_error);
            k_err2 = warp_reduce_sum(k_err2);
            k_max = warp_reduce_max(k_max);
            if (lane == 0) {
                // Add 128 * 32 * 2^-35 for subnormal Q_lo rounding.
                s_qs_error[t] = row_error + 0x1p-23f;
                s_ks_error[t] = make_float3(sqrtf(k_err2.x), sqrtf(k_err2.y), k_max);
            }
            *(gdn_half4_t *) (s_k_hi + t * KP + s)              = kh;
            *(gdn_half4_t *) (s_k_lo + t * KP + s)              = kl;
            *(gdn_half4_t *) (u_work.s12.qt.q.q_hi + t * KP + s) = qh;
            *(gdn_half4_t *) (u_work.s12.qt.q.q_lo + t * KP + s) = ql;
        }
        __syncthreads();

        // Stage 1a: qk = Q K^T * decay (j <= i), all 8 waves split K in half across the 4 tiles
        {
            const int ib = (wave / 2) % 2;
            const int jb = wave % 2;
            const int kh = wave / 4;

            gdn_float8_t acc_hi = zero;
            gdn_float8_t acc_lo = zero;
#pragma unroll 1
            for (int ab = 0; ab < HEAD_DIM/32; ab++) {
                const int k0 = (kh * (HEAD_DIM/32) + ab) * 16;
                const gdn_half16_t a_hi = gdn_w_load(u_work.s12.qt.q.q_hi, KP, ib*16, k0, lane);
                const gdn_half16_t a_lo = gdn_w_load(u_work.s12.qt.q.q_lo, KP, ib*16, k0, lane);
                const gdn_half16_t b_hi = gdn_w_load(s_k_hi, KP, jb*16, k0, lane);
                const gdn_half16_t b_lo = gdn_w_load(s_k_lo, KP, jb*16, k0, lane);
                acc_hi = gdn_w_mma(a_hi, b_hi, acc_hi);
                acc_lo = gdn_w_mma(a_hi, b_lo, acc_lo);
                acc_lo = gdn_w_mma(a_lo, b_hi, acc_lo);
            }

            const int j = jb*16 + ln;
            if (kh == 1) {
#pragma unroll
                for (int l = 0; l < 8; l++) {
                    const int i = ib*16 + 2*l + hf;
                    u_work.s12.qku.qk_tmp[i][j] = acc_hi[l] + acc_lo[l] * GDN_W_INV_LO_SCALE;
                }
            }
            __syncthreads();
            gdn_float8_t dots = zero;
            if (kh == 0) {
                const float g_j = s_g_cs[j];
#pragma unroll
                for (int l = 0; l < 8; l++) {
                    const int i = ib*16 + 2*l + hf;
                    dots[l] = (acc_hi[l] + acc_lo[l] * GDN_W_INV_LO_SCALE + u_work.s12.qku.qk_tmp[i][j]) * gdn_exp2(s_g_cs[i] - g_j);
                }
            }
            __syncthreads();
            if (kh == 0) {
#pragma unroll
                for (int l = 0; l < 8; l++) {
                    const int i = ib*16 + 2*l + hf;
                    if (j == i) {
                        s_qk_diag[i]                      = dots[l];
                        u_work.s12.qku.qk.qk_hi[i*CP + j] = __float2half(0.0f);
                        u_work.s12.qku.qk.qk_lo[i*CP + j] = __float2half(0.0f);
                    } else if (j < i) {
                        range_bad |= !(fabsf(dots[l]) <= 2.0f);
                        const half dh = __float2half(dots[l]);
                        u_work.s12.qku.qk.qk_hi[i*CP + j] = dh;
                        u_work.s12.qku.qk.qk_lo[i*CP + j] = __float2half((dots[l] - __half2float(dh)) * GDN_W_LO_SCALE);
                    } else {
                        u_work.s12.qku.qk.qk_hi[i*CP + j] = __float2half(0.0f);
                        u_work.s12.qku.qk.qk_lo[i*CP + j] = __float2half(0.0f);
                    }
                }
            }
        }

        // Per-wave dynamic power-of-two scale for S, shared by Q*S and K*S
        float max_s = 0.0f;
        max_s = gdn_w_tile_max_abs(S0, max_s); max_s = gdn_w_tile_max_abs(S1, max_s);
        max_s = gdn_w_tile_max_abs(S2, max_s); max_s = gdn_w_tile_max_abs(S3, max_s);
        max_s = gdn_w_tile_max_abs(S4, max_s); max_s = gdn_w_tile_max_abs(S5, max_s);
        max_s = gdn_w_tile_max_abs(S6, max_s); max_s = gdn_w_tile_max_abs(S7, max_s);
        range_bad |= !(max_s <= max_partner);
        const int   s_shift = gdn_w_pow2_shift(max_s);
        const float s_scale = gdn_w_pow2(s_shift);
        const float s_inv   = gdn_w_pow2(-s_shift);
        static_assert(CHUNK == WARP_SIZE, "one error bound per lane");
        // Each wave checks all Q rows against its own state scale. The final
        // output divides by sqrt(128); leave margin below 1e-5 for this term.
        range_bad |= !(s_qs_error[lane] * s_inv <= 1.0e-4f);

        // V - KS exposes split error without the QS output scale. For normalized keys
        // and |S| < 2, the three terms sum to < 1e-5. Refine larger tiles only.
        if (s_shift < 4) {
            float3 sums = make_float3(0.0f, 0.0f, 0.0f);
            const auto add = [&](float x) {
                const float v = x * s_scale;
                const float h = (float) (_Float16) v;
                const float r = v - h;
                const float e = r - (float) (_Float16) (r * GDN_W_LO_SCALE) * GDN_W_INV_LO_SCALE;
                sums.x += r * r;
                sums.y += h * h;
                sums.z += e * e;
            };
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                add(S0[l]); add(S1[l]); add(S2[l]); add(S3[l]);
                add(S4[l]); add(S5[l]); add(S6[l]); add(S7[l]);
            }
            const auto max_norm = [&](float x) {
                return sqrtf(warp_reduce_max(x + ggml_cuda_shfl_xor(x, 16, WARP_SIZE))) * s_inv;
            };
            // Cauchy bounds for low-low, K rounding and S rounding. The Gram check limits ||K_hi||.
            const float3 ke = s_ks_error[lane];
            const float err = ke.x * max_norm(sums.x) + ke.y * max_norm(sums.y) + 1.006f * max_norm(sums.z);
            // Weight the direct state update by max |K|, retaining the normalized attention scale.
            const float weight = s_beta_decay[lane] * fmaxf(ke.z, 1.006f * scale);
            range_bad |= !(err * weight <= 9.8e-6f);
        }

        // Stage 1b: fused QS = Q * S and Y = K * S (computes S_hi/lo once); Q is dead right after
        gdn_float8_t QS0 = zero, QS1 = zero;
        gdn_float8_t Y0  = zero, Y1  = zero;
        {
            gdn_float8_t QS0_lo = zero, QS1_lo = zero;
            gdn_float8_t Y0_lo  = zero, Y1_lo  = zero;
#define GDN_QKS_STEP(ab_, Sv_) do { \
                gdn_half16_t B_hi, B_lo; \
                gdn_w_operand_hilo(Sv_, s_scale, lane, B_hi, B_lo); \
                { \
                    const gdn_half16_t k_hi = gdn_w_load(s_k_hi, KP,  0, (ab_)*16, lane); \
                    const gdn_half16_t k_lo = gdn_w_load(s_k_lo, KP,  0, (ab_)*16, lane); \
                    Y0    = gdn_w_mma(k_hi, B_hi, Y0); \
                    Y0_lo = gdn_w_mma(k_hi, B_lo, Y0_lo); \
                    Y0_lo = gdn_w_mma(k_lo, B_hi, Y0_lo); \
                } \
                { \
                    const gdn_half16_t k_hi = gdn_w_load(s_k_hi, KP, 16, (ab_)*16, lane); \
                    const gdn_half16_t k_lo = gdn_w_load(s_k_lo, KP, 16, (ab_)*16, lane); \
                    Y1    = gdn_w_mma(k_hi, B_hi, Y1); \
                    Y1_lo = gdn_w_mma(k_hi, B_lo, Y1_lo); \
                    Y1_lo = gdn_w_mma(k_lo, B_hi, Y1_lo); \
                } \
                { \
                    const gdn_half16_t q_hi = gdn_w_load(u_work.s12.qt.q.q_hi, KP,  0, (ab_)*16, lane); \
                    const gdn_half16_t q_lo = gdn_w_load(u_work.s12.qt.q.q_lo, KP,  0, (ab_)*16, lane); \
                    QS0    = gdn_w_mma(q_hi, B_hi, QS0); \
                    QS0_lo = gdn_w_mma(q_hi, B_lo, QS0_lo); \
                    QS0_lo = gdn_w_mma(q_lo, B_hi, QS0_lo); \
                } \
                { \
                    const gdn_half16_t q_hi = gdn_w_load(u_work.s12.qt.q.q_hi, KP, 16, (ab_)*16, lane); \
                    const gdn_half16_t q_lo = gdn_w_load(u_work.s12.qt.q.q_lo, KP, 16, (ab_)*16, lane); \
                    QS1    = gdn_w_mma(q_hi, B_hi, QS1); \
                    QS1_lo = gdn_w_mma(q_hi, B_lo, QS1_lo); \
                    QS1_lo = gdn_w_mma(q_lo, B_hi, QS1_lo); \
                } \
            } while (0)
            GDN_QKS_STEP(0, S0); GDN_QKS_STEP(1, S1); GDN_QKS_STEP(2, S2); GDN_QKS_STEP(3, S3);
            GDN_QKS_STEP(4, S4); GDN_QKS_STEP(5, S5); GDN_QKS_STEP(6, S6); GDN_QKS_STEP(7, S7);
#undef GDN_QKS_STEP
            Y0  = (Y0  + Y0_lo  * GDN_W_INV_LO_SCALE) * s_inv;
            Y1  = (Y1  + Y1_lo  * GDN_W_INV_LO_SCALE) * s_inv;
            QS0 = (QS0 + QS0_lo * GDN_W_INV_LO_SCALE) * s_inv;
            QS1 = (QS1 + QS1_lo * GDN_W_INV_LO_SCALE) * s_inv;
        }
        __syncthreads();

        // Stage 2a: A = beta * K K^T * decay (j < i) in Q's reclaimed LDS slot (split-K across 8 waves)
        {
            const int ib = (wave / 2) % 2;
            const int jb = wave % 2;
            const int kh = wave / 4;

            gdn_float8_t acc_hi = zero;
            gdn_float8_t acc_lo = zero;
#pragma unroll 1
            for (int ab = 0; ab < HEAD_DIM/32; ab++) {
                const int k0 = (kh * (HEAD_DIM/32) + ab) * 16;
                const gdn_half16_t a_hi = gdn_w_load(s_k_hi, KP, ib*16, k0, lane);
                const gdn_half16_t a_lo = gdn_w_load(s_k_lo, KP, ib*16, k0, lane);
                const gdn_half16_t b_hi = gdn_w_load(s_k_hi, KP, jb*16, k0, lane);
                const gdn_half16_t b_lo = gdn_w_load(s_k_lo, KP, jb*16, k0, lane);
                acc_hi = gdn_w_mma(a_hi, b_hi, acc_hi);
                acc_lo = gdn_w_mma(a_hi, b_lo, acc_lo);
                acc_lo = gdn_w_mma(a_lo, b_hi, acc_lo);
            }

            const int j = jb*16 + ln;
            if (kh == 1) {
#pragma unroll
                for (int l = 0; l < 8; l++) {
                    const int i = ib*16 + 2*l + hf;
                    u_work.s12.qt.at.tu.a_tmp[i][j] = acc_hi[l] + acc_lo[l] * GDN_W_INV_LO_SCALE;
                }
            }
            __syncthreads();
            if (kh == 0) {
                const float g_j = s_g_cs[j];
#pragma unroll
                for (int l = 0; l < 8; l++) {
                    const int   i   = ib*16 + 2*l + hf;
                    const float dot = (acc_hi[l] + acc_lo[l] * GDN_W_INV_LO_SCALE + u_work.s12.qt.at.tu.a_tmp[i][j]) * gdn_exp2(s_g_cs[i] - g_j);
                    // A component bound alone does not prevent amplification across chunks.
                    range_bad |= (j == i && !(dot <= 1.01f));
                    u_work.s12.qt.at.a[i][j] = j < i ? s_beta[i] * dot : 0.0f;
                }
            }
        }
        __syncthreads();

        // Stage 2b: Tinv = (I+A)^-1 by forward substitution in fp32 (a and tinv are disjoint)
        {
            float x0 = lane == wave*4 + 0 ? 1.0f : 0.0f;
            float x1 = lane == wave*4 + 1 ? 1.0f : 0.0f;
            float x2 = lane == wave*4 + 2 ? 1.0f : 0.0f;
            float x3 = lane == wave*4 + 3 ? 1.0f : 0.0f;
            for (int i = 0; i < CHUNK - 1; i++) {
                const float a = u_work.s12.qt.at.a[lane][i];
                x0 -= a * ggml_cuda_shfl(x0, i, WARP_SIZE);
                x1 -= a * ggml_cuda_shfl(x1, i, WARP_SIZE);
                x2 -= a * ggml_cuda_shfl(x2, i, WARP_SIZE);
                x3 -= a * ggml_cuda_shfl(x3, i, WARP_SIZE);
            }
#define GDN_STORE_TINV(c4_, xv_) do { \
                const float tv = lane == wave*4 + (c4_) ? 0.0f : (xv_); \
                const half  th = __float2half(tv); \
                range_bad |= !(fabsf(tv) <= 2.0f); \
                u_work.s12.qt.at.tu.tinv.tinv_hi[lane*CP + wave*4 + (c4_)] = th; \
                u_work.s12.qt.at.tu.tinv.tinv_lo[lane*CP + wave*4 + (c4_)] = __float2half((tv - __half2float(th)) * GDN_W_LO_SCALE); \
            } while (0)
            GDN_STORE_TINV(0, x0); GDN_STORE_TINV(1, x1); GDN_STORE_TINV(2, x2); GDN_STORE_TINV(3, x3);
#undef GDN_STORE_TINV
        }


        // Y = V*beta - K*beta*exp(g_cs) * S and Q*S*exp(g_cs)
#pragma unroll
        for (int l = 0; l < 8; l++) {
            const int   r0  = 2*l + hf;
            const int   r1  = 16 + r0;
            const float vv0 = r0 < n_valid ? v[sequence * sv3 + (tok0 + r0) * sv2 + head * sv1 + col] : 0.0f;
            const float vv1 = r1 < n_valid ? v[sequence * sv3 + (tok0 + r1) * sv2 + head * sv1 + col] : 0.0f;
            Y0[l]   = vv0 * s_beta[r0] - s_beta_decay[r0] * Y0[l];
            Y1[l]   = vv1 * s_beta[r1] - s_beta_decay[r1] * Y1[l];
            QS0[l] *= s_decay[r0];
            QS1[l] *= s_decay[r1];
        }
        __syncthreads();

        // Stage 2d: v_new = Tinv * Y = Y + (Tinv - I) * Y
        {
            const float max_y   = gdn_w_tile_max_abs(Y1, gdn_w_tile_max_abs(Y0, 0.0f));
            range_bad |= !(max_y <= max_partner);
            const int   y_shift = gdn_w_pow2_shift(max_y);
            const float y_scale = gdn_w_pow2(y_shift);
            const float y_inv   = gdn_w_pow2(-y_shift);

            gdn_half16_t Y0_hi, Y0_lo;
            gdn_w_operand_hilo(Y0, y_scale, lane, Y0_hi, Y0_lo);
            {
                const gdn_half16_t t00_hi = gdn_w_load(u_work.s12.qt.at.tu.tinv.tinv_hi, CP, 0, 0, lane);
                const gdn_half16_t t00_lo = gdn_w_load(u_work.s12.qt.at.tu.tinv.tinv_lo, CP, 0, 0, lane);
                gdn_float8_t d0_hi = gdn_w_mma(t00_hi, Y0_hi, zero);
                gdn_float8_t d0_lo = gdn_w_mma(t00_hi, Y0_lo, zero);
                d0_lo              = gdn_w_mma(t00_lo, Y0_hi, d0_lo);
                Y0 = Y0 + (d0_hi + d0_lo * GDN_W_INV_LO_SCALE) * y_inv;
            }
            gdn_float8_t d1_hi, d1_lo;
            {
                const gdn_half16_t t10_hi = gdn_w_load(u_work.s12.qt.at.tu.tinv.tinv_hi, CP, 16, 0, lane);
                const gdn_half16_t t10_lo = gdn_w_load(u_work.s12.qt.at.tu.tinv.tinv_lo, CP, 16, 0, lane);
                d1_hi = gdn_w_mma(t10_hi, Y0_hi, zero);
                d1_lo = gdn_w_mma(t10_hi, Y0_lo, zero);
                d1_lo = gdn_w_mma(t10_lo, Y0_hi, d1_lo);
            }
            {
                gdn_half16_t Y1_hi, Y1_lo;
                gdn_w_operand_hilo(Y1, y_scale, lane, Y1_hi, Y1_lo);
                const gdn_half16_t t11_hi = gdn_w_load(u_work.s12.qt.at.tu.tinv.tinv_hi, CP, 16, 16, lane);
                const gdn_half16_t t11_lo = gdn_w_load(u_work.s12.qt.at.tu.tinv.tinv_lo, CP, 16, 16, lane);
                d1_hi = gdn_w_mma(t11_hi, Y1_hi, d1_hi);
                d1_lo = gdn_w_mma(t11_hi, Y1_lo, d1_lo);
                d1_lo = gdn_w_mma(t11_lo, Y1_hi, d1_lo);
                Y1 = Y1 + (d1_hi + d1_lo * GDN_W_INV_LO_SCALE) * y_inv;
            }
        }

        // Convert v_new once with dynamic scaling for both qk*v_new and K^T*v_new
        gdn_half16_t B0_hi, B0_lo, B1_hi, B1_lo;
        float v_inv;
        {
            const float max_v   = gdn_w_tile_max_abs(Y1, gdn_w_tile_max_abs(Y0, 0.0f));
            range_bad |= !(max_v <= max_partner);
            const int   v_shift = gdn_w_pow2_shift(max_v);
            const float v_scale = gdn_w_pow2(v_shift);
            v_inv               = gdn_w_pow2(-v_shift);
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                v_abs_sum += fabsf(Y0[l]) + fabsf(Y1[l]);
            }
            gdn_w_operand_hilo(Y0, v_scale, lane, B0_hi, B0_lo);
            gdn_w_operand_hilo(Y1, v_scale, lane, B1_hi, B1_lo);
        }

        // out = scale * (Q*S*exp(g_cs) + diag(qk)*v_new + strict_lower(qk)*v_new)
        {
            {
                const gdn_half16_t q00_hi = gdn_w_load(u_work.s12.qku.qk.qk_hi, CP, 0, 0, lane);
                const gdn_half16_t q00_lo = gdn_w_load(u_work.s12.qku.qk.qk_lo, CP, 0, 0, lane);
                gdn_float8_t o0_hi = gdn_w_mma(q00_hi, B0_hi, zero);
                gdn_float8_t o0_lo = gdn_w_mma(q00_hi, B0_lo, zero);
                o0_lo              = gdn_w_mma(q00_lo, B0_hi, o0_lo);
                QS0 = QS0 + (o0_hi + o0_lo * GDN_W_INV_LO_SCALE) * v_inv;
            }
            gdn_float8_t o1_hi, o1_lo;
            {
                const gdn_half16_t q10_hi = gdn_w_load(u_work.s12.qku.qk.qk_hi, CP, 16, 0, lane);
                const gdn_half16_t q10_lo = gdn_w_load(u_work.s12.qku.qk.qk_lo, CP, 16, 0, lane);
                o1_hi = gdn_w_mma(q10_hi, B0_hi, zero);
                o1_lo = gdn_w_mma(q10_hi, B0_lo, zero);
                o1_lo = gdn_w_mma(q10_lo, B0_hi, o1_lo);
            }
            {
                const gdn_half16_t q11_hi = gdn_w_load(u_work.s12.qku.qk.qk_hi, CP, 16, 16, lane);
                const gdn_half16_t q11_lo = gdn_w_load(u_work.s12.qku.qk.qk_lo, CP, 16, 16, lane);
                o1_hi = gdn_w_mma(q11_hi, B1_hi, o1_hi);
                o1_lo = gdn_w_mma(q11_hi, B1_lo, o1_lo);
                o1_lo = gdn_w_mma(q11_lo, B1_hi, o1_lo);
                QS1 = QS1 + (o1_hi + o1_lo * GDN_W_INV_LO_SCALE) * v_inv;
            }
        }
#pragma unroll
        for (int l = 0; l < 8; l++) {
            const int i0 = 2*l + hf;
            const int i1 = 16 + i0;
            if (i0 < n_valid) {
                dst[((int64_t) sequence * n_tokens + tok0 + i0) * n_heads * HEAD_DIM + (int64_t) head * HEAD_DIM + col] =
                    (QS0[l] + s_qk_diag[i0] * Y0[l]) * scale;
            }
            if (i1 < n_valid) {
                dst[((int64_t) sequence * n_tokens + tok0 + i1) * n_heads * HEAD_DIM + (int64_t) head * HEAD_DIM + col] =
                    (QS1[l] + s_qk_diag[i1] * Y1[l]) * scale;
            }
        }
        __syncthreads();

        // Stage 3: transpose K * exp(g_last - g_cs) into reclaimed u_work.kt and update S
#pragma unroll 1
        for (int i = 0; i < CHUNK * HEAD_DIM / 4 / GDN_W_THREADS; i++) {
            const int   idx  = tid + i * GDN_W_THREADS;
            const int   t    = idx / (HEAD_DIM / 4);
            const int   s    = (idx - t * (HEAD_DIM / 4)) * 4;
            const float dend = s_decay_end[t];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float kv  = __half2float(s_k_hi[t*KP + s + j]) + GDN_W_INV_LO_SCALE * __half2float(s_k_lo[t*KP + s + j]);
                const float ktv = kv * dend;
                const half  kh  = __float2half(ktv);
                u_work.kt.kt_hi[(s + j)*CP + t] = kh;
                u_work.kt.kt_lo[(s + j)*CP + t] = __float2half((ktv - __half2float(kh)) * GDN_W_LO_SCALE);
            }
        }
        __syncthreads();

        {
            const float chunk_decay = gdn_exp2(s_g_cs[CHUNK - 1]);
#define GDN_S_STEP(ab_, Sv_) do { \
                gdn_float8_t dS_hi, dS_lo; \
                { \
                    const gdn_half16_t k0_hi = gdn_w_load(u_work.kt.kt_hi, CP, (ab_)*16, 0, lane); \
                    const gdn_half16_t k0_lo = gdn_w_load(u_work.kt.kt_lo, CP, (ab_)*16, 0, lane); \
                    dS_hi = gdn_w_mma(k0_hi, B0_hi, zero); \
                    dS_lo = gdn_w_mma(k0_hi, B0_lo, zero); \
                    dS_lo = gdn_w_mma(k0_lo, B0_hi, dS_lo); \
                } \
                { \
                    const gdn_half16_t k1_hi = gdn_w_load(u_work.kt.kt_hi, CP, (ab_)*16, 16, lane); \
                    const gdn_half16_t k1_lo = gdn_w_load(u_work.kt.kt_lo, CP, (ab_)*16, 16, lane); \
                    dS_hi = gdn_w_mma(k1_hi, B1_hi, dS_hi); \
                    dS_lo = gdn_w_mma(k1_hi, B1_lo, dS_lo); \
                    dS_lo = gdn_w_mma(k1_lo, B1_hi, dS_lo); \
                } \
                Sv_ = Sv_ * chunk_decay + (dS_hi + dS_lo * GDN_W_INV_LO_SCALE) * v_inv; \
            } while (0)
            GDN_S_STEP(0, S0); GDN_S_STEP(1, S1); GDN_S_STEP(2, S2); GDN_S_STEP(3, S3);
            GDN_S_STEP(4, S4); GDN_S_STEP(5, S5); GDN_S_STEP(6, S6); GDN_S_STEP(7, S7);
#undef GDN_S_STEP
        }
    }

    // A key component rounded to zero can lose up to 2^-35. Limit its direct contribution
    // to 2^-21 per state entry by summing |v_new| over both lanes of each column.
    const float col_bound = v_abs_sum + ggml_cuda_shfl_xor(v_abs_sum, 16, WARP_SIZE);
    const int bad = __syncthreads_or(range_bad || !(col_bound <= 16384.0f));
    if (tid == 0) {
        replay[sequence * n_heads + head] = bad;
    }

    // Fused cache can alias state_in. Leave rejected heads untouched for replay.
    if (bad) {
        return;
    }

    const int64_t state_out_off = ((int64_t) sequence * n_heads + head) * HEAD_DIM * HEAD_DIM + (int64_t) col * HEAD_DIM;
#define GDN_STORE_S(ab_, src_) do { \
        for (int l = 0; l < 8; l++) { state_out[state_out_off + (ab_)*16 + 2*l + hf] = (src_)[l]; } \
    } while (0)
    GDN_STORE_S(0, S0); GDN_STORE_S(1, S1); GDN_STORE_S(2, S2); GDN_STORE_S(3, S3);
    GDN_STORE_S(4, S4); GDN_STORE_S(5, S5); GDN_STORE_S(6, S6); GDN_STORE_S(7, S7);
#undef GDN_STORE_S
#else
    GGML_UNUSED_VARS(q, k, v, g, beta, state_in, dst, state_out, n_tokens, n_heads, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
        neqk1_magic, rq3_magic, scale, replay);
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP) && defined(RDNA3_5)
}

__global__ void __launch_bounds__(GDN_W_THREADS, GDN_W_MIN_WAVES_PER_SIMD_WGP)
gdn_chunked_wmma_wgp(GDN_CHUNKED_PARAMS, int * replay) {
    gdn_chunked_wmma_body(GDN_CHUNKED_ARGS, replay);
}

__global__ void GDN_CU_MODE __launch_bounds__(GDN_W_THREADS, GDN_W_MIN_WAVES_PER_SIMD_CU)
gdn_chunked_wmma_cu(GDN_CHUNKED_PARAMS, int * replay) {
    gdn_chunked_wmma_body(GDN_CHUNKED_ARGS, replay);
}

void ggml_cuda_gdn_chunked(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_chunked_args & args) {
    GGML_ASSERT(args.S_v == GDN_HEAD_DIM);

    const uint3 neqk1_magic = init_fastdiv_values(args.neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(args.rq3);

    const dim3 block_nums(args.H, args.n_seqs, 1);
    // Null selects unconditional F32. Otherwise WMMA writes one flag per head on this stream.
    ggml_cuda_pool_alloc<int> replay;
#if defined(GGML_USE_HIP)
    static const bool wmma_enabled = []() {
        const char * env = getenv("GGML_CUDA_GDN_WMMA");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (wmma_enabled && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc)) {
        const int nsm     = ggml_cuda_info().devices[ctx.device].nsm;
        const int nblocks = args.H * args.n_seqs;
        const bool wmma_cu = nblocks > nsm && nblocks <= 2 * nsm;
        replay.alloc(ctx.pool(), nblocks);
        const auto wmma_k  = wmma_cu ? gdn_chunked_wmma_cu : gdn_chunked_wmma_wgp;
        const ggml_cuda_kernel_launch_params launch_params_wmma(block_nums, dim3(GDN_W_THREADS, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(wmma_k, launch_params_wmma,
            args.q, args.k, args.v, args.g, args.beta, args.state_in, args.dst, args.state_out,
            args.n_tokens, args.H,
            args.sq1, args.sq2, args.sq3, args.sv1, args.sv2, args.sv3, args.sb1, args.sb2, args.sb3,
            neqk1_magic, rq3_magic, args.scale, replay.get());
    }
#endif
    const dim3 block_dims(GDN_BLOCK_SIZE, 1, 1);

    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, ctx.stream());

    // nsm counts WGPs on RDNA, and a block occupies one CU in CU mode but spreads over the whole WGP
    // in WGP mode. Below one block per WGP, CU mode leaves the second CU of each WGP idle and costs
    // about a quarter of the op; above it every CU is busy either way and CU mode is worth ~10%.
    const bool cu_mode = args.H * args.n_seqs > ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const auto kernel  = cu_mode ? gdn_chunked_f32_cu : gdn_chunked_f32_wgp;

    ggml_cuda_kernel_launch(kernel, launch_params,
        args.q, args.k, args.v, args.g, args.beta, args.state_in, args.dst, args.state_out,
        args.n_tokens, args.H,
        args.sq1, args.sq2, args.sq3, args.sv1, args.sv2, args.sv3, args.sb1, args.sb2, args.sb3,
        neqk1_magic, rq3_magic, args.scale, replay.get());
}
