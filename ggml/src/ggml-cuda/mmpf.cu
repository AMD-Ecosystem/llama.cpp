#include "mmpf.cuh"
#include "convert.cuh"
#include "mmid.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdlib>

#if defined(RDNA3)
typedef _Float16 mmpf_half16 __attribute__((ext_vector_type(16)));
typedef _Float16 mmpf_half4  __attribute__((ext_vector_type(4)));
typedef float    mmpf_float8 __attribute__((ext_vector_type(8)));

// 16 consecutive weights of a row: half `part` of its 32-value block kb, dequantized to F16
template <ggml_type type> struct mmpf_w;

template <> struct mmpf_w<GGML_TYPE_Q8_0> {
    static __device__ __forceinline__ void load(const char * row, const int kb, const int part, mmpf_half16 & v) {
        const block_q8_0 * b = (const block_q8_0 *) row + kb;
        const float d = __half2float(b->d);
        const int * qs = (const int *) (b->qs + part*16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                v[4*j + l] = (_Float16) (d*(float) (int8_t) (q >> 8*l));
            }
        }
    }
};

template <> struct mmpf_w<GGML_TYPE_F32> {
    static __device__ __forceinline__ void load(const char * row, const int kb, const int part, mmpf_half16 & v) {
        const float4 * f = (const float4 *) ((const float *) row + kb*32 + part*16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 x = f[j];
            v[4*j + 0] = (_Float16) x.x;
            v[4*j + 1] = (_Float16) x.y;
            v[4*j + 2] = (_Float16) x.z;
            v[4*j + 3] = (_Float16) x.w;
        }
    }
};

template <> struct mmpf_w<GGML_TYPE_Q5_1> {
    static __device__ __forceinline__ void load(const char * row, const int kb, const int part, mmpf_half16 & v) {
        const block_q5_1 * b = (const block_q5_1 *) row + kb;
        const float2 dm = __half22float2(b->dm);
        uint32_t qh;
        memcpy(&qh, b->qh, sizeof(qh));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int l = part*16 + i;
            const int q = ((b->qs[i] >> 4*part) & 0xF) | (((qh >> l) & 1) << 4);
            v[i] = (_Float16) (dm.x*q + dm.y);
        }
    }
};

static __device__ __forceinline__ void mmpf_scale_min_k4(const int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

template <> struct mmpf_w<GGML_TYPE_Q4_K> {
    static __device__ __forceinline__ void load(const char * row, const int kb, const int part, mmpf_half16 & v) {
        const block_q4_K * b = (const block_q4_K *) row + kb/8;
        const int j = kb % 8;
        int sc, mn;
        mmpf_scale_min_k4(j, b->scales, sc, mn);
        const float2 dm = __half22float2(b->dm);
        const float d = dm.x*sc, m = dm.y*mn;
        const uint8_t * qs = b->qs + 32*(j/2) + part*16;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = (_Float16) (d*((qs[i] >> 4*(j % 2)) & 0xF) - m);
        }
    }
};

template <> struct mmpf_w<GGML_TYPE_Q5_K> {
    static __device__ __forceinline__ void load(const char * row, const int kb, const int part, mmpf_half16 & v) {
        const block_q5_K * b = (const block_q5_K *) row + kb/8;
        const int j = kb % 8;
        int sc, mn;
        mmpf_scale_min_k4(j, b->scales, sc, mn);
        const float2 dm = __half22float2(b->dm);
        const float d = dm.x*sc, m = dm.y*mn;
        const uint8_t * qs = b->qs + 32*(j/2) + part*16;
        const uint8_t * qh = b->qh + part*16;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int q = ((qs[i] >> 4*(j % 2)) & 0xF) | (((qh[i] >> j) & 1) << 4);
            v[i] = (_Float16) (d*q - m);
        }
    }
};

template <> struct mmpf_w<GGML_TYPE_Q6_K> {
    static __device__ __forceinline__ void load(const char * row, const int kb, const int part, mmpf_half16 & v) {
        const block_q6_K * b = (const block_q6_K *) row + kb/8;
        // the 32 values of kb are quarter g of the half n of the 256-value block: low or high nibbles of ql, bits 2g of qh
        const int j = kb % 8, n = j/4, g = j % 4;
        const float d = __half2float(b->d)*b->scales[8*n + 2*g + part];
        const uint8_t * ql = b->ql + 64*n + 32*(g % 2) + 16*part;
        const uint8_t * qh = b->qh + 32*n + 16*part;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int q = ((ql[i] >> 4*(g/2)) & 0xF) | (((qh[i] >> 2*g) & 3) << 4);
            v[i] = (_Float16) (d*(q - 32));
        }
    }
};

template <> struct mmpf_w<GGML_TYPE_IQ4_XS> {
    static __device__ __forceinline__ void load(const char * row, const int kb, const int part, mmpf_half16 & v) {
        const block_iq4_xs * b = (const block_iq4_xs *) row + kb/8;
        const int ib = kb % 8;
        const int ls = ((b->scales_l[ib/2] >> 4*(ib % 2)) & 0xF) | (((b->scales_h >> 2*ib) & 3) << 4);
        const float d = __half2float(b->d)*(ls - 32);
        // the low nibbles of the 16 bytes of kb are its first 16 values, the high nibbles the others
        const int * qs = (const int *) (b->qs + 16*ib);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 q = get_int_from_table_16(qs[i], kvalues_iq4nl);
            const int  x = part ? q.y : q.x;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                v[4*i + l] = (_Float16) (d*(float) (int8_t) (x >> 8*l));
            }
        }
    }
};
#endif // defined(RDNA3)

// what the block tile computes from the product (see mul_mat_pf); the W rows of the tile are split into this many parts
enum mmpf_epi { MMPF_EPI_PLAIN, MMPF_EPI_GLU, MMPF_EPI_HC_PRE };
template <int EPI> constexpr int mmpf_nsplit = EPI == MMPF_EPI_GLU ? 2 : EPI == MMPF_EPI_HC_PRE ? 4 : 1;

#if defined(RDNA3)
typedef uint32_t mmpf_u32x4 __attribute__((ext_vector_type(4)));
typedef float    mmpf_f32x4 __attribute__((ext_vector_type(4)));

// the 16-byte A chunks and 16-value W halves of K step kb that thread tid loads (W dequantized): part p of the W rows
// of the tile has the output columns from n0 on, of W2 for the second part with GLU, of rows p*N + column with HC_PRE
template <ggml_type type, int EPI, int NA, int NW, int NT, int BK, int BN>
static __device__ __forceinline__ void mmpf_load(const _Float16 * A, const int * a_row, const int64_t stride_a,
        const char * W, const char * W2, const int n0, const int N, const int64_t stride_w, const int kb, const int tid,
        mmpf_u32x4 (&ra)[NA], mmpf_half16 (&rw)[NW]) {
    constexpr int BP = BN/mmpf_nsplit<EPI>;
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int c = tid + i*NT;
        const int r = a_row[c / (BK/8)];
        ra[i] = r >= 0 ? *(const mmpf_u32x4 *) (A + r*stride_a + kb*BK + (c % (BK/8))*8) : mmpf_u32x4{0, 0, 0, 0};
    }
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        const int u    = tid + i*NT;
        const int part = (u/2) / BP;
        const int col  = n0 + (u/2) % BP;
        const char * w = EPI == MMPF_EPI_GLU && part > 0 ? W2 : W;
        const int64_t row = col >= N ? 0 : EPI == MMPF_EPI_HC_PRE ? (int64_t) part*N + col : col;
        mmpf_w<type>::load(w + row*stride_w, kb, u % 2, rw[i]);
    }
}

template <int NA, int NW, int NT, int BK, int BM, int BN, int LDA>
static __device__ __forceinline__ void mmpf_store(_Float16 (&As)[BM][LDA], _Float16 (&Ws)[BN][LDA], const int tid,
        const mmpf_u32x4 (&ra)[NA], const mmpf_half16 (&rw)[NW]) {
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int c = tid + i*NT;
        *(mmpf_u32x4 *) &As[c / (BK/8)][(c % (BK/8))*8] = ra[i];
    }
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        const int u = tid + i*NT;
        *(mmpf_half16 *) &Ws[u / 2][(u % 2)*16] = rw[i];
    }
}

// the wave's WMMA tiles of one K step, its columns from col0 on; with NSPLIT parts of the W rows column tile j is
// tile j % (TN/NSPLIT) from col0/NSPLIT on in part j / (TN/NSPLIT), so that a lane holds the same column of each part.
// Row tiles at and past tm_live hold no rows.
template <int NSPLIT, int TM, int TN, int BK, int BM, int BN, int LDA>
static __device__ __forceinline__ void mmpf_mma(const _Float16 (&As)[BM][LDA], const _Float16 (&Ws)[BN][LDA],
        const int row0, const int col0, const int lane, const int tm_live, mmpf_float8 (&acc)[TM][TN]) {
    constexpr int TP = TN/NSPLIT;
    static_assert(TP >= 1, "each part takes a column tile of each wave");
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
        mmpf_half16 b[TN];
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = (j / TP)*(BN/NSPLIT) + col0/NSPLIT + (j % TP)*16;
            b[j] = *(const mmpf_half16 *) &Ws[c + (lane & 15)][kk];
        }
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < tm_live) {
                const mmpf_half16 a = *(const mmpf_half16 *) &As[row0 + i*16 + (lane & 15)][kk];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b[j], acc[i][j]);
                }
            }
        }
    }
}
#endif // defined(RDNA3)

// C = A * W^T in BM x BN block tiles of WAVES_M x WAVES_N waves, each (BM/WAVES_M) x (BN/WAVES_N) in 16x16 WMMA tiles.
// The A rows and W values of a K step of 32 are loaded into registers (W dequantized) two steps ahead, in two register
// sets taken in turn, and written to one of two LDS buffers while the other one is multiplied.
// Dense (tiles == nullptr): A row m0 + r is token m0 + r, C row the same.
// Experts: block y takes the columns [col_low, col_high) of tiles[y], all of one expert, A row ids_src1[col], C row
// ids_dst[col], the expert's weights at W + expert*stride_e.
// GLU: C = silu(A * W^T) * (A * W2^T), a block takes BN/2 columns of both and each wave the same ones of both, so that
// a lane holds a column of both.
// HC_PRE: the hyper-connection pre-mix of the hc.n_streams = 4 streams of the gate G = A * W^T (N columns per stream),
// C[col*sd0 + row*sd1] = scale * sum_s hc.x[col*sx0 + s*sx1 + row*sx2] * sigmoid(G[row, s*N + col]) as DSV4_HC_PRE
// computes it, a block takes BN/4 columns of each stream.
struct mmpf_hc_pre_args {
    const float * x;
    int64_t sx0, sx1, sx2, sd0, sd1;
    float scale;
};

template <ggml_type type, int BM, int BN, int WAVES_M, int WAVES_N, int EPI>
static __global__ __launch_bounds__(WAVES_M*WAVES_N*32)
void mul_mat_pf(const half * __restrict__ A_h, const char * __restrict__ W, const char * __restrict__ W2,
                float * __restrict__ C, const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
                const ggml_cuda_mm_id_tile_spec * __restrict__ tiles,
                const int M, const int N, const int K, const int64_t stride_a, const int64_t stride_w, const int64_t stride_e,
                const int64_t stride_c, const mmpf_hc_pre_args hc) {
#if defined(RDNA3)
    constexpr bool GLU    = EPI == MMPF_EPI_GLU;
    constexpr int  NSPLIT = mmpf_nsplit<EPI>;
    constexpr int NT  = WAVES_M*WAVES_N*32;
    constexpr int BK  = 32;
    constexpr int WM  = BM / WAVES_M, WN = BN / WAVES_N;
    constexpr int TM  = WM / 16, TN = WN / 16;
    constexpr int LDA = BK + 8; // padded rows keep the fragment reads of consecutive lanes in distinct banks
    constexpr int A_CHUNKS = BM*BK/8; // 16-byte chunks of an A tile
    constexpr int W_UNITS  = BN*2;    // 16-value halves of the W rows of a K step
    static_assert(A_CHUNKS % NT == 0 && W_UNITS % NT == 0, "the threads must split the tiles evenly");
    constexpr int NA = A_CHUNKS / NT, NW = W_UNITS / NT;

    const _Float16 * A = (const _Float16 *) A_h;

    __shared__ _Float16 As[2][BM][LDA];
    __shared__ _Float16 Ws[2][BN][LDA];
    __shared__ int a_row[BM];
    __shared__ int c_row[BM];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm  = wave / WAVES_N, wn = wave % WAVES_N;
    const int n0  = blockIdx.x*(BN/NSPLIT);
    const int nkb = K / BK;

    // the A and C rows of the tile, -1 past its end
    int n_live;
    if (tiles) {
        const ggml_cuda_mm_id_tile_spec t = tiles[blockIdx.y];
        if (t.col_low >= t.col_high) {
            return;
        }
        W += t.expert*stride_e;
        if (GLU) {
            W2 += t.expert*stride_e;
        }
        n_live = t.col_high - t.col_low;
        for (int r = tid; r < BM; r += NT) {
            const int col = t.col_low + r;
            a_row[r] = col < t.col_high ? ids_src1[col] : -1;
            c_row[r] = col < t.col_high ? ids_dst[col]  : -1;
        }
    } else {
        n_live = M - blockIdx.y*BM;
        for (int r = tid; r < BM; r += NT) {
            const int m = blockIdx.y*BM + r;
            a_row[r] = m < M ? m : -1;
            c_row[r] = m < M ? m : -1;
        }
    }
    __syncthreads();

    // the row tiles of the wave that hold rows of the tile
    const int tm_live = min(TM, max(0, (n_live - wm*WM + 15)/16));

    mmpf_float8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = mmpf_float8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    mmpf_u32x4  ra0[NA], ra1[NA];
    mmpf_half16 rw0[NW], rw1[NW];

    mmpf_load<type, EPI, NA, NW, NT, BK, BN>(A, a_row, stride_a, W, W2, n0, N, stride_w, 0, tid, ra0, rw0);
    if (nkb > 1) {
        mmpf_load<type, EPI, NA, NW, NT, BK, BN>(A, a_row, stride_a, W, W2, n0, N, stride_w, 1, tid, ra1, rw1);
    }
    mmpf_store<NA, NW, NT, BK>(As[0], Ws[0], tid, ra0, rw0);
    __syncthreads();

    for (int kb = 0; kb < nkb; kb += 2) {
        // step kb from buffer 0, step kb + 1 waits in ra1/rw1
        if (kb + 2 < nkb) {
            mmpf_load<type, EPI, NA, NW, NT, BK, BN>(A, a_row, stride_a, W, W2, n0, N, stride_w, kb + 2, tid, ra0, rw0);
        }
        mmpf_mma<NSPLIT, TM, TN, BK>(As[0], Ws[0], wm*WM, wn*WN, lane, tm_live, acc);
        if (kb + 1 < nkb) {
            mmpf_store<NA, NW, NT, BK>(As[1], Ws[1], tid, ra1, rw1);
        }
        __syncthreads();
        if (kb + 1 >= nkb) {
            break;
        }

        // step kb + 1 from buffer 1, step kb + 2 waits in ra0/rw0
        if (kb + 3 < nkb) {
            mmpf_load<type, EPI, NA, NW, NT, BK, BN>(A, a_row, stride_a, W, W2, n0, N, stride_w, kb + 3, tid, ra1, rw1);
        }
        mmpf_mma<NSPLIT, TM, TN, BK>(As[1], Ws[1], wm*WM, wn*WN, lane, tm_live, acc);
        if (kb + 2 < nkb) {
            mmpf_store<NA, NW, NT, BK>(As[0], Ws[0], tid, ra0, rw0);
        }
        __syncthreads();
    }

    // lane l holds rows 2v + l/16 of column l%16 of each tile; tile j + p*TP has the column of tile j in part p
    constexpr int TP = TN/NSPLIT;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TP; ++j) {
            const int n = n0 + wn*WN/NSPLIT + j*16 + (lane & 15);
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int r = c_row[wm*WM + i*16 + 2*v + (lane >> 4)];
                if (r < 0 || n >= N) {
                    continue;
                }
                if constexpr (EPI == MMPF_EPI_HC_PRE) {
                    // as dsv4_hc_pre_f32 sums the streams
                    float sum = 0.0f;
#pragma unroll
                    for (int s = 0; s < NSPLIT; ++s) {
                        const float xv = hc.x[n*hc.sx0 + s*hc.sx1 + r*hc.sx2];
                        const float wv = 1.0f / (1.0f + expf(-acc[i][j + s*TP][v]));
                        sum += xv * wv;
                    }
                    C[n*hc.sd0 + r*hc.sd1] = hc.scale * sum;
                } else {
                    float x = acc[i][j][v];
                    if (GLU) {
                        x = ggml_cuda_op_silu_single(x) * acc[i][j + TP][v];
                    }
                    C[r*stride_c + n] = x;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_h, W, W2, C, ids_src1, ids_dst, tiles, M, N, K, stride_a, stride_w, stride_e, stride_c, hc);
    NO_DEVICE_CODE;
#endif // defined(RDNA3)
}

// C0 = X * W0^T and C1 = X * W1^T in one pass over the hyper-connection streams X, too wide to read once per block
// column: a block takes BM rows of X and all N0 rows of the Q8_0 W0, multiplied in F16 with WMMA as in mul_mat_pf, and
// the threads that load X also sum the n1 <= N1 F32 rows of W1 in F32.
template <int BM, int N0, int N1, int WAVES_M, int WAVES_N>
static __global__ __launch_bounds__(WAVES_M*WAVES_N*32)
void mul_mat_pf_hc_down(const float * __restrict__ X, const char * __restrict__ W0, const float * __restrict__ W1,
                        float * __restrict__ C0, float * __restrict__ C1, const int M, const int K, const int n1,
                        const int64_t stride_x, const int64_t stride_w0, const int64_t stride_w1, const int64_t stride_c0,
                        const int64_t stride_c1) {
#if defined(RDNA3)
    constexpr int NT  = WAVES_M*WAVES_N*32;
    constexpr int BK  = 32;
    constexpr int WM  = BM / WAVES_M, WN = N0 / WAVES_N;
    constexpr int TM  = WM / 16, TN = WN / 16;
    constexpr int LDA = BK + 8;
    constexpr int X_CHUNKS = BM*BK/4; // float4 chunks of an X tile
    constexpr int W_UNITS  = N0*2;
    static_assert(X_CHUNKS <= NT && W_UNITS % NT == 0, "the threads must cover the tiles");
    constexpr int NW = W_UNITS / NT;

    __shared__ _Float16 As[2][BM][LDA];
    __shared__ _Float16 Ws[2][N0][LDA];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm  = wave / WAVES_N, wn = wave % WAVES_N;
    const int m0  = blockIdx.x*BM;
    const int nkb = K / BK;

    // the X chunk of this thread: values 4*xc .. 4*xc + 3 of row xr in each K step
    const bool has_x = tid < X_CHUNKS;
    const int  xr = tid / (BK/4), xc = tid % (BK/4);
    const bool x_ok = has_x && m0 + xr < M;
    const float * xp = X + (x_ok ? (int64_t) (m0 + xr)*stride_x : 0) + 4*xc;

    mmpf_float8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = mmpf_float8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
    float inj[N1];
#pragma unroll
    for (int j = 0; j < N1; ++j) {
        inj[j] = 0.0f;
    }

    // the values of a K step, loaded two steps ahead into two sets taken in turn as in mul_mat_pf
    struct regs {
        mmpf_f32x4  x;
        mmpf_f32x4  w1[N1];
        mmpf_half16 w[NW];
    } r0, r1;

    auto load_global = [&](regs & r, const int kb) {
        r.x = x_ok ? *(const mmpf_f32x4 *) (xp + kb*BK) : mmpf_f32x4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < N1; ++j) {
            r.w1[j] = has_x && j < n1 ? *(const mmpf_f32x4 *) (W1 + j*stride_w1 + kb*BK + 4*xc) : mmpf_f32x4{0.0f, 0.0f, 0.0f, 0.0f};
        }
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int u = tid + i*NT;
            mmpf_w<GGML_TYPE_Q8_0>::load(W0 + (u/2)*stride_w0, kb, u % 2, r.w[i]);
        }
    };
    // the F32 rows of W1 are summed as the values go to LDS
    auto store_lds = [&](const regs & r, const int buf) {
#pragma unroll
        for (int j = 0; j < N1; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                inj[j] = fmaf(r.x[e], r.w1[j][e], inj[j]);
            }
        }
        if (has_x) {
            *(mmpf_half4 *) &As[buf][xr][4*xc] = __builtin_convertvector(r.x, mmpf_half4);
        }
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int u = tid + i*NT;
            *(mmpf_half16 *) &Ws[buf][u / 2][(u % 2)*16] = r.w[i];
        }
    };

    load_global(r0, 0);
    if (nkb > 1) {
        load_global(r1, 1);
    }
    store_lds(r0, 0);
    __syncthreads();

    for (int kb = 0; kb < nkb; kb += 2) {
        if (kb + 2 < nkb) {
            load_global(r0, kb + 2);
        }
        mmpf_mma<1, TM, TN, BK>(As[0], Ws[0], wm*WM, wn*WN, lane, TM, acc);
        if (kb + 1 < nkb) {
            store_lds(r1, 1);
        }
        __syncthreads();
        if (kb + 1 >= nkb) {
            break;
        }

        if (kb + 3 < nkb) {
            load_global(r1, kb + 3);
        }
        mmpf_mma<1, TM, TN, BK>(As[1], Ws[1], wm*WM, wn*WN, lane, TM, acc);
        if (kb + 2 < nkb) {
            store_lds(r0, 0);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = wn*WN + j*16 + (lane & 15);
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int r = m0 + wm*WM + i*16 + 2*v + (lane >> 4);
                if (r < M) {
                    C0[r*stride_c0 + n] = acc[i][j][v];
                }
            }
        }
    }

    // the BK/4 threads of a row are consecutive lanes
#pragma unroll
    for (int j = 0; j < N1; ++j) {
#pragma unroll
        for (int off = 1; off < BK/4; off <<= 1) {
            inj[j] += __shfl_xor(inj[j], off, 32);
        }
    }
    if (x_ok && xc == 0) {
#pragma unroll
        for (int j = 0; j < N1; ++j) {
            if (j < n1) {
                C1[(m0 + xr)*stride_c1 + j] = inj[j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(X, W0, W1, C0, C1, M, K, n1, stride_x, stride_w0, stride_w1, stride_c0, stride_c1);
    NO_DEVICE_CODE;
#endif // defined(RDNA3)
}

// sorting the expert slots by counting: mm_ids_helper scans every token per expert, which grows with the batch

static __global__ void mmpf_ids_count(const int32_t * __restrict__ ids, int * __restrict__ counts, const int n_tokens,
                                      const int n_expert_used, const int64_t si1) {
    const int s = blockIdx.x*blockDim.x + threadIdx.x;
    if (s >= n_tokens*n_expert_used) {
        return;
    }
    atomicAdd(&counts[ids[(s / n_expert_used)*si1 + s % n_expert_used]], 1);
}

// one block, a thread per expert: the first sorted column of each expert and its tiles of bm columns
static __global__ void mmpf_ids_tiles(const int * __restrict__ counts, int * __restrict__ cursor,
                                      ggml_cuda_mm_id_tile_spec * __restrict__ tiles, const int n_experts, const int bm) {
    __shared__ int s_cols[1024];
    __shared__ int s_tiles[1024];

    const int e  = threadIdx.x;
    const int c  = e < n_experts ? counts[e] : 0;
    const int nt = (c + bm - 1)/bm;
    s_cols[e]  = c;
    s_tiles[e] = nt;
    __syncthreads();
    for (int off = 1; off < (int) blockDim.x; off <<= 1) {
        const int a = e >= off ? s_cols[e - off]  : 0;
        const int b = e >= off ? s_tiles[e - off] : 0;
        __syncthreads();
        s_cols[e]  += a;
        s_tiles[e] += b;
        __syncthreads();
    }
    if (e >= n_experts) {
        return;
    }
    const int col0  = s_cols[e]  - c;
    const int tile0 = s_tiles[e] - nt;
    cursor[e] = col0;
    for (int t = 0; t < nt; ++t) {
        tiles[tile0 + t] = { e, col0 + t*bm, col0 + min(c, (t + 1)*bm), 0 };
    }
}

// the order within an expert follows the atomics, which changes nothing: every row is computed on its own
static __global__ void mmpf_ids_scatter(const int32_t * __restrict__ ids, int * __restrict__ cursor,
                                        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, const int n_tokens,
                                        const int n_expert_used, const int64_t si1, const int sis1, const int nchannels_y) {
    const int s = blockIdx.x*blockDim.x + threadIdx.x;
    if (s >= n_tokens*n_expert_used) {
        return;
    }
    const int it  = s / n_expert_used;
    const int iex = s % n_expert_used;
    const int pos = atomicAdd(&cursor[ids[it*si1 + iex]], 1);
    ids_src1[pos] = it*sis1 + iex % nchannels_y;
    ids_dst[pos]  = it*n_expert_used + iex;
}

static bool ggml_cuda_mmpf_enabled(const int cc) {
    static const bool enabled = [] { // TEMP mmpf: LLAMA_MMPF=0 disables
        const char * e = getenv("LLAMA_MMPF");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled && GGML_CUDA_CC_IS_RDNA3_5(cc);
}

// TEMP mmpf: LLAMA_MMPF_MASK bits 1 dense quantized, 2 dense F32, 4 experts, 8 HC down + inject, 16 GLU, 32 HC pre-mix
static bool ggml_cuda_mmpf_part(const int bit) {
    static const int mask = [] {
        const char * e = getenv("LLAMA_MMPF_MASK");
        return e ? atoi(e) : 63;
    }();
    return (mask & bit) != 0;
}

static bool ggml_cuda_mmpf_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_should_use_mmpf(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    if (!ggml_cuda_mmpf_enabled(cc)) {
        return false;
    }
    // F32 weights (routers, small gates) are multiplied in F16 too; a few output columns would waste the tiles
    const bool type_ok = (ggml_cuda_mmpf_part(1) && ggml_cuda_mmpf_type_supported(src0->type)) ||
        (ggml_cuda_mmpf_part(2) && src0->type == GGML_TYPE_F32 && src0->ne[1] >= 32 && src0->nb[1] % 16 == 0);
    return type_ok && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] >= 512 && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->ne[0] % 32 == 0 && src0->nb[0] == ggml_type_size(src0->type) &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && (uintptr_t) src1->data % 16 == 0 &&
        dst->nb[0] == sizeof(float);
}

bool ggml_cuda_should_use_mmpf_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                  const ggml_tensor * dst, int cc) {
    if (!ggml_cuda_mmpf_enabled(cc) || !ggml_cuda_mmpf_part(4)) {
        return false;
    }
    return ggml_cuda_mmpf_type_supported(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ids->type == GGML_TYPE_I32 && src1->ne[2] >= 512 && src0->ne[3] == 1 && src1->ne[3] == 1 &&
        src0->ne[0] % 32 == 0 && src0->nb[0] == ggml_type_size(src0->type) &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % src1->nb[1] == 0 &&
        (uintptr_t) src1->data % 16 == 0 && dst->nb[0] == sizeof(float) && dst->nb[2] == dst->ne[1]*dst->nb[1];
}

struct mmpf_args {
    const half * a; const char * w; const char * w2; float * c;
    const int32_t * ids_src1; const int32_t * ids_dst; const ggml_cuda_mm_id_tile_spec * tiles; int ntiles;
    int M, N, K;
    int64_t stride_a, stride_w, stride_e, stride_c;
    mmpf_hc_pre_args hc;
};

template <ggml_type type, int EPI>
static void ggml_cuda_mul_mat_pf_launch(const mmpf_args & p, const int bm, cudaStream_t stream) {
    // the output columns of a block: a part of the W rows of the tile
    const int bn = 128/mmpf_nsplit<EPI>;
    if (bm == 256) {
        const dim3 grid((p.N + bn - 1)/bn, p.tiles ? p.ntiles : (p.M + 255)/256);
        mul_mat_pf<type, 256, 128, 4, 2, EPI><<<grid, 256, 0, stream>>>(p.a, p.w, p.w2, p.c, p.ids_src1, p.ids_dst,
            p.tiles, p.M, p.N, p.K, p.stride_a, p.stride_w, p.stride_e, p.stride_c, p.hc);
    } else if (bm == 128) {
        const dim3 grid((p.N + bn - 1)/bn, p.tiles ? p.ntiles : (p.M + 127)/128);
        mul_mat_pf<type, 128, 128, 4, 2, EPI><<<grid, 256, 0, stream>>>(p.a, p.w, p.w2, p.c, p.ids_src1, p.ids_dst,
            p.tiles, p.M, p.N, p.K, p.stride_a, p.stride_w, p.stride_e, p.stride_c, p.hc);
    } else if constexpr (EPI != MMPF_EPI_HC_PRE) {
        GGML_ASSERT(bm == 64);
        const dim3 grid((p.N + bn - 1)/bn, p.tiles ? p.ntiles : (p.M + 63)/64);
        mul_mat_pf<type, 64, 128, 2, 4, EPI><<<grid, 256, 0, stream>>>(p.a, p.w, p.w2, p.c, p.ids_src1, p.ids_dst,
            p.tiles, p.M, p.N, p.K, p.stride_a, p.stride_w, p.stride_e, p.stride_c, p.hc);
    } else {
        GGML_ABORT("the pre-mix takes 4 column tiles per wave");
    }
}

template <int EPI>
static void ggml_cuda_mul_mat_pf_type(const ggml_type type, const mmpf_args & p, const int bm, cudaStream_t stream) {
    if constexpr (EPI == MMPF_EPI_HC_PRE) {
        switch (type) {
            case GGML_TYPE_Q8_0: ggml_cuda_mul_mat_pf_launch<GGML_TYPE_Q8_0, EPI>(p, bm, stream); break;
            case GGML_TYPE_Q6_K: ggml_cuda_mul_mat_pf_launch<GGML_TYPE_Q6_K, EPI>(p, bm, stream); break;
            default:
                GGML_ABORT("unsupported type");
        }
    } else {
        switch (type) {
            case GGML_TYPE_F32:
                if constexpr (EPI == MMPF_EPI_PLAIN) {
                    ggml_cuda_mul_mat_pf_launch<GGML_TYPE_F32, EPI>(p, bm, stream);
                    break;
                }
                GGML_ABORT("unsupported type");
            case GGML_TYPE_Q8_0: ggml_cuda_mul_mat_pf_launch<GGML_TYPE_Q8_0, EPI>(p, bm, stream); break;
            case GGML_TYPE_Q5_1: ggml_cuda_mul_mat_pf_launch<GGML_TYPE_Q5_1, EPI>(p, bm, stream); break;
            case GGML_TYPE_Q4_K: ggml_cuda_mul_mat_pf_launch<GGML_TYPE_Q4_K, EPI>(p, bm, stream); break;
            case GGML_TYPE_Q5_K: ggml_cuda_mul_mat_pf_launch<GGML_TYPE_Q5_K, EPI>(p, bm, stream); break;
            case GGML_TYPE_Q6_K: ggml_cuda_mul_mat_pf_launch<GGML_TYPE_Q6_K, EPI>(p, bm, stream); break;
            case GGML_TYPE_IQ4_XS: ggml_cuda_mul_mat_pf_launch<GGML_TYPE_IQ4_XS, EPI>(p, bm, stream); break;
            default:
                GGML_ABORT("unsupported type");
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// TEMP mmpf: LLAMA_MMPF_CACHE 0 converts every time, 1 drops the copy for the first node of a fused group only, 2 for all
int ggml_cuda_mmpf_cache_mode() {
    static const int mode = [] {
        const char * e = getenv("LLAMA_MMPF_CACHE");
        return e ? atoi(e) : 2;
    }();
    return mode;
}

// the F16 copy of src1's rows (ne0 values each, rows of a stride of nb1), shared with the next products of the same tensor
static const half * ggml_cuda_mmpf_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    const int64_t n_rows = ggml_nrows(src1);
    const size_t  nbytes = (size_t) n_rows*src1->ne[0]*sizeof(half);
    const bool    contiguous = ggml_is_contiguous(src1);
    auto & c = ctx.mmpf_f16;
    // the copy of contiguous data is the same for every view of it (the router and expert inputs of a layer)
    if (ggml_cuda_mmpf_cache_mode() != 0 && c.buf && c.data == src1->data && c.nbytes == nbytes && (c.tensor == src1 || (c.contiguous && contiguous))) {
        return c.buf->get();
    }
    c.buf.reset();
    c.buf = std::make_unique<ggml_cuda_pool_alloc<half>>(ctx.pool(), (size_t) n_rows*src1->ne[0]);
    c.tensor = src1;
    c.data   = src1->data;
    c.nbytes = nbytes;
    c.src_nbytes = ggml_nbytes(src1);
    c.contiguous = contiguous;
    if (contiguous) {
        ggml_get_to_fp16_cuda(GGML_TYPE_F32)(src1->data, c.buf->get(), n_rows*src1->ne[0], ctx.stream());
    } else {
        ggml_get_to_fp16_nc_cuda(GGML_TYPE_F32)(src1->data, c.buf->get(), src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
            src1->nb[1]/sizeof(float), src1->nb[2]/sizeof(float), src1->nb[3]/sizeof(float), ctx.stream());
    }
    return c.buf->get();
}

void ggml_cuda_mmpf_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    auto & c = ctx.mmpf_f16;
    if (!c.buf) {
        return;
    }
    const char * a0 = (const char *) c.data;
    const char * b0 = (const char *) node->data;
    if (node == c.tensor || (b0 < a0 + c.src_nbytes && a0 < b0 + ggml_nbytes(node))) {
        c.buf.reset();
        c.tensor = nullptr;
    }
}

void ggml_cuda_mmpf_reset(ggml_backend_cuda_context & ctx) {
    ctx.mmpf_f16.buf.reset();
    ctx.mmpf_f16.tensor = nullptr;
}

// TEMP mmpf check: F32 reference of 64 sampled rows of C = X W^T, sums of the squared error, squared reference, max |x|
static __global__ void mmpf_check(const float * X, const char * W, const float * C, const int K, const int64_t sx,
                                  const int64_t sw, const int64_t sc, const int t_step, const bool q8, float * acc) {
    const int n = blockIdx.x, t = blockIdx.y*t_step;
    const float * x = X + t*sx;
    const char  * w = W + n*sw;
    float s = 0.0f, xm = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float wv;
        if (q8) {
            const block_q8_0 * b = (const block_q8_0 *) w + k/32;
            wv = __half2float(b->d)*b->qs[k % 32];
        } else {
            wv = ((const float *) w)[k];
        }
        s += x[k]*wv;
        xm = fmaxf(xm, fabsf(x[k]));
    }
    __shared__ float ss[256], sm[256];
    ss[threadIdx.x] = s; sm[threadIdx.x] = xm;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            ss[threadIdx.x] += ss[threadIdx.x + o];
            sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + o]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float ref = ss[0], err = C[t*sc + n] - ref;
        atomicAdd(&acc[0], err*err);
        atomicAdd(&acc[1], ref*ref);
        atomicMax((int *) &acc[2], __float_as_int(sm[0]));
    }
}

void ggml_cuda_mmpf_check(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    static const bool on = getenv("LLAMA_MMPF_CHECK") != nullptr;
    if (!on || (src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_F32) || src1->ne[2]*src1->ne[3] != 1) {
        return;
    }
    ggml_cuda_pool_alloc<float> acc(ctx.pool(), 3);
    CUDA_CHECK(cudaMemsetAsync(acc.get(), 0, 3*sizeof(float), ctx.stream()));
    const int M = src1->ne[1];
    const int t_step = std::max(1, M/64);
    mmpf_check<<<dim3(src0->ne[1], M/t_step), 256, 0, ctx.stream()>>>((const float *) src1->data, (const char *) src0->data,
        (const float *) dst->data, src0->ne[0], src1->nb[1]/4, src0->nb[1], dst->nb[1]/4, t_step, src0->type == GGML_TYPE_Q8_0, acc.get());
    float h[3];
    CUDA_CHECK(cudaMemcpyAsync(h, acc.get(), sizeof(h), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    fprintf(stderr, "MMPF_CHECK %-28s %s M %5d N %6d K %6d rel_rms %.3e max|x| %.3e\n", src0->name, ggml_type_name(src0->type),
        M, (int) src0->ne[1], (int) src0->ne[0], sqrtf(h[0]/fmaxf(h[1], 1e-30f)), h[2]);
}

// the token rows of a dense block tile of bn output columns: wide outputs fill the CUs with the taller tile, which reads
// each W block for twice the rows, narrow ones take the shorter tile so that there are blocks for all CUs
static int ggml_cuda_mmpf_dense_bm(const ggml_backend_cuda_context & ctx, const int M, const int N, const int K,
                                   const int bn) {
    if (N >= 4096 && M >= 2048) {
        return 256;
    }
    const int64_t blocks = (int64_t) ((N + bn - 1)/bn) * ((M + 127)/128);
    // with short rows the shorter tile pays off up to more blocks, with long ones it reads each W block too often
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    return blocks < 2*nsm || (blocks < 4*nsm && K <= 2048) ? 64 : 128;
}

void ggml_cuda_mul_mat_pf(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    mmpf_args p = {};
    p.a = ggml_cuda_mmpf_f16(ctx, src1);
    p.w = (const char *) src0->data;
    p.c = (float *) dst->data;
    p.M = src1->ne[1];
    p.N = src0->ne[1];
    p.K = src0->ne[0];
    p.stride_a = p.K;
    p.stride_w = src0->nb[1];
    p.stride_c = dst->nb[1] / sizeof(float);

    const int bm = ggml_cuda_mmpf_dense_bm(ctx, p.M, p.N, p.K, 128);
    ggml_cuda_mul_mat_pf_type<MMPF_EPI_PLAIN>(src0->type, p, bm, ctx.stream());
}

bool ggml_cuda_should_use_mmpf_hc_pre(const ggml_tensor * mm, const ggml_tensor * hc_pre, int cc) {
    const ggml_tensor * x = hc_pre->src[0];
    const ggml_tensor * w = hc_pre->src[1];
    return ggml_cuda_mmpf_part(32) && (mm->src[0]->type == GGML_TYPE_Q8_0 || mm->src[0]->type == GGML_TYPE_Q6_K) &&
        ggml_cuda_should_use_mmpf(mm->src[0], mm->src[1], mm, cc) && ggml_get_op_params_i32(hc_pre, 1) != 0 &&
        w->view_src == mm && w->view_offs == 0 && ggml_nbytes(w) == ggml_nbytes(mm) && ggml_is_contiguous(mm) &&
        x->type == GGML_TYPE_F32 && x->ne[1] == mmpf_nsplit<MMPF_EPI_HC_PRE> && x->ne[3] == 1 &&
        x->ne[0]*x->ne[1] == mm->ne[0] && x->ne[2] == mm->ne[1] && ggml_are_same_shape(x, w) &&
        hc_pre->type == GGML_TYPE_F32 && hc_pre->ne[0] == x->ne[0] && hc_pre->ne[1] == x->ne[2];
}

void ggml_cuda_mul_mat_pf_hc_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * hc_pre) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * x    = hc_pre->src[0];
    mmpf_args p = {};
    p.a = ggml_cuda_mmpf_f16(ctx, src1);
    p.w = (const char *) src0->data;
    p.c = (float *) hc_pre->data;
    p.M = src1->ne[1];
    p.N = x->ne[0]; // the columns of a stream
    p.K = src0->ne[0];
    p.stride_a = p.K;
    p.stride_w = src0->nb[1];
    p.hc.x     = (const float *) x->data;
    p.hc.sx0   = x->nb[0]/sizeof(float);
    p.hc.sx1   = x->nb[1]/sizeof(float);
    p.hc.sx2   = x->nb[2]/sizeof(float);
    p.hc.sd0   = hc_pre->nb[0]/sizeof(float);
    p.hc.sd1   = hc_pre->nb[1]/sizeof(float);
    p.hc.scale = ggml_get_op_params_f32(hc_pre, 0);

    const int bm = src0->ne[1] >= 4096 && p.M >= 2048 ? 256 : 128;
    ggml_cuda_mul_mat_pf_type<MMPF_EPI_HC_PRE>(src0->type, p, bm, ctx.stream());
}

// the expert product of src0, or with src0_up silu(src0 product) * (src0_up product)
static void ggml_cuda_mul_mat_pf_id_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                         const ggml_tensor * src0_up, const ggml_tensor * src1, const ggml_tensor * ids,
                                         ggml_tensor * dst) {
    const int K = src0->ne[0];
    const int N = src0->ne[1];
    const int n_experts     = src0->ne[2];
    const int n_tokens      = src1->ne[2];
    const int n_expert_used = ids->ne[0];
    const int n_slots       = n_tokens*n_expert_used;
    cudaStream_t stream = ctx.stream();

    // a tile per expert holds its average token count
    static const int bm_env = [] { // TEMP mmpf: LLAMA_MMPF_MOE_BM forces the expert tile rows
        const char * e = getenv("LLAMA_MMPF_MOE_BM");
        return e ? atoi(e) : 0;
    }();
    const int bm = bm_env ? bm_env : (int64_t) n_slots >= 96LL*n_experts ? 128 : 64;
    const int ntiles = (n_slots + bm - 1)/bm + n_experts;
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_slots);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_slots);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), ntiles);
    // the tiles past the last expert's stay empty
    CUDA_CHECK(cudaMemsetAsync(tiles.get(), 0, ntiles*sizeof(ggml_cuda_mm_id_tile_spec), stream));
    const int64_t si1  = ids->nb[1] / ggml_element_size(ids);
    const int     sis1 = src1->ne[1]; // rows of the contiguous F16 copy
    if (n_experts <= 1024) {
        ggml_cuda_pool_alloc<int> counts(ctx.pool(), 2*n_experts);
        int * cnt    = counts.get();
        int * cursor = cnt + n_experts;
        CUDA_CHECK(cudaMemsetAsync(cnt, 0, n_experts*sizeof(int), stream));
        const int nblk = (n_slots + 255)/256;
        mmpf_ids_count<<<nblk, 256, 0, stream>>>((const int32_t *) ids->data, cnt, n_tokens, n_expert_used, si1);
        mmpf_ids_tiles<<<1, GGML_PAD(n_experts, 32), 0, stream>>>(cnt, cursor, tiles.get(), n_experts, bm);
        mmpf_ids_scatter<<<nblk, 256, 0, stream>>>((const int32_t *) ids->data, cursor, ids_src1.get(), ids_dst.get(),
            n_tokens, n_expert_used, si1, sis1, src1->ne[1]);
    } else {
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tiles.get(),
            n_experts, n_tokens, n_expert_used, src1->ne[1], bm, si1, sis1, /*write_inverse =*/ false, stream);
    }

    // the rows of src1: one per token for the broadcast gate/up input, one per token and slot for down
    mmpf_args p = {};
    p.a        = ggml_cuda_mmpf_f16(ctx, src1);
    p.w        = (const char *) src0->data;
    p.c        = (float *) dst->data;
    p.ids_src1 = ids_src1.get();
    p.ids_dst  = ids_dst.get();
    p.tiles    = tiles.get();
    p.ntiles   = ntiles;
    p.M        = n_slots;
    p.N        = N;
    p.K        = K;
    p.stride_a = K;
    p.stride_w = src0->nb[1];
    p.stride_e = src0->nb[2];
    p.stride_c = dst->nb[1] / sizeof(float);
    if (src0_up) {
        p.w2 = (const char *) src0_up->data;
        ggml_cuda_mul_mat_pf_type<MMPF_EPI_GLU>(src0->type, p, bm, stream);
    } else {
        ggml_cuda_mul_mat_pf_type<MMPF_EPI_PLAIN>(src0->type, p, bm, stream);
    }
}

void ggml_cuda_mul_mat_pf_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                             const ggml_tensor * ids, ggml_tensor * dst) {
    ggml_cuda_mul_mat_pf_id_impl(ctx, src0, nullptr, src1, ids, dst);
}

bool ggml_cuda_should_use_mmpf_id_glu(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu, int cc) {
    const ggml_tensor * src1 = gate->src[1];
    const ggml_tensor * ids  = gate->src[2];
    return ggml_cuda_mmpf_part(16) && ggml_cuda_should_use_mmpf_id(gate->src[0], src1, ids, gate, cc) &&
        up->src[1] == src1 && up->src[2] == ids && up->src[0]->type == gate->src[0]->type &&
        ggml_are_same_shape(up->src[0], gate->src[0]) && ggml_are_same_stride(up->src[0], gate->src[0]) &&
        ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && ggml_get_op_params_i32(glu, 1) == 0 &&
        glu->src[0] == gate && glu->src[1] == up && glu->type == GGML_TYPE_F32 && ggml_are_same_shape(glu, gate) &&
        glu->nb[0] == sizeof(float) && glu->nb[2] == glu->ne[1]*glu->nb[1];
}

void ggml_cuda_mul_mat_pf_id_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                                 ggml_tensor * glu) {
    ggml_cuda_mul_mat_pf_id_impl(ctx, gate->src[0], up->src[0], gate->src[1], gate->src[2], glu);
}

bool ggml_cuda_should_use_mmpf_glu(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu, int cc) {
    const ggml_tensor * src1 = gate->src[1];
    return ggml_cuda_mmpf_part(16) && gate->op == GGML_OP_MUL_MAT && up->op == GGML_OP_MUL_MAT &&
        gate->src[0]->type != GGML_TYPE_F32 && ggml_cuda_should_use_mmpf(gate->src[0], src1, gate, cc) &&
        up->src[1] == src1 &&
        up->src[0]->type == gate->src[0]->type && ggml_are_same_shape(up->src[0], gate->src[0]) &&
        ggml_are_same_stride(up->src[0], gate->src[0]) &&
        ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && ggml_get_op_params_i32(glu, 1) == 0 &&
        glu->src[0] == gate && glu->src[1] == up && glu->type == GGML_TYPE_F32 && ggml_are_same_shape(glu, gate) &&
        glu->nb[0] == sizeof(float);
}

void ggml_cuda_mul_mat_pf_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                              ggml_tensor * glu) {
    const ggml_tensor * src0 = gate->src[0];
    const ggml_tensor * src1 = gate->src[1];
    mmpf_args p = {};
    p.a  = ggml_cuda_mmpf_f16(ctx, src1);
    p.w  = (const char *) src0->data;
    p.w2 = (const char *) up->src[0]->data;
    p.c  = (float *) glu->data;
    p.M  = src1->ne[1];
    p.N  = src0->ne[1];
    p.K  = src0->ne[0];
    p.stride_a = p.K;
    p.stride_w = src0->nb[1];
    p.stride_c = glu->nb[1] / sizeof(float);
    const int bm = ggml_cuda_mmpf_dense_bm(ctx, p.M, p.N, p.K, 128/mmpf_nsplit<MMPF_EPI_GLU>);
    ggml_cuda_mul_mat_pf_type<MMPF_EPI_GLU>(src0->type, p, bm, ctx.stream());
}

// the rows of W0 one block covers
static constexpr int MMPF_HC_DOWN_N0 = 320;
static constexpr int MMPF_HC_DOWN_N1 = 4;

bool ggml_cuda_should_use_mmpf_hc_down(const ggml_tensor * down, const ggml_tensor * inject, int cc) {
    const ggml_tensor * x  = down->src[1];
    const ggml_tensor * w1 = inject->src[0];
    const ggml_tensor * x1 = inject->src[1];
    return ggml_cuda_mmpf_part(8) && down->op == GGML_OP_MUL_MAT && inject->op == GGML_OP_MUL_MAT && down->src[0]->type == GGML_TYPE_Q8_0 &&
        down->src[0]->ne[1] == MMPF_HC_DOWN_N0 && ggml_cuda_should_use_mmpf(down->src[0], x, down, cc) &&
        x1->data == x->data && ggml_are_same_shape(x1, x) && ggml_are_same_stride(x1, x) &&
        w1->type == GGML_TYPE_F32 && w1->ne[0] == x->ne[0] && w1->ne[1] <= MMPF_HC_DOWN_N1 && w1->ne[2] == 1 &&
        w1->ne[3] == 1 && w1->nb[0] == sizeof(float) && w1->nb[1] % 16 == 0 && (uintptr_t) w1->data % 16 == 0 &&
        inject->type == GGML_TYPE_F32 && ggml_is_contiguous(inject);
}

void ggml_cuda_mul_mat_pf_hc_down(ggml_backend_cuda_context & ctx, ggml_tensor * down, const ggml_tensor * inject,
                                  float * inject_dst) {
    const ggml_tensor * w0 = down->src[0];
    const ggml_tensor * x  = down->src[1];
    const ggml_tensor * w1 = inject->src[0];
    const int M = x->ne[1];
    constexpr int BM = 32;
    mul_mat_pf_hc_down<BM, MMPF_HC_DOWN_N0, MMPF_HC_DOWN_N1, 2, 5><<<(M + BM - 1)/BM, 320, 0, ctx.stream()>>>(
        (const float *) x->data, (const char *) w0->data, (const float *) w1->data, (float *) down->data, inject_dst,
        M, x->ne[0], w1->ne[1], x->nb[1]/sizeof(float), w0->nb[1], w1->nb[1]/sizeof(float), down->nb[1]/sizeof(float),
        w1->ne[1]);
    CUDA_CHECK(cudaGetLastError());
}
