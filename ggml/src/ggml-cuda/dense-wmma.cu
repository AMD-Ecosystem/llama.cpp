// Dense matrix multiplication of a prompt batch with BF16 WMMA on RDNA3: dst[r, t] = w[r, :] . x[t, :] for BF16 copies
// of the weights, made once before the first graph, and F32 activations, which are rounded to BF16 first (once for the
// products that read the same activations one after another). A copy is tiled: per tile of 128 rows, the 128 x 64
// values of each K step follow one another (16 KB, row-major within), so that the weights of a step are one
// contiguous read.
//
// A block computes 128 tokens x BR rows (128, or 256 when all row counts allow it, which reads a quarter fewer bytes per
// product) with BR / 16 waves of 64 tokens x 32 rows (2 waves over the tokens). K goes in steps of 64 through one LDS
// buffer, the next step loaded into registers during the products: a row of a step is a whole 128 byte cache line, which
// steps of 32 read in halves at different times, so that most halves became a line request of their own to L2. The 16
// byte chunks of an LDS row are swizzled against bank conflicts instead of padded. The activations are the A operand
// and the weights the B operand of v_wmma_f32_16x16x16_bf16, so a lane of the D fragment holds one row of 8 tokens, and
// 16 lanes store 16 consecutive rows of a token. The row tiles of up to GGML_CUDA_DENSE_GROUP_MAX products of the same
// activations follow one another in the grid.

#include "dense-wmma.cuh"
#include "convert.cuh"
#include "mmq.cuh"

#include <climits>

#if defined(GGML_USE_HIP)

static constexpr int DW_BT = 128;  // tokens per block
static constexpr int DW_BR = 128;  // rows per block at least
static constexpr int DW_BK = 64;   // K per step
static constexpr int DW_SPLIT = 2; // interleaved partitions of the row tiles, see dense_wmma_kernel
static constexpr int DW_TR = 128;  // rows of a tile of the weight copies

// clang vectors: the HIP vector types are structs, which copies from global memory leave on the stack
typedef short    dw_short16 __attribute__((ext_vector_type(16)));
typedef uint32_t dw_uint4   __attribute__((ext_vector_type(4)));
typedef uint32_t dw_uint8   __attribute__((ext_vector_type(8)));
typedef float    dw_float8  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint32_t dw_pack_bf16(const float lo, const float hi) {
    const uint32_t ul = __float_as_uint(lo), uh = __float_as_uint(hi);
    return ((uh + 0x7FFFu + ((uh >> 16) & 1u)) & 0xFFFF0000u) | ((ul + 0x7FFFu + ((ul >> 16) & 1u)) >> 16);
}

// barrier for the LDS only: __syncthreads also waits for the prefetched global loads
static __device__ __forceinline__ void dw_lds_sync() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// the offset of chunk c (8 BF16 values) of LDS row r: the 8 chunks of a 128 byte row are permuted with bits 0..3 of r,
// so that 8 consecutive rows read with 128 bit loads hit distinct banks of 128 bytes, and 16 rows those of 256 bytes
static __device__ __forceinline__ int dw_off(const int r, const int c) {
    return r * DW_BK + 8 * (c ^ ((r ^ (r >> 3)) & 7));
}

// the 16 K values of chunks c0, c0 + 1 of LDS row r as a WMMA fragment
static __device__ __forceinline__ dw_short16 dw_frag(const uint16_t * t, const int r, const int c0) {
    const dw_uint4 lo = *(const dw_uint4 *) (t + dw_off(r, c0));
    const dw_uint4 hi = *(const dw_uint4 *) (t + dw_off(r, c0 + 1));
    return __builtin_bit_cast(dw_short16, dw_uint8{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w});
}

// 4 values per thread, rows of K values
static __global__ void dense_wmma_to_bf16(const float * __restrict__ x, const int64_t sx, uint32_t * __restrict__ y,
        const int K, const int N) {
    const int64_t i  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int     k4 = K / 4;
    if (i >= (int64_t) N * k4) {
        return;
    }
    const int64_t t = i / k4;
    const int     k = 4 * (i % k4);
    const float4  v = *(const float4 *) (x + t * sx + k);
    *(uint2 *) (y + (t * K + k) / 2) = make_uint2(dw_pack_bf16(v.x, v.y), dw_pack_bf16(v.z, v.w));
}

// the tiled copy of rows x K BF16 values with a row stride of s values: 8 values per thread
static __global__ void dense_wmma_retile_kernel(const uint16_t * __restrict__ src, const int64_t s, uint16_t * __restrict__ dst,
        const int K, const int64_t rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * (K / 8)) {
        return;
    }
    const int64_t r = i / (K / 8);
    const int     k = 8 * (int) (i % (K / 8));
    const int64_t o = ((r / DW_TR * (K / DW_BK) + k / DW_BK) * DW_TR + r % DW_TR) * DW_BK + k % DW_BK;
    *(uint4 *) (dst + o) = *(const uint4 *) (src + r * s + k);
}

struct dense_wmma_args {
    const uint16_t * w[GGML_CUDA_DENSE_GROUP_MAX];    // tiled BF16 weights
    float *          dst[GGML_CUDA_DENSE_GROUP_MAX];
    int64_t          sd[GGML_CUDA_DENSE_GROUP_MAX];   // dst column strides in values
    int              tile0[GGML_CUDA_DENSE_GROUP_MAX + 1]; // the first row tile of each product in the grid, then the total
    const uint16_t * x;                               // BF16 activations, K per token
    int              K, N;
    int              tiles_t;                         // token tiles
};

template <int BR>
static __global__ void __launch_bounds__(2 * BR) dense_wmma_kernel(const dense_wmma_args a) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    constexpr int NT = 2 * BR;
    constexpr int CR = DW_BK / 8;                 // 16 byte chunks of a row
    constexpr int CX = DW_BT * CR / NT;           // chunks of activations per thread and step
    constexpr int CW = BR * CR / NT;              // of weights
    __shared__ __attribute__((aligned(16))) uint16_t xs[DW_BT * DW_BK];
    __shared__ __attribute__((aligned(16))) uint16_t ws[BR * DW_BK];

    // block bid of the 1D grid: the even blocks take the even row tiles and the odd blocks the odd ones, the token tile
    // varying fastest. The two halves of the blocks run on different parts of the GPU, so the blocks running at the same
    // time on each read the same weights (measured: L2 hit rate 60 -> 67%, 8% faster; groups of 4 or 8 parts, or fewer
    // token tiles per group of consecutive blocks, were slower or within 0.3% overall, also with 128 row tiles).
    const int bid = blockIdx.x;
    const int kb  = bid / DW_SPLIT;
    const int tt  = kb % a.tiles_t;
    const int rt  = (kb / a.tiles_t) * DW_SPLIT + bid % DW_SPLIT;
    if (rt >= a.tile0[GGML_CUDA_DENSE_GROUP_MAX]) {
        return;  // the row tiles rounded up to a multiple of DW_SPLIT
    }

    int g = 0;
#pragma unroll
    for (int k = 1; k < GGML_CUDA_DENSE_GROUP_MAX; ++k) {
        g += rt >= a.tile0[k];
    }
    const uint16_t * w   = a.w[g];
    float *          dst = a.dst[g];
    const int64_t    sd  = a.sd[g];
    const uint16_t * x   = a.x;
    const int        K   = a.K, N = a.N;

    const int tid = threadIdx.x;
    const int t0  = tt * DW_BT;
    const int r0  = (rt - a.tile0[g]) * BR;

    // loads of a step: chunk tid + j * NT is chunk % CR of row / token chunk / CR, 8 lanes read a whole row; a token past
    // N reads token 0 instead, its products are not stored
    const uint16_t * xp[CX];
    const uint16_t * wp[CW];
    int xo[CX], wo[CW];
#pragma unroll
    for (int j = 0; j < CX; ++j) {
        const int ci = tid + j * NT, t = ci / CR, c = ci % CR;
        xp[j] = x + (int64_t) (t0 + t < N ? t0 + t : 0) * K + 8 * c;
        xo[j] = dw_off(t, c);
    }
    // the weights of row R of step s: tile R / DW_TR, then step s of it, then row R % DW_TR
#pragma unroll
    for (int j = 0; j < CW; ++j) {
        const int ci = tid + j * NT, r = ci / CR, c = ci % CR, R = r0 + r;
        wp[j] = w + ((int64_t) (R / DW_TR) * (K / DW_BK) * DW_TR + R % DW_TR) * DW_BK + 8 * c;
        wo[j] = dw_off(r, c);
    }

    dw_uint4 xv[CX], wv[CW];
#define DW_LOAD(s)                                                                                                     \
    _Pragma("unroll") for (int j = 0; j < CX; ++j) { xv[j] = *(const dw_uint4 *) (xp[j] + (s) * DW_BK); }              \
    _Pragma("unroll") for (int j = 0; j < CW; ++j) { wv[j] = *(const dw_uint4 *) (wp[j] + (int64_t) (s) * DW_TR * DW_BK); }
#define DW_STORE()                                                                                       \
    _Pragma("unroll") for (int j = 0; j < CX; ++j) { *(dw_uint4 *) (xs + xo[j]) = xv[j]; }               \
    _Pragma("unroll") for (int j = 0; j < CW; ++j) { *(dw_uint4 *) (ws + wo[j]) = wv[j]; }

    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, hw = lane / 16, r16 = lane % 16;
    const int wt = 64 * (wave % 2);   // tokens of this wave in the block
    const int wr = 32 * (wave / 2);   // rows of this wave in the block (BR / 32 waves)

    dw_float8 acc[4][2] = {};

    // the weight fragments of a 16 K step, then an activation fragment at a time. The scheduler groups (0x100 LDS
    // reads, 0x008 WMMA) load the next activation fragment during the products of the previous one: 6 reads (both
    // weight fragments and the first activation fragment), then 3 times 2 reads and 2 products, then 2 products. The
    // scheduler barrier keeps the loads of the second step after the products of the first, which would otherwise
    // hold twice the fragments.
#define DW_COMPUTE()                                                                              \
    _Pragma("unroll") for (int kk = 0; kk < DW_BK / 16; ++kk) {                                   \
        dw_short16 bv[2];                                                                         \
        _Pragma("unroll") for (int j = 0; j < 2; ++j) {                                           \
            bv[j] = dw_frag(ws, wr + 16 * j + r16, 2 * kk);                                       \
        }                                                                                         \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                           \
            const dw_short16 av = dw_frag(xs, wt + 16 * i + r16, 2 * kk);                         \
            _Pragma("unroll") for (int j = 0; j < 2; ++j) {                                       \
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av, bv[j], acc[i][j]);    \
            }                                                                                     \
        }                                                                                         \
        __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);                                        \
        _Pragma("unroll") for (int i = 0; i < 3; ++i) {                                           \
            __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);                                    \
            __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);                                    \
        }                                                                                         \
        __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);                                        \
        __builtin_amdgcn_sched_barrier(0);                                                        \
    }

    // step s from the LDS while the registers receive step s + 1, which goes to the LDS between two barriers
    const int steps = K / DW_BK;
    DW_LOAD(0);
    DW_STORE();
    if (steps > 1) {
        DW_LOAD(1);
    }
    dw_lds_sync();

    for (int s = 0; s < steps; ++s) {
        DW_COMPUTE();
        if (s + 1 < steps) {
            dw_lds_sync();
            DW_STORE();
            if (s + 2 < steps) {
                DW_LOAD(s + 2);
            }
            dw_lds_sync();
        }
    }
#undef DW_COMPUTE
#undef DW_LOAD
#undef DW_STORE

        // D: lane holds column (row of dst) r16 and A rows (tokens) 2*v + hw
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = t0 + wt + 16 * i + 2 * v + hw;
            if (t < N) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    dst[(int64_t) t * sd + r0 + wr + 16 * j + r16] = acc[i][j][v];
                }
            }
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

// x = h + l with h and l rounded to BF16 (to about 2^-16 relative), pairs packed with the first value in the low halves
static __device__ __forceinline__ void dw_split(const float a, const float b, uint32_t & h, uint32_t & l) {
    h = dw_pack_bf16(a, b);
    l = dw_pack_bf16(a - __uint_as_float(h << 16), b - __uint_as_float(h & 0xFFFF0000u));
}

struct dense_wmma_f32_args {
    const float * w[GGML_CUDA_DENSE_GROUP_MAX];     // F32 weights, rows of K values
    int64_t       sw[GGML_CUDA_DENSE_GROUP_MAX];    // their row strides in values
    float *       dst[GGML_CUDA_DENSE_GROUP_MAX];
    int64_t       sd[GGML_CUDA_DENSE_GROUP_MAX];
    int           rows[GGML_CUDA_DENSE_GROUP_MAX];
    int           tile0[GGML_CUDA_DENSE_GROUP_MAX + 1];
    const float * x;                                // F32 activations, K per token at stride sx
    int64_t       sx;
    int           K, N;
    int           tiles_t;
};

// The F32 variant for F32 weights (routers and gates of a few dozen rows, a small part of the time): both operands are
// read in place as F32 and split into BF16 high and residual parts on the way to the LDS, each product as
// lo*hi + hi*lo + hi*hi, so that the results are within about FP32 rounding of an F32 GEMM (BF16 activations cost the
// routing and the decays of the linear attention measurable quality). With W_BF16 the weights are BF16 values (as
// those of the Qwen routers and gates), whose residual parts are zero: lo*hi + hi*hi. Blocks of 128 tokens x 128 rows as
// in dense_wmma_kernel, the last row tile of a product may be partial.
template <bool W_BF16>
static __global__ void __launch_bounds__(2 * DW_BR) dense_wmma_f32_kernel(const dense_wmma_f32_args a) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    constexpr int BR = DW_BR;
    constexpr int NT = 2 * BR;
    constexpr int CR = DW_BK / 8;
    constexpr int CX = DW_BT * CR / NT;
    constexpr int CW = BR * CR / NT;
    __shared__ __attribute__((aligned(16))) uint16_t xs[2][DW_BT * DW_BK]; // high, residual
    __shared__ __attribute__((aligned(16))) uint16_t ws[W_BF16 ? 1 : 2][BR * DW_BK];

    const int bid = blockIdx.x;
    const int kb  = bid / DW_SPLIT;
    const int tt  = kb % a.tiles_t;
    const int rt  = (kb / a.tiles_t) * DW_SPLIT + bid % DW_SPLIT;
    if (rt >= a.tile0[GGML_CUDA_DENSE_GROUP_MAX]) {
        return;
    }

    int g = 0;
#pragma unroll
    for (int k = 1; k < GGML_CUDA_DENSE_GROUP_MAX; ++k) {
        g += rt >= a.tile0[k];
    }
    const float * w   = a.w[g];
    float *       dst = a.dst[g];
    const int64_t sd  = a.sd[g];
    const int     nr  = a.rows[g];
    const int     K   = a.K, N = a.N;

    const int tid = threadIdx.x;
    const int t0  = tt * DW_BT;
    const int r0  = (rt - a.tile0[g]) * BR;

    // as in dense_wmma_kernel, chunks of 8 values; a token past N and a row past nr read token / row 0 instead
    const float * xp[CX];
    const float * wp[CW];
    int xo[CX], wo[CW];
#pragma unroll
    for (int j = 0; j < CX; ++j) {
        const int ci = tid + j * NT, t = ci / CR, c = ci % CR;
        xp[j] = a.x + (int64_t) (t0 + t < N ? t0 + t : 0) * a.sx + 8 * c;
        xo[j] = dw_off(t, c);
    }
#pragma unroll
    for (int j = 0; j < CW; ++j) {
        const int ci = tid + j * NT, r = ci / CR, c = ci % CR, R = r0 + r;
        wp[j] = w + (int64_t) (R < nr ? R : 0) * a.sw[g] + 8 * c;
        wo[j] = dw_off(r, c);
    }

    float4 xv[CX][2], wv[CW][2];
#define DWF_LOAD(s)                                                                                                   \
    _Pragma("unroll") for (int j = 0; j < CX; ++j) {                                                                   \
        xv[j][0] = *(const float4 *) (xp[j] + (s) * DW_BK); xv[j][1] = *(const float4 *) (xp[j] + (s) * DW_BK + 4);    \
    }                                                                                                                 \
    _Pragma("unroll") for (int j = 0; j < CW; ++j) {                                                                   \
        wv[j][0] = *(const float4 *) (wp[j] + (s) * DW_BK); wv[j][1] = *(const float4 *) (wp[j] + (s) * DW_BK + 4);    \
    }
#define DWF_SPLIT_STORE(v, t, o)                                                                       \
    {                                                                                                 \
        uint32_t h0, h1, h2, h3, l0, l1, l2, l3;                                                      \
        dw_split((v)[0].x, (v)[0].y, h0, l0); dw_split((v)[0].z, (v)[0].w, h1, l1);                   \
        dw_split((v)[1].x, (v)[1].y, h2, l2); dw_split((v)[1].z, (v)[1].w, h3, l3);                   \
        *(dw_uint4 *) ((t)[0] + (o)) = dw_uint4{h0, h1, h2, h3};                                      \
        *(dw_uint4 *) ((t)[1] + (o)) = dw_uint4{l0, l1, l2, l3};                                      \
    }
#define DWF_STORE()                                                                                          \
    _Pragma("unroll") for (int j = 0; j < CX; ++j) { DWF_SPLIT_STORE(xv[j], xs, xo[j]) }                   \
    _Pragma("unroll") for (int j = 0; j < CW; ++j) {                                                         \
        if constexpr (W_BF16) {                                                                              \
            *(dw_uint4 *) (ws[0] + wo[j]) = dw_uint4{dw_pack_bf16(wv[j][0].x, wv[j][0].y), dw_pack_bf16(wv[j][0].z, wv[j][0].w), \
                                                     dw_pack_bf16(wv[j][1].x, wv[j][1].y), dw_pack_bf16(wv[j][1].z, wv[j][1].w)}; \
        } else {                                                                                             \
            DWF_SPLIT_STORE(wv[j], ws, wo[j])                                                                \
        }                                                                                                    \
    }

    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, hw = lane / 16, r16 = lane % 16;
    const int wt = 64 * (wave % 2);
    const int wr = 32 * (wave / 2);

    dw_float8 acc[4][2] = {};

    const int steps = K / DW_BK;
    DWF_LOAD(0);
    DWF_STORE();
    if (steps > 1) {
        DWF_LOAD(1);
    }
    dw_lds_sync();

    for (int s = 0; s < steps; ++s) {
#pragma unroll
        for (int kk = 0; kk < DW_BK / 16; ++kk) {
            dw_short16 bh[2], bl[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                bh[j] = dw_frag(ws[0], wr + 16 * j + r16, 2 * kk);
                if constexpr (!W_BF16) {
                    bl[j] = dw_frag(ws[W_BF16 ? 0 : 1], wr + 16 * j + r16, 2 * kk);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const dw_short16 ah = dw_frag(xs[0], wt + 16 * i + r16, 2 * kk);
                const dw_short16 al = dw_frag(xs[1], wt + 16 * i + r16, 2 * kk);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(al, bh[j], acc[i][j]);
                    if constexpr (!W_BF16) {
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bl[j], acc[i][j]);
                    }
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bh[j], acc[i][j]);
                }
            }
        }
        if (s + 1 < steps) {
            dw_lds_sync();
            DWF_STORE();
            if (s + 2 < steps) {
                DWF_LOAD(s + 2);
            }
            dw_lds_sync();
        }
    }
#undef DWF_LOAD
#undef DWF_SPLIT_STORE
#undef DWF_STORE

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = t0 + wt + 16 * i + 2 * v + hw;
            if (t < N) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r = r0 + wr + 16 * j + r16;
                    if (r < nr) {
                        dst[(int64_t) t * sd + r] = acc[i][j][v];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

static bool dense_wmma_enabled(const int cc) {
    static const bool disabled = getenv("GGML_CUDA_NO_DENSE_WMMA") != nullptr;
    return !disabled && GGML_CUDA_CC_IS_RDNA3(cc);
}

// the shape of a weight that the kernel takes: whole row tiles and K steps
static bool dense_wmma_weight_shape(const ggml_tensor * w) {
    return w->ne[1] % DW_BR == 0 && w->ne[0] % DW_BK == 0 && w->ne[2] == 1 && w->ne[3] == 1;
}

// an F32 weight that the F32 variant reads in place: routers and gates of a few dozen rows or more, whole K steps
static bool dense_wmma_f32_weight(const ggml_tensor * w) {
    static const bool off = getenv("GGML_CUDA_NO_DENSE_F32") != nullptr;
    return !off && w->type == GGML_TYPE_F32 && w->ne[1] > 8 && w->ne[0] % DW_BK == 0 && w->ne[2] == 1 && w->ne[3] == 1 &&
        w->nb[0] == sizeof(float) && w->nb[1] % 16 == 0 && (uintptr_t) w->data % 16 == 0 && w->buffer != nullptr &&
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

// a weight that gets a tiled BF16 copy: BF16, or a K-quant one that a prompt batch would multiply with hipBLAS (no MMQ
// for many columns)
static bool dense_wmma_copies(const ggml_tensor * w, const int cc) {
    const bool quant = ggml_is_quantized(w->type) && ggml_get_to_bf16_cuda(w->type) != nullptr &&
        !ggml_cuda_should_use_mmq(w->type, cc, 4096, /*n_experts =*/ 0);
    return (quant || w->type == GGML_TYPE_BF16) && w->buffer != nullptr &&
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && ggml_is_contiguous(w) &&
        (uintptr_t) w->data % 16 == 0 && dense_wmma_weight_shape(w);
}

void ggml_cuda_dense_wmma_retile(const void * src, const int64_t s, void * dst, const int64_t rows, const int K, cudaStream_t stream) {
    const int64_t n = rows * (K / 8);
    dense_wmma_retile_kernel<<<(n + 255) / 256, 256, 0, stream>>>((const uint16_t *) src, s, (uint16_t *) dst, K, rows);
    CUDA_CHECK(cudaGetLastError());
}


bool ggml_cuda_dense_wmma_wants_copy(const ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    return dense_wmma_enabled(cc) && dense_wmma_copies(w, cc) && ctx.dense_bf16.count(w->data) == 0;
}

// the tiled BF16 copy of a weight, or nullptr
static const uint16_t * dense_wmma_weight(const ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (!dense_wmma_weight_shape(w)) {
        return nullptr;
    }
    const auto it = ctx.dense_bf16.find(w->data);
    return it == ctx.dense_bf16.end() ? nullptr : (const uint16_t *) it->second;
}

bool ggml_cuda_dense_wmma_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * dst) {
    if (!dense_wmma_enabled(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    return (dense_wmma_weight(ctx, src0) != nullptr || dense_wmma_f32_weight(src0)) && src1->type == GGML_TYPE_F32 &&
        dst->type == GGML_TYPE_F32 && src1->ne[2] == 1 && src1->ne[3] == 1 && src1->nb[0] == sizeof(float) &&
        src1->nb[1] % 16 == 0 && (uintptr_t) src1->data % 16 == 0 && dst->nb[0] == sizeof(float) &&
        dst->nb[1] % sizeof(float) == 0;
}

bool ggml_cuda_dense_wmma_is_f32(const ggml_tensor * w) {
    return dense_wmma_f32_weight(w);
}

// ORs the low halves of n F32 values into *bits
static __global__ void dense_wmma_low_bits(const uint32_t * __restrict__ x, const int64_t n, uint32_t * __restrict__ bits) {
    uint32_t b = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        b |= x[i] & 0xFFFFu;
    }
    if (b != 0) {
        atomicOr(bits, b);
    }
}

void ggml_cuda_dense_wmma_prepare_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (!dense_wmma_enabled(ggml_cuda_info().devices[ctx.device].cc) || !dense_wmma_f32_weight(w) ||
            ctx.dense_f32_bf16.count(w->data) != 0 || !ggml_is_contiguous(w)) {
        return;
    }
    ggml_cuda_pool_alloc<uint32_t> bits(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(bits.get(), 0, sizeof(uint32_t), ctx.stream()));
    dense_wmma_low_bits<<<64, 256, 0, ctx.stream()>>>((const uint32_t *) w->data, ggml_nelements(w), bits.get());
    CUDA_CHECK(cudaGetLastError());
    uint32_t h = 1;
    CUDA_CHECK(cudaMemcpyAsync(&h, bits.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    ctx.dense_f32_bf16[w->data] = h == 0;
}

static void dense_wmma_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * const * dsts, const int n) {
    const ggml_tensor * src1 = dsts[0]->src[1];
    dense_wmma_f32_args a = {};
    bool w_bf16 = true;
    int tiles = 0;
    for (int g = 0; g < GGML_CUDA_DENSE_GROUP_MAX; ++g) {
        a.tile0[g] = tiles;
        if (g >= n) {
            a.tile0[g] = INT_MAX;
            continue;
        }
        const ggml_tensor * dst = dsts[g];
        const ggml_tensor * w   = dst->src[0];
        GGML_ASSERT(dst->src[1] == src1 && dense_wmma_f32_weight(w));
        const auto it = ctx.dense_f32_bf16.find(w->data);
        w_bf16 = w_bf16 && it != ctx.dense_f32_bf16.end() && it->second;
        a.w[g]    = (const float *) w->data;
        a.sw[g]   = w->nb[1] / sizeof(float);
        a.dst[g]  = (float *) dst->data;
        a.sd[g]   = dst->nb[1] / sizeof(float);
        a.rows[g] = w->ne[1];
        tiles += (w->ne[1] + DW_BR - 1) / DW_BR;
    }
    a.x  = (const float *) src1->data;
    a.sx = src1->nb[1] / sizeof(float);
    a.K  = src1->ne[0];
    a.N  = src1->ne[1];
    a.tiles_t = (a.N + DW_BT - 1) / DW_BT;
    a.tile0[GGML_CUDA_DENSE_GROUP_MAX] = tiles;

    const dim3 grid(a.tiles_t * ((tiles + DW_SPLIT - 1) / DW_SPLIT) * DW_SPLIT);
    if (w_bf16) {
        dense_wmma_f32_kernel<true><<<grid, 2 * DW_BR, 0, ctx.stream()>>>(a);
    } else {
        dense_wmma_f32_kernel<false><<<grid, 2 * DW_BR, 0, ctx.stream()>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

static const uint16_t * dense_wmma_x(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int K, int N);

void ggml_cuda_dense_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= GGML_CUDA_DENSE_GROUP_MAX);
    if (dense_wmma_f32_weight(dsts[0]->src[0])) {
        dense_wmma_f32(ctx, dsts, n);
        return;
    }
    const ggml_tensor * src1 = dsts[0]->src[1];
    const int K = src1->ne[0];
    const int N = src1->ne[1];
    cudaStream_t stream = ctx.stream();

    // the hyper-connection pre-mix wrote it as BF16 already
    const uint16_t * x = src1 == ctx.hc_bf16_src && src1->nb[1] == K * sizeof(float) ? ctx.hc_bf16_buf : dense_wmma_x(ctx, src1, K, N);

    // the larger row tile if every product has whole tiles of 256 rows
    bool br256 = true;
    for (int g = 0; g < n; ++g) {
        br256 = br256 && dsts[g]->src[0]->ne[1] % 256 == 0;
    }
    const int BR = br256 ? 256 : DW_BR;

    dense_wmma_args a = {};
    int tiles = 0;
    for (int g = 0; g < GGML_CUDA_DENSE_GROUP_MAX; ++g) {
        a.tile0[g] = tiles;
        if (g >= n) {
            a.tile0[g] = INT_MAX;
            continue;
        }
        const ggml_tensor * dst = dsts[g];
        GGML_ASSERT(dst->src[1] == src1);
        a.w[g] = dense_wmma_weight(ctx, dst->src[0]);
        GGML_ASSERT(a.w[g] != nullptr);
        a.dst[g] = (float *) dst->data;
        a.sd[g]  = dst->nb[1] / sizeof(float);
        tiles += dst->src[0]->ne[1] / BR;
    }
    a.x = x;
    a.K = K;
    a.N = N;
    a.tiles_t = (N + DW_BT - 1) / DW_BT;
    a.tile0[GGML_CUDA_DENSE_GROUP_MAX] = tiles;

    const dim3 grid(a.tiles_t * ((tiles + DW_SPLIT - 1) / DW_SPLIT) * DW_SPLIT);
    if (br256) {
        dense_wmma_kernel<256><<<grid, 2 * 256, 0, stream>>>(a);
    } else {
        dense_wmma_kernel<DW_BR><<<grid, 2 * DW_BR, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

// the BF16 activations of src1 (F32, K per token at stride nb1): converted once per tensor and stream
static const uint16_t * dense_wmma_x(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int K, const int N) {
    cudaStream_t stream = ctx.stream();
    if (ctx.dense_x_src != src1 || ctx.dense_x_stream != stream) {
        uint16_t * xb = (uint16_t *) ggml_cuda_dense_x_reserve(ctx, (size_t) N * K * sizeof(uint16_t));
        const int64_t n4 = (int64_t) N * (K / 4);
        dense_wmma_to_bf16<<<(n4 + 255) / 256, 256, 0, stream>>>((const float *) src1->data, src1->nb[1] / sizeof(float),
            (uint32_t *) xb, K, N);
        CUDA_CHECK(cudaGetLastError());
        ctx.dense_x_src    = src1;
        ctx.dense_x_stream = stream;
    }
    return (const uint16_t *) ctx.dense_x_buf;
}

#else

bool ggml_cuda_dense_wmma_supported(const ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) {
    return false;
}

void ggml_cuda_dense_wmma(ggml_backend_cuda_context &, const ggml_tensor * const *, int) {
    GGML_ABORT("not supported");
}

bool ggml_cuda_dense_wmma_wants_copy(const ggml_backend_cuda_context &, const ggml_tensor *) {
    return false;
}

bool ggml_cuda_dense_wmma_is_f32(const ggml_tensor *) {
    return false;
}

void ggml_cuda_dense_wmma_prepare_f32(ggml_backend_cuda_context &, const ggml_tensor *) {
}

void ggml_cuda_dense_wmma_retile(const void *, int64_t, void *, int64_t, int, cudaStream_t) {
    GGML_ABORT("not supported");
}

#endif // defined(GGML_USE_HIP)
