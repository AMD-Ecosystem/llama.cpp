// MoE expert matrix multiplication with BF16 WMMA on RDNA3, on expert weights repacked in place.
//
// The bytes of each expert are permuted once (the size does not change): per group of 32 rows and block of a row
// the parts of the block go to separate planes, so that a wave reading 16 rows (lanes 0..15 one half of a 32 value
// step, lanes 16..31 the other) issues 16 byte loads that cover whole cache lines. Each lane dequantizes its 16
// values to BF16 in registers, the halves are swapped with permlanex16 and multiplied with
// v_wmma_f32_16x16x16_bf16 against a BF16 tile of up to 48 activation columns in LDS.
//
// A block has 20 waves of 16 rows each. The gate/up kernel gives waves 0..9 gate rows and waves 10..19 the same up
// rows; the up results go to the gate waves through LDS for the GLU.

#include "moe-wmma.cuh"
#include "moe-wmma-vecdot.cuh"
#include "mmid.cuh"
#include "quantize.cuh"

#include <algorithm>
#include <cstdlib>
#include <vector>

#if defined(GGML_USE_HIP)

// waves per block: 20, 16 for the tiles of 96 columns, whose accumulators take more registers
static constexpr __host__ __device__ int moe_wmma_nw(const int tile) {
    return tile == 96 ? 16 : 20;
}

// K per activation chunk in LDS at most, the chunk is prefetched in registers
static constexpr __host__ __device__ int moe_wmma_kcmax(const int tile) {
    return tile == 96 ? 256 : 640;
}

typedef short moe_wmma_short16 __attribute__((ext_vector_type(16)));
typedef float moe_wmma_float8  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint32_t moe_wmma_pack_bf16(const float lo, const float hi) {
    return (__float_as_uint(hi) & 0xFFFF0000u) | (__float_as_uint(lo) >> 16);
}

// 4 values d * byte + m of the bytes of u, as 2 words of BF16 pairs
static __device__ __forceinline__ void moe_wmma_cvt4(const uint32_t u, const float d, const float m, uint32_t * aw) {
    aw[0] = moe_wmma_pack_bf16(fmaf(d, (float) (u & 0xFF), m), fmaf(d, (float) ((u >> 8) & 0xFF), m));
    aw[1] = moe_wmma_pack_bf16(fmaf(d, (float) ((u >> 16) & 0xFF), m), fmaf(d, (float) (u >> 24), m));
}

// magnitudes with the sign mask m (0xFF in the bytes of negative values), biased by 128
static __device__ __forceinline__ uint32_t moe_wmma_sign(const uint32_t mag, const uint32_t m) {
    return ((mag ^ m) + (m & 0x01010101u)) ^ 0x80808080u;
}

// 8 sign bits -> 2 words of 0xFF byte masks
static __device__ __forceinline__ uint2 moe_wmma_sign_masks(const uint32_t s8) {
    return make_uint2((((s8 & 0xF) * 0x00204081u) & 0x01010101u) * 0xFFu, (((s8 >> 4) * 0x00204081u) & 0x01010101u) * 0xFFu);
}

// kvalues_iq4nl + 128, looked up with 4 bit indices in the low nibbles of the bytes of q
static __device__ __forceinline__ uint32_t moe_wmma_lut_iq4nl(const uint32_t q) {
    const uint32_t lo = __builtin_amdgcn_perm(0x766A5D4Fu, 0x3F2D1801u, q & 0x07070707u);
    const uint32_t hi = __builtin_amdgcn_perm(0xF1D9C5B5u, 0xA6998D81u, q & 0x07070707u);
    return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((q & 0x08080808u) >> 1));
}

static __device__ __forceinline__ void moe_wmma_copy(uint8_t * dst, const uint8_t * src, const int n) {
    for (int i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

// Per type: the block in registers, its load from the repacked layout, the dequantization of 16 values of step sub
// (32 values) for half hw, and the repacking of a GGUF block. R rows and U blocks per row of an expert; gk the
// index of a group of 32 rows and a block, r32 the row in the group.
template <ggml_type type> struct moe_wmma_type;

struct moe_wmma_no_tables {
    uint32_t unused[4];
    __device__ void init(const int, const int) {}
};

// IQ3_XXS: grid [g][u][half][32][32 B] (the 4 grid indices of half h of each 32 values), aux [g][u][32][32 B], d [g][u][32][2 B]
template <> struct moe_wmma_type<GGML_TYPE_IQ3_XXS> {
    static constexpr int QK = QK_K, PF = 1;
    struct tables {
        uint32_t grid[256];
        uint2    sgn[128];
        __device__ void init(const int tid, const int nt) {
            for (int i = tid; i < 256; i += nt) {
                grid[i] = iq3xxs_grid[i];
            }
            for (int i = tid; i < 128; i += nt) {
                sgn[i] = moe_wmma_sign_masks(i | ((__popc(i) & 1) << 7));
            }
        }
    };
    struct blk { uint4 grid[2]; uint4 aux[2]; uint32_t dh; };

    static __device__ __forceinline__ void load(const uint8_t * we, const int R, const int U, const int row, const int u, const int hw, blk & o) {
        const size_t gk = (size_t) (row / 32) * U + u;
        const int r32 = row % 32;
        const uint4 * pg = (const uint4 *) (we + ((gk * 2 + hw) * 32 + r32) * 32);
        const uint4 * pa = (const uint4 *) (we + (size_t) R * U * 64 + (gk * 32 + r32) * 32);
        o.grid[0] = pg[0];
        o.grid[1] = pg[1];
        o.aux[0]  = pa[0];
        o.aux[1]  = pa[1];
        o.dh = *(const uint16_t *) (we + (size_t) R * U * 96 + (gk * 32 + r32) * 2);
    }
    static __device__ __forceinline__ void deq16(const blk & b, const int sub, const int hw, const tables & t, uint32_t * aw) {
        const uint32_t a32  = ((const uint32_t *) b.aux)[sub];
        const uint32_t idx4 = ((const uint32_t *) b.grid)[sub];
        const float db = __half2float(__ushort_as_half((uint16_t) b.dh)) * (0.5f + (float) (a32 >> 28)) * 0.5f;
        const uint2 s0 = t.sgn[(a32 >> (14 * hw))     & 127u];
        const uint2 s1 = t.sgn[(a32 >> (14 * hw + 7)) & 127u];
        const uint32_t m[4] = { s0.x, s0.y, s1.x, s1.y };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            moe_wmma_cvt4(moe_wmma_sign(t.grid[(idx4 >> (8 * e)) & 0xFF], m[e]), db, -128.0f * db, aw + 2 * e);
        }
    }
    static __device__ void repack(const uint8_t * b, uint8_t * we, const int R, const int U, const int row, const int u) {
        const size_t gk = (size_t) (row / 32) * U + u;
        const int r32 = row % 32;
        for (int hw = 0; hw < 2; ++hw) {
            for (int ib = 0; ib < 8; ++ib) {
                moe_wmma_copy(we + ((gk * 2 + hw) * 32 + r32) * 32 + 4 * ib, b + 2 + 8 * ib + 4 * hw, 4);
            }
        }
        moe_wmma_copy(we + (size_t) R * U * 64 + (gk * 32 + r32) * 32, b + 2 + 64, 32);
        moe_wmma_copy(we + (size_t) R * U * 96 + (gk * 32 + r32) * 2, b, 2);
    }
};

// IQ4_XS: qs [g][u][half][32][64 B] (per 32 values 2 words, byte j of word w = value 8w+j | value 8w+j+4 << 4),
// meta [g][u][32][8 B] (d, scales_h, scales_l)
template <> struct moe_wmma_type<GGML_TYPE_IQ4_XS> {
    static constexpr int QK = QK_K, PF = 1;
    typedef moe_wmma_no_tables tables;
    struct blk { uint4 q[4]; uint2 meta; };

    static __device__ __forceinline__ void load(const uint8_t * we, const int R, const int U, const int row, const int u, const int hw, blk & o) {
        const size_t gk = (size_t) (row / 32) * U + u;
        const int r32 = row % 32;
        const uint4 * pq = (const uint4 *) (we + ((gk * 2 + hw) * 32 + r32) * 64);
        o.q[0] = pq[0];
        o.q[1] = pq[1];
        o.q[2] = pq[2];
        o.q[3] = pq[3];
        o.meta = *(const uint2 *) (we + (size_t) R * U * 128 + (gk * 32 + r32) * 8);
    }
    static __device__ __forceinline__ void deq16(const blk & b, const int sub, const int, const tables &, uint32_t * aw) {
        const uint32_t * q = (const uint32_t *) b.q;
        const int ls = (int) (((b.meta.y >> (4 * sub)) & 0xF) | (((b.meta.x >> (16 + 2 * sub)) & 3) << 4));
        const float db = __half2float(__ushort_as_half((uint16_t) b.meta.x)) * (float) (ls - 32);
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t x = q[2 * sub + w];
            moe_wmma_cvt4(moe_wmma_lut_iq4nl(x),      db, -128.0f * db, aw + 4 * w);
            moe_wmma_cvt4(moe_wmma_lut_iq4nl(x >> 4), db, -128.0f * db, aw + 4 * w + 2);
        }
    }
    static __device__ void repack(const uint8_t * b, uint8_t * we, const int R, const int U, const int row, const int u) {
        const size_t gk = (size_t) (row / 32) * U + u;
        const int r32 = row % 32;
        const uint8_t * qs = b + 8;
        for (int hw = 0; hw < 2; ++hw) {
            uint8_t * o = we + ((gk * 2 + hw) * 32 + r32) * 64;
            for (int ib = 0; ib < 8; ++ib) {
                for (int w = 0; w < 2; ++w) {
                    for (int j = 0; j < 4; ++j) {
                        const int v0 = 8 * w + j, v1 = v0 + 4;
                        const int n0 = hw == 0 ? (qs[16 * ib + v0] & 0xF) : (qs[16 * ib + v0] >> 4);
                        const int n1 = hw == 0 ? (qs[16 * ib + v1] & 0xF) : (qs[16 * ib + v1] >> 4);
                        o[8 * ib + 4 * w + j] = n0 | (n1 << 4);
                    }
                }
            }
        }
        moe_wmma_copy(we + (size_t) R * U * 128 + (gk * 32 + r32) * 8, b, 8);
    }
};

// IQ2_S: q [g][u][half][32][32 B] (per 32 values a word: grid index low bits of groups 2h, 2h+1, their signs),
// meta [g][u][32][16 B] (qh[8], scales[8]), d [g][u][32][2 B]
template <> struct moe_wmma_type<GGML_TYPE_IQ2_S> {
    static constexpr int QK = QK_K, PF = 1;
    struct tables {
        uint2 grid[1024];
        uint2 sgn[256];
        __device__ void init(const int tid, const int nt) {
            for (int i = tid; i < 1024; i += nt) {
                grid[i] = make_uint2((uint32_t) iq2s_grid[i], (uint32_t) (iq2s_grid[i] >> 32));
            }
            for (int i = tid; i < 256; i += nt) {
                sgn[i] = moe_wmma_sign_masks(i);
            }
        }
    };
    struct blk { uint4 q[2]; uint4 meta; uint32_t dh; };

    static __device__ __forceinline__ void load(const uint8_t * we, const int R, const int U, const int row, const int u, const int hw, blk & o) {
        const size_t gk = (size_t) (row / 32) * U + u;
        const int r32 = row % 32;
        const uint4 * pq = (const uint4 *) (we + ((gk * 2 + hw) * 32 + r32) * 32);
        o.q[0] = pq[0];
        o.q[1] = pq[1];
        o.meta = *(const uint4 *) (we + (size_t) R * U * 64 + (gk * 32 + r32) * 16);
        o.dh = *(const uint16_t *) (we + (size_t) R * U * 80 + (gk * 32 + r32) * 2);
    }
    static __device__ __forceinline__ void deq16(const blk & b, const int sub, const int hw, const tables & t, uint32_t * aw) {
        const uint32_t x  = ((const uint32_t *) b.q)[sub];
        const uint32_t qh = (((const uint32_t *) &b.meta)[sub / 4] >> (8 * (sub % 4))) & 0xFF;
        const uint32_t sc = (((const uint32_t *) &b.meta)[2 + sub / 4] >> (8 * (sub % 4) + 4 * hw)) & 0xF;
        const float db = __half2float(__ushort_as_half((uint16_t) b.dh)) * (0.5f + (float) sc) * 0.25f;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t idx = ((x >> (8 * l)) & 0xFF) | (((qh >> (2 * (2 * hw + l))) & 3) << 8);
            const uint2 g = t.grid[idx];
            const uint2 m = t.sgn[(x >> (16 + 8 * l)) & 0xFF];
            moe_wmma_cvt4(moe_wmma_sign(g.x, m.x), db, -128.0f * db, aw + 4 * l);
            moe_wmma_cvt4(moe_wmma_sign(g.y, m.y), db, -128.0f * db, aw + 4 * l + 2);
        }
    }
    static __device__ void repack(const uint8_t * b, uint8_t * we, const int R, const int U, const int row, const int u) {
        const size_t gk = (size_t) (row / 32) * U + u;
        const int r32 = row % 32;
        const uint8_t * qs = b + 2, * signs = b + 2 + 32, * qh = b + 2 + 64, * scales = b + 2 + 72;
        for (int hw = 0; hw < 2; ++hw) {
            for (int ib = 0; ib < 8; ++ib) {
                uint8_t * o = we + ((gk * 2 + hw) * 32 + r32) * 32 + 4 * ib;
                o[0] = qs[4 * ib + 2 * hw];
                o[1] = qs[4 * ib + 2 * hw + 1];
                o[2] = signs[4 * ib + 2 * hw];
                o[3] = signs[4 * ib + 2 * hw + 1];
            }
        }
        moe_wmma_copy(we + (size_t) R * U * 64 + (gk * 32 + r32) * 16,     qh,     8);
        moe_wmma_copy(we + (size_t) R * U * 64 + (gk * 32 + r32) * 16 + 8, scales, 8);
        moe_wmma_copy(we + (size_t) R * U * 80 + (gk * 32 + r32) * 2, b, 2);
    }
};

// Q5_0: qs [g][u][32][16 B], qh [g][u][32][4 B], d [g][u][32][2 B]
template <> struct moe_wmma_type<GGML_TYPE_Q5_0> {
    static constexpr int QK = QK5_0, PF = 2;
    typedef moe_wmma_no_tables tables;
    struct blk { uint4 qs; uint32_t qh; uint32_t dh; };

    static __device__ __forceinline__ void load(const uint8_t * we, const int R, const int U, const int row, const int u, const int, blk & o) {
        const size_t gi = ((size_t) (row / 32) * U + u) * 32 + row % 32;
        o.qs = *(const uint4 *) (we + gi * 16);
        o.qh = *(const uint32_t *) (we + (size_t) R * U * 16 + gi * 4);
        o.dh = *(const uint16_t *) (we + (size_t) R * U * 20 + gi * 2);
    }
    static __device__ __forceinline__ void deq16(const blk & b, const int, const int hw, const tables &, uint32_t * aw) {
        const uint32_t * qs = (const uint32_t *) &b.qs;
        const float d = __half2float(__ushort_as_half((uint16_t) b.dh));
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t x = (qs[w] >> (4 * hw)) & 0x0F0F0F0Fu;
            x |= ((((b.qh >> (4 * w + 16 * hw)) & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
            moe_wmma_cvt4(x, d, -16.0f * d, aw + 2 * w);
        }
    }
    static __device__ void repack(const uint8_t * b, uint8_t * we, const int R, const int U, const int row, const int u) {
        const size_t gi = ((size_t) (row / 32) * U + u) * 32 + row % 32;
        moe_wmma_copy(we + gi * 16, b + 6, 16);
        moe_wmma_copy(we + (size_t) R * U * 16 + gi * 4, b + 2, 4);
        moe_wmma_copy(we + (size_t) R * U * 20 + gi * 2, b, 2);
    }
};

// IQ4_NL: qs [g][u][32][16 B], d [g][u][32][2 B]
template <> struct moe_wmma_type<GGML_TYPE_IQ4_NL> {
    static constexpr int QK = QK4_NL, PF = 2;
    typedef moe_wmma_no_tables tables;
    struct blk { uint4 qs; uint32_t dh; };

    static __device__ __forceinline__ void load(const uint8_t * we, const int R, const int U, const int row, const int u, const int, blk & o) {
        const size_t gi = ((size_t) (row / 32) * U + u) * 32 + row % 32;
        o.qs = *(const uint4 *) (we + gi * 16);
        o.dh = *(const uint16_t *) (we + (size_t) R * U * 16 + gi * 2);
    }
    static __device__ __forceinline__ void deq16(const blk & b, const int, const int hw, const tables &, uint32_t * aw) {
        const uint32_t * qs = (const uint32_t *) &b.qs;
        const float d = __half2float(__ushort_as_half((uint16_t) b.dh));
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            moe_wmma_cvt4(moe_wmma_lut_iq4nl(qs[w] >> (4 * hw)), d, -128.0f * d, aw + 2 * w);
        }
    }
    static __device__ void repack(const uint8_t * b, uint8_t * we, const int R, const int U, const int row, const int u) {
        const size_t gi = ((size_t) (row / 32) * U + u) * 32 + row % 32;
        moe_wmma_copy(we + gi * 16, b + 2, 16);
        moe_wmma_copy(we + (size_t) R * U * 16 + gi * 2, b, 2);
    }
};

// Q2_0: qs [g][u][32][16 B] (word 2 sub + h holds values 32 sub + 16 h + v, v at bits 2 (v / 4) of byte v % 4),
// d [g][u][32][2 B]
template <> struct moe_wmma_type<GGML_TYPE_Q2_0> {
    static constexpr int QK = QK2_0, PF = 2;
    typedef moe_wmma_no_tables tables;
    struct blk { uint4 qs; uint32_t dh; };

    static __device__ __forceinline__ void load(const uint8_t * we, const int R, const int U, const int row, const int u, const int, blk & o) {
        const size_t gi = ((size_t) (row / 32) * U + u) * 32 + row % 32;
        o.qs = *(const uint4 *) (we + gi * 16);
        o.dh = *(const uint16_t *) (we + (size_t) R * U * 16 + gi * 2);
    }
    static __device__ __forceinline__ void deq16(const blk & b, const int sub, const int hw, const tables &, uint32_t * aw) {
        const uint32_t * qs = (const uint32_t *) &b.qs;
        const uint32_t x = hw ? qs[2 * sub + 1] : qs[2 * sub];
        const float d = __half2float(__ushort_as_half((uint16_t) b.dh));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            moe_wmma_cvt4((x >> (2 * i)) & 0x03030303u, d, -d, aw + 2 * i);
        }
    }
    static __device__ void repack(const uint8_t * b, uint8_t * we, const int R, const int U, const int row, const int u) {
        const size_t gi = ((size_t) (row / 32) * U + u) * 32 + row % 32;
        uint8_t o[16] = {};
        for (int j = 0; j < 64; ++j) {
            const int q = (b[2 + j / 4] >> (2 * (j % 4))) & 3;
            const int v = j % 16;
            o[4 * (j / 16) + v % 4] |= q << (2 * (v / 4));
        }
        moe_wmma_copy(we + gi * 16, o, 16);
        moe_wmma_copy(we + (size_t) R * U * 16 + gi * 2, b, 2);
    }
};

template <ggml_type type>
static constexpr size_t moe_wmma_tables_size() {
    return (sizeof(typename moe_wmma_type<type>::tables) + 15) & ~size_t(15);
}

// one thread per row and block of n experts: GGUF blocks from src, repacked into dst
template <ggml_type type>
static __global__ void moe_wmma_repack_kernel(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int n, const int R, const int U, const size_t blk_size, const size_t estride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n * R * U) {
        return;
    }
    const int u   = i % U;
    const int row = (i / U) % R;
    const int e   = i / ((int64_t) U * R);
    const size_t eo = e * estride;
    moe_wmma_type<type>::repack(src + eo + ((size_t) row * U + u) * blk_size, dst + eo, R, U, row, u);
}

struct moe_wmma_args {
    const uint8_t * w0;                       // the matrix, the gate matrix of the GLU kernel
    const uint8_t * w1;                       // the up matrix of the GLU kernel
    size_t          estride;                  // bytes per expert
    int             R, K, U, KC;              // rows, columns, blocks per row of an expert, K per activation chunk
    const uint16_t * y;                       // BF16 activations, K per column
    const int32_t  * ids_src1;                // compact column -> activation column
    const int32_t  * ids_dst;                 // compact column -> dst column
    const ggml_cuda_mm_id_tile_spec * tiles;
    float *         dst;                      // R floats per column
    uint16_t *      dst16;                    // if not null: dst as BF16 (as moe_wmma_to_bf16 rounds), R per column
};

template <ggml_type type, int TILE, bool GLU>
static __global__ void __launch_bounds__(32 * moe_wmma_nw(TILE))
__attribute__((amdgpu_waves_per_eu(GLU ? 2 * moe_wmma_nw(TILE) / 4 : 1)))
moe_wmma_kernel(const moe_wmma_args a) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    typedef moe_wmma_type<type> T;
    typedef typename T::blk blk;
    constexpr int NW = moe_wmma_nw(TILE);
    constexpr int ROWS_WG = GLU ? 16 * NW / 2 : 16 * NW;
    constexpr int NVMAX = (TILE * moe_wmma_kcmax(TILE) / 8 + 32 * NW - 1) / (32 * NW);
    constexpr int SUBS = T::QK / 32, PF = T::PF;

    const ggml_cuda_mm_id_tile_spec ts = a.tiles[blockIdx.y];
    const int count = ts.col_high - ts.col_low;
    if (count <= 0) {
        return;
    }

    extern __shared__ uint4 moe_wmma_smem[];
    typename T::tables & tab = *(typename T::tables *) moe_wmma_smem;
    uint16_t * ys = (uint16_t *) ((char *) moe_wmma_smem + moe_wmma_tables_size<type>());
    const int ystride = a.KC + 8;

    const int tid = threadIdx.y * 32 + threadIdx.x;
    tab.init(tid, 32 * NW);

    const int lane = threadIdx.x, hw = lane / 16, r16 = lane % 16;
    const bool is_up = GLU && threadIdx.y >= NW / 2;
    const int wrow = GLU ? threadIdx.y % (NW / 2) : threadIdx.y;
    const int row0 = blockIdx.x * ROWS_WG + wrow * 16;
    const bool active = row0 < a.R;
    const uint8_t * we = (is_up ? a.w1 : a.w0) + (size_t) ts.expert * a.estride;
    const int row = row0 + r16;

    moe_wmma_float8 acc[TILE / 16] = {};

    // the activation chunk after the one that is computed, in registers
    const int nv = TILE * (a.KC / 8);
    uint4 yv[NVMAX];
#define MOE_WMMA_LOAD_Y(k0)                                                                                     \
    _Pragma("unroll") for (int j = 0; j < NVMAX; ++j) {                                                          \
        const int i = tid + j * 32 * NW;                                                                         \
        const int t = i / (a.KC / 8), c = i % (a.KC / 8);                                                        \
        yv[j] = make_uint4(0, 0, 0, 0);                                                                          \
        if (i < nv && t < count) {                                                                               \
            yv[j] = ((const uint4 *) (a.y + (int64_t) a.ids_src1[ts.col_low + t] * a.K + (k0)))[c];              \
        }                                                                                                        \
    }

    blk pf[PF];
#pragma unroll
    for (int j = 0; j < PF; ++j) {
        if (active && j < a.U) {
            T::load(we, a.R, a.U, row, j, hw, pf[j]);
        }
    }
    MOE_WMMA_LOAD_Y(0);

    const int UC = a.KC / T::QK;
    for (int k0 = 0; k0 < a.K; k0 += a.KC) {
        __syncthreads(); // the previous chunk is no longer read (and the tables are written)
#pragma unroll
        for (int j = 0; j < NVMAX; ++j) {
            const int i = tid + j * 32 * NW;
            if (i < nv) {
                *(uint4 *) (ys + (i / (a.KC / 8)) * ystride + (i % (a.KC / 8)) * 8) = yv[j];
            }
        }
        __syncthreads();
        if (k0 + a.KC < a.K) {
            MOE_WMMA_LOAD_Y(k0 + a.KC);
        }
        if (!active) {
            continue;
        }
        for (int uc = 0; uc < UC; ++uc) {
            const int u = k0 / T::QK + uc;
            const blk cur = pf[0];
#pragma unroll
            for (int j = 0; j < PF - 1; ++j) {
                pf[j] = pf[j + 1];
            }
            if (u + PF < a.U) {
                T::load(we, a.R, a.U, row, u + PF, hw, pf[PF - 1]);
            }
#pragma unroll
            for (int sub = 0; sub < SUBS; ++sub) {
                uint32_t own[8], fr[2][8];
                T::deq16(cur, sub, hw, tab, own);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t o = __builtin_amdgcn_permlanex16(own[j], own[j], 0x76543210u, 0xFEDCBA98u, false, false);
                    fr[0][j] = hw == 0 ? own[j] : o;
                    fr[1][j] = hw == 0 ? o : own[j];
                }
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    moe_wmma_short16 av;
                    __builtin_memcpy(&av, fr[hh], sizeof(av));
                    const int kk = uc * T::QK + sub * 32 + hh * 16;
#pragma unroll
                    for (int c = 0; c < TILE / 16; ++c) {
                        // a third of the tiles of a prompt have at most 16 columns
                        if (16 * c < count) {
                            const moe_wmma_short16 bv = *(const moe_wmma_short16 *) (ys + (16 * c + r16) * ystride + kk);
                            acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av, bv, acc[c]);
                        }
                    }
                }
            }
        }
    }

    // D: lane holds column lane % 16 and rows 2*i + lane / 16; rows 2*i and 2*i + 1 go out in one store,
    // lanes 0..15 store i < 4 and lanes 16..31 i >= 4
    const float * xs = (const float *) ys;
    if constexpr (GLU) {
        __syncthreads();
        if (is_up) {
#pragma unroll
            for (int c = 0; c < TILE / 16; ++c) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ((float *) ys)[((wrow * (TILE / 16) + c) * 8 + i) * 32 + lane] = acc[c][i];
                }
            }
        }
        __syncthreads();
        if (is_up) {
            return;
        }
    }
    if (!active) {
        return;
    }
#pragma unroll
    for (int c = 0; c < TILE / 16; ++c) {
        const int t = 16 * c + r16;
        const int64_t o = t < count ? (int64_t) a.ids_dst[ts.col_low + t] * a.R + row0 : -1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = acc[c][i];
            if constexpr (GLU) {
                v = v / (1.0f + __expf(-v)) * xs[((wrow * (TILE / 16) + c) * 8 + i) * 32 + lane];
            }
            const float vo = __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xFEDCBA98u, false, false));
            if ((hw == 0) == (i < 4) && o >= 0) {
                const float2 pair = hw == 0 ? make_float2(v, vo) : make_float2(vo, v);
                if (a.dst16 != nullptr) {
                    const uint32_t ul = __float_as_uint(pair.x), uh = __float_as_uint(pair.y);
                    *(uint32_t *) (a.dst16 + o + 2 * i) = ((ul + 0x7FFFu + ((ul >> 16) & 1u)) >> 16) |
                        (((uh + 0x7FFFu + ((uh >> 16) & 1u)) >> 16) << 16);
                } else {
                    *(float2 *) (a.dst + o + 2 * i) = pair;
                }
            }
        }
    }
#undef MOE_WMMA_LOAD_Y
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

// one token: lane l of warp w computes row 32*(4*blockIdx.x + w) + l of the expert in slot blockIdx.y, q8_1 activations
template <ggml_type type>
static __global__ void __launch_bounds__(4 * 32) moe_rp_mmvq_kernel(
        const uint8_t * __restrict__ w, const size_t estride, const int R, const int K, const int32_t * __restrict__ ids,
        const block_q8_1 * __restrict__ y, const int y_stride, const int ne11, float * __restrict__ dst) {
    const int slot   = blockIdx.y;
    const int expert = ids[slot];
    const int row    = (4 * blockIdx.x + threadIdx.y) * 32 + threadIdx.x;
    if (expert < 0 || row >= R) {
        return;
    }
    dst[(int64_t) slot * R + row] = vec_dot_rp_row<type>(w + (size_t) expert * estride, y + (int64_t) (slot % ne11) * y_stride, row, R, K);
}

// the same for the gate (wg) and up (wu) products of a row with dst = silu(gate) * up
template <ggml_type type>
static __global__ void __launch_bounds__(4 * 32) moe_rp_mmvq_glu_kernel(
        const uint8_t * __restrict__ wg, const uint8_t * __restrict__ wu, const size_t estride, const int R, const int K,
        const int32_t * __restrict__ ids, const block_q8_1 * __restrict__ y, const int y_stride, const int ne11,
        float * __restrict__ dst) {
    const int slot   = blockIdx.y;
    const int expert = ids[slot];
    const int row    = (4 * blockIdx.x + threadIdx.y) * 32 + threadIdx.x;
    if (expert < 0 || row >= R) {
        return;
    }
    const block_q8_1 * ys = y + (int64_t) (slot % ne11) * y_stride;
    const float g = vec_dot_rp_row<type>(wg + (size_t) expert * estride, ys, row, R, K);
    const float u = vec_dot_rp_row<type>(wu + (size_t) expert * estride, ys, row, R, K);
    dst[(int64_t) slot * R + row] = g / (1.0f + expf(-g)) * u;
}

static __global__ void moe_wmma_to_bf16(const float * __restrict__ x, uint16_t * __restrict__ y, const int K,
        const int64_t ncols, const int64_t sx) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncols * K) {
        return;
    }
    const int64_t col = i / K;
    const uint32_t u = __float_as_uint(x[col * sx + i % K]);
    y[i] = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

// ---------------------------------------------------------------------------------------------------------------

static char moe_wmma_repacked_tag;

static int moe_wmma_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_MOE_WMMA");
        return env ? atoi(env) : 0;
    }();
    return mode;
}

static int moe_wmma_qk(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_S:  return QK_K;
        case GGML_TYPE_Q5_0:   return QK5_0;
        case GGML_TYPE_IQ4_NL: return QK4_NL;
        case GGML_TYPE_Q2_0:   return QK2_0;
        default:               return 0;
    }
}

bool ggml_cuda_moe_wmma_is_repacked(const ggml_tensor * w) {
    return w != nullptr && w->extra == &moe_wmma_repacked_tag;
}

static bool moe_wmma_eligible(const ggml_tensor * w) {
    const int mode = moe_wmma_mode();
    if (mode == 0 || w->extra != nullptr || w->view_src != nullptr || w->buffer == nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }
    const int qk = moe_wmma_qk(w->type);
    if (qk == 0 || !ggml_is_contiguous(w) || w->ne[3] != 1 || w->ne[1] % 32 != 0 || w->ne[0] % qk != 0) {
        return false;
    }
    return mode >= 2 || ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

template <ggml_type type>
static void moe_wmma_repack(ggml_backend_cuda_context & ctx, ggml_tensor * w) {
    cudaStream_t stream = ctx.stream();
    const int R = w->ne[1], U = w->ne[0] / moe_wmma_qk(type);
    const size_t estride = w->nb[2];
    const int64_t n_exp = w->ne[2];
    const int64_t batch = std::max<int64_t>(1, std::min<int64_t>(n_exp, (64 << 20) / estride));

    ggml_cuda_pool_alloc<uint8_t> tmp(ctx.pool(), batch * estride);
    for (int64_t e0 = 0; e0 < n_exp; e0 += batch) {
        const int64_t n = std::min(batch, n_exp - e0);
        uint8_t * data = (uint8_t *) w->data + e0 * estride;
        CUDA_CHECK(cudaMemcpyAsync(tmp.get(), data, n * estride, cudaMemcpyDeviceToDevice, stream));
        const int64_t nthreads = n * R * U;
        moe_wmma_repack_kernel<type><<<(nthreads + 255) / 256, 256, 0, stream>>>(tmp.get(), data, n, R, U,
            ggml_type_size(type), estride);
        CUDA_CHECK(cudaGetLastError());
    }
    w->extra = &moe_wmma_repacked_tag;

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: repacking MoE experts for BF16 WMMA, first %s (%s)\n", __func__, w->name, ggml_type_name(type));
    }
}

void ggml_cuda_moe_wmma_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (moe_wmma_mode() == 0) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT_ID || !moe_wmma_eligible(node->src[0])) {
            continue;
        }
        ggml_tensor * w = node->src[0];
        switch (w->type) {
            case GGML_TYPE_IQ3_XXS: moe_wmma_repack<GGML_TYPE_IQ3_XXS>(ctx, w); break;
            case GGML_TYPE_IQ4_XS:  moe_wmma_repack<GGML_TYPE_IQ4_XS> (ctx, w); break;
            case GGML_TYPE_IQ2_S:   moe_wmma_repack<GGML_TYPE_IQ2_S>  (ctx, w); break;
            case GGML_TYPE_Q5_0:    moe_wmma_repack<GGML_TYPE_Q5_0>   (ctx, w); break;
            case GGML_TYPE_IQ4_NL:  moe_wmma_repack<GGML_TYPE_IQ4_NL> (ctx, w); break;
            case GGML_TYPE_Q2_0:    moe_wmma_repack<GGML_TYPE_Q2_0>   (ctx, w); break;
            default: GGML_ABORT("fatal error");
        }
    }
}

template <ggml_type type, int TILE, bool GLU>
static void moe_wmma_launch(const moe_wmma_args & a, const int ntiles, cudaStream_t stream) {
    constexpr int NW = moe_wmma_nw(TILE);
    constexpr int ROWS_WG = GLU ? 16 * NW / 2 : 16 * NW;
    const size_t nbytes_shared = moe_wmma_tables_size<type>() + (size_t) TILE * (a.KC + 8) * sizeof(uint16_t);
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    GGML_ASSERT(nbytes_shared <= smpbo);
    CUDA_SET_SHARED_MEMORY_LIMIT((moe_wmma_kernel<type, TILE, GLU>), smpbo);
    const dim3 grid((a.R + ROWS_WG - 1) / ROWS_WG, ntiles, 1);
    const dim3 block(32, NW, 1);
    moe_wmma_kernel<type, TILE, GLU><<<grid, block, nbytes_shared, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int TILE, bool GLU>
static void moe_wmma_switch_type(const ggml_type type, const moe_wmma_args & a, const int ntiles, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_IQ3_XXS: moe_wmma_launch<GGML_TYPE_IQ3_XXS, TILE, GLU>(a, ntiles, stream); break;
        case GGML_TYPE_IQ4_XS:  moe_wmma_launch<GGML_TYPE_IQ4_XS,  TILE, GLU>(a, ntiles, stream); break;
        case GGML_TYPE_IQ2_S:   moe_wmma_launch<GGML_TYPE_IQ2_S,   TILE, GLU>(a, ntiles, stream); break;
        case GGML_TYPE_Q5_0:    moe_wmma_launch<GGML_TYPE_Q5_0,    TILE, GLU>(a, ntiles, stream); break;
        case GGML_TYPE_IQ4_NL:  moe_wmma_launch<GGML_TYPE_IQ4_NL,  TILE, GLU>(a, ntiles, stream); break;
        case GGML_TYPE_Q2_0:    moe_wmma_launch<GGML_TYPE_Q2_0,    TILE, GLU>(a, ntiles, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// columns per tile: the experts of a prompt get dozens of tokens each, fewer tiles dequantize the weights fewer times
static int moe_wmma_tile(const int64_t n_tokens) {
    static const int big = [] {
        const char * env = getenv("GGML_CUDA_MOE_WMMA_TILE");
        return env ? atoi(env) : 96;
    }();
    return n_tokens >= 256 ? big : n_tokens > 8 ? 48 : 16;
}

// the largest K per activation chunk that divides K, holds whole blocks and fits in LDS with the tables
static int moe_wmma_kc(const ggml_type type, const int K, const int tile, const bool glu) {
    size_t tables = 16;
    if (type == GGML_TYPE_IQ3_XXS) {
        tables = moe_wmma_tables_size<GGML_TYPE_IQ3_XXS>();
    } else if (type == GGML_TYPE_IQ2_S) {
        tables = moe_wmma_tables_size<GGML_TYPE_IQ2_S>();
    }
    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    const int qk = moe_wmma_qk(type);
    // the GLU kernel hands the up results to the gate waves in the activation buffer
    const size_t glu_bytes = glu ? (size_t) (moe_wmma_nw(tile) / 2) * (tile / 16) * 8 * 32 * sizeof(float) : 0;
    for (int kc = std::min(K, moe_wmma_kcmax(tile)) / qk * qk; kc >= qk; kc -= qk) {
        const size_t ybytes = (size_t) tile * (kc + 8) * sizeof(uint16_t);
        if (K % kc == 0 && kc % 8 == 0 && tables + ybytes <= smpbo && ybytes >= glu_bytes) {
            return kc;
        }
    }
    return 0;
}

// dst16: the result as BF16 into the memory of dst; y16: src1 is the BF16 result of an earlier run, not F32
static void moe_wmma_run(ggml_backend_cuda_context & ctx, const ggml_tensor * w0, const ggml_tensor * w1,
        const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const bool glu, const bool dst16 = false,
        const bool y16 = false) {
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(src1->nb[0] == sizeof(float) && src1->nb[2] == src1->ne[1] * src1->nb[1] && src1->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));

    const int R = w0->ne[1], K = w0->ne[0];
    const int64_t n_tokens = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_slots = n_tokens * n_expert_used;
    GGML_ASSERT(src1->ne[0] == K && dst->ne[0] == R && dst->ne[1] == n_expert_used && dst->ne[2] == n_tokens);

    if (n_tokens == 1) {
        // one token: MMVQ with one lane per row on the q8_1 activations
        const int64_t ne10_padded = GGML_PAD(K, MATRIX_ROW_PADDING);
        ggml_cuda_pool_alloc<char> y_q8_1(ctx.pool(), src1->ne[1] * ne10_padded / QK8_1 * sizeof(block_q8_1));
        quantize_row_q8_1_cuda((const float *) src1->data, y_q8_1.get(), K, src1->nb[1] / sizeof(float),
            src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float), ne10_padded, src1->ne[1], 1, 1, stream);
        CUDA_CHECK(cudaGetLastError());
        const dim3 grid((R / 32 + 3) / 4, n_expert_used, 1);
        const dim3 block(32, 4, 1);
#define MOE_RP_MMVQ_CASE(T) \
        case T: \
            if (glu) { \
                moe_rp_mmvq_glu_kernel<T><<<grid, block, 0, stream>>>((const uint8_t *) w0->data, (const uint8_t *) w1->data, \
                    w0->nb[2], R, K, (const int32_t *) ids->data, (const block_q8_1 *) y_q8_1.get(), ne10_padded / QK8_1, \
                    src1->ne[1], (float *) dst->data); \
            } else { \
                moe_rp_mmvq_kernel<T><<<grid, block, 0, stream>>>((const uint8_t *) w0->data, w0->nb[2], R, K, \
                    (const int32_t *) ids->data, (const block_q8_1 *) y_q8_1.get(), ne10_padded / QK8_1, src1->ne[1], \
                    (float *) dst->data); \
            } \
            break;
        switch (w0->type) {
            MOE_RP_MMVQ_CASE(GGML_TYPE_IQ3_XXS)
            MOE_RP_MMVQ_CASE(GGML_TYPE_IQ4_XS)
            MOE_RP_MMVQ_CASE(GGML_TYPE_IQ2_S)
            MOE_RP_MMVQ_CASE(GGML_TYPE_Q5_0)
            MOE_RP_MMVQ_CASE(GGML_TYPE_IQ4_NL)
            MOE_RP_MMVQ_CASE(GGML_TYPE_Q2_0)
            default: GGML_ABORT("fatal error");
        }
#undef MOE_RP_MMVQ_CASE
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int tile = moe_wmma_tile(n_tokens);
    const int kc = moe_wmma_kc(w0->type, K, tile, glu);
    GGML_ASSERT(kc > 0);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_slots);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_slots + tile);
    const int ntiles = (n_slots + tile - 1) / tile + w0->ne[2];
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), ntiles);
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tiles.get(),
        w0->ne[2], n_tokens, n_expert_used, src1->ne[1], tile, ids->nb[1] / ggml_element_size(ids),
        src1->nb[2] / src1->nb[1], /*write_inverse =*/ false, stream);
    CUDA_CHECK(cudaGetLastError());
    if (getenv("GGML_CUDA_MOE_WMMA_STATS") && n_tokens > 8) {
        std::vector<ggml_cuda_mm_id_tile_spec> h(ntiles);
        CUDA_CHECK(cudaMemcpyAsync(h.data(), tiles.get(), ntiles * sizeof(h[0]), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int hist[7] = {}, nonempty = 0;
        for (const auto & t : h) {
            const int c = t.col_high - t.col_low;
            if (c > 0) {
                nonempty++;
                hist[std::min(6, (c - 1) / 8)]++;
            }
        }
        fprintf(stderr, "%s: %s %lld slots, %d tiles, columns 1-8 %d, 9-16 %d, 17-24 %d, 25-32 %d, 33-40 %d, 41-48 %d\n", __func__,
            w0->name, (long long) n_slots, nonempty, hist[0], hist[1], hist[2], hist[3], hist[4], hist[5] + hist[6]);
    }

    const int64_t ncols = src1->ne[1] * n_tokens;
    ggml_cuda_pool_alloc<uint16_t> y(ctx.pool());
    // the hyper-connection pre-mix wrote these activations as BF16 already (same rounding as moe_wmma_to_bf16)
    const ggml_tensor * hc = ctx.hc_bf16_src;
    const bool y_hc = !y16 && hc != nullptr && src1->data == hc->data && ggml_nelements(src1) == ggml_nelements(hc) &&
        src1->nb[1] == K * sizeof(float) && hc->nb[1] == K * sizeof(float);
    if (!y16 && !y_hc) {
        y.alloc(ncols * K);
        moe_wmma_to_bf16<<<(ncols * K + 255) / 256, 256, 0, stream>>>((const float *) src1->data, y.get(), K, ncols,
            src1->nb[1] / sizeof(float));
        CUDA_CHECK(cudaGetLastError());
    } else if (y16) {
        GGML_ASSERT(ggml_is_contiguous(src1));
    }

    moe_wmma_args a;
    a.w0       = (const uint8_t *) w0->data;
    a.w1       = w1 ? (const uint8_t *) w1->data : nullptr;
    a.estride  = w0->nb[2];
    a.R        = R;
    a.K        = K;
    a.U        = K / moe_wmma_qk(w0->type);
    a.KC       = kc;
    a.y        = y16 ? (const uint16_t *) src1->data : y_hc ? ctx.hc_bf16_buf : y.get();
    a.ids_src1 = ids_src1.get();
    a.ids_dst  = ids_dst.get();
    a.tiles    = tiles.get();
    a.dst      = (float *) dst->data;
    a.dst16    = dst16 ? (uint16_t *) dst->data : nullptr;

    switch (tile) {
        case 96: glu ? moe_wmma_switch_type<96, true>(w0->type, a, ntiles, stream) : moe_wmma_switch_type<96, false>(w0->type, a, ntiles, stream); break;
        case 48: glu ? moe_wmma_switch_type<48, true>(w0->type, a, ntiles, stream) : moe_wmma_switch_type<48, false>(w0->type, a, ntiles, stream); break;
        case 16: glu ? moe_wmma_switch_type<16, true>(w0->type, a, ntiles, stream) : moe_wmma_switch_type<16, false>(w0->type, a, ntiles, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

void ggml_cuda_moe_wmma_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool y16 = ctx.moe_bf16_src != nullptr && ctx.moe_bf16_src == dst->src[1] && dst->src[1]->ne[2] > 1;
    ctx.moe_bf16_src = nullptr;
    const bool dst16 = ctx.moe_down_bf16 == dst && dst->src[1]->ne[2] > 1;
    moe_wmma_run(ctx, dst->src[0], nullptr, dst->src[1], dst->src[2], dst, /*glu =*/ false, dst16, y16);
}

bool ggml_cuda_moe_wmma_can_fuse_glu(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu) {
    const ggml_tensor * wg = gate->src[0];
    const ggml_tensor * wu = up->src[0];
    if (!ggml_cuda_moe_wmma_is_repacked(wg) || !ggml_cuda_moe_wmma_is_repacked(wu) || wg->type != wu->type ||
            !ggml_are_same_shape(wg, wu) || wg->nb[2] != wu->nb[2]) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !ggml_are_same_shape(glu, gate)) {
        return false;
    }
    return moe_wmma_kc(wg->type, wg->ne[0], moe_wmma_tile(up->src[1]->ne[2]), true) > 0;
}

void ggml_cuda_moe_wmma_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu,
        const bool bf16) {
    moe_wmma_run(ctx, gate->src[0], up->src[0], up->src[1], up->src[2], glu, /*glu =*/ true, bf16);
    ctx.moe_bf16_src = bf16 ? glu : nullptr;
}

#else

bool ggml_cuda_moe_wmma_is_repacked(const ggml_tensor *) {
    return false;
}

void ggml_cuda_moe_wmma_prepare(ggml_backend_cuda_context &, const ggml_cgraph *) {
}

void ggml_cuda_moe_wmma_mul_mat_id(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("fatal error");
}

bool ggml_cuda_moe_wmma_can_fuse_glu(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) {
    return false;
}

void ggml_cuda_moe_wmma_glu(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) {
    GGML_ABORT("fatal error");
}

#endif // defined(GGML_USE_HIP)
