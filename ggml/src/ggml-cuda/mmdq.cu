#include "mmdq.cuh"
#include "convert.cuh"
#include "mmid.cuh"
#include "mmq-few.cuh"
#include "mmvq.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdlib>
#include <type_traits>

// The structure follows the gfx11 W4A16 Triton GEMM in vLLM (Apache-2.0, rdna_hybrid_w4a16.py):
// fp16 activations, 4-bit -> fp16 via the 0x6400 exponent trick, fp16 WMMA with fp32 accumulators.

#define MMDQ_BK  64 // K per main loop step; one Q4_K/Q6_K block holds 4 steps
#define MMDQ_TAIL_COST 5 // time for the weights of a tile with 128 tokens, in units of the time for 16 tokens. Measured with Q4_K
#define MMDQ_MAX_WORKERS 256
#define MMDQ_PAD  8 // halfs of LDS row padding, keeps the 16-row fragment reads free of bank conflicts

#if (defined(GGML_USE_HIP) && defined(RDNA3_5))
typedef _Float16 mmdq_half16_t __attribute__((ext_vector_type(16)));
typedef float    mmdq_float8_t __attribute__((ext_vector_type(8)));
typedef uint32_t mmdq_u32x4_t  __attribute__((ext_vector_type(4)));
#endif // (defined(GGML_USE_HIP) && defined(RDNA3_5))

// GGML_CUDA_MMDQ_PERM_UNPACK=0 at compile time selects the shift/mask unpack
#ifndef GGML_CUDA_MMDQ_PERM_UNPACK
#define GGML_CUDA_MMDQ_PERM_UNPACK 1
#endif

// bytes 0,1 (lo) or 2,3 (hi) of v, each < 64, as fp16 pair (1024 + b)
#if (defined(GGML_USE_HIP) && defined(RDNA3_5)) && GGML_CUDA_MMDQ_PERM_UNPACK
// one v_perm_b32 per pair: selector bytes 0-3 take a byte of v, 4 takes the 0x64 exponent byte
static __device__ __forceinline__ half2 mmdq_bytes_lo(const uint32_t v) {
    const uint32_t e = 0x64646464u;
    uint32_t u;
    __asm__("v_perm_b32 %0, %1, %2, 0x04010400" : "=v"(u) : "v"(e), "v"(v));
    return *(const half2 *) &u;
}

static __device__ __forceinline__ half2 mmdq_bytes_hi(const uint32_t v) {
    const uint32_t e = 0x64646464u;
    uint32_t u;
    __asm__("v_perm_b32 %0, %1, %2, 0x04030402" : "=v"(u) : "v"(e), "v"(v));
    return *(const half2 *) &u;
}
#else
static __device__ __forceinline__ half2 mmdq_bytes_lo(const uint32_t v) {
    const uint32_t u = (v & 0xFFu) | ((v << 8) & 0xFF0000u) | 0x64006400u;
    return *(const half2 *) &u;
}

static __device__ __forceinline__ half2 mmdq_bytes_hi(const uint32_t v) {
    const uint32_t u = ((v >> 16) & 0xFFu) | ((v >> 8) & 0xFF0000u) | 0x64006400u;
    return *(const half2 *) &u;
}
#endif

static __device__ __forceinline__ uint32_t mmdq_h2_as_u32(const half2 h) {
    return *(const uint32_t *) &h;
}

// raw weight data for one MMDQ_BK step of one row, as loaded from global memory
template <ggml_type type> struct mmdq_raw;

template <> struct mmdq_raw<GGML_TYPE_Q4_K> {
    static constexpr int threads_per_row = 2;
    uint4 hdr; // d, dmin, scales[12]
    uint4 qs;  // 16 bytes of qs: lo nibbles of sub-block 2j, hi nibbles of sub-block 2j+1
};

template <> struct mmdq_raw<GGML_TYPE_Q5_K> {
    static constexpr int threads_per_row = 2;
    uint4 hdr; // d, dmin, scales[12]
    uint4 qs;  // as for Q4_K
    uint4 qh;  // qh bytes of the same 16 positions, bit 2j/2j+1 is bit 4 of the low/high nibble
};

template <> struct mmdq_raw<GGML_TYPE_Q6_K> {
    static constexpr int threads_per_row = 2;
    int ql[8];
    int qh[8];
    int sc; // 2 int8 scales
    half d;
};

template <> struct mmdq_raw<GGML_TYPE_Q5_1> {
    static constexpr int threads_per_row = 2;
    half2    dm;
    uint32_t qh;
    uint4    qs; // one block of 32 values per thread
};

template <> struct mmdq_raw<GGML_TYPE_Q4_0> {
    static constexpr int threads_per_row = 2;
    half  d;
    uint4 qs; // one block of 32 values per thread
};

template <> struct mmdq_raw<GGML_TYPE_Q5_0> {
    static constexpr int threads_per_row = 2;
    half     d;
    uint32_t qh;
    uint4    qs; // one block of 32 values per thread
};

template <> struct mmdq_raw<GGML_TYPE_F32> {
    static constexpr int threads_per_row = 2;
#if (defined(GGML_USE_HIP) && defined(RDNA3_5))
    mmdq_u32x4_t w[8]; // 32 values per thread
#else
    uint4 w[8];
#endif
};

#if (defined(GGML_USE_HIP) && defined(RDNA3_5))
template <> struct mmdq_raw<GGML_TYPE_F16> {
    static constexpr int threads_per_row = 2;
    mmdq_u32x4_t w[4]; // 32 values per thread
};

template <> struct mmdq_raw<GGML_TYPE_BF16> : mmdq_raw<GGML_TYPE_F16> {};
#endif

template <> struct mmdq_raw<GGML_TYPE_IQ4_NL> {
    static constexpr int threads_per_row = 2;
    half  d;
    uint4 qs; // one block of 32 values per thread
};

template <> struct mmdq_raw<GGML_TYPE_IQ4_XS> {
    static constexpr int threads_per_row = 2;
    uint2 hdr; // d, scales_h, scales_l[4]
    uint4 qs;  // one sub-block of 32 values per thread
};

template <> struct mmdq_raw<GGML_TYPE_Q8_0> {
    static constexpr int threads_per_row = 2;
    int  qs[8]; // one block of 32 values per thread
    half d;
};

// h: which part of the row this thread handles, kq: K index of the step inside the block
static __device__ __forceinline__ void mmdq_load(mmdq_raw<GGML_TYPE_Q4_K> & raw, const char * row, const int ib, const int kq, const int h) {
    const block_q4_K * b = (const block_q4_K *) row + ib;
    raw.hdr = *(const uint4 *) b;
    raw.qs  = *(const uint4 *) (b->qs + 32*(kq/64) + 16*h);
}

static __device__ __forceinline__ void mmdq_load(mmdq_raw<GGML_TYPE_Q5_K> & raw, const char * row, const int ib, const int kq, const int h) {
    const block_q5_K * b = (const block_q5_K *) row + ib;
    raw.hdr = *(const uint4 *) b;
    raw.qs  = *(const uint4 *) (b->qs + 32*(kq/64) + 16*h);
    raw.qh  = *(const uint4 *) (b->qh + 16*h);
}

static __device__ __forceinline__ void mmdq_load(mmdq_raw<GGML_TYPE_Q6_K> & raw, const char * row, const int ib, const int kq, const int h) {
    const block_q6_K * b = (const block_q6_K *) row + ib;
    const int c  = kq/64;
    const int ip = c/2;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        raw.ql[i] = get_int_b2(b->ql + 64*ip + 32*h, i);
        raw.qh[i] = get_int_b2(b->qh + 32*ip, i);
    }
    const uint16_t * sc16 = (const uint16_t *) b->scales;
    raw.sc = sc16[2*c + h];
    raw.d  = b->d;
}

// ib/kq are in units of QK_K like for the K-quants, thread h takes the block kq/32 + h
static __device__ __forceinline__ void mmdq_load(mmdq_raw<GGML_TYPE_Q5_1> & raw, const char * row, const int ib, const int kq, const int h) {
    const block_q5_1 * b = (const block_q5_1 *) row + ib*(QK_K/QK5_1) + kq/QK5_1 + h;
    raw.dm = *(const half2 *) &b->dm;
    raw.qh = *(const uint32_t *) b->qh;
    const uint2 * qs = (const uint2 *) b->qs;
    const uint2 q0 = qs[0];
    const uint2 q1 = qs[1];
    raw.qs = make_uint4(q0.x, q0.y, q1.x, q1.y);
}

// Q4_0 blocks are 18 bytes, read with 2 byte loads
static __device__ __forceinline__ void mmdq_load(mmdq_raw<GGML_TYPE_Q4_0> & raw, const char * row, const int ib, const int kq, const int h) {
    const block_q4_0 * b = (const block_q4_0 *) row + ib*(QK_K/QK4_0) + kq/QK4_0 + h;
    raw.d  = b->d;
    raw.qs = make_uint4(get_int_b2(b->qs, 0), get_int_b2(b->qs, 1), get_int_b2(b->qs, 2), get_int_b2(b->qs, 3));
}

// IQ4_NL blocks are 18 bytes, read with 2 byte loads
static __device__ __forceinline__ void mmdq_load(mmdq_raw<GGML_TYPE_IQ4_NL> & raw, const char * row, const int ib, const int kq, const int h) {
    const block_iq4_nl * b = (const block_iq4_nl *) row + ib*(QK_K/QK4_NL) + kq/QK4_NL + h;
    raw.d  = b->d;
    raw.qs = make_uint4(get_int_b2(b->qs, 0), get_int_b2(b->qs, 1), get_int_b2(b->qs, 2), get_int_b2(b->qs, 3));
}

// IQ4_XS blocks are 136 bytes, read with 8 byte loads
static __device__ __forceinline__ void mmdq_load(mmdq_raw<GGML_TYPE_IQ4_XS> & raw, const char * row, const int ib, const int kq, const int h) {
    const block_iq4_xs * b = (const block_iq4_xs *) row + ib;
    raw.hdr = *(const uint2 *) b;
    const uint2 * qs = (const uint2 *) (b->qs + 16*(kq/32 + h));
    const uint2 q0 = qs[0];
    const uint2 q1 = qs[1];
    raw.qs = make_uint4(q0.x, q0.y, q1.x, q1.y);
}

// Q5_0 blocks are 22 bytes, read with 2 byte loads
static __device__ __forceinline__ void mmdq_load(mmdq_raw<GGML_TYPE_Q5_0> & raw, const char * row, const int ib, const int kq, const int h) {
    const block_q5_0 * b = (const block_q5_0 *) row + ib*(QK_K/QK5_0) + kq/QK5_0 + h;
    raw.d  = b->d;
    raw.qh = get_int_b2(b->qh, 0);
    raw.qs = make_uint4(get_int_b2(b->qs, 0), get_int_b2(b->qs, 1), get_int_b2(b->qs, 2), get_int_b2(b->qs, 3));
}

static __device__ __forceinline__ void mmdq_load(mmdq_raw<GGML_TYPE_F32> & raw, const char * row, const int ib, const int kq, const int h) {
#if (defined(GGML_USE_HIP) && defined(RDNA3_5))
    const mmdq_u32x4_t * w = (const mmdq_u32x4_t *) (row + sizeof(float)*(ib*QK_K + kq + 32*h));
#else
    const uint4 * w = (const uint4 *) (row + sizeof(float)*(ib*QK_K + kq + 32*h));
#endif
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        raw.w[i] = w[i];
    }
}

#if (defined(GGML_USE_HIP) && defined(RDNA3_5))
// 16-bit weights, stored as they are; the matmul runs in the format of the weights
static __device__ __forceinline__ void mmdq_load(mmdq_raw<GGML_TYPE_F16> & raw, const char * row, const int ib, const int kq, const int h) {
    const mmdq_u32x4_t * w = (const mmdq_u32x4_t *) (row + sizeof(half)*(ib*QK_K + kq + 32*h));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        raw.w[i] = w[i];
    }
}

static __device__ __forceinline__ void mmdq_store(const mmdq_raw<GGML_TYPE_F16> & raw, half * srow, const int kq, const int h) {
    GGML_UNUSED_VARS(kq);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        *(mmdq_u32x4_t *) (srow + 32*h + 8*i) = raw.w[i];
    }
}

// 8 values of a row of k 16-bit values starting at column c, 0 past the end of the row
static __device__ __forceinline__ mmdq_u32x4_t mmdq_load_tail(const char * row, const int c, const int k) {
    uint32_t v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = c + 2*i + 0 < k ? *(const uint16_t *) (row + sizeof(half)*(c + 2*i + 0)) : 0;
        const uint32_t hi = c + 2*i + 1 < k ? *(const uint16_t *) (row + sizeof(half)*(c + 2*i + 1)) : 0;
        v[i] = lo | (hi << 16);
    }
    return mmdq_u32x4_t{v[0], v[1], v[2], v[3]};
}

template <ggml_type type>
static __device__ __forceinline__ void mmdq_wmma(mmdq_float8_t & acc, const mmdq_half16_t & a, const mmdq_half16_t & b) {
    if constexpr (type == GGML_TYPE_BF16) {
        typedef short short16_t __attribute__((ext_vector_type(16)));
        short16_t ab;
        short16_t bb;
        memcpy(&ab, &a, sizeof(ab));
        memcpy(&bb, &b, sizeof(bb));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ab, bb, acc);
    } else {
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    }
}
#endif

static __device__ __forceinline__ void mmdq_load(mmdq_raw<GGML_TYPE_Q8_0> & raw, const char * row, const int ib, const int kq, const int h) {
    const block_q8_0 * b = (const block_q8_0 *) row + ib*(QK_K/QK8_0) + kq/QK8_0 + h;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        raw.qs[i] = get_int_b2(b->qs, i);
    }
    raw.d = b->d;
}

// get_scale_min_k4 on the scales held in hdr.y/z/w
static __device__ __forceinline__ void mmdq_scale_min_q4_K(const uint4 & hdr, const int j, int & sc, int & m) {
    if (j < 4) {
        sc = (hdr.y >> (8*j)) & 63;
        m  = (hdr.z >> (8*j)) & 63;
    } else {
        const int s = 8*(j - 4);
        sc = ((hdr.w >> s) & 0xF) | (((hdr.y >> (s + 6)) & 3) << 4);
        m  = ((hdr.w >> (s + 4)) & 0xF) | (((hdr.z >> (s + 6)) & 3) << 4);
    }
}

// Q4_K/Q5_K: dequantize 32 fp16 values, qh5 holds the Q5_K high bits (0 for Q4_K)
// v[0..7]: sub-block 2j values 16h..16h+15, v[8..15]: sub-block 2j+1 values 16h..16h+15
static __device__ __forceinline__ void mmdq_dequant_k(const uint4 & hdr, const uint4 & qs, const uint4 & qh5, const int kq, uint32_t * v) {
    const int j = kq/64;
    int s0, m0, s1, m1;
    mmdq_scale_min_q4_K(hdr, 2*j + 0, s0, m0);
    mmdq_scale_min_q4_K(hdr, 2*j + 1, s1, m1);
    const half2 dm   = *(const half2 *) &hdr.x;
    const float d    = __low2float(dm);
    const float dmin = __high2float(dm);
    const half2 d0  = __float2half2_rn(d*s0);
    const half2 b0  = __float2half2_rn(-dmin*m0);
    const half2 d1  = __float2half2_rn(d*s1);
    const half2 b1  = __float2half2_rn(-dmin*m1);
    const half2 off = __float2half2_rn(1024.0f);

    const uint32_t q[4] = {qs.x, qs.y, qs.z, qs.w};
    const uint32_t u[4] = {qh5.x, qh5.y, qh5.z, qh5.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ql = (q[i] & 0x0F0F0F0Fu)        | (((u[i] >> (2*j + 0)) & 0x01010101u) << 4);
        const uint32_t qh = ((q[i] >> 4) & 0x0F0F0F0Fu) | (((u[i] >> (2*j + 1)) & 0x01010101u) << 4);
        v[2*i + 0] = mmdq_h2_as_u32(__hfma2(__hsub2(mmdq_bytes_lo(ql), off), d0, b0));
        v[2*i + 1] = mmdq_h2_as_u32(__hfma2(__hsub2(mmdq_bytes_hi(ql), off), d0, b0));
        v[2*i + 8] = mmdq_h2_as_u32(__hfma2(__hsub2(mmdq_bytes_lo(qh), off), d1, b1));
        v[2*i + 9] = mmdq_h2_as_u32(__hfma2(__hsub2(mmdq_bytes_hi(qh), off), d1, b1));
    }
}

static __device__ __forceinline__ void mmdq_dequant(const mmdq_raw<GGML_TYPE_Q4_K> & raw, const int kq, const int h, uint32_t * v) {
    GGML_UNUSED(h);
    mmdq_dequant_k(raw.hdr, raw.qs, make_uint4(0, 0, 0, 0), kq, v);
}

static __device__ __forceinline__ void mmdq_dequant(const mmdq_raw<GGML_TYPE_Q5_K> & raw, const int kq, const int h, uint32_t * v) {
    GGML_UNUSED(h);
    mmdq_dequant_k(raw.hdr, raw.qs, raw.qh, kq, v);
}

// Q6_K: v[0..15] are the values 32h..32h+31 of the 64-step
static __device__ __forceinline__ void mmdq_dequant(const mmdq_raw<GGML_TYPE_Q6_K> & raw, const int kq, const int h, uint32_t * v) {
    const int odd = (kq/64) % 2;
    const int sl  = 4*odd;
    const int sh  = 4*odd + 2*h;
    const float d = __half2float(raw.d);
    const half2 dA  = __float2half2_rn(d*(int8_t) (raw.sc & 0xFF));
    const half2 dB  = __float2half2_rn(d*(int8_t) ((raw.sc >> 8) & 0xFF));
    const half2 off = __float2half2_rn(1056.0f); // 1024 + 32
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q = (((uint32_t) raw.ql[i] >> sl) & 0x0F0F0F0Fu) | ((((uint32_t) raw.qh[i] >> sh) & 0x03030303u) << 4);
        const half2 ds = i < 4 ? dA : dB;
        v[2*i + 0] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_lo(q), off), ds));
        v[2*i + 1] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_hi(q), off), ds));
    }
}

// Q5_1: v[0..15] are the values 32h..32h+31 of the 64-step
static __device__ __forceinline__ void mmdq_dequant(const mmdq_raw<GGML_TYPE_Q5_1> & raw, const int kq, const int h, uint32_t * v) {
    GGML_UNUSED_VARS(kq, h);
    const half2 d   = __low2half2(raw.dm);
    const half2 m   = __high2half2(raw.dm);
    const half2 off = __float2half2_rn(1024.0f);
    const uint32_t q[4] = {raw.qs.x, raw.qs.y, raw.qs.z, raw.qs.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // bit j of qh is bit 4 of value j, values 4i..4i+3 (low nibbles) and 16+4i..16+4i+3 (high nibbles)
        const uint32_t hl = (raw.qh >> (4*i))      & 0xFu;
        const uint32_t hh = (raw.qh >> (16 + 4*i)) & 0xFu;
        const uint32_t bl = (hl * 0x02040810u) & 0x10101010u;
        const uint32_t bh = (hh * 0x02040810u) & 0x10101010u;
        const uint32_t ql = (q[i] & 0x0F0F0F0Fu) | bl;
        const uint32_t qu = ((q[i] >> 4) & 0x0F0F0F0Fu) | bh;
        v[2*i + 0] = mmdq_h2_as_u32(__hfma2(__hsub2(mmdq_bytes_lo(ql), off), d, m));
        v[2*i + 1] = mmdq_h2_as_u32(__hfma2(__hsub2(mmdq_bytes_hi(ql), off), d, m));
        v[2*i + 8] = mmdq_h2_as_u32(__hfma2(__hsub2(mmdq_bytes_lo(qu), off), d, m));
        v[2*i + 9] = mmdq_h2_as_u32(__hfma2(__hsub2(mmdq_bytes_hi(qu), off), d, m));
    }
}

// Q4_0: value = (q - 8)*d, byte j holds value j (low nibble) and value j + 16 (high nibble)
static __device__ __forceinline__ void mmdq_dequant(const mmdq_raw<GGML_TYPE_Q4_0> & raw, const int kq, const int h, uint32_t * v) {
    GGML_UNUSED_VARS(kq, h);
    const half2 d   = __half2half2(raw.d);
    const half2 off = __float2half2_rn(1032.0f); // 1024 + 8
    const uint32_t q[4] = {raw.qs.x, raw.qs.y, raw.qs.z, raw.qs.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ql = q[i] & 0x0F0F0F0Fu;
        const uint32_t qu = (q[i] >> 4) & 0x0F0F0F0Fu;
        v[2*i + 0] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_lo(ql), off), d));
        v[2*i + 1] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_hi(ql), off), d));
        v[2*i + 8] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_lo(qu), off), d));
        v[2*i + 9] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_hi(qu), off), d));
    }
}

// kvalues_iq4nl + 128 of the 4 nibbles held in the bytes of q
static __device__ __forceinline__ uint32_t mmdq_iq4_lookup(const uint32_t q) {
#if (defined(GGML_USE_HIP) && defined(RDNA3_5)) && GGML_CUDA_MMDQ_PERM_UNPACK
    // v_perm_b32 is an 8 entry byte table: selector 0-3 takes a byte of the last operand, 4-7 of the first
    const uint32_t s = q & 0x07070707u;
    uint32_t r0, r1;
    __asm__("v_perm_b32 %0, %1, %2, %3" : "=v"(r0) : "v"(0x766A5D4Fu), "v"(0x3F2D1801u), "v"(s));
    __asm__("v_perm_b32 %0, %1, %2, %3" : "=v"(r1) : "v"(0xF1D9C5B5u), "v"(0xA6998D81u), "v"(s));
    const uint32_t m = ((q >> 3) & 0x01010101u)*0xFFu;
    return (r1 & m) | (r0 & ~m);
#else
    const uint64_t t[2] = {0x766A5D4F3F2D1801ull, 0xF1D9C5B5A6998D81ull};
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t n = (q >> (8*i)) & 0xFu;
        r |= (uint32_t) ((t[n >> 3] >> (8*(n & 7))) & 0xFFu) << (8*i);
    }
    return r;
#endif
}
// IQ4_NL/IQ4_XS: value = kvalues_iq4nl[q]*d, byte j holds value j (low nibble) and value j + 16 (high nibble)
static __device__ __forceinline__ void mmdq_dequant_iq4(const uint4 & qs, const half2 d, uint32_t * v) {
    const half2 off = __float2half2_rn(1152.0f); // 1024 + 128
    const uint32_t q[4] = {qs.x, qs.y, qs.z, qs.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ql = mmdq_iq4_lookup(q[i] & 0x0F0F0F0Fu);
        const uint32_t qu = mmdq_iq4_lookup((q[i] >> 4) & 0x0F0F0F0Fu);
        v[2*i + 0] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_lo(ql), off), d));
        v[2*i + 1] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_hi(ql), off), d));
        v[2*i + 8] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_lo(qu), off), d));
        v[2*i + 9] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_hi(qu), off), d));
    }
}

static __device__ __forceinline__ void mmdq_dequant(const mmdq_raw<GGML_TYPE_IQ4_NL> & raw, const int kq, const int h, uint32_t * v) {
    GGML_UNUSED_VARS(kq, h);
    mmdq_dequant_iq4(raw.qs, __half2half2(raw.d), v);
}

static __device__ __forceinline__ void mmdq_dequant(const mmdq_raw<GGML_TYPE_IQ4_XS> & raw, const int kq, const int h, uint32_t * v) {
    const int ib32 = kq/32 + h;
    const int ls   = ((raw.hdr.y >> (4*ib32)) & 0xF) | (((raw.hdr.x >> (16 + 2*ib32)) & 3) << 4);
    const float d  = __half2float(*(const half *) &raw.hdr.x);
    mmdq_dequant_iq4(raw.qs, __float2half2_rn(d*(ls - 32)), v);
}

// Q5_0: as Q5_1 with value = (q - 16)*d
static __device__ __forceinline__ void mmdq_dequant(const mmdq_raw<GGML_TYPE_Q5_0> & raw, const int kq, const int h, uint32_t * v) {
    GGML_UNUSED_VARS(kq, h);
    const half2 d   = __half2half2(raw.d);
    const half2 off = __float2half2_rn(1040.0f); // 1024 + 16
    const uint32_t q[4] = {raw.qs.x, raw.qs.y, raw.qs.z, raw.qs.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t hl = (raw.qh >> (4*i))      & 0xFu;
        const uint32_t hh = (raw.qh >> (16 + 4*i)) & 0xFu;
        const uint32_t bl = (hl * 0x02040810u) & 0x10101010u;
        const uint32_t bh = (hh * 0x02040810u) & 0x10101010u;
        const uint32_t ql = (q[i] & 0x0F0F0F0Fu) | bl;
        const uint32_t qu = ((q[i] >> 4) & 0x0F0F0F0Fu) | bh;
        v[2*i + 0] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_lo(ql), off), d));
        v[2*i + 1] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_hi(ql), off), d));
        v[2*i + 8] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_lo(qu), off), d));
        v[2*i + 9] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_hi(qu), off), d));
    }
}

// F32: v[0..15] are the values 32h..32h+31 of the 64-step, rounded to fp16
static __device__ __forceinline__ void mmdq_dequant(const mmdq_raw<GGML_TYPE_F32> & raw, const int kq, const int h, uint32_t * v) {
    GGML_UNUSED_VARS(kq, h);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 w = *(const float4 *) &raw.w[i];
        v[2*i + 0] = mmdq_h2_as_u32(__floats2half2_rn(w.x, w.y));
        v[2*i + 1] = mmdq_h2_as_u32(__floats2half2_rn(w.z, w.w));
    }
}

// Q8_0: v[0..15] are the values 32h..32h+31 of the 64-step; the int8 values are biased by 128 to use the 0x6400 trick
static __device__ __forceinline__ void mmdq_dequant(const mmdq_raw<GGML_TYPE_Q8_0> & raw, const int kq, const int h, uint32_t * v) {
    GGML_UNUSED_VARS(kq, h);
    const half2 d   = __half2half2(raw.d);
    const half2 off = __float2half2_rn(1152.0f); // 1024 + 128
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q = (uint32_t) raw.qs[i] ^ 0x80808080u;
        v[2*i + 0] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_lo(q), off), d));
        v[2*i + 1] = mmdq_h2_as_u32(__hmul2(__hsub2(mmdq_bytes_hi(q), off), d));
    }
}

static __device__ __forceinline__ void mmdq_store_v16(const uint32_t * v, half * dst0, half * dst1) {
    uint4 * d0 = (uint4 *) dst0;
    uint4 * d1 = (uint4 *) dst1;
    d0[0] = make_uint4(v[0],  v[1],  v[2],  v[3]);
    d0[1] = make_uint4(v[4],  v[5],  v[6],  v[7]);
    d1[0] = make_uint4(v[8],  v[9],  v[10], v[11]);
    d1[1] = make_uint4(v[12], v[13], v[14], v[15]);
}

// write the dequantized values of one row and one 64-step to the LDS row
static __device__ __forceinline__ void mmdq_store(const mmdq_raw<GGML_TYPE_Q4_K> & raw, half * srow, const int kq, const int h) {
    uint32_t v[16];
    mmdq_dequant(raw, kq, h, v);
    mmdq_store_v16(v, srow + 16*h, srow + 32 + 16*h);
}

static __device__ __forceinline__ void mmdq_store(const mmdq_raw<GGML_TYPE_Q5_K> & raw, half * srow, const int kq, const int h) {
    uint32_t v[16];
    mmdq_dequant(raw, kq, h, v);
    mmdq_store_v16(v, srow + 16*h, srow + 32 + 16*h);
}

static __device__ __forceinline__ void mmdq_store(const mmdq_raw<GGML_TYPE_Q6_K> & raw, half * srow, const int kq, const int h) {
    uint32_t v[16];
    mmdq_dequant(raw, kq, h, v);
    mmdq_store_v16(v, srow + 32*h, srow + 32*h + 16);
}

static __device__ __forceinline__ void mmdq_store(const mmdq_raw<GGML_TYPE_Q4_0> & raw, half * srow, const int kq, const int h) {
    uint32_t v[16];
    mmdq_dequant(raw, kq, h, v);
    mmdq_store_v16(v, srow + 32*h, srow + 32*h + 16);
}

static __device__ __forceinline__ void mmdq_store(const mmdq_raw<GGML_TYPE_IQ4_NL> & raw, half * srow, const int kq, const int h) {
    uint32_t v[16];
    mmdq_dequant(raw, kq, h, v);
    mmdq_store_v16(v, srow + 32*h, srow + 32*h + 16);
}

static __device__ __forceinline__ void mmdq_store(const mmdq_raw<GGML_TYPE_IQ4_XS> & raw, half * srow, const int kq, const int h) {
    uint32_t v[16];
    mmdq_dequant(raw, kq, h, v);
    mmdq_store_v16(v, srow + 32*h, srow + 32*h + 16);
}

static __device__ __forceinline__ void mmdq_store(const mmdq_raw<GGML_TYPE_Q5_0> & raw, half * srow, const int kq, const int h) {
    uint32_t v[16];
    mmdq_dequant(raw, kq, h, v);
    mmdq_store_v16(v, srow + 32*h, srow + 32*h + 16);
}

static __device__ __forceinline__ void mmdq_store(const mmdq_raw<GGML_TYPE_F32> & raw, half * srow, const int kq, const int h) {
    uint32_t v[16];
    mmdq_dequant(raw, kq, h, v);
    mmdq_store_v16(v, srow + 32*h, srow + 32*h + 16);
}

static __device__ __forceinline__ void mmdq_store(const mmdq_raw<GGML_TYPE_Q8_0> & raw, half * srow, const int kq, const int h) {
    uint32_t v[16];
    mmdq_dequant(raw, kq, h, v);
    mmdq_store_v16(v, srow + 32*h, srow + 32*h + 16);
}

// MUL_MAT_ID: the rows of y are sorted by expert (see mm_ids_helper), each block works on one tile_spec entry.
struct mmdq_ids_args {
    const int32_t *                   ids_src1;        // compact row -> row of y
    const int32_t *                   ids_dst;         // compact row -> row of dst
    const ggml_cuda_mm_id_tile_spec * tile_spec;       // per-block {expert, col_low, col_high}
    int64_t                           stride_expert_x;
};

// Output of the dense matmul. Everything but NONE writes the 16-bit input of the next matmul (FP16, BF16 for BF16 weights).
// For the GLU modes x is the gate weight and x_up the up weight. LDS rows alternate between 16 gate rows and the same 16 up rows, so each wave
// holds both (needs an even TO).
enum mmdq_out {
    MMDQ_OUT_NONE        = 0, // F32: dst[t][o] += bias[o] + res[t][o] for the non-null ones
    MMDQ_OUT_SWIGLU      = 1, // silu(gate)*up
    MMDQ_OUT_GEGLU       = 2, // gelu(gate)*up
    MMDQ_OUT_GELU_BIAS   = 3, // gelu(x + bias)
    MMDQ_OUT_SWIGLU_BIAS = 4, // silu(gate + bias)*(up + bias_up)
    MMDQ_OUT_GEGLU_BIAS  = 5, // gelu(gate + bias)*(up + bias_up)
    MMDQ_OUT_F16_BIAS    = 6, // half(x + bias), F16 for all weight types
    MMDQ_OUT_F16_ROWS    = 7, // dst_h[dst_rows[t]][o] = half(x + bias), bias optional
};

static constexpr bool mmdq_is_glu(const int out) {
    return out == MMDQ_OUT_SWIGLU || out == MMDQ_OUT_GEGLU || out == MMDQ_OUT_SWIGLU_BIAS || out == MMDQ_OUT_GEGLU_BIAS;
}

// ggml_cuda_op_gelu_single with 0.5*(1 + tanh(t)) = 1/(1 + exp(-2*t)), about a third of the instructions
static __device__ __forceinline__ float mmdq_gelu(const float x) {
#if defined(GGML_USE_HIP) && defined(RDNA3_5)
    constexpr float coef_a         = 0.044715f;
    constexpr float sqrt_2_over_pi = 0.79788456080286535587989211986876f;
    constexpr float log2e          = 1.44269504088896340736f;
    const float t = sqrt_2_over_pi*x*(1.0f + coef_a*x*x);
    return x*__builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-2.0f*log2e*t));
#else
    return ggml_cuda_op_gelu_single(x);
#endif
}

struct mmdq_epi_args {
    const char  * x_up;
    half        * dst_h;
    const float * bias;
    const float * res;
    int64_t       stride_col_res;
    const float * bias_up;
    const int64_t * dst_rows; // row of dst_h for each token
};

// uniform base + zero-extended 32-bit offset: SGPR base + VGPR offset addressing
template <typename T>
static __device__ __forceinline__ T mmdq_load_off(const char * base, const uint32_t off) {
    return *(const T *) (base + (uint64_t) off);
}

struct mmdq_worker_args {
    const char   * x;
    const half   * y;
    float        * dst;
    float        * part;  // partial sums, one tile per worker
    uint32_t     * flags; // one per worker, 1 = partial sums of this worker are ready, reset by the reader
    int            ncols_x;
    int            nrows_x;
    int            ncols_y;
    int            nworkers;
    int            swizzle; // token tiles per tile group
    int64_t        stride_row_x;
    int64_t        stride_col_dst;
    int64_t        stride_col_y;
    mmdq_epi_args  epi;
};

// dst[t][o] = sum_k y[t][k] * x[o][k]; t: token (src1 column), o: output row (src0 row)
// BT x BO output tile, NWT x NWO waves, each wave computes (BT/NWT) x (BO/NWO)
// There is one persistent block (worker) per CU. The workers first take whole tiles in rounds. The tiles left over do not fill the GPU, so they are laid
// out as one sequence of K steps that is cut into nworkers equal segments, and all workers finish together. A tile that is cut this way is finished by the
// worker with its first K steps, which adds the partial sums of the others in a fixed order (deterministic). It only waits for workers with a lower block
// index, these start first and never wait themselves before their partial sums are written.
// add: bit 0 = add epi.bias, bit 1 = add epi.res (compile time, a runtime check in the store loop slows Q4_K down by up to 16%)
// PART: the number of tokens is not a multiple of BT. The partly filled token tiles come last, their empty groups of 16 tokens are not computed, and the
// segments have equal amounts of work instead of equal numbers of K steps.
template <ggml_type type, int out, int add, int BT, int BO, int NWT, int NWO, bool PART>
__launch_bounds__(32*NWT*NWO, 1)
static __global__ void mul_mat_dq(const mmdq_worker_args args) {
#if (defined(GGML_USE_HIP) && defined(RDNA3_5))
    constexpr bool glu     = mmdq_is_glu(out);
    constexpr bool is_16bit = type == GGML_TYPE_F16 || type == GGML_TYPE_BF16; // K can be any number
    static_assert(!glu || (BO/(16*NWO)) % 2 == 0, "bad glu config");
    static_assert(add == 0 || out == MMDQ_OUT_NONE || (out == MMDQ_OUT_F16_ROWS && add == 1), "bad add config");
    constexpr int nthreads = 32*NWT*NWO;
    constexpr int TT  = BT/(16*NWT);
    constexpr int TO  = BO/(16*NWO);
    constexpr int LDK = MMDQ_BK + MMDQ_PAD;
    constexpr int tpr = mmdq_raw<type>::threads_per_row;
    constexpr int tpt = MMDQ_BK/8; // threads per token
    constexpr int nload_y = BT*tpt/nthreads;
    constexpr int nload_x = BO*tpr/nthreads;
    constexpr int rows_per_tile = glu ? BO/2 : BO;
    static_assert(nload_y*nthreads == BT*tpt, "bad y tile");
    static_assert(nload_x*nthreads == BO*tpr, "bad x tile");

    alignas(16) __shared__ half sy[BT*LDK];
    alignas(16) __shared__ half sx[BO*LDK];

    const mmdq_epi_args & epi = args.epi;
    const int ncols_x = args.ncols_x;
    const int nrows_x = args.nrows_x;
    const int ncols_y = args.ncols_y;
    const int nw      = args.nworkers;

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int wave = tid / 32;
    const int wt   = wave / NWO;
    const int wo   = wave % NWO;

    const int     nsteps  = (ncols_x + MMDQ_BK - 1)/MMDQ_BK;
    const int     ntiles_t = PART ? ncols_y/BT : (ncols_y + BT - 1)/BT; // PART: only the full ones
    const int     ntiles_o = (nrows_x + rows_per_tile - 1)/rows_per_tile;
    const int     ntiles  = ntiles_t*ntiles_o;
    const int     nrounds = ntiles/nw;
    const int64_t nleft   = (int64_t) (ntiles - nrounds*nw)*nsteps;
    // at most one segment per step: an empty segment would never set the flag that the first piece of its tile waits for
    int           nseg    = (int) min((int64_t) nw, nleft);
    const int     seg     = nw - 1 - (int) blockIdx.x;
    int           s_cur   = !PART && seg < nseg ? (int) (seg*nleft/nseg)       : 0;
    const int     s_end   = !PART && seg < nseg ? (int) ((seg + 1)*nleft/nseg) : 0;

    // PART: the sequence of the tiles left over has the full ones first, then the partly filled ones, each with nsteps steps
    const int ntail     = (ncols_y % BT + 15)/16; // groups of 16 tokens in a partly filled tile
    int       left_tile = 0; // next tile of this worker and its first step
    int       left_step = 0;
    int       left_n    = 0; // steps of this worker
    int       g_end     = 0; // segments seg + 1 .. g_end - 1 hold the rest of the last tile of this worker
    if (PART) {
        // work per step in groups of 16 tokens, reading the weights costs the same for every tile
        // 32 bit: 64 bit divisions need many registers, see mmdq_use_part
        const uint32_t w_full    = BT/16 + MMDQ_TAIL_COST;
        const uint32_t w_tail    = ntail + MMDQ_TAIL_COST;
        const int      n_full    = ntiles - nrounds*nw;
        const uint32_t work_full = (uint32_t) n_full*nsteps*w_full;
        const uint32_t work      = work_full + (uint32_t) ntiles_o*nsteps*w_tail;
        nseg = (int) min((uint32_t) nw, work/(n_full > 0 ? w_full : w_tail)); // at least one step each, as above
        auto seg_start = [&](const int g) __attribute__((always_inline)) -> int {
            const uint32_t w = (uint32_t) g*work/(uint32_t) nseg;
            return w < work_full ? (int) (w/w_full) : n_full*nsteps + (int) ((w - work_full)/w_tail);
        };
        // all divisions are done here, before the accumulators take the registers
        const int s_beg = seg < nseg ? seg_start(seg)     : 0;
        const int s_fin = seg < nseg ? seg_start(seg + 1) : 0;
        left_tile = nrounds*nw + s_beg/nsteps;
        left_step = s_beg % nsteps;
        left_n    = s_fin - s_beg;
        g_end     = seg + 1;
        if (left_n > 0) {
            const int last_end = ((s_fin - 1)/nsteps + 1)*nsteps;
            while (g_end < nseg && seg_start(g_end) < last_end) {
                g_end++;
            }
        }
    }

    // work item: K steps [k_lo, k_hi) of one tile
    int it   = 0;
    int tile = 0;
    int k_lo = 0;
    int k_hi = 0;
    int o0   = 0;
    int t0   = 0;
    const char * y0 = nullptr;
    const char * xr[nload_x];
    const uint32_t yoff = (uint32_t) ((tid/tpt)*(int) args.stride_col_y + 8*(tid % tpt))*sizeof(half);

    auto next_item = [&]() __attribute__((always_inline)) -> bool {
        if (it < nrounds) {
            tile = it*nw + blockIdx.x;
            k_lo = 0;
            k_hi = nsteps*MMDQ_BK;
        } else if (PART) {
            if (left_n <= 0) {
                return false;
            }
            const int s_hi = min(nsteps, left_step + left_n);
            tile      = left_tile++;
            k_lo      = left_step*MMDQ_BK;
            k_hi      = s_hi*MMDQ_BK;
            left_n   -= s_hi - left_step;
            left_step = 0;
        } else {
            if (s_cur >= s_end) {
                return false;
            }
            const int s    = s_cur % nsteps;
            const int s_hi = min(nsteps, s + s_end - s_cur);
            tile   = nrounds*nw + s_cur/nsteps;
            k_lo   = s*MMDQ_BK;
            k_hi   = s_hi*MMDQ_BK;
            s_cur += s_hi - s;
        }
        it++;
        // tiles run in groups of swizzle token tiles x all row tiles, so the activations of a group stay in cache
        if (PART && tile >= ntiles) {
            t0 = ntiles_t*BT;
            o0 = (tile - ntiles)*rows_per_tile;
        } else {
            const int per_g = args.swizzle*ntiles_o;
            const int x0    = (tile/per_g)*args.swizzle;
            const int gx    = min(args.swizzle, ntiles_t - x0);
            t0 = (x0 + (tile % per_g) % gx)*BT;
            o0 = ((tile % per_g)/gx)*rows_per_tile;
        }
        y0 = (const char *) (args.y + (int64_t) t0*args.stride_col_y);
#pragma unroll
        for (int i = 0; i < nload_x; ++i) {
            const int r = (tid + i*nthreads)/tpr;
            const int o = min(glu ? o0 + (r/32)*16 + r % 16 : o0 + r, nrows_x - 1);
            xr[i] = (glu && (r/16) % 2 ? epi.x_up : args.x) + o*args.stride_row_x;
        }
        return true;
    };

    mmdq_u32x4_t   ry[nload_y];
    mmdq_raw<type> rx[nload_x];

    // rows past the last token are filled with copies of it and not stored
#define MMDQ_LOAD_GLOBAL(K0_ARG) do { \
        const int _k0 = (K0_ARG); \
        const int _nt = ncols_y - t0; \
        if (is_16bit && _k0 + MMDQ_BK > ncols_x) { \
            if constexpr (is_16bit) { \
                _Pragma("unroll") \
                for (int i = 0; i < nload_y; ++i) { \
                    const int r = min(tid/tpt + i*(nthreads/tpt), _nt - 1); \
                    ry[i] = mmdq_load_tail(y0 + (int64_t) r*args.stride_col_y*sizeof(half), _k0 + 8*(tid % tpt), ncols_x); \
                } \
                _Pragma("unroll") \
                for (int i = 0; i < nload_x; ++i) { \
                    _Pragma("unroll") \
                    for (int j = 0; j < 4; ++j) { \
                        rx[i].w[j] = mmdq_load_tail(xr[i], _k0 + 32*(tid % tpr) + 8*j, ncols_x); \
                    } \
                } \
            } \
            break; \
        } \
        if (_nt >= BT) { \
            _Pragma("unroll") \
            for (int i = 0; i < nload_y; ++i) { \
                ry[i] = mmdq_load_off<mmdq_u32x4_t>(y0 + ((int64_t) i*(nthreads/tpt)*args.stride_col_y + _k0)*sizeof(half), yoff); \
            } \
        } else { \
            _Pragma("unroll") \
            for (int i = 0; i < nload_y; ++i) { \
                const int r = min(tid/tpt + i*(nthreads/tpt), _nt - 1); \
                ry[i] = mmdq_load_off<mmdq_u32x4_t>(y0 + _k0*sizeof(half), (uint32_t) (r*(int) args.stride_col_y + 8*(tid % tpt))*sizeof(half)); \
            } \
        } \
        _Pragma("unroll") \
        for (int i = 0; i < nload_x; ++i) { \
            mmdq_load(rx[i], xr[i], _k0/QK_K, _k0 % QK_K, tid % tpr); \
        } \
    } while (0)

#define MMDQ_STORE_LDS(K0_ARG) do { \
        const int _k0 = (K0_ARG); \
        _Pragma("unroll") \
        for (int i = 0; i < nload_y; ++i) { \
            *(mmdq_u32x4_t *) (sy + (tid/tpt + i*(nthreads/tpt))*LDK + 8*(tid % tpt)) = ry[i]; \
        } \
        _Pragma("unroll") \
        for (int i = 0; i < nload_x; ++i) { \
            mmdq_store(rx[i], sx + ((tid + i*nthreads)/tpr)*LDK, _k0 % QK_K, tid % tpr); \
        } \
    } while (0)

    bool more = next_item();
    if (!more) {
        return;
    }
    MMDQ_LOAD_GLOBAL(k_lo);

    while (more) {
        const int  c_lo     = k_lo;
        const int  c_hi     = k_hi;
        const int  c_o0     = o0;
        const int  c_t0     = t0;
        const bool first    = c_lo == 0;
        const bool last     = c_hi == nsteps*MMDQ_BK;
        const int  tile_end = (tile - nrounds*nw + 1)*nsteps; // in steps of the sequence of left over tiles

        mmdq_float8_t acc[TT][TO];
#pragma unroll
        for (int i = 0; i < TT; ++i) {
#pragma unroll
            for (int j = 0; j < TO; ++j) {
                acc[i][j] = mmdq_float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        __syncthreads(); // the LDS reads of the previous item are done
        MMDQ_STORE_LDS(c_lo);
        __syncthreads();

        // TAIL: only the first nact groups of 16 tokens of this wave exist
        auto steps = [&](auto tail_c, const int nact) __attribute__((always_inline)) {
            constexpr bool TAIL = decltype(tail_c)::value;
            for (int k0 = c_lo; k0 < c_hi; k0 += MMDQ_BK) {
                const bool has_next = k0 + MMDQ_BK < c_hi;
                // prefetch the next step into registers while the WMMAs run, across items
                if (has_next) {
                    MMDQ_LOAD_GLOBAL(k0 + MMDQ_BK);
                } else {
                    more = next_item();
                    if (more) {
                        MMDQ_LOAD_GLOBAL(k_lo);
                    }
                }

#pragma unroll
                for (int kk = 0; kk < MMDQ_BK; kk += 16) {
                    mmdq_half16_t A[TT];
                    mmdq_half16_t B[TO];
#pragma unroll
                    for (int i = 0; i < TT; ++i) {
                        if (TAIL && i >= nact) {
                            continue;
                        }
                        const uint4 * src = (const uint4 *) (sy + (wt*TT*16 + i*16 + lane % 16)*LDK + kk);
                        uint4 tmp[2] = {src[0], src[1]};
                        memcpy(&A[i], tmp, sizeof(A[i]));
                    }
#pragma unroll
                    for (int j = 0; j < TO; ++j) {
                        const uint4 * src = (const uint4 *) (sx + (wo*TO*16 + j*16 + lane % 16)*LDK + kk);
                        uint4 tmp[2] = {src[0], src[1]};
                        memcpy(&B[j], tmp, sizeof(B[j]));
                    }
#pragma unroll
                    for (int i = 0; i < TT; ++i) {
                        if (TAIL && i >= nact) {
                            continue;
                        }
#pragma unroll
                        for (int j = 0; j < TO; ++j) {
                            mmdq_wmma<type>(acc[i][j], A[i], B[j]);
                        }
                    }
                }

                if (has_next) {
                    __syncthreads();
                    MMDQ_STORE_LDS(k0 + MMDQ_BK);
                    __syncthreads();
                }
            }
        };
        if (PART && c_t0 + BT > ncols_y) {
            steps(std::true_type{}, max(0, min(TT, ntail - wt*TT)));
        } else {
            steps(std::false_type{}, TT);
        }

        if (!first) {
            float4 * p = (float4 *) (args.part + (int64_t) seg*(BT*BO)) + tid;
#pragma unroll
            for (int i = 0; i < TT*TO; ++i) {
                const mmdq_float8_t & c = acc[i/TO][i % TO];
                p[(2*i + 0)*nthreads] = make_float4(c[0], c[1], c[2], c[3]);
                p[(2*i + 1)*nthreads] = make_float4(c[4], c[5], c[6], c[7]);
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (tid == 0) {
                __scoped_atomic_store_n(args.flags + seg, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            continue;
        }
        if (!last) {
            for (int g = seg + 1; PART ? g < g_end : g < nseg && (int) (g*nleft/nseg) < tile_end; ++g) {
                while (__scoped_atomic_load_n(args.flags + g, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) == 0) {
                    __builtin_amdgcn_s_sleep(1);
                }
                const float4 * p = (const float4 *) (args.part + (int64_t) g*(BT*BO)) + tid;
#pragma unroll
                for (int i = 0; i < TT*TO; ++i) {
                    const float4 u = p[(2*i + 0)*nthreads];
                    const float4 v = p[(2*i + 1)*nthreads];
                    acc[i/TO][i % TO] += mmdq_float8_t{u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
                    // one load at a time, all of them at once need more registers than there are
                    __asm__ __volatile__("" : "+v"(acc[i/TO][i % TO]) :: "memory");
                }
                __syncthreads(); // all waves have seen the flag
                if (tid == 0) {
                    __scoped_atomic_store_n(args.flags + g, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
            }
        }

        // acc element l of a lane: token 2*l + lane/16, output row lane % 16
        // all output rows of a token first: the tokens are far apart, often by a power of two that maps them to the same cache sets
#pragma unroll
        for (int i = 0; i < TT; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int t = c_t0 + wt*TT*16 + i*16 + 2*l + lane/16;
                if (t >= ncols_y) {
                    continue;
                }
                const int64_t t_dst = out == MMDQ_OUT_F16_ROWS ? epi.dst_rows[t] : t;
#pragma unroll
                for (int j = 0; j < TO; j += glu ? 2 : 1) {
                    const int o = c_o0 + (glu ? (wo*TO + j)/2 : wo*TO + j)*16 + lane % 16;
                    if (o >= nrows_x) {
                        continue;
                    }
                    float v = acc[i][j][l];
                    if constexpr (out == MMDQ_OUT_F16_ROWS) {
                        if constexpr (add & 1) {
                            v += epi.bias[o];
                        }
#if defined(GGML_USE_HIP)
                        asm volatile("" : "+v"(v)); // round to F32 first, as when the output is converted later
#endif
                        epi.dst_h[t_dst*args.stride_col_dst + o] = __float2half(v);
                    } else if constexpr (out != MMDQ_OUT_NONE) {
                        float u = acc[i][j + (glu ? 1 : 0)][l];
                        if constexpr (out == MMDQ_OUT_GELU_BIAS || out == MMDQ_OUT_SWIGLU_BIAS || out == MMDQ_OUT_GEGLU_BIAS || out == MMDQ_OUT_F16_BIAS) {
                            v += epi.bias[o];
                        }
                        if constexpr (out == MMDQ_OUT_SWIGLU_BIAS || out == MMDQ_OUT_GEGLU_BIAS) {
                            u += epi.bias_up[o];
                        }
                        if constexpr (out == MMDQ_OUT_F16_BIAS) {
#if defined(GGML_USE_HIP)
                            asm volatile("" : "+v"(v)); // round to F32 first, as when the output is converted later
#endif
                        } else {
                            v = out == MMDQ_OUT_SWIGLU || out == MMDQ_OUT_SWIGLU_BIAS ? ggml_cuda_op_silu_single(v) : mmdq_gelu(v);
                        }
                        if constexpr (glu) {
                            v *= u;
                        }
                        const int64_t idx = (int64_t) t*args.stride_col_dst + o;
                        if constexpr (type == GGML_TYPE_BF16 && out != MMDQ_OUT_F16_BIAS) {
                            ((nv_bfloat16 *) epi.dst_h)[idx] = ggml_cuda_cast<nv_bfloat16>(v);
                        } else {
                            epi.dst_h[idx] = __float2half(v);
                        }
                    } else {
                        if constexpr (add & 1) {
                            v += epi.bias[o];
                        }
                        if constexpr (add & 2) {
                            v += epi.res[(int64_t) t*epi.stride_col_res + o];
                        }
                        args.dst[(int64_t) t*args.stride_col_dst + o] = v;
                    }
                }
            }
        }
    }
#undef MMDQ_LOAD_GLOBAL
#undef MMDQ_STORE_LDS
#else
    GGML_UNUSED_VARS(args);
    NO_DEVICE_CODE;
#endif // (defined(GGML_USE_HIP) && defined(RDNA3_5))
}

// MoE experts with few tokens per expert: each lane reads its weight row from global memory into registers and dequantizes it there,
// so every weight is read once per expert and token group; only the activations go through LDS.
// Block: NW waves x 16 output rows, up to 16*NT tokens of one expert.
#define MMDQ_MOE_KC 128 // K per LDS activation chunk

// The dequantized 64-step of a lane is 2 groups of 8 dwords. Group g holds 16-K step s_own[g] in lanes 0-15 and step s_other[g] in
// lanes 16-31, so for s_own[g] lanes 16-31 take the group from lanes 0-15 and for s_other[g] the other way around.
template <ggml_type type> struct mmdq_moe_map {
    static constexpr int s_own[2]   = {0, 2};
    static constexpr int s_other[2] = {1, 3};
};

template <> struct mmdq_moe_map<GGML_TYPE_Q6_K> {
    static constexpr int s_own[2]   = {0, 1};
    static constexpr int s_other[2] = {2, 3};
};

template <> struct mmdq_moe_map<GGML_TYPE_Q5_1> : mmdq_moe_map<GGML_TYPE_Q6_K> {};

// glu: waves [0, NW/2) compute gate rows, waves [NW/2, NW) the same up rows, dst_h = half(silu(gate) * up)
template <ggml_type type, int NT, int NW, bool glu>
__launch_bounds__(32*NW, 1)
static __global__ void mul_mat_dq_moe(
        const char * __restrict__ x, const half * __restrict__ y, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int64_t stride_row_x, const int64_t stride_col_dst, const mmdq_ids_args ids,
        const mmdq_epi_args epi) {
#if (defined(GGML_USE_HIP) && defined(RDNA3_5))
    constexpr int NWR = glu ? NW/2 : NW; // waves per 16-row group
    static_assert(!glu || (NW % 2 == 0 && 16*NT*16*NWR*sizeof(float) <= 16*NT*(MMDQ_MOE_KC + MMDQ_PAD)*sizeof(half)), "bad glu config");
    constexpr int TMAX     = 16*NT;
    constexpr int LDK      = MMDQ_MOE_KC + MMDQ_PAD;
    constexpr int nthreads = 32*NW;
    constexpr int nload    = TMAX*(MMDQ_MOE_KC/8)/nthreads; // uint4 of activations per thread and chunk
    static_assert(nload*nthreads == TMAX*(MMDQ_MOE_KC/8), "bad activation tile");

    alignas(16) __shared__ half sy[TMAX*LDK];
    __shared__ int  s_rows[TMAX];

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int wave = tid / 32;
    const int h    = lane / 16;

    // blockIdx.x: row block, blockIdx.y: tile_spec entry, so that the blocks reading the same activations run close together in time
    const ggml_cuda_mm_id_tile_spec ts = ids.tile_spec[blockIdx.y];
    const int ntok = ts.col_high - ts.col_low;
    if (ntok <= 0) {
        return;
    }
    const int lo     = ts.expert;
    const int t0     = ts.col_low;
    const int ntiles = (ntok + 15)/16;
    for (int t = tid; t < TMAX; t += nthreads) {
        s_rows[t] = t < ntok ? ids.ids_src1[t0 + t] : -1;
    }

    const bool is_up = glu && wave >= NWR;
    const int o = blockIdx.x*16*NWR + (wave % NWR)*16 + lane % 16;
    const char * xrow = (is_up ? epi.x_up : x) + lo*ids.stride_expert_x + min(o, nrows_x - 1)*stride_row_x;

    mmdq_float8_t acc[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        acc[i] = mmdq_float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    // the weights and activations of the next chunk are loaded to registers while the current chunk is used
    mmdq_u32x4_t ry[nload];
    mmdq_raw<type> raw[2];
    mmdq_raw<type> raw_next[2];

#define MMDQ_MOE_LOAD_Y(KC_ARG) do { \
        const int _kc = (KC_ARG); \
        _Pragma("unroll") \
        for (int i = 0; i < nload; ++i) { \
            const int idx = tid + i*nthreads; \
            const int t   = idx / (MMDQ_MOE_KC/8); \
            const int c   = idx % (MMDQ_MOE_KC/8); \
            const int row = s_rows[t]; \
            ry[i] = row >= 0 && _kc + 8*c < ncols_x ? *(const mmdq_u32x4_t *) (y + (int64_t) row*ncols_x + _kc + 8*c) : mmdq_u32x4_t{0, 0, 0, 0}; \
        } \
    } while (0)
#define MMDQ_MOE_STORE_Y() do { \
        _Pragma("unroll") \
        for (int i = 0; i < nload; ++i) { \
            const int idx = tid + i*nthreads; \
            *(mmdq_u32x4_t *) (sy + (idx / (MMDQ_MOE_KC/8))*LDK + 8*(idx % (MMDQ_MOE_KC/8))) = ry[i]; \
        } \
    } while (0)
#define MMDQ_MOE_LOAD_X(R_ARG, KC_ARG) do { \
        const int _kc = (KC_ARG); \
        _Pragma("unroll") \
        for (int j = 0; j < MMDQ_MOE_KC/64; ++j) { \
            const int k = _kc + 64*j; \
            if (k < ncols_x) { \
                mmdq_load((R_ARG)[j], xrow, k/QK_K, k % QK_K, h); \
            } \
        } \
    } while (0)

    __syncthreads(); // s_rows
    MMDQ_MOE_LOAD_X(raw, 0);
    MMDQ_MOE_LOAD_Y(0);
    MMDQ_MOE_STORE_Y();
    __syncthreads();

    for (int kc = 0; kc < ncols_x; kc += MMDQ_MOE_KC) {
        const bool has_next = kc + MMDQ_MOE_KC < ncols_x;
        if (has_next) {
            MMDQ_MOE_LOAD_X(raw_next, kc + MMDQ_MOE_KC);
            MMDQ_MOE_LOAD_Y(kc + MMDQ_MOE_KC);
        }

#pragma unroll
        for (int j = 0; j < MMDQ_MOE_KC/64; ++j) {
            const int k0 = kc + 64*j;
            if (k0 >= ncols_x) {
                break; // K is a multiple of 64, only the last chunk can be partial
            }

            uint32_t w[16];
            mmdq_dequant(raw[j], k0 % QK_K, h, w);

            // B fragments of the 4 16-K steps
            mmdq_half16_t B[4];
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                uint32_t b_own[8];
                uint32_t b_other[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t wo = w[8*g + i];
                    const uint32_t wx = __builtin_amdgcn_permlanex16(wo, wo, 0x76543210u, 0xfedcba98u, false, false);
                    b_own[i]   = h == 0 ? wo : wx;
                    b_other[i] = h == 0 ? wx : wo;
                }
                memcpy(&B[mmdq_moe_map<type>::s_own[g]],   b_own,   sizeof(B[0]));
                memcpy(&B[mmdq_moe_map<type>::s_other[g]], b_other, sizeof(B[0]));
            }

#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (i < ntiles) {
#pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        const uint4 * src = (const uint4 *) (sy + (16*i + lane % 16)*LDK + 64*j + 16*st);
                        uint4 tmp[2] = {src[0], src[1]};
                        mmdq_half16_t A;
                        memcpy(&A, tmp, sizeof(A));
                        acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B[st], acc[i]);
                    }
                }
                // keep the A loads of a tile next to its WMMAs, hoisting all of them costs too many VGPRs
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        if (has_next) {
#pragma unroll
            for (int j = 0; j < MMDQ_MOE_KC/64; ++j) {
                raw[j] = raw_next[j];
            }
            __syncthreads();
            MMDQ_MOE_STORE_Y();
#undef MMDQ_MOE_LOAD_Y
#undef MMDQ_MOE_STORE_Y
#undef MMDQ_MOE_LOAD_X
            __syncthreads();
        }
    }

    // acc element l of a lane: token 2*l + lane/16, output row lane % 16
    if constexpr (glu) {
        // the up waves pass their results to the gate waves through LDS
        float * s_up = (float *) sy;
        __syncthreads();
        if (is_up) {
#pragma unroll
            for (int i = 0; i < NT; ++i) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    s_up[(16*i + 2*l + h)*16*NWR + (wave - NWR)*16 + lane % 16] = acc[i][l];
                }
            }
        }
        __syncthreads();
        if (is_up || o >= nrows_x) {
            return;
        }
#pragma unroll
        for (int i = 0; i < NT; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int t = 16*i + 2*l + h;
                if (t < ntok) {
                    const float up = s_up[t*16*NWR + wave*16 + lane % 16];
                    epi.dst_h[ids.ids_dst[t0 + t]*stride_col_dst + o] = __float2half(ggml_cuda_op_silu_single(acc[i][l]) * up);
                }
            }
        }
        return;
    }
    if (o >= nrows_x) {
        return;
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int t = 16*i + 2*l + h;
            if (t < ntok) {
                dst[ids.ids_dst[t0 + t]*stride_col_dst + o] = acc[i][l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, dst, ncols_x, nrows_x, stride_row_x, stride_col_dst, ids, epi);
    NO_DEVICE_CODE;
#endif // (defined(GGML_USE_HIP) && defined(RDNA3_5))
}

static int mmdq_env_int(const char * name, const int def) {
    const char * env = getenv(name);
    return env != nullptr ? atoi(env) : def;
}

static bool mmdq_env_flag(const char * name, const bool def = false) {
    return mmdq_env_int(name, def ? 1 : 0) != 0;
}

static int mmdq_swizzle_cfg() {
    // GGML_CUDA_MMDQ_SWIZZLE=n (default 4): the workers go through all rows for n token tiles, then for the next n
    static const int swizzle = std::max(1, mmdq_env_int("GGML_CUDA_MMDQ_SWIZZLE", 4));
    return swizzle;
}

static int mmdq_moe_cfg() {
    // up to 96 tokens of one expert per block was the best or close to the best on every measured shape (gfx1151)
    static const int cfg = mmdq_env_int("GGML_CUDA_MMDQ_MOE_CFG", 2);
    return cfg;
}

static int mmdq_moe_nt() {
    switch (mmdq_moe_cfg()) {
        case 1: return 2;
        case 2: return 6;
        case 3: return 8;
        default: GGML_ABORT("bad mmdq moe config %d", mmdq_moe_cfg());
    }
}

template <ggml_type type, int NT, int NW, bool glu>
static void mul_mat_dq_moe_launch(
        const char * x, const half * y, float * dst, const int ncols_x, const int nrows_x, const int ntj,
        const int64_t stride_row_x, const int64_t stride_col_dst, const mmdq_ids_args & ids, const mmdq_epi_args & epi, cudaStream_t stream) {
    constexpr int rows_per_block = 16*(glu ? NW/2 : NW);
    const dim3 grid((nrows_x + rows_per_block - 1)/rows_per_block, ntj, 1);
    mul_mat_dq_moe<type, NT, NW, glu><<<grid, 32*NW, 0, stream>>>(x, y, dst, ncols_x, nrows_x, stride_row_x, stride_col_dst, ids, epi);
}

// HIP counts WGPs on RDNA; the LDS of one WGP holds the tiles of two workers, one per CU
static int mmdq_num_workers(const int device) {
    static const int per_wgp = std::max(1, mmdq_env_int("GGML_CUDA_MMDQ_WORKERS_PER_WGP", 2));
    return std::min(per_wgp*ggml_cuda_info().devices[device].nsm, MMDQ_MAX_WORKERS);
}

// context that runs the current dense matmul, for the partial sums and flags of the workers
static thread_local ggml_backend_cuda_context * mmdq_ctx = nullptr;

// Weights that are not quantized: image encoders, where the other order of the sums with partly filled tiles can change a few very sensitive tokens
static constexpr bool mmdq_can_use_part(const ggml_type type) {
    return type != GGML_TYPE_F16 && type != GGML_TYPE_BF16 && type != GGML_TYPE_F32;
}

// Skip the empty part of the last token tiles? Only pays off if it is a large part of the matmul: measured with 64 to 1024 tokens.
// Tiles with 256 tokens gain nothing, there the weights take most of the time.
static bool mmdq_use_part(const int64_t ncols_x, const int64_t nrows_x, const int ncols_y, const int bt) {
    static const bool enabled = mmdq_env_flag("GGML_CUDA_MMDQ_PART", true);
    if (!enabled || bt != 128 || ncols_y % bt == 0 || ncols_y/bt + (ncols_y % bt + 15)/16 >= 8) {
        return false;
    }
    // the workers divide their work with 32 bit arithmetic
    const int64_t tiles_o = 2*nrows_x/64 + 1; // smallest tile, GLU
    const int64_t steps   = ncols_x/MMDQ_BK + 1;
    return (tiles_o + MMDQ_MAX_WORKERS)*steps*(128/16 + MMDQ_TAIL_COST)*MMDQ_MAX_WORKERS <= UINT32_MAX;
}

template <ggml_type type, int out, int BT, int BO, int NWT, int NWO, bool PART>
static void mul_mat_dq_launch_add(const mmdq_worker_args & args, cudaStream_t stream) {
    constexpr int nthreads = 32*NWT*NWO;
    if constexpr (out == MMDQ_OUT_NONE) {
        switch ((args.epi.bias ? 1 : 0) | (args.epi.res ? 2 : 0)) {
            case 1: mul_mat_dq<type, 0, 1, BT, BO, NWT, NWO, PART><<<args.nworkers, nthreads, 0, stream>>>(args); return;
            case 2: mul_mat_dq<type, 0, 2, BT, BO, NWT, NWO, PART><<<args.nworkers, nthreads, 0, stream>>>(args); return;
            case 3: mul_mat_dq<type, 0, 3, BT, BO, NWT, NWO, PART><<<args.nworkers, nthreads, 0, stream>>>(args); return;
            default: break;
        }
    }
    if constexpr (out == MMDQ_OUT_F16_ROWS) {
        if (args.epi.bias) {
            mul_mat_dq<type, out, 1, BT, BO, NWT, NWO, PART><<<args.nworkers, nthreads, 0, stream>>>(args);
            return;
        }
    }
    mul_mat_dq<type, out, 0, BT, BO, NWT, NWO, PART><<<args.nworkers, nthreads, 0, stream>>>(args);
}

template <ggml_type type, int out, int BT, int BO, int NWT, int NWO>
static void mul_mat_dq_launch(
        const char * x, const half * y, float * dst, const int ncols_x, const int nrows_x, const int ncols_y,
        const int64_t stride_row_x, const int64_t stride_col_dst, const mmdq_epi_args & epi, cudaStream_t stream, const int64_t stride_col_y) {
    GGML_ASSERT(mmdq_ctx != nullptr);
    constexpr int rows_per_tile = mmdq_is_glu(out) ? BO/2 : BO;
    const int ntiles = ((ncols_y + BT - 1)/BT)*((nrows_x + rows_per_tile - 1)/rows_per_tile);
    const int nsteps = (ncols_x + MMDQ_BK - 1)/MMDQ_BK;
    const bool part_tile = mmdq_can_use_part(type) && mmdq_use_part(ncols_x, nrows_x, ncols_y, BT);
    const int ncu    = mmdq_num_workers(mmdq_ctx->device);
    // at least 4 steps per worker
    const int nworkers = (int) std::min<int64_t>(ncu, std::max<int64_t>(1, (int64_t) ntiles*nsteps/4));

    uint32_t * & flags = mmdq_ctx->mmdq_flags[mmdq_ctx->curr_stream_no];
    if (flags == nullptr) {
        CUDA_CHECK(cudaMalloc(&flags, MMDQ_MAX_WORKERS*sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(flags, 0, MMDQ_MAX_WORKERS*sizeof(uint32_t)));
    }
    ggml_cuda_pool_alloc<float> part(mmdq_ctx->pool());
    if (part_tile || ntiles % nworkers != 0) {
        part.alloc((size_t) nworkers*BT*BO);
    }
    const mmdq_worker_args args = { x, y, dst, part.ptr, flags, ncols_x, nrows_x, ncols_y, nworkers, mmdq_swizzle_cfg(),
        stride_row_x, stride_col_dst, stride_col_y, epi };

    static const bool log_route = mmdq_env_flag("GGML_CUDA_MMDQ_LOG_ROUTE");
    if (log_route) {
        GGML_LOG_INFO("mmdq: type=%s out=%d k=%d m=%d n=%d tile=%dx%d tiles=%d workers=%d\n",
            ggml_type_name(type), out, ncols_x, nrows_x, ncols_y, BT, BO, ntiles, nworkers);
    }
    if constexpr (BT == 128 && mmdq_can_use_part(type)) {
        if (part_tile) {
            mul_mat_dq_launch_add<type, out, BT, BO, NWT, NWO, true>(args, stream);
            return;
        }
    }
    mul_mat_dq_launch_add<type, out, BT, BO, NWT, NWO, false>(args, stream);
}

struct mmdq_tile_cfg {
    int   bt;
    int   bo;
    float rate; // relative speed on large matmuls
};

// measured on gfx1151 with Q4_K, K = 2048 and 11008
static constexpr mmdq_tile_cfg mmdq_tile_cfgs[4] = {
    { 256, 128, 1.00f },
    { 128, 256, 0.98f },
    { 128, 128, 0.94f },
    { 128,  64, 0.79f },
};

static float mmdq_tile_time(const mmdq_tile_cfg & c, const float tiles_t, const int ncols_x, const int rows, const int ncu) {
    const float ntiles = tiles_t*((rows + c.bo - 1)/c.bo);
    const float area   = (float) c.bt*c.bo;
    float t = 2.0f*ntiles*area*ncols_x/(c.rate*37e6f); // us
    if (ntiles < ncu) {
        t += (ncu/ntiles)*area*8.0f/100e3f; // write + read of the partial sums of one tile
    }
    return t;
}

static int mmdq_pick_tile(const int ncols_x, const int nrows_x, const int ncols_y, const bool glu, const int ncu, const int first, const bool can_use_part = true,
        float * time = nullptr) {
    int   best   = first;
    float best_t = 0.0f;
    for (int i = first; i < 4; ++i) {
        mmdq_tile_cfg c = mmdq_tile_cfgs[i];
        if (i == 1 && can_use_part && (glu || ncols_x >= 4096)) {
            c.rate = 0.955f; // measured with quantized weights and 280 to 1920 tokens
        }
        const int   rows   = glu ? 2*nrows_x : nrows_x;
        const float tiles_t = can_use_part && mmdq_use_part(ncols_x, nrows_x, ncols_y, c.bt) ?
            ncols_y/c.bt + (float) ((ncols_y % c.bt + 15)/16 + MMDQ_TAIL_COST)/(c.bt/16 + MMDQ_TAIL_COST) :
            (ncols_y + c.bt - 1)/c.bt;
        const float t = mmdq_tile_time(c, tiles_t, ncols_x, rows, ncu);
        if (i == first || t < best_t) {
            best   = i;
            best_t = t;
        }
    }
    if (time) {
        *time = best_t;
    }
    return best;
}

// The last tokens can run in a second kernel with tiles of 160 or 192 tokens, if the tiles above leave too much of their last token tile empty.
// The tokens before them are a multiple of 256, or none.
static constexpr mmdq_tile_cfg mmdq_tile_cfgs_last[2] = {
    { 160, 128, 0.95f },
    { 192, 128, 0.96f },
};

struct mmdq_last_tiles {
    int n   = 0; // tokens, 0: no second kernel
    int cfg = 0;
};

static mmdq_last_tiles mmdq_pick_last_tiles(const int ncols_x, const int nrows_x, const int ncols_y, const bool glu, const int ncu) {
    static const bool enabled = mmdq_env_flag("GGML_CUDA_MMDQ_LAST_TILE", true);
    mmdq_last_tiles res;
    const int rest = ncols_y % 256;
    if (!enabled || rest == 0 || rest > 192) {
        return res;
    }
    const int rows = glu ? 2*nrows_x : nrows_x;
    float     best = 0.0f;
    mmdq_pick_tile(ncols_x, nrows_x, ncols_y, glu, ncu, 0, true, &best);
    for (int n_main = ncols_y - rest; n_main >= 0; n_main -= 256) {
        // the second kernel starts when the first one is done
        const float t_main = n_main > 0 ? mmdq_tile_time(mmdq_tile_cfgs[0], n_main/256, ncols_x, rows, ncu) + 10.0f : 0.0f;
        for (int i = 0; i < 2; ++i) {
            const mmdq_tile_cfg & c = mmdq_tile_cfgs_last[i];
            const int   n = ncols_y - n_main;
            const float t = t_main + mmdq_tile_time(c, (n + c.bt - 1)/c.bt, ncols_x, rows, ncu);
            if (t < best) {
                best    = t;
                res.n   = n;
                res.cfg = i;
            }
        }
    }
    return res;
}

template <ggml_type type, int glu>
static void mul_mat_dq_switch(
        const char * x, const half * y, float * dst, const int ncols_x, const int nrows_x, const int ncols_y,
        const int64_t stride_row_x, const int64_t stride_col_dst, const mmdq_epi_args & epi, cudaStream_t stream, int64_t stride_col_y = 0) {
    if (stride_col_y == 0) {
        stride_col_y = ncols_x;
    }
    // GGML_CUDA_MMDQ_CFG=0-3 forces one tile shape
    static const int cfg_env = mmdq_env_int("GGML_CUDA_MMDQ_CFG", -1);
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) {
        const mmdq_last_tiles last = cfg_env >= 0 ? mmdq_last_tiles() :
            mmdq_pick_last_tiles(ncols_x, nrows_x, ncols_y, mmdq_is_glu(glu), mmdq_num_workers(mmdq_ctx->device));
        if (last.n > 0) {
            const int64_t n_main = ncols_y - last.n;
            if (n_main > 0) {
                mul_mat_dq_switch<type, glu>(x, y, dst, ncols_x, nrows_x, n_main, stride_row_x, stride_col_dst, epi, stream, stride_col_y);
            }
            mmdq_epi_args epi_last = epi;
            if (glu == MMDQ_OUT_F16_ROWS) {
                epi_last.dst_rows += n_main;
            } else if (epi.dst_h) {
                epi_last.dst_h += n_main*stride_col_dst;
            }
            if (epi.res) {
                epi_last.res += n_main*epi.stride_col_res;
            }
            const half * y_last   = y + n_main*stride_col_y;
            float      * dst_last = dst ? dst + n_main*stride_col_dst : nullptr;
            if (last.cfg == 0) {
                mul_mat_dq_launch<type, glu, 160, 128, 2, 4>(x, y_last, dst_last, ncols_x, nrows_x, last.n, stride_row_x, stride_col_dst, epi_last, stream, stride_col_y);
            } else {
                mul_mat_dq_launch<type, glu, 192, 128, 4, 2>(x, y_last, dst_last, ncols_x, nrows_x, last.n, stride_row_x, stride_col_dst, epi_last, stream, stride_col_y);
            }
            return;
        }
    }
    // the raw F32 rows of the larger tiles do not fit into the registers
    constexpr int first = type == GGML_TYPE_F32 ? 2 : 0;
    const int cfg = std::max(first, cfg_env >= 0 ? cfg_env : mmdq_pick_tile(ncols_x, nrows_x, ncols_y, mmdq_is_glu(glu), mmdq_num_workers(mmdq_ctx->device), first,
        mmdq_can_use_part(type)));
#define MMDQ_CASE(id, BT, BO, NWT, NWO) case id: mul_mat_dq_launch<type, glu, BT, BO, NWT, NWO>(x, y, dst, ncols_x, nrows_x, ncols_y, stride_row_x, stride_col_dst, epi, stream, stride_col_y); break
    if constexpr (first == 0) {
        switch (cfg) {
            MMDQ_CASE(0, 256, 128, 4, 2);
            MMDQ_CASE(1, 128, 256, 2, 4);
            default: break;
        }
    }
    switch (cfg) {
        case 0:
        case 1: break;
        MMDQ_CASE(2, 128, 128, 2, 4);
        MMDQ_CASE(3, 128,  64, 2, 2);
        default: GGML_ABORT("bad mmdq config %d", cfg);
    }
#undef MMDQ_CASE
}

template <int glu = 0>
static void mul_mat_dq_switch_type(
        const ggml_type type, const char * x, const half * y, float * dst, const int ncols_x, const int nrows_x, const int ncols_y,
        const int64_t stride_row_x, const int64_t stride_col_dst, cudaStream_t stream, const mmdq_epi_args & epi = {}, const int64_t stride_col_y = 0) {
    switch (type) {
        case GGML_TYPE_Q4_K:
            mul_mat_dq_switch<GGML_TYPE_Q4_K, glu>(x, y, dst, ncols_x, nrows_x, ncols_y, stride_row_x, stride_col_dst, epi, stream, stride_col_y);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_dq_switch<GGML_TYPE_Q6_K, glu>(x, y, dst, ncols_x, nrows_x, ncols_y, stride_row_x, stride_col_dst, epi, stream, stride_col_y);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_dq_switch<GGML_TYPE_Q4_0, glu>(x, y, dst, ncols_x, nrows_x, ncols_y, stride_row_x, stride_col_dst, epi, stream, stride_col_y);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_dq_switch<GGML_TYPE_IQ4_NL, glu>(x, y, dst, ncols_x, nrows_x, ncols_y, stride_row_x, stride_col_dst, epi, stream, stride_col_y);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_dq_switch<GGML_TYPE_IQ4_XS, glu>(x, y, dst, ncols_x, nrows_x, ncols_y, stride_row_x, stride_col_dst, epi, stream, stride_col_y);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_dq_switch<GGML_TYPE_Q5_0, glu>(x, y, dst, ncols_x, nrows_x, ncols_y, stride_row_x, stride_col_dst, epi, stream, stride_col_y);
            break;
        case GGML_TYPE_F32:
            if constexpr (!glu) {
                mul_mat_dq_switch<GGML_TYPE_F32, 0>(x, y, dst, ncols_x, nrows_x, ncols_y, stride_row_x, stride_col_dst, epi, stream, stride_col_y);
                break;
            }
            [[fallthrough]];
        case GGML_TYPE_Q5_K:
            if constexpr (!glu) {
                mul_mat_dq_switch<GGML_TYPE_Q5_K, 0>(x, y, dst, ncols_x, nrows_x, ncols_y, stride_row_x, stride_col_dst, epi, stream, stride_col_y);
                break;
            }
            [[fallthrough]];
        case GGML_TYPE_Q8_0:
            if constexpr (!glu) {
                mul_mat_dq_switch<GGML_TYPE_Q8_0, 0>(x, y, dst, ncols_x, nrows_x, ncols_y, stride_row_x, stride_col_dst, epi, stream, stride_col_y);
                break;
            }
            [[fallthrough]];
        default:
            GGML_ABORT("unsupported type for mmdq: %s", ggml_type_name(type));
    }
}

// checks shared by MUL_MAT and MUL_MAT_ID
static bool mmdq_supported_shape(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (ggml_prec_get_acc(dst) != GGML_PREC_UNDEFINED && ggml_prec_get_acc(dst) != GGML_PREC_F32) ||
            ggml_prec_get_src(dst, 1) != GGML_PREC_UNDEFINED ||
            (src0->type == GGML_TYPE_F32 && (ggml_prec_get_acc(dst) == GGML_PREC_F32 || ggml_prec_get_src(dst, 0) != GGML_PREC_UNDEFINED)) ||
            (dst->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(dst, 1) != 0) ||
            getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") != nullptr) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) || !ggml_is_contiguous(src1) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    // Q4_K/Q5_K/F32 rows are read with 16 byte loads, IQ4_XS rows with 8 byte loads, the other types with 2 byte loads (Q5_1 is checked by the caller)
    const size_t align = src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_F32 ? 16 : src0->type == GGML_TYPE_IQ4_XS ? 8 : 1;
    if ((uintptr_t) src0->data % align != 0 || src0->nb[1] % align != 0 || src0->nb[2] % align != 0) {
        return false;
    }
    return src0->ne[1] <= INT_MAX && src1->ne[1]*src1->ne[2] <= INT_MAX;
}

static bool mmdq_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    static const bool enabled = mmdq_env_flag("GGML_CUDA_MMDQ", true);
    return enabled && mmdq_supported_shape(src0, src1, dst, cc);
}

bool ggml_cuda_should_use_mmdq(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    static const bool no_q6k    = mmdq_env_flag("GGML_CUDA_MMDQ_NO_Q6K");
    // below these batch sizes mmq is as fast for Q4_K; for Q6_K mmq is slower at any batch size
    static const int  min_batch_q4_K = mmdq_env_int("GGML_CUDA_MMDQ_MIN_BATCH", 64);
    static const int  min_batch_q6_K = mmdq_env_int("GGML_CUDA_MMDQ_MIN_BATCH", 32);
    static const bool q8_0           = mmdq_env_flag("GGML_CUDA_MMDQ_Q8_0", true);
    static const int  min_batch_q8_0 = mmdq_env_int("GGML_CUDA_MMDQ_Q8_0_MIN_BATCH", 96);

    if (!mmdq_supported(src0, src1, dst, cc)) {
        return false;
    }
    if (ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc) || ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1])) {
        return false;
    }
    static const bool q5_K           = mmdq_env_flag("GGML_CUDA_MMDQ_Q5_K", true);
    static const bool q5_0           = mmdq_env_flag("GGML_CUDA_MMDQ_Q5_0", true);
    static const bool q4_0           = mmdq_env_flag("GGML_CUDA_MMDQ_Q4_0", true);
    static const bool f32            = mmdq_env_flag("GGML_CUDA_MMDQ_F32", true);
    static const bool iq4            = mmdq_env_flag("GGML_CUDA_MMDQ_IQ4", true);
    const bool is_iq4  = src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_IQ4_NL;
    const bool is_q8_0 = src0->type == GGML_TYPE_Q8_0;
    const bool is_q5_0 = src0->type == GGML_TYPE_Q5_0;
    const bool is_q4_0 = src0->type == GGML_TYPE_Q4_0;
    const bool is_q5_K = src0->type == GGML_TYPE_Q5_K;
    const bool is_f32  = src0->type == GGML_TYPE_F32;
    if (src0->type != GGML_TYPE_Q4_K && (src0->type != GGML_TYPE_Q6_K || no_q6k) &&
            (!is_q8_0 || !q8_0) && (!is_q5_0 || !q5_0) && (!is_q4_0 || !q4_0) && (!is_q5_K || !q5_K) && (!is_f32 || !f32) && (!is_iq4 || !iq4)) {
        return false;
    }
    // these types are read in steps of 64 values
    if ((is_q8_0 || is_q5_0 || is_q4_0 || is_f32 || is_iq4) && src0->ne[0] % 64 != 0) {
        return false;
    }
    // GGML_CUDA_MMDQ_FEW_ROWS=N (default 256, 0 to disable): allow matmuls with up to N output rows from 64 tokens
    static const int few_rows = mmdq_env_int("GGML_CUDA_MMDQ_FEW_ROWS", 256);
    if (few_rows > 0 && src0->ne[1] <= few_rows && src1->ne[1] >= 64) {
        return src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1;
    }
    const int min_batch = is_q8_0 ? min_batch_q8_0 : src0->type == GGML_TYPE_Q4_K ? min_batch_q4_K : min_batch_q6_K;
    if (src1->ne[1] < min_batch) {
        return false;
    }
    // too few output tiles to fill the GPU. mmq is slower for Q8_0 than for the other types, measured with 512 rows and more
    if (is_q8_0 ? src0->ne[1] < 512 : src0->ne[1] < 1024 && src1->ne[1] < 512) {
        return false;
    }
    return src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1;
}

static bool mmdq_moe_enabled() {
    static const bool enabled = mmdq_env_flag("GGML_CUDA_MMDQ_MOE", true);
    return enabled;
}

bool ggml_cuda_should_use_mmdq_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc) {
    static const int  min_batch_moe = mmdq_env_int("GGML_CUDA_MMDQ_MOE_MIN_BATCH", 16);
    static const bool mmdq_moe_all  = mmdq_env_flag("GGML_CUDA_MMDQ_MOE_ALL"); // skip the shape rules, for tests

    const bool moe = mmdq_moe_enabled();
    if (!moe || !mmdq_supported_shape(src0, src1, dst, cc)) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K && (!moe || src0->type != GGML_TYPE_Q5_1)) {
        return false;
    }
    // Q5_1 is read in steps of 64 values with 8 byte loads
    if (src0->type == GGML_TYPE_Q5_1 && (src0->ne[0] % 64 != 0 || (uintptr_t) src0->data % 8 != 0 || src0->nb[1] % 8 != 0 || src0->nb[2] % 8 != 0)) {
        return false;
    }
    // src1: [K, n_expert_used or 1, n_tokens], dst: [N, n_expert_used, n_tokens], one weight matrix per expert
    if (src1->ne[2] < min_batch_moe || src1->ne[3] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (moe && !mmdq_moe_all) {
        // measured on gfx1151: mmq is as fast or faster with < 16 tokens per expert on average, or < 32 for short K-quant rows
        const int64_t min_tokens_per_expert = src0->type != GGML_TYPE_Q5_1 && src0->ne[0] < 2048 ? 32 : 16;
        if (src1->ne[2]*ids->ne[0] < min_tokens_per_expert*src0->ne[2]) {
            return false;
        }
    }
    return ids->ne[0] == dst->ne[1] && src1->ne[2] == dst->ne[2];
}

// MUL_MAT_ID with the weight streaming kernel
template <bool glu = false>
static void mul_mat_dq_moe_switch(
        const ggml_type type, const char * x, const half * y, float * dst, const int ncols_x, const int nrows_x, const int ntj,
        const int64_t stride_row_x, const int64_t stride_col_dst, const mmdq_ids_args & ids, cudaStream_t stream,
        const mmdq_epi_args & epi = {}) {
    const int cfg = mmdq_moe_cfg();
#define MMDQ_MOE_CASE(NT, NW) \
    switch (type) { \
        case GGML_TYPE_Q4_K: mul_mat_dq_moe_launch<GGML_TYPE_Q4_K, NT, NW, glu>(x, y, dst, ncols_x, nrows_x, ntj, stride_row_x, stride_col_dst, ids, epi, stream); break; \
        case GGML_TYPE_Q5_K: mul_mat_dq_moe_launch<GGML_TYPE_Q5_K, NT, NW, glu>(x, y, dst, ncols_x, nrows_x, ntj, stride_row_x, stride_col_dst, ids, epi, stream); break; \
        case GGML_TYPE_Q6_K: mul_mat_dq_moe_launch<GGML_TYPE_Q6_K, NT, NW, glu>(x, y, dst, ncols_x, nrows_x, ntj, stride_row_x, stride_col_dst, ids, epi, stream); break; \
        case GGML_TYPE_Q5_1: mul_mat_dq_moe_launch<GGML_TYPE_Q5_1, NT, NW, glu>(x, y, dst, ncols_x, nrows_x, ntj, stride_row_x, stride_col_dst, ids, epi, stream); break; \
        default: GGML_ABORT("unsupported type for mmdq moe: %s", ggml_type_name(type)); \
    }
    switch (cfg) {
        case 1: MMDQ_MOE_CASE(2, 8); break;
        case 2: MMDQ_MOE_CASE(6, 8); break;
        case 3: MMDQ_MOE_CASE(8, 8); break;
        default: GGML_ABORT("bad mmdq moe config %d", cfg);
    }
#undef MMDQ_MOE_CASE
}

static bool mmdq_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    const size_t a_sz = a->buffer ? ggml_backend_buffer_get_alloc_size(a->buffer, a) : ggml_nbytes(a);
    const size_t b_sz = b->buffer ? ggml_backend_buffer_get_alloc_size(b->buffer, b) : ggml_nbytes(b);
    return a0 < b0 + b_sz && b0 < a0 + a_sz;
}

static bool mmdq_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
        t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

int64_t ggml_cuda_mmdq_row_stride(const ggml_backend_cuda_context & ctx, const int64_t ne0) {
    const ggml_cuda_row_pad_params & row_pad = ggml_cuda_info().devices[ctx.device].row_pad;
    const bool aliases = row_pad.pad > 0 && row_pad.pad % 16 == 0 && (ne0*sizeof(half)) % row_pad.alias_stride == 0;
    return aliases ? ne0 + (int64_t) (row_pad.pad/sizeof(half)) : ne0;
}

// packed F32 rows to padded 16-bit rows, consecutive threads work on consecutive memory
template <typename T>
static __global__ void mmdq_convert_padded(const float * __restrict__ x, T * __restrict__ y, const int ne0_4, const int nrows, const int stride) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (int64_t) ne0_4*nrows) {
        return;
    }
    const int row = (int) (i/ne0_4);
    const int col = (int) (i - (int64_t) row*ne0_4);
    const float4 v = ((const float4 *) x)[i];
    struct alignas(4*sizeof(T)) vec4 { T v[4]; } out;
    out.v[0] = ggml_cuda_cast<T>(v.x);
    out.v[1] = ggml_cuda_cast<T>(v.y);
    out.v[2] = ggml_cuda_cast<T>(v.z);
    out.v[3] = ggml_cuda_cast<T>(v.w);
    ((vec4 *) (y + (int64_t) row*stride))[col] = out;
}

void ggml_cuda_mmdq_convert_16bit(ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_type type, void * dst, const int64_t stride) {
    const int64_t ne0   = src->ne[0];
    const int64_t nrows = ggml_nrows(src);
    if (stride != ne0) {
        GGML_ASSERT(ggml_cuda_can_convert_rows_padded(src->type, src->data, ne0, ne0, stride));
        const int64_t nblocks = (ne0/4*nrows + 255)/256;
        if (type == GGML_TYPE_BF16) {
            mmdq_convert_padded<<<nblocks, 256, 0, ctx.stream()>>>((const float *) src->data, (nv_bfloat16 *) dst, (int) ne0/4, (int) nrows, (int) stride);
        } else {
            mmdq_convert_padded<<<nblocks, 256, 0, ctx.stream()>>>((const float *) src->data, (half *) dst, (int) ne0/4, (int) nrows, (int) stride);
        }
    } else if (type == GGML_TYPE_BF16) {
        ggml_get_to_bf16_cuda(src->type)(src->data, (nv_bfloat16 *) dst, ne0*nrows, ctx.stream());
    } else {
        ggml_get_to_fp16_cuda(src->type)(src->data, (half *) dst, ne0*nrows, ctx.stream());
    }
}

// stride for the FP16 copy of src1: packed if the rows cannot be converted to padded ones
static int64_t mmdq_src1_stride(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    const int64_t ne0    = src1->ne[0];
    const int64_t stride = ggml_cuda_mmdq_row_stride(ctx, ne0);
    return ggml_cuda_can_convert_rows_padded(src1->type, src1->data, ne0, ne0, stride) ? stride : ne0;
}

bool ggml_cuda_mmdq_can_write_rows(const ggml_tensor * src0) {
    return src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q4_0;
}

void ggml_cuda_mul_mat_dq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const float * bias, const ggml_tensor * res, const int64_t * dst_rows) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    mmdq_ctx = &ctx;

    const int64_t stride_y = mmdq_src1_stride(ctx, src1);

    auto & shared = ctx.mmdq_src1;
    const bool use_shared = shared.src1 == src1 && shared.type == GGML_TYPE_F16 && ctx.curr_stream_no == 0;
    ggml_cuda_pool_alloc<half> src1_f16(ctx.pool());
    const half * y;
    if (use_shared) {
        if (!shared.buf) {
            shared.buf = std::make_unique<ggml_cuda_pool_alloc<half>>(ctx.pool(), stride_y*ne11);
            ggml_cuda_mmdq_convert_16bit(ctx, src1, GGML_TYPE_F16, shared.buf->get(), stride_y);
        }
        y = shared.buf->get();
    } else {
        src1_f16.alloc(stride_y*ne11);
        ggml_cuda_mmdq_convert_16bit(ctx, src1, GGML_TYPE_F16, src1_f16.get(), stride_y);
        y = src1_f16.get();
    }

    mmdq_epi_args epi = {nullptr, nullptr, bias};
    if (res) {
        epi.res            = (const float *) res->data;
        epi.stride_col_res = res->nb[1]/sizeof(float);
    }
    if (dst_rows) {
        GGML_ASSERT(dst->type == GGML_TYPE_F16 && !res);
        epi.dst_h    = (half *) dst->data;
        epi.dst_rows = dst_rows;
        const int64_t stride_dst = nb1/sizeof(half);
        switch (src0->type) {
            case GGML_TYPE_Q4_K: mul_mat_dq_switch<GGML_TYPE_Q4_K, MMDQ_OUT_F16_ROWS>((const char *) src0->data, y, nullptr, ne00, ne01, ne11, nb01, stride_dst, epi, stream, stride_y); break;
            case GGML_TYPE_Q6_K: mul_mat_dq_switch<GGML_TYPE_Q6_K, MMDQ_OUT_F16_ROWS>((const char *) src0->data, y, nullptr, ne00, ne01, ne11, nb01, stride_dst, epi, stream, stride_y); break;
            case GGML_TYPE_Q4_0: mul_mat_dq_switch<GGML_TYPE_Q4_0, MMDQ_OUT_F16_ROWS>((const char *) src0->data, y, nullptr, ne00, ne01, ne11, nb01, stride_dst, epi, stream, stride_y); break;
            default: GGML_ABORT("fatal error");
        }
    } else {
        mul_mat_dq_switch_type<0>(src0->type, (const char *) src0->data, y, (float *) dst->data, ne00, ne01, ne11,
            nb01, nb1/sizeof(float), stream, epi, stride_y);
    }

    if (use_shared && --shared.remaining <= 0) {
        ggml_cuda_mmdq_src1_release(ctx);
    }
}

template <ggml_type type>
static void mul_mat_dq_16bit(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * w_up, const void * y, const int64_t stride_y,
        const int64_t n, const ggml_unary_op act, const mmdq_epi_args & epi, float * dst, const int64_t stride_dst) {
    const char * x = (const char *) w->data;
    const half * h = (const half *) y;
    const int64_t k = w->ne[0];
    const int64_t m = w->ne[1];
    if (w_up && act == GGML_UNARY_OP_SILU) {
        mul_mat_dq_switch<type, MMDQ_OUT_SWIGLU_BIAS>(x, h, nullptr, k, m, n, w->nb[1], stride_dst, epi, ctx.stream(), stride_y);
    } else if (w_up) {
        mul_mat_dq_switch<type, MMDQ_OUT_GEGLU_BIAS>(x, h, nullptr, k, m, n, w->nb[1], stride_dst, epi, ctx.stream(), stride_y);
    } else if (!dst) {
        mul_mat_dq_switch<type, MMDQ_OUT_F16_BIAS>(x, h, nullptr, k, m, n, w->nb[1], stride_dst, epi, ctx.stream(), stride_y);
    } else if (act == GGML_UNARY_OP_GELU) {
        mul_mat_dq_switch<type, MMDQ_OUT_GELU_BIAS>(x, h, nullptr, k, m, n, w->nb[1], stride_dst, epi, ctx.stream(), stride_y);
    } else {
        mul_mat_dq_switch<type, MMDQ_OUT_NONE>(x, h, dst, k, m, n, w->nb[1], stride_dst, epi, ctx.stream(), stride_y);
    }
}

bool ggml_cuda_should_use_mmdq_16bit(const ggml_tensor * w, const int64_t n, const int cc) {
    static const bool enabled = mmdq_env_flag("GGML_CUDA_MMDQ_16BIT", true);
    static const int min_batch = mmdq_env_int("GGML_CUDA_MMDQ_16BIT_MIN_BATCH", 64);
    return enabled && GGML_CUDA_CC_IS_RDNA3_5(cc) && (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) && n >= min_batch &&
        ggml_is_contiguous_1(w) && w->ne[2] == 1 && w->ne[3] == 1;
}

void ggml_cuda_mul_mat_dq_16bit(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * w_up, const void * y, const int64_t stride_y,
        const int64_t n, const ggml_unary_op act, const float * bias, const float * bias_up, const float * res, void * dst, const int64_t stride_dst) {
    GGML_ASSERT(!w_up || (w_up->type == w->type && w_up->nb[1] == w->nb[1]));
    mmdq_epi_args epi = {};
    epi.x_up           = w_up ? (const char *) w_up->data : nullptr;
    epi.dst_h          = (half *) dst;
    epi.bias           = bias;
    epi.bias_up        = bias_up;
    epi.res            = res;
    epi.stride_col_res = w->ne[1];
    mmdq_ctx = &ctx;
    if (w->type == GGML_TYPE_BF16) {
        mul_mat_dq_16bit<GGML_TYPE_BF16>(ctx, w, w_up, y, stride_y, n, act, epi, (float *) dst, stride_dst);
    } else {
        mul_mat_dq_16bit<GGML_TYPE_F16>(ctx, w, w_up, y, stride_y, n, act, epi, (float *) dst, stride_dst);
    }
}

const half * ggml_cuda_mmdq_src1_get(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_type type, ggml_cuda_pool_alloc<half> & local, int64_t * stride) {
    *stride = mmdq_src1_stride(ctx, x);
    auto & shared = ctx.mmdq_src1;
    const size_t size = *stride*x->ne[1];
    if (shared.src1 == x && shared.type == type && ctx.curr_stream_no == 0) {
        if (!shared.buf) {
            shared.buf = std::make_unique<ggml_cuda_pool_alloc<half>>(ctx.pool(), size);
            ggml_cuda_mmdq_convert_16bit(ctx, x, type, shared.buf->get(), *stride);
        }
        return shared.buf->get();
    }
    local.alloc(size);
    ggml_cuda_mmdq_convert_16bit(ctx, x, type, local.get(), *stride);
    return local.get();
}

void ggml_cuda_mmdq_src1_done(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_type type) {
    auto & shared = ctx.mmdq_src1;
    if (shared.src1 == x && shared.type == type && ctx.curr_stream_no == 0 && --shared.remaining <= 0) {
        ggml_cuda_mmdq_src1_release(ctx);
    }
}

void ggml_cuda_mul_mat_dq_16bit(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const float * bias, const float * res, float * dst, half * dst16) {
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    mmdq_ctx = &ctx;
    {
        int64_t stride = 0;
        ggml_cuda_pool_alloc<half> local(ctx.pool());
        const half * y = ggml_cuda_mmdq_src1_get(ctx, x, w->type, local, &stride);
        if (dst16) {
            GGML_ASSERT(bias && !res);
            mmdq_epi_args epi = {};
            epi.dst_h = dst16;
            epi.bias  = bias;
            if (w->type == GGML_TYPE_BF16) {
                mul_mat_dq_16bit<GGML_TYPE_BF16>(ctx, w, nullptr, y, stride, x->ne[1], GGML_UNARY_OP_COUNT, epi, nullptr, mm->ne[0]);
            } else {
                mul_mat_dq_16bit<GGML_TYPE_F16>(ctx, w, nullptr, y, stride, x->ne[1], GGML_UNARY_OP_COUNT, epi, nullptr, mm->ne[0]);
            }
        } else {
            ggml_cuda_mul_mat_dq_16bit(ctx, w, nullptr, y, stride, x->ne[1], GGML_UNARY_OP_COUNT, bias, nullptr, res, dst, mm->ne[0]);
        }
    }
    ggml_cuda_mmdq_src1_done(ctx, x, w->type);
}

// type of the shared src1 that mm reads if it is a dense mmdq matmul, COUNT otherwise
static ggml_type mmdq_src1_type(const ggml_tensor * mm, const int cc) {
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    if (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) {
        return x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && ggml_is_contiguous(x) && ggml_cuda_should_use_mmdq_16bit(w, x->ne[1], cc) ? w->type : GGML_TYPE_COUNT;
    }
    return ggml_cuda_should_use_mmdq(w, x, mm, cc) ? GGML_TYPE_F16 : GGML_TYPE_COUNT;
}

void ggml_cuda_mmdq_src1_release(ggml_backend_cuda_context & ctx) {
    // a reader that did not use the shared rows has read a tensor that was never written
    GGML_ASSERT(!ctx.mmdq_src1.direct || ctx.mmdq_src1.remaining <= 0);
    ctx.mmdq_src1.direct    = false;
    ctx.mmdq_src1.buf.reset();
    ctx.mmdq_src1.src1      = nullptr;
    ctx.mmdq_src1.remaining = 0;
    ctx.mmdq_src1.last_idx  = -1;
}

void ggml_cuda_mmdq_src1_share(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const int max_j) {
    static const bool enabled = mmdq_env_flag("GGML_CUDA_MMDQ_SHARE_SRC1", true);
    if (ctx.mmdq_src1.src1 != nullptr && i > ctx.mmdq_src1.last_idx) {
        ggml_cuda_mmdq_src1_release(ctx);
    }
    const ggml_tensor * node = cgraph->nodes[i];
    if (!enabled || ctx.mmdq_src1.src1 != nullptr || ctx.curr_stream_no != 0 || node->op != GGML_OP_MUL_MAT ||
            (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_type type = mmdq_src1_type(node, cc);
    if (type == GGML_TYPE_COUNT || mmdq_tensors_overlap(node, node->src[1])) {
        return;
    }
    const int end_j = (max_j >= 0 && max_j < cgraph->n_nodes) ? max_j : cgraph->n_nodes;
    // users close by in the graph (attention Q/K/V with their norm/rope nodes in between)
    int n = 0;
    int last_idx = i;
    for (int j = i + 1; j < end_j && j <= i + 32; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (!mmdq_is_view_or_noop(t) && mmdq_tensors_overlap(t, node->src[1])) {
            break;
        }
        if (t->op == GGML_OP_MUL_MAT && t->src[1] == node->src[1] && mmdq_src1_type(t, cc) == type) {
            n++;
            last_idx = j;
        }
    }
    if (n > 0) {
        ctx.mmdq_src1.src1      = node->src[1];
        ctx.mmdq_src1.type      = type;
        ctx.mmdq_src1.remaining = n + 1;
        ctx.mmdq_src1.last_idx  = last_idx;
    }
}

half * ggml_cuda_mmdq_src1_begin_direct(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_type type, const int n_readers, const int last_idx, int64_t * stride) {
    GGML_ASSERT(ctx.mmdq_src1.src1 == nullptr && ctx.curr_stream_no == 0);
    *stride = mmdq_src1_stride(ctx, x);
    ctx.mmdq_src1.src1      = x;
    ctx.mmdq_src1.type      = type;
    ctx.mmdq_src1.remaining = n_readers;
    ctx.mmdq_src1.last_idx  = last_idx;
    ctx.mmdq_src1.direct    = true;
    ctx.mmdq_src1.buf       = std::make_unique<ggml_cuda_pool_alloc<half>>(ctx.pool(), *stride*x->ne[1]);
    return ctx.mmdq_src1.buf->get();
}

bool ggml_cuda_mmdq_direct_src1_enabled() {
    static const bool enabled = mmdq_env_flag("GGML_CUDA_MMDQ_DIRECT_SRC1", true);
    return enabled;
}

half * ggml_cuda_mmdq_src1_direct(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int idx, const int max_j, int64_t * stride) {
    const ggml_tensor * x = cgraph->nodes[idx];
    auto usable = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_is_contiguous(t);
    };
    if (!ggml_cuda_mmdq_direct_src1_enabled() || ctx.mmdq_src1.src1 != nullptr || ctx.curr_stream_no != 0 || x->view_src != nullptr || !usable(x)) {
        return nullptr;
    }
    const int cc    = ggml_cuda_info().devices[ctx.device].cc;
    const int end_j = std::min({cgraph->n_nodes, idx + 33, max_j});
    auto reads = [](const ggml_tensor * node, const ggml_tensor * t) {
        return std::find(node->src, node->src + GGML_MAX_SRC, t) != node->src + GGML_MAX_SRC;
    };

    int n_uses = ggml_node_get_use_count(cgraph, idx);
    int start  = idx + 1;
    if (n_uses == 1 && start < end_j && cgraph->nodes[start]->op == GGML_OP_RESHAPE && cgraph->nodes[start]->src[0] == x) {
        x      = cgraph->nodes[start];
        n_uses = ggml_node_get_use_count(cgraph, start);
        start++;
        if (!usable(x)) {
            return nullptr;
        }
    }

    int n = 0;
    int last_idx = -1;
    for (int j = start; j < end_j && n < n_uses; ++j) {
        const ggml_tensor * mm = cgraph->nodes[j];
        if (!reads(mm, x)) {
            continue;
        }
        if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != x || mm->src[0] == x || (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                !ggml_is_quantized(mm->src[0]->type) || ggml_get_src_scale(mm, 0) || !ggml_cuda_should_use_mmdq(mm->src[0], x, mm, cc)) {
            return nullptr;
        }
        // gate and up of a GLU: only if the GLU is fused by mmdq, other fusions read x
        for (int k = j + 1; k < cgraph->n_nodes && k <= j + 2; ++k) {
            const ggml_tensor * glu = cgraph->nodes[k];
            if (glu->op != GGML_OP_GLU || !reads(glu, mm)) {
                continue;
            }
            const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT };
            const int down = k + 1;
            if (down >= cgraph->n_nodes || ggml_get_src_scale(cgraph->nodes[down], 0) || !ggml_cuda_should_use_mmdq_glu(glu, cgraph->nodes[down], cc) ||
                    !ggml_can_fuse_subgraph(cgraph, k - 2, 4, ops, &down, 1)) {
                return nullptr;
            }
        }
        n++;
        last_idx = j;
    }
    if (n == 0 || n != n_uses) {
        return nullptr;
    }

    return ggml_cuda_mmdq_src1_begin_direct(ctx, x, GGML_TYPE_F16, n, last_idx, stride);
}

bool ggml_cuda_should_use_mmdq_glu(const ggml_tensor * glu, const ggml_tensor * down, int cc) {
    static const bool enabled = mmdq_env_flag("GGML_CUDA_MMDQ_GLU", true);
    static const bool geglu_enabled = mmdq_env_flag("GGML_CUDA_MMDQ_GEGLU", true);
    if (!enabled || glu->op != GGML_OP_GLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const ggml_glu_op activation = ggml_get_glu_op(glu);
    if (activation != GGML_GLU_OP_SWIGLU &&
            !(geglu_enabled && activation == GGML_GLU_OP_GEGLU && glu->src[0]->op == GGML_OP_MUL_MAT)) {
        return false;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (up == nullptr || gate->op != up->op || down->op != gate->op || down->src[1] != glu ||
            (gate->op != GGML_OP_MUL_MAT && (gate->op != GGML_OP_MUL_MAT_ID || !mmdq_moe_enabled()))) {
        return false;
    }
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * w_up   = up->src[0];
    if (gate->src[1] != up->src[1] || w_gate->type != w_up->type || w_gate->ne[0] != w_up->ne[0] || w_gate->ne[1] != w_up->ne[1] ||
            w_gate->ne[2] != w_up->ne[2] || w_gate->nb[1] != w_up->nb[1] || w_gate->nb[2] != w_up->nb[2]) {
        return false;
    }
    if (!ggml_are_same_shape(glu, gate) || !ggml_are_same_shape(gate, up) || !ggml_is_contiguous(glu) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(up)) {
        return false;
    }
    if (gate->op == GGML_OP_MUL_MAT) {
        return (w_gate->type == GGML_TYPE_Q4_K || w_gate->type == GGML_TYPE_Q6_K || w_gate->type == GGML_TYPE_Q5_0 || w_gate->type == GGML_TYPE_Q4_0 ||
                w_gate->type == GGML_TYPE_IQ4_XS || w_gate->type == GGML_TYPE_IQ4_NL) &&
            ggml_cuda_should_use_mmdq(w_gate, gate->src[1], gate, cc) && ggml_cuda_should_use_mmdq(w_up, up->src[1], up, cc) &&
            ggml_cuda_should_use_mmdq(down->src[0], glu, down, cc);
    }
    // down reads glu row (token, slot) = token*n_expert_used + slot, which is the ids_dst row of gate/up
    const ggml_tensor * ids = gate->src[2];
    return up->src[2] == ids && down->src[2] == ids && glu->ne[1] == ids->ne[0] && down->src[0]->ne[2] == w_gate->ne[2] &&
        ggml_cuda_should_use_mmdq_id(w_gate, gate->src[1], ids, gate, cc) && ggml_cuda_should_use_mmdq_id(w_up, up->src[1], ids, up, cc) &&
        ggml_cuda_should_use_mmdq_id(down->src[0], glu, ids, down, cc);
}

static void ggml_cuda_mul_mat_id_dq_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * down) {
    const ggml_tensor * w_gate = glu->src[0]->src[0];
    const ggml_tensor * w_up   = glu->src[1]->src[0];
    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * x      = glu->src[0]->src[1];
    const ggml_tensor * ids    = glu->src[0]->src[2];

    const int64_t n_experts     = w_gate->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_tokens      = x->ne[2];
    const int64_t n_rows        = n_tokens*n_expert_used;
    const int64_t n_ff          = w_gate->ne[1];

    cudaStream_t stream = ctx.stream();

    const int tile_width = 16*mmdq_moe_nt();
    const int ntj        = (n_rows + tile_width - 1)/tile_width + n_experts;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    const int si1  = ids->nb[1] / ggml_element_size(ids);
    const int sis1 = x->nb[2] / x->nb[1];
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
        n_experts, n_tokens, n_expert_used, x->ne[1], tile_width, si1, sis1, /*write_inverse =*/ false,
        down->data, down->ne[0], down->nb[1]/ggml_type_size(down->type), down->nb[2]/ggml_type_size(down->type), down->type, stream);
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_pool_alloc<half> x_f16(ctx.pool(), ggml_nelements(x));
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(x->data, x_f16.get(), ggml_nelements(x), stream);

    ggml_cuda_pool_alloc<half> h_f16(ctx.pool(), ggml_nelements(glu));
    const mmdq_ids_args args = {ids_src1.get(), ids_dst.get(), tile_spec.get(), (int64_t) w_gate->nb[2]};
    mul_mat_dq_moe_switch<true>(w_gate->type, (const char *) w_gate->data, x_f16.get(), nullptr, x->ne[0], n_ff, ntj,
        w_gate->nb[1], n_ff, args, stream, mmdq_epi_args{(const char *) w_up->data, h_f16.get(), nullptr});

    const mmdq_ids_args args_down = {ids_dst.get(), ids_dst.get(), tile_spec.get(), (int64_t) w_down->nb[2]};
    mul_mat_dq_moe_switch(w_down->type, (const char *) w_down->data, h_f16.get(), (float *) down->data, n_ff, w_down->ne[1], ntj,
        w_down->nb[1], down->nb[1]/sizeof(float), args_down, stream);
}

void ggml_cuda_mul_mat_dq_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, const ggml_tensor * down, ggml_tensor * dst, const ggml_tensor * res) {
    if (down->op == GGML_OP_MUL_MAT_ID) {
        GGML_ASSERT(dst == down && res == nullptr);
        ggml_cuda_mul_mat_id_dq_glu(ctx, glu, dst);
        return;
    }
    const ggml_tensor * w_gate = glu->src[0]->src[0];
    const ggml_tensor * w_up   = glu->src[1]->src[0];
    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * x      = glu->src[0]->src[1];

    const int64_t ne10 = x->ne[0];
    const int64_t ne11 = x->ne[1];
    const int64_t n_ff = w_gate->ne[1];

    cudaStream_t stream = ctx.stream();
    mmdq_ctx = &ctx;

    const int64_t stride_x = mmdq_src1_stride(ctx, x);
    const int64_t stride_h = ggml_cuda_mmdq_row_stride(ctx, n_ff);

    auto & shared = ctx.mmdq_src1;
    const bool use_shared = shared.src1 == x && shared.type == GGML_TYPE_F16 && ctx.curr_stream_no == 0;
    ggml_cuda_pool_alloc<half> x_f16(ctx.pool());
    const half * input_f16;
    if (use_shared) {
        if (!shared.buf) {
            shared.buf = std::make_unique<ggml_cuda_pool_alloc<half>>(ctx.pool(), stride_x*ne11);
            ggml_cuda_mmdq_convert_16bit(ctx, x, GGML_TYPE_F16, shared.buf->get(), stride_x);
        }
        input_f16 = shared.buf->get();
    } else {
        x_f16.alloc(stride_x*ne11);
        ggml_cuda_mmdq_convert_16bit(ctx, x, GGML_TYPE_F16, x_f16.get(), stride_x);
        input_f16 = x_f16.get();
    }

    {
        ggml_cuda_pool_alloc<half> h_f16(ctx.pool(), stride_h*ne11);
        // Compile-time activation keeps the existing SwiGLU store loop unchanged.
        if (ggml_get_glu_op(glu) == GGML_GLU_OP_GEGLU) {
            mul_mat_dq_switch_type<2>(w_gate->type, (const char *) w_gate->data, input_f16, nullptr, ne10, n_ff, ne11,
                w_gate->nb[1], stride_h, stream, mmdq_epi_args{(const char *) w_up->data, h_f16.get(), nullptr}, stride_x);
        } else {
            mul_mat_dq_switch_type<1>(w_gate->type, (const char *) w_gate->data, input_f16, nullptr, ne10, n_ff, ne11,
                w_gate->nb[1], stride_h, stream, mmdq_epi_args{(const char *) w_up->data, h_f16.get(), nullptr}, stride_x);
        }

        mmdq_epi_args epi = {};
        if (res) {
            epi.res            = (const float *) res->data;
            epi.stride_col_res = res->nb[1]/sizeof(float);
        }
        mul_mat_dq_switch_type<0>(w_down->type, (const char *) w_down->data, h_f16.get(), (float *) dst->data, n_ff, w_down->ne[1], ne11,
            w_down->nb[1], dst->nb[1]/sizeof(float), stream, epi, stride_h);
    }

    // Free h_f16 before releasing shared.buf so VMM pool deallocations stay strictly LIFO.
    if (use_shared) {
        shared.remaining -= 2;
        if (shared.remaining <= 0) {
            ggml_cuda_mmdq_src1_release(ctx);
        }
    }
}

void ggml_cuda_mul_mat_id_dq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_rows        = ne12*n_expert_used; // compact rows, one per (token, used expert)
    const int     tile_width    = 16*mmdq_moe_nt();
    const int     ntj           = (n_rows + tile_width - 1)/tile_width + ne02;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    const int si1  = ids->nb[1] / ggml_element_size(ids);
    const int sis1 = nb12 / nb11;
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
        ne02, ne12, n_expert_used, ne11, tile_width, si1, sis1, /*write_inverse =*/ false,
        dst->data, ne0, nb1/ggml_type_size(dst->type), nb2/ggml_type_size(dst->type), dst->type, stream);
    CUDA_CHECK(cudaGetLastError());

    // src1 is converted once, the kernel reads its rows through ids_src1
    ggml_cuda_pool_alloc<half> src1_f16(ctx.pool(), ne10*ne11*ne12);
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(src1->data, src1_f16.get(), ne10*ne11*ne12, stream);

    const mmdq_ids_args args = {ids_src1.get(), ids_dst.get(), tile_spec.get(), (int64_t) nb02};
    mul_mat_dq_moe_switch(src0->type, (const char *) src0->data, src1_f16.get(), (float *) dst->data, ne00, ne01, ntj,
        nb01, nb1/sizeof(float), args, stream);
}
