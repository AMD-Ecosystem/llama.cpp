#pragma once

#include "common.cuh"
#include "hip-rdna4m-config.cuh"
#include "unary.cuh"

#if GGML_HIP_RDNA4M_OPT_MMVQ || GGML_HIP_RDNA4M_OPT_MMVQ_MC

enum Rdna4mMmvqFuseMode : int {
    RDNA4M_MMVQ_FUSE_NONE    = 0,
    RDNA4M_MMVQ_FUSE_BIAS    = 1,
    RDNA4M_MMVQ_FUSE_GATE_UP = 2,
};

__device__ __forceinline__ uint32_t rdna4m_unpack_scales_q45k(
        uint32_t s0, uint32_t s1, uint32_t s2,
        uint32_t sel_01, uint32_t sel_2, uint32_t sh_a, uint32_t mask_a) {
#if defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    const uint32_t a = __builtin_amdgcn_perm(s1, s0, sel_01);
    const uint32_t b = __builtin_amdgcn_perm(s2 >> 4, s2, sel_2);
    return ((a >> sh_a) & mask_a) | (b & 0x0F0F0F0Fu);
#else
    GGML_UNUSED_VARS(s0, s1, s2, sel_01, sel_2, sh_a, mask_a);
    return 0u;
#endif
}

struct Rdna4mYVecVdr4 {
    int4     u0;
    int4     u1;
    uint32_t ds0;
    uint32_t ds1;
};

__device__ __forceinline__ Rdna4mYVecVdr4 rdna4m_load_y_vdr4(
        const block_q8_1 * __restrict__ y_col, int kbx, int j, int l) {
    const block_q8_1 * bq8 = y_col + 8 * kbx + 2 * j;
    Rdna4mYVecVdr4 r;
    r.ds0 = *reinterpret_cast<const uint32_t *>(&bq8[0].ds);
    r.ds1 = *reinterpret_cast<const uint32_t *>(&bq8[1].ds);
    const int * q0 = reinterpret_cast<const int *>(bq8[0].qs + 16 * l);
    const int * q1 = reinterpret_cast<const int *>(bq8[1].qs + 16 * l);
    r.u0 = make_int4(q0[0], q0[1], q0[2], q0[3]);
    r.u1 = make_int4(q1[0], q1[1], q1[2], q1[3]);
    return r;
}

__device__ __forceinline__ float rdna4m_apply_glu(
        float x_val, float g_val, ggml_glu_op glu_op, float glu_limit) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:       return x_val * ggml_cuda_op_silu_single(g_val);
        case GGML_GLU_OP_GEGLU:        return x_val * ggml_cuda_op_gelu_single(g_val);
        case GGML_GLU_OP_SWIGLU_OAI:   return ggml_cuda_op_swiglu_oai_single(g_val, x_val);
        case GGML_GLU_OP_SWIGLU_CLAMP: return ggml_cuda_op_swiglu_clamp_single(g_val, x_val, glu_limit);
        default:                       return x_val * g_val;
    }
}

typedef uint32_t rdna4m_u32_align2 __attribute__((aligned(2)));

__device__ __forceinline__ uint2 rdna4m_load_u64_align2(const char * p) {
    const rdna4m_u32_align2 * p32 = reinterpret_cast<const rdna4m_u32_align2 *>(p);
    return make_uint2(p32[0], p32[1]);
}

struct Rdna4mYVecQ6K {
    int2     u0;
    int2     u1;
    uint32_t ds0;
    uint32_t ds1;
};

__device__ __forceinline__ uint32_t rdna4m_load_q6k_meta(const char * xp, size_t sc_off) {
    const uint16_t d_bits = *reinterpret_cast<const uint16_t *>(xp + 208);
    const uint8_t  sc0    = *reinterpret_cast<const uint8_t *>(xp + 192 + sc_off);
    const uint8_t  sc1    = *reinterpret_cast<const uint8_t *>(xp + 196 + sc_off);
    return uint32_t(d_bits) | (uint32_t(sc0) << 16) | (uint32_t(sc1) << 24);
}

#if GGML_HIP_RDNA4M_OPT_MMVQ

__device__ __forceinline__ void rdna4m_accum_q4k_row_vdr4(
        uint32_t hdr_w, const uint4 & qw, const int4 & u0, const int4 & u1,
        float d8_0, float d8_1_div16, float d8_su0, float d8_su1,
        uint32_t sel_01, uint32_t sel_2, uint32_t sh_a, uint32_t mask_a, float & acc) {
#if defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    const uint32_t dm_u = __builtin_amdgcn_mov_dpp(hdr_w, 0x00, 0xF, 0xF, true);
    const uint32_t s0   = __builtin_amdgcn_mov_dpp(hdr_w, 0x55, 0xF, 0xF, true);
    const uint32_t s1   = __builtin_amdgcn_mov_dpp(hdr_w, 0xAA, 0xF, 0xF, true);
    const uint32_t s2   = __builtin_amdgcn_mov_dpp(hdr_w, 0xFF, 0xF, 0xF, true);
    const uint32_t scm  = rdna4m_unpack_scales_q45k(s0, s1, s2, sel_01, sel_2, sh_a, mask_a);

    int dot0 = __builtin_amdgcn_sudot4(false, int(qw.x & 0x0F0F0F0Fu), true, u0.x, 0,    false);
    dot0     = __builtin_amdgcn_sudot4(false, int(qw.y & 0x0F0F0F0Fu), true, u0.y, dot0, false);
    dot0     = __builtin_amdgcn_sudot4(false, int(qw.z & 0x0F0F0F0Fu), true, u0.z, dot0, false);
    dot0     = __builtin_amdgcn_sudot4(false, int(qw.w & 0x0F0F0F0Fu), true, u0.w, dot0, false);

    int dot1 = __builtin_amdgcn_sudot4(false, int(qw.x & 0xF0F0F0F0u), true, u1.x, 0,    false);
    dot1     = __builtin_amdgcn_sudot4(false, int(qw.y & 0xF0F0F0F0u), true, u1.y, dot1, false);
    dot1     = __builtin_amdgcn_sudot4(false, int(qw.z & 0xF0F0F0F0u), true, u1.z, dot1, false);
    dot1     = __builtin_amdgcn_sudot4(false, int(qw.w & 0xF0F0F0F0u), true, u1.w, dot1, false);

    const uint8_t * scm8 = reinterpret_cast<const uint8_t *>(&scm);
    const float sc0 = float(scm8[0]);
    const float sc1 = float(scm8[1]);
    const float m0  = float(scm8[2]);
    const float m1  = float(scm8[3]);

    const float2 dmf = __half22float2(*reinterpret_cast<const half2 *>(&dm_u));
    const float sum_d = fmaf(d8_0, sc0 * float(dot0), d8_1_div16 * (sc1 * float(dot1)));
    const float sum_m = fmaf(d8_su0, m0, d8_su1 * m1);
    acc = fmaf(dmf.x, sum_d, fmaf(-dmf.y, sum_m, acc));
#else
    GGML_UNUSED_VARS(hdr_w, qw, u0, u1, d8_0, d8_1_div16, d8_su0, d8_su1, sel_01, sel_2, sh_a, mask_a, acc);
#endif
}

__device__ __forceinline__ void rdna4m_accum_q5k_row_vdr4(
        uint32_t hdr_w, const uint2 & qh_half, const uint4 & ql, const int4 & u0, const int4 & u1,
        float d8_0, float d8_1, float d8_su0, float d8_su1,
        uint32_t sel_01, uint32_t sel_2, uint32_t sh_a, uint32_t mask_a,
        uint32_t rot0, uint32_t rot1, float & acc) {
#if defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    const uint32_t dm_u = __builtin_amdgcn_mov_dpp(hdr_w, 0x00, 0xF, 0xF, true);
    const uint32_t s0   = __builtin_amdgcn_mov_dpp(hdr_w, 0x55, 0xF, 0xF, true);
    const uint32_t s1   = __builtin_amdgcn_mov_dpp(hdr_w, 0xAA, 0xF, 0xF, true);
    const uint32_t s2   = __builtin_amdgcn_mov_dpp(hdr_w, 0xFF, 0xF, 0xF, true);
    const uint32_t scm  = rdna4m_unpack_scales_q45k(s0, s1, s2, sel_01, sel_2, sh_a, mask_a);

    const uint32_t qh_x = __builtin_amdgcn_mov_dpp(qh_half.x, 0x44, 0xF, 0xF, true);
    const uint32_t qh_y = __builtin_amdgcn_mov_dpp(qh_half.y, 0x44, 0xF, 0xF, true);
    const uint32_t qh_z = __builtin_amdgcn_mov_dpp(qh_half.x, 0xEE, 0xF, 0xF, true);
    const uint32_t qh_w = __builtin_amdgcn_mov_dpp(qh_half.y, 0xEE, 0xF, 0xF, true);

    const uint32_t v0_x = (__builtin_amdgcn_alignbit(qh_x, qh_x, rot0) & 0x10101010u) | (ql.x & 0x0F0F0F0Fu);
    const uint32_t v0_y = (__builtin_amdgcn_alignbit(qh_y, qh_y, rot0) & 0x10101010u) | (ql.y & 0x0F0F0F0Fu);
    const uint32_t v0_z = (__builtin_amdgcn_alignbit(qh_z, qh_z, rot0) & 0x10101010u) | (ql.z & 0x0F0F0F0Fu);
    const uint32_t v0_w = (__builtin_amdgcn_alignbit(qh_w, qh_w, rot0) & 0x10101010u) | (ql.w & 0x0F0F0F0Fu);

    int dot0 = __builtin_amdgcn_sudot4(false, int(v0_x), true, u0.x, 0,    false);
    dot0     = __builtin_amdgcn_sudot4(false, int(v0_y), true, u0.y, dot0, false);
    dot0     = __builtin_amdgcn_sudot4(false, int(v0_z), true, u0.z, dot0, false);
    dot0     = __builtin_amdgcn_sudot4(false, int(v0_w), true, u0.w, dot0, false);

    const uint32_t v1_x = (__builtin_amdgcn_alignbit(qh_x, qh_x, rot1) & 0x10101010u) | ((ql.x >> 4) & 0x0F0F0F0Fu);
    const uint32_t v1_y = (__builtin_amdgcn_alignbit(qh_y, qh_y, rot1) & 0x10101010u) | ((ql.y >> 4) & 0x0F0F0F0Fu);
    const uint32_t v1_z = (__builtin_amdgcn_alignbit(qh_z, qh_z, rot1) & 0x10101010u) | ((ql.z >> 4) & 0x0F0F0F0Fu);
    const uint32_t v1_w = (__builtin_amdgcn_alignbit(qh_w, qh_w, rot1) & 0x10101010u) | ((ql.w >> 4) & 0x0F0F0F0Fu);

    int dot1 = __builtin_amdgcn_sudot4(false, int(v1_x), true, u1.x, 0,    false);
    dot1     = __builtin_amdgcn_sudot4(false, int(v1_y), true, u1.y, dot1, false);
    dot1     = __builtin_amdgcn_sudot4(false, int(v1_z), true, u1.z, dot1, false);
    dot1     = __builtin_amdgcn_sudot4(false, int(v1_w), true, u1.w, dot1, false);

    const uint8_t * scm8 = reinterpret_cast<const uint8_t *>(&scm);
    const float sc0 = float(scm8[0]);
    const float sc1 = float(scm8[1]);
    const float m0  = float(scm8[2]);
    const float m1  = float(scm8[3]);

    const float2 dmf = __half22float2(*reinterpret_cast<const half2 *>(&dm_u));
    const float sum_d = fmaf(d8_0, sc0 * float(dot0), d8_1 * (sc1 * float(dot1)));
    const float sum_m = fmaf(d8_su0, m0, d8_su1 * m1);
    acc = fmaf(dmf.x, sum_d, fmaf(-dmf.y, sum_m, acc));
#else
    GGML_UNUSED_VARS(hdr_w, qh_half, ql, u0, u1, d8_0, d8_1, d8_su0, d8_su1, sel_01, sel_2, sh_a, mask_a, rot0, rot1, acc);
#endif
}

template <ggml_type TYPE_X, int M_ROWS, Rdna4mMmvqFuseMode FUSE_MODE>
struct Rdna4mQ45KStageBuf {
    Rdna4mYVecVdr4 y;
    uint32_t hdr_x[M_ROWS];
    uint4    qw_x[M_ROWS];
    uint2    qh_x[TYPE_X == GGML_TYPE_Q5_K ? M_ROWS : 1];
    uint32_t hdr_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1];
    uint4    qw_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1];
    uint2    qh_g[(TYPE_X == GGML_TYPE_Q5_K && FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) ? M_ROWS : 1];
};

template <ggml_type TYPE_X, int WARPS_M, int M_ROWS, Rdna4mMmvqFuseMode FUSE_MODE>
__global__ __launch_bounds__(WARPS_M * 32, 8)
static void rdna4m_mmvq_q45k_vdr4(
        const char * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        uint32_t ncols_x, uint32_t nrows_x, uint32_t stride_row_x,
        uint3 channel_ratio, uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint3 sample_ratio, uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst) {
#if !defined(RDNA3) && !defined(RDNA4_M) && !defined(RDNA4)
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, channel_ratio,
                     stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
#else
    constexpr size_t BS = (TYPE_X == GGML_TYPE_Q5_K) ? 176u : 144u;
    const int lane     = threadIdx.x;
    const int warp_m   = __builtin_amdgcn_readfirstlane(int(threadIdx.y));
    const int row_base = (int(blockIdx.x) * WARPS_M + warp_m) * M_ROWS;
    if (row_base >= int(nrows_x)) {
        return;
    }

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);

    const block_q8_1 * y_col = vy + size_t(sample_dst) * stride_sample_y + size_t(channel_dst) * stride_channel_y;
    const size_t x_chan_off  = (size_t(sample_x) * stride_sample_x + size_t(channel_x) * stride_channel_x) * BS;
    const char * x_base      = vx + x_chan_off;
    const char * g_base      = (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) ? (reinterpret_cast<const char *>(fusion.gate) + x_chan_off) : nullptr;

    const int s_blk = lane >> 3;
    const int t8    = lane & 7;
    const int q4    = lane & 3;
    const int j     = t8 >> 1;
    const int l     = t8 & 1;

    const uint32_t sel_01 = (j & 1) ? 0x07060302u : 0x05040100u;
    const uint32_t sel_2  = (j < 2) ? 0x0C0C0C0Cu : ((j & 1) ? 0x07060302u : 0x05040100u);
    const uint32_t sh_a   = (j >= 2) ? 2u : 0u;
    const uint32_t mask_a = (j >= 2) ? 0x30303030u : 0x3F3F3F3Fu;
    const uint32_t rot0   = uint32_t((2 * j - 4) & 31);
    const uint32_t rot1   = uint32_t((2 * j - 3) & 31);

    constexpr size_t QS_BASE = (TYPE_X == GGML_TYPE_Q5_K) ? 48u : 16u;
    const size_t qw_off  = QS_BASE + 16u * size_t(t8);
    const size_t qh_off  = 16u + 16u * size_t(l) + 8u * size_t(j & 1);
    const size_t hdr_off = 4u * size_t(q4);

    size_t row_byte_off[M_ROWS];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) {
        const uint32_t rr = uint32_t(min(row_base + r, int(nrows_x) - 1));
        row_byte_off[r] = size_t(rr) * stride_row_x * BS;
    }

    float acc_x[M_ROWS] = {0.0f};
    float acc_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1] = {0.0f};

    const int n_sb    = int(ncols_x >> 8);
    const int n_steps = n_sb >> 2;

    auto load_stage = [&](int step, Rdna4mQ45KStageBuf<TYPE_X, M_ROWS, FUSE_MODE> & b) __attribute__((always_inline)) {
        const int kbx = step * 4 + s_blk;
        b.y = rdna4m_load_y_vdr4(y_col, kbx, j, l);
        const size_t k_off = size_t(kbx) * BS;
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            const char * xp = x_base + row_byte_off[r] + k_off;
            b.hdr_x[r] = *reinterpret_cast<const uint32_t *>(xp + hdr_off);
            if constexpr (TYPE_X == GGML_TYPE_Q5_K) {
                b.qh_x[r] = *reinterpret_cast<const uint2 *>(xp + qh_off);
            }
            b.qw_x[r]  = *reinterpret_cast<const uint4 *>(xp + qw_off);
            if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                const char * gp = g_base + row_byte_off[r] + k_off;
                b.hdr_g[r] = *reinterpret_cast<const uint32_t *>(gp + hdr_off);
                if constexpr (TYPE_X == GGML_TYPE_Q5_K) {
                    b.qh_g[r] = *reinterpret_cast<const uint2 *>(gp + qh_off);
                }
                b.qw_g[r]  = *reinterpret_cast<const uint4 *>(gp + qw_off);
            }
        }
    };

    auto compute_stage = [&](const Rdna4mQ45KStageBuf<TYPE_X, M_ROWS, FUSE_MODE> & b) __attribute__((always_inline)) {
        int su0 = __builtin_amdgcn_sudot4(true, b.y.u0.x, false, 0x01010101, 0,   false);
        su0     = __builtin_amdgcn_sudot4(true, b.y.u0.y, false, 0x01010101, su0, false);
        su0     = __builtin_amdgcn_sudot4(true, b.y.u0.z, false, 0x01010101, su0, false);
        su0     = __builtin_amdgcn_sudot4(true, b.y.u0.w, false, 0x01010101, su0, false);

        int su1 = __builtin_amdgcn_sudot4(true, b.y.u1.x, false, 0x01010101, 0,   false);
        su1     = __builtin_amdgcn_sudot4(true, b.y.u1.y, false, 0x01010101, su1, false);
        su1     = __builtin_amdgcn_sudot4(true, b.y.u1.z, false, 0x01010101, su1, false);
        su1     = __builtin_amdgcn_sudot4(true, b.y.u1.w, false, 0x01010101, su1, false);

        const float d8_0       = __low2float(*reinterpret_cast<const half2 *>(&b.y.ds0));
        const float d8_1       = __low2float(*reinterpret_cast<const half2 *>(&b.y.ds1));
        const float d8_1_div16 = d8_1 * 0.0625f;
        const float d8_su0     = d8_0 * float(su0);
        const float d8_su1     = d8_1 * float(su1);

        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            if constexpr (TYPE_X == GGML_TYPE_Q4_K) {
                rdna4m_accum_q4k_row_vdr4(b.hdr_x[r], b.qw_x[r], b.y.u0, b.y.u1,
                                          d8_0, d8_1_div16, d8_su0, d8_su1, sel_01, sel_2, sh_a, mask_a, acc_x[r]);
                if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                    rdna4m_accum_q4k_row_vdr4(b.hdr_g[r], b.qw_g[r], b.y.u0, b.y.u1,
                                              d8_0, d8_1_div16, d8_su0, d8_su1, sel_01, sel_2, sh_a, mask_a, acc_g[r]);
                }
            } else {
                rdna4m_accum_q5k_row_vdr4(b.hdr_x[r], b.qh_x[r], b.qw_x[r], b.y.u0, b.y.u1,
                                          d8_0, d8_1, d8_su0, d8_su1, sel_01, sel_2, sh_a, mask_a, rot0, rot1, acc_x[r]);
                if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                    rdna4m_accum_q5k_row_vdr4(b.hdr_g[r], b.qh_g[r], b.qw_g[r], b.y.u0, b.y.u1,
                                              d8_0, d8_1, d8_su0, d8_su1, sel_01, sel_2, sh_a, mask_a, rot0, rot1, acc_g[r]);
                }
            }
        }
    };

    if (n_steps > 0) {
        Rdna4mQ45KStageBuf<TYPE_X, M_ROWS, FUSE_MODE> buf0, buf1;
        load_stage(0, buf0);
        int st = 0;
        #pragma unroll 1
        for (; st + 2 < n_steps; st += 2) {
            load_stage(st + 1, buf1);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf0);
            __builtin_amdgcn_sched_barrier(0);

            load_stage(st + 2, buf0);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf1);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (st + 1 < n_steps) {
            load_stage(st + 1, buf1);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf0);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf1);
        } else {
            compute_stage(buf0);
        }
    }

    if ((n_sb & 3) != 0) {
        const int kbx = (n_steps << 2) + s_blk;
        if (kbx < n_sb) {
            Rdna4mQ45KStageBuf<TYPE_X, M_ROWS, FUSE_MODE> tail_buf;
            load_stage(n_steps, tail_buf);
            compute_stage(tail_buf);
        }
    }

    const size_t dst_off = size_t(sample_dst) * stride_sample_dst + size_t(channel_dst) * stride_channel_dst + size_t(row_base);
    float * dst_out = dst + dst_off;
    const float * xb = (FUSE_MODE != RDNA4M_MMVQ_FUSE_NONE && fusion.x_bias)
        ? (reinterpret_cast<const float *>(fusion.x_bias) + dst_off) : nullptr;
    const float * gb = (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP && fusion.gate_bias)
        ? (reinterpret_cast<const float *>(fusion.gate_bias) + dst_off) : nullptr;

    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) {
        const float sum_x = warp_reduce_sum<32>(acc_x[r]);
        float sum_g = 0.0f;
        if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
            sum_g = warp_reduce_sum<32>(acc_g[r]);
        }
        if (lane == 0 && (row_base + r) < int(nrows_x)) {
            float val = sum_x + (xb ? xb[r] : 0.0f);
            if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                const float gval = sum_g + (gb ? gb[r] : 0.0f);
                val = rdna4m_apply_glu(val, gval, fusion.glu_op, fusion.glu_limit);
            }
            dst_out[r] = val;
        }
    }
#endif // defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
}

template <int M_ROWS, Rdna4mMmvqFuseMode FUSE_MODE>
struct Rdna4mQ6KStageBuf {
    Rdna4mYVecQ6K y;
    uint2    vl_x[M_ROWS];
    uint2    vh_x[M_ROWS];
    uint32_t meta_x[M_ROWS];
    uint2    vl_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1];
    uint2    vh_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1];
    uint32_t meta_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1];
};

__device__ __forceinline__ void rdna4m_accum_q6k_row_vdr2(
        const uint2 & vl, const uint2 & vh, uint32_t meta,
        const int2 & u0, const int2 & u1, int su0_m32, int su1_m32,
        float d8_0, float d8_1, uint32_t rot0, uint32_t rot1, float & acc) {
#if defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    const uint32_t v0_x = (__builtin_amdgcn_alignbit(vh.x, vh.x, rot0) & 0x30303030u) | (vl.x & 0x0F0F0F0Fu);
    const uint32_t v0_y = (__builtin_amdgcn_alignbit(vh.y, vh.y, rot0) & 0x30303030u) | (vl.y & 0x0F0F0F0Fu);
    int dot0 = __builtin_amdgcn_sudot4(false, int(v0_x), true, u0.x, su0_m32, false);
    dot0     = __builtin_amdgcn_sudot4(false, int(v0_y), true, u0.y, dot0,    false);

    const uint32_t v1_x = ((vh.x >> rot1) & 0x30303030u) | ((vl.x >> 4) & 0x0F0F0F0Fu);
    const uint32_t v1_y = ((vh.y >> rot1) & 0x30303030u) | ((vl.y >> 4) & 0x0F0F0F0Fu);
    int dot1 = __builtin_amdgcn_sudot4(false, int(v1_x), true, u1.x, su1_m32, false);
    dot1     = __builtin_amdgcn_sudot4(false, int(v1_y), true, u1.y, dot1,    false);

    const int8_t * m_i8 = reinterpret_cast<const int8_t *>(&meta);
    const float sc0 = float(m_i8[2]);
    const float sc1 = float(m_i8[3]);
    const uint16_t d_u16 = uint16_t(meta & 0xFFFFu);
    const float d_w = __half2float(*reinterpret_cast<const half *>(&d_u16));

    const float sum_f = fmaf(d8_0, sc0 * float(dot0), d8_1 * (sc1 * float(dot1)));
    acc = fmaf(d_w, sum_f, acc);
#else
    GGML_UNUSED_VARS(vl, vh, meta, u0, u1, su0_m32, su1_m32, d8_0, d8_1, rot0, rot1, acc);
#endif
}

template <int WARPS_M, int M_ROWS, Rdna4mMmvqFuseMode FUSE_MODE>
__global__ __launch_bounds__(WARPS_M * 32, 8)
static void rdna4m_mmvq_q6k_vdr2(
        const char * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        uint32_t ncols_x, uint32_t nrows_x, uint32_t stride_row_x,
        uint3 channel_ratio, uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint3 sample_ratio, uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst) {
#if !defined(RDNA3) && !defined(RDNA4_M) && !defined(RDNA4)
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, channel_ratio,
                     stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
#else
    constexpr size_t BS = 210u;
    const int lane     = threadIdx.x;
    const int warp_m   = __builtin_amdgcn_readfirstlane(int(threadIdx.y));
    const int row_base = (int(blockIdx.x) * WARPS_M + warp_m) * M_ROWS;
    if (row_base >= int(nrows_x)) {
        return;
    }

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);

    const block_q8_1 * y_col = vy + size_t(sample_dst) * stride_sample_y + size_t(channel_dst) * stride_channel_y;
    const size_t x_chan_off  = (size_t(sample_x) * stride_sample_x + size_t(channel_x) * stride_channel_x) * BS;
    const char * x_base      = vx + x_chan_off;
    const char * g_base      = (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) ? (reinterpret_cast<const char *>(fusion.gate) + x_chan_off) : nullptr;

    const int s_blk = lane >> 4;
    const int t16   = lane & 15;
    const int n_hlf = t16 >> 3;
    const int l8    = t16 & 7;
    const int sub   = l8 >> 2;
    const int l4    = l8 & 3;

    const uint32_t rot0   = uint32_t((2 * sub - 4) & 31);
    const uint32_t rot1   = uint32_t(2 * sub);
    const size_t   ql_off = 8u * size_t(t16);
    const size_t   qh_off = 128u + 32u * size_t(n_hlf) + 8u * size_t(l4);
    const size_t   sc_off = 8u * size_t(n_hlf) + size_t(l8 >> 1);
    const int      bq8_sub = 4 * n_hlf + sub;

    size_t row_byte_off[M_ROWS];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) {
        const uint32_t rr = uint32_t(min(row_base + r, int(nrows_x) - 1));
        row_byte_off[r] = size_t(rr) * stride_row_x * BS;
    }

    float acc_x[M_ROWS] = {0.0f};
    float acc_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1] = {0.0f};

    const int n_sb    = int(ncols_x >> 8);
    const int n_steps = n_sb >> 1;

    auto load_stage = [&](int step, Rdna4mQ6KStageBuf<M_ROWS, FUSE_MODE> & b) __attribute__((always_inline)) {
        const int kbx = step * 2 + s_blk;
        const block_q8_1 * bq8 = y_col + 8 * kbx + bq8_sub;
        b.y.ds0 = *reinterpret_cast<const uint32_t *>(&bq8[0].ds);
        b.y.ds1 = *reinterpret_cast<const uint32_t *>(&bq8[2].ds);
        const int * q0 = reinterpret_cast<const int *>(bq8[0].qs + 8 * l4);
        const int * q1 = reinterpret_cast<const int *>(bq8[2].qs + 8 * l4);
        b.y.u0 = make_int2(q0[0], q0[1]);
        b.y.u1 = make_int2(q1[0], q1[1]);

        const size_t k_off = size_t(kbx) * BS;
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            const char * xp = x_base + row_byte_off[r] + k_off;
            b.vl_x[r]   = rdna4m_load_u64_align2(xp + ql_off);
            b.vh_x[r]   = rdna4m_load_u64_align2(xp + qh_off);
            b.meta_x[r] = rdna4m_load_q6k_meta(xp, sc_off);
            if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                const char * gp = g_base + row_byte_off[r] + k_off;
                b.vl_g[r]   = rdna4m_load_u64_align2(gp + ql_off);
                b.vh_g[r]   = rdna4m_load_u64_align2(gp + qh_off);
                b.meta_g[r] = rdna4m_load_q6k_meta(gp, sc_off);
            }
        }
    };

    auto compute_stage = [&](const Rdna4mQ6KStageBuf<M_ROWS, FUSE_MODE> & b) __attribute__((always_inline)) {
        int su0_m32 = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, b.y.u0.x, 0,       false);
        su0_m32     = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, b.y.u0.y, su0_m32, false);
        int su1_m32 = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, b.y.u1.x, 0,       false);
        su1_m32     = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, b.y.u1.y, su1_m32, false);

        const float d8_0 = __low2float(*reinterpret_cast<const half2 *>(&b.y.ds0));
        const float d8_1 = __low2float(*reinterpret_cast<const half2 *>(&b.y.ds1));

        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            rdna4m_accum_q6k_row_vdr2(b.vl_x[r], b.vh_x[r], b.meta_x[r], b.y.u0, b.y.u1,
                                      su0_m32, su1_m32, d8_0, d8_1, rot0, rot1, acc_x[r]);
            if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                rdna4m_accum_q6k_row_vdr2(b.vl_g[r], b.vh_g[r], b.meta_g[r], b.y.u0, b.y.u1,
                                          su0_m32, su1_m32, d8_0, d8_1, rot0, rot1, acc_g[r]);
            }
        }
    };

    if (n_steps > 0) {
        Rdna4mQ6KStageBuf<M_ROWS, FUSE_MODE> buf0, buf1;
        load_stage(0, buf0);
        int st = 0;
        #pragma unroll 1
        for (; st + 2 < n_steps; st += 2) {
            load_stage(st + 1, buf1);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf0);
            __builtin_amdgcn_sched_barrier(0);

            load_stage(st + 2, buf0);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf1);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (st + 1 < n_steps) {
            load_stage(st + 1, buf1);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf0);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf1);
        } else {
            compute_stage(buf0);
        }
    }

    if ((n_sb & 1) != 0) {
        const int kbx = (n_steps << 1) + s_blk;
        if (kbx < n_sb) {
            Rdna4mQ6KStageBuf<M_ROWS, FUSE_MODE> tail_buf;
            load_stage(n_steps, tail_buf);
            compute_stage(tail_buf);
        }
    }

    const size_t dst_off = size_t(sample_dst) * stride_sample_dst + size_t(channel_dst) * stride_channel_dst + size_t(row_base);
    float * dst_out = dst + dst_off;
    const float * xb = (FUSE_MODE != RDNA4M_MMVQ_FUSE_NONE && fusion.x_bias)
        ? (reinterpret_cast<const float *>(fusion.x_bias) + dst_off) : nullptr;
    const float * gb = (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP && fusion.gate_bias)
        ? (reinterpret_cast<const float *>(fusion.gate_bias) + dst_off) : nullptr;

    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) {
        const float sum_x = warp_reduce_sum<32>(acc_x[r]);
        float sum_g = 0.0f;
        if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
            sum_g = warp_reduce_sum<32>(acc_g[r]);
        }
        if (lane == 0 && (row_base + r) < int(nrows_x)) {
            float val = sum_x + (xb ? xb[r] : 0.0f);
            if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                const float gval = sum_g + (gb ? gb[r] : 0.0f);
                val = rdna4m_apply_glu(val, gval, fusion.glu_op, fusion.glu_limit);
            }
            dst_out[r] = val;
        }
    }
#endif
}

#endif // GGML_HIP_RDNA4M_OPT_MMVQ

#if GGML_HIP_RDNA4M_OPT_MMVQ_MC

struct Rdna4mUnpackedQ45K {
    uint4 w0;
    uint4 w1;
    float dsc0;
    float dsc1;
    float ndm0;
    float ndm1;
};

template <ggml_type TYPE_X>
__device__ __forceinline__ Rdna4mUnpackedQ45K rdna4m_unpack_q45k_row_mc(
        uint32_t hdr_w, const uint2 & qh_half, const uint4 & qw,
        uint32_t sel_01, uint32_t sel_2, uint32_t sh_a, uint32_t mask_a,
        uint32_t rot0, uint32_t rot1) {
    Rdna4mUnpackedQ45K u{};
#if defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    const uint32_t dm_u = __builtin_amdgcn_mov_dpp(hdr_w, 0x00, 0xF, 0xF, true);
    const uint32_t s0   = __builtin_amdgcn_mov_dpp(hdr_w, 0x55, 0xF, 0xF, true);
    const uint32_t s1   = __builtin_amdgcn_mov_dpp(hdr_w, 0xAA, 0xF, 0xF, true);
    const uint32_t s2   = __builtin_amdgcn_mov_dpp(hdr_w, 0xFF, 0xF, 0xF, true);
    const uint32_t scm  = rdna4m_unpack_scales_q45k(s0, s1, s2, sel_01, sel_2, sh_a, mask_a);
    const uint8_t * scm8 = reinterpret_cast<const uint8_t *>(&scm);
    const float2 dmf = __half22float2(*reinterpret_cast<const half2 *>(&dm_u));

    u.dsc0 = dmf.x * float(scm8[0]);
    u.dsc1 = ((TYPE_X == GGML_TYPE_Q4_K) ? (dmf.x * 0.0625f) : dmf.x) * float(scm8[1]);
    u.ndm0 = -dmf.y * float(scm8[2]);
    u.ndm1 = -dmf.y * float(scm8[3]);

    if constexpr (TYPE_X == GGML_TYPE_Q4_K) {
        GGML_UNUSED_VARS(qh_half, rot0, rot1);
        u.w0 = make_uint4(qw.x & 0x0F0F0F0Fu, qw.y & 0x0F0F0F0Fu, qw.z & 0x0F0F0F0Fu, qw.w & 0x0F0F0F0Fu);
        u.w1 = make_uint4(qw.x & 0xF0F0F0F0u, qw.y & 0xF0F0F0F0u, qw.z & 0xF0F0F0F0u, qw.w & 0xF0F0F0F0u);
    } else {
        const uint32_t qh_x = __builtin_amdgcn_mov_dpp(qh_half.x, 0x44, 0xF, 0xF, true);
        const uint32_t qh_y = __builtin_amdgcn_mov_dpp(qh_half.y, 0x44, 0xF, 0xF, true);
        const uint32_t qh_z = __builtin_amdgcn_mov_dpp(qh_half.x, 0xEE, 0xF, 0xF, true);
        const uint32_t qh_w = __builtin_amdgcn_mov_dpp(qh_half.y, 0xEE, 0xF, 0xF, true);
        u.w0 = make_uint4(
            (__builtin_amdgcn_alignbit(qh_x, qh_x, rot0) & 0x10101010u) | (qw.x & 0x0F0F0F0Fu),
            (__builtin_amdgcn_alignbit(qh_y, qh_y, rot0) & 0x10101010u) | (qw.y & 0x0F0F0F0Fu),
            (__builtin_amdgcn_alignbit(qh_z, qh_z, rot0) & 0x10101010u) | (qw.z & 0x0F0F0F0Fu),
            (__builtin_amdgcn_alignbit(qh_w, qh_w, rot0) & 0x10101010u) | (qw.w & 0x0F0F0F0Fu));
        u.w1 = make_uint4(
            (__builtin_amdgcn_alignbit(qh_x, qh_x, rot1) & 0x10101010u) | ((qw.x >> 4) & 0x0F0F0F0Fu),
            (__builtin_amdgcn_alignbit(qh_y, qh_y, rot1) & 0x10101010u) | ((qw.y >> 4) & 0x0F0F0F0Fu),
            (__builtin_amdgcn_alignbit(qh_z, qh_z, rot1) & 0x10101010u) | ((qw.z >> 4) & 0x0F0F0F0Fu),
            (__builtin_amdgcn_alignbit(qh_w, qh_w, rot1) & 0x10101010u) | ((qw.w >> 4) & 0x0F0F0F0Fu));
    }
#else
    GGML_UNUSED_VARS(hdr_w, qh_half, qw, sel_01, sel_2, sh_a, mask_a, rot0, rot1);
#endif
    return u;
}

__device__ __forceinline__ void rdna4m_dot_q45k_col_mc(
        const Rdna4mUnpackedQ45K & uw, const int4 & u0, const int4 & u1,
        float d8_0, float d8_1, float d8_su0, float d8_su1, float & acc) {
#if defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    int dot0 = __builtin_amdgcn_sudot4(false, int(uw.w0.x), true, u0.x, 0,    false);
    dot0     = __builtin_amdgcn_sudot4(false, int(uw.w0.y), true, u0.y, dot0, false);
    dot0     = __builtin_amdgcn_sudot4(false, int(uw.w0.z), true, u0.z, dot0, false);
    dot0     = __builtin_amdgcn_sudot4(false, int(uw.w0.w), true, u0.w, dot0, false);

    int dot1 = __builtin_amdgcn_sudot4(false, int(uw.w1.x), true, u1.x, 0,    false);
    dot1     = __builtin_amdgcn_sudot4(false, int(uw.w1.y), true, u1.y, dot1, false);
    dot1     = __builtin_amdgcn_sudot4(false, int(uw.w1.z), true, u1.z, dot1, false);
    dot1     = __builtin_amdgcn_sudot4(false, int(uw.w1.w), true, u1.w, dot1, false);

    acc = fmaf(d8_0 * float(dot0), uw.dsc0,
          fmaf(d8_1 * float(dot1), uw.dsc1,
          fmaf(d8_su0, uw.ndm0, fmaf(d8_su1, uw.ndm1, acc))));
#else
    GGML_UNUSED_VARS(uw, u0, u1, d8_0, d8_1, d8_su0, d8_su1, acc);
#endif
}

struct Rdna4mYBlockReg {
    int4     q0;
    int4     q1;
    uint32_t ds;
};

__device__ __forceinline__ void rdna4m_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

template <int NCOLS>
struct alignas(16) Rdna4mQ45KMcSharedY {
    int4  u0[NCOLS][32];
    int4  u1[NCOLS][32];
    float d8_0[NCOLS][16];
    float d8_1[NCOLS][16];
    float d8_su0[NCOLS][16];
    float d8_su1[NCOLS][16];
};

template <ggml_type TYPE_X, int M_ROWS, Rdna4mMmvqFuseMode FUSE_MODE>
struct Rdna4mQ45KMcStageBuf {
    uint32_t hdr_x[M_ROWS];
    uint4    qw_x[M_ROWS];
    uint2    qh_x[TYPE_X == GGML_TYPE_Q5_K ? M_ROWS : 1];
    uint32_t hdr_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1];
    uint4    qw_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1];
    uint2    qh_g[(TYPE_X == GGML_TYPE_Q5_K && FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) ? M_ROWS : 1];
};

template <ggml_type TYPE_X, int NCOLS, int WARPS_M, int M_ROWS, Rdna4mMmvqFuseMode FUSE_MODE>
__global__ __launch_bounds__(WARPS_M * 32, (NCOLS <= 4) ? (16 / WARPS_M) : (12 / WARPS_M))
static void rdna4m_mmvq_q45k_mc_vdr4(
        const char * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        uint32_t ncols_x, uint32_t nrows_x, uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        uint3 channel_ratio, uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint3 sample_ratio, uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst) {
#if !defined(RDNA3) && !defined(RDNA4_M) && !defined(RDNA4)
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                     channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
#else
    if (int(blockIdx.x) * WARPS_M * M_ROWS >= int(nrows_x)) {
        return;
    }
    constexpr size_t BS       = (TYPE_X == GGML_TYPE_Q5_K) ? 176u : 144u;
    constexpr size_t QS_BASE  = (TYPE_X == GGML_TYPE_Q5_K) ? 48u  : 16u;
    constexpr int    NTHREADS = WARPS_M * 32;
    constexpr int    Y_TOTAL  = 32 * NCOLS;
    constexpr int    Y_ITERS  = (Y_TOTAL + NTHREADS - 1) / NTHREADS;

    __shared__ Rdna4mQ45KMcSharedY<NCOLS> sh_y;

    const int lane     = threadIdx.x;
    const int warp_m   = __builtin_amdgcn_readfirstlane(int(threadIdx.y));
    const int tid      = warp_m * 32 + lane;
    const int row_base = (int(blockIdx.x) * WARPS_M + warp_m) * M_ROWS;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);

    const block_q8_1 * y_base = vy + size_t(sample_dst) * stride_sample_y + size_t(channel_dst) * stride_channel_y;
    const size_t x_chan_off   = (size_t(sample_x) * stride_sample_x + size_t(channel_x) * stride_channel_x) * BS;
    const char * x_base       = vx + x_chan_off;
    const char * g_base       = (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) ? (reinterpret_cast<const char *>(fusion.gate) + x_chan_off) : nullptr;

    const int s_blk = lane >> 3;
    const int t8    = lane & 7;
    const int q4    = lane & 3;
    const int j     = t8 >> 1;
    const int l     = t8 & 1;

    const uint32_t sel_01 = (j & 1) ? 0x07060302u : 0x05040100u;
    const uint32_t sel_2  = (j < 2) ? 0x0C0C0C0Cu : ((j & 1) ? 0x07060302u : 0x05040100u);
    const uint32_t sh_a   = (j >= 2) ? 2u : 0u;
    const uint32_t mask_a = (j >= 2) ? 0x30303030u : 0x3F3F3F3Fu;
    const uint32_t rot0   = uint32_t((2 * j - 4) & 31);
    const uint32_t rot1   = uint32_t((2 * j - 3) & 31);

    const size_t qw_off  = QS_BASE + 16u * size_t(t8);
    const size_t qh_off  = 16u + 16u * size_t(l) + 8u * size_t(j & 1);
    const size_t hdr_off = 4u * size_t(q4);

    size_t row_byte_off[M_ROWS];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) {
        const uint32_t rr = uint32_t(min(row_base + r, int(nrows_x) - 1));
        row_byte_off[r] = size_t(rr) * stride_row_x * BS;
    }

    float acc_x[M_ROWS][NCOLS] = {{0.0f}};
    float acc_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1][NCOLS] = {{0.0f}};

    const int n_sb    = int(ncols_x >> 8);
    const int n_steps = n_sb >> 2;
    const int p_half  = lane >> 1;
    const bool even_l = (lane & 1) == 0;

    auto load_y_global = [&](int step, Rdna4mYBlockReg (&yb)[Y_ITERS], int max_blk32) __attribute__((always_inline)) {
        #pragma unroll
        for (int it = 0; it < Y_ITERS; ++it) {
            const int idx = it * NTHREADS + tid;
            if (idx < Y_TOTAL) {
                const int c     = idx >> 5;
                const int blk32 = idx & 31;
                if (blk32 < max_blk32) {
                    const block_q8_1 * bq8 = y_base + size_t(c) * stride_col_y + size_t(step * 32 + blk32);
                    yb[it].ds = *reinterpret_cast<const uint32_t *>(&bq8->ds);
                    const int * q0 = reinterpret_cast<const int *>(bq8->qs);
                    const int * q1 = reinterpret_cast<const int *>(bq8->qs + 16);
                    yb[it].q0 = make_int4(q0[0], q0[1], q0[2], q0[3]);
                    yb[it].q1 = make_int4(q1[0], q1[1], q1[2], q1[3]);
                } else {
                    yb[it].ds = 0u;
                    yb[it].q0 = make_int4(0, 0, 0, 0);
                    yb[it].q1 = make_int4(0, 0, 0, 0);
                }
            }
        }
    };

    auto store_y_lds = [&](const Rdna4mYBlockReg (&yb)[Y_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int it = 0; it < Y_ITERS; ++it) {
            const int idx = it * NTHREADS + tid;
            if (idx < Y_TOTAL) {
                const int c     = idx >> 5;
                const int blk32 = idx & 31;
                const int p     = blk32 >> 1;
                const int bl    = blk32 & ~1;
                int su = __builtin_amdgcn_sudot4(true, yb[it].q0.x, false, 0x01010101, 0,  false);
                su     = __builtin_amdgcn_sudot4(true, yb[it].q0.y, false, 0x01010101, su, false);
                su     = __builtin_amdgcn_sudot4(true, yb[it].q0.z, false, 0x01010101, su, false);
                su     = __builtin_amdgcn_sudot4(true, yb[it].q0.w, false, 0x01010101, su, false);
                su     = __builtin_amdgcn_sudot4(true, yb[it].q1.x, false, 0x01010101, su, false);
                su     = __builtin_amdgcn_sudot4(true, yb[it].q1.y, false, 0x01010101, su, false);
                su     = __builtin_amdgcn_sudot4(true, yb[it].q1.z, false, 0x01010101, su, false);
                su     = __builtin_amdgcn_sudot4(true, yb[it].q1.w, false, 0x01010101, su, false);
                const float d8    = __low2float(*reinterpret_cast<const half2 *>(&yb[it].ds));
                const float d8_su = d8 * float(su);
                if ((blk32 & 1) == 0) {
                    sh_y.u0[c][bl]     = yb[it].q0;
                    sh_y.u0[c][bl + 1] = yb[it].q1;
                    sh_y.d8_0[c][p]    = d8;
                    sh_y.d8_su0[c][p]  = d8_su;
                } else {
                    sh_y.u1[c][bl]     = yb[it].q0;
                    sh_y.u1[c][bl + 1] = yb[it].q1;
                    sh_y.d8_1[c][p]    = d8;
                    sh_y.d8_su1[c][p]  = d8_su;
                }
            }
        }
    };

    auto load_stage = [&](int step, Rdna4mQ45KMcStageBuf<TYPE_X, M_ROWS, FUSE_MODE> & b) __attribute__((always_inline)) {
        const int kbx = min(step * 4 + s_blk, max(n_sb - 1, 0));
        const size_t k_off = size_t(kbx) * BS;
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            const char * xp = x_base + row_byte_off[r] + k_off;
            b.hdr_x[r] = *reinterpret_cast<const uint32_t *>(xp + hdr_off);
            if constexpr (TYPE_X == GGML_TYPE_Q5_K) {
                b.qh_x[r] = *reinterpret_cast<const uint2 *>(xp + qh_off);
            }
            b.qw_x[r] = *reinterpret_cast<const uint4 *>(xp + qw_off);
            if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                const char * gp = g_base + row_byte_off[r] + k_off;
                b.hdr_g[r] = *reinterpret_cast<const uint32_t *>(gp + hdr_off);
                if constexpr (TYPE_X == GGML_TYPE_Q5_K) {
                    b.qh_g[r] = *reinterpret_cast<const uint2 *>(gp + qh_off);
                }
                b.qw_g[r] = *reinterpret_cast<const uint4 *>(gp + qw_off);
            }
        }
    };

    auto compute_stage = [&](const Rdna4mQ45KMcStageBuf<TYPE_X, M_ROWS, FUSE_MODE> & b, int valid_sb) __attribute__((always_inline)) {
        if (s_blk >= valid_sb) {
            return;
        }
        if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
            #pragma unroll
            for (int r = 0; r < M_ROWS; ++r) {
                const uint2 qhx = (TYPE_X == GGML_TYPE_Q5_K) ? b.qh_x[r] : make_uint2(0u, 0u);
                const uint2 qhg = (TYPE_X == GGML_TYPE_Q5_K) ? b.qh_g[r] : make_uint2(0u, 0u);
                const Rdna4mUnpackedQ45K ux = rdna4m_unpack_q45k_row_mc<TYPE_X>(b.hdr_x[r], qhx, b.qw_x[r], sel_01, sel_2, sh_a, mask_a, rot0, rot1);
                const Rdna4mUnpackedQ45K ug = rdna4m_unpack_q45k_row_mc<TYPE_X>(b.hdr_g[r], qhg, b.qw_g[r], sel_01, sel_2, sh_a, mask_a, rot0, rot1);
                #pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                    const int4  u0     = sh_y.u0[c][lane];
                    const int4  u1     = sh_y.u1[c][lane];
                    const float d8_0   = sh_y.d8_0[c][p_half];
                    const float d8_1   = sh_y.d8_1[c][p_half];
                    const float d8_su0 = even_l ? sh_y.d8_su0[c][p_half] : 0.0f;
                    const float d8_su1 = even_l ? sh_y.d8_su1[c][p_half] : 0.0f;
                    rdna4m_dot_q45k_col_mc(ux, u0, u1, d8_0, d8_1, d8_su0, d8_su1, acc_x[r][c]);
                    rdna4m_dot_q45k_col_mc(ug, u0, u1, d8_0, d8_1, d8_su0, d8_su1, acc_g[r][c]);
                }
            }
        } else {
            #pragma unroll
            for (int r0 = 0; r0 < M_ROWS; r0 += 2) {
                const uint2 qhx0 = (TYPE_X == GGML_TYPE_Q5_K) ? b.qh_x[r0] : make_uint2(0u, 0u);
                const Rdna4mUnpackedQ45K ux0 = rdna4m_unpack_q45k_row_mc<TYPE_X>(b.hdr_x[r0], qhx0, b.qw_x[r0], sel_01, sel_2, sh_a, mask_a, rot0, rot1);
                Rdna4mUnpackedQ45K ux1{};
                if constexpr (M_ROWS > 1) {
                    if (r0 + 1 < M_ROWS) {
                        const uint2 qhx1 = (TYPE_X == GGML_TYPE_Q5_K) ? b.qh_x[r0 + 1] : make_uint2(0u, 0u);
                        ux1 = rdna4m_unpack_q45k_row_mc<TYPE_X>(b.hdr_x[r0 + 1], qhx1, b.qw_x[r0 + 1], sel_01, sel_2, sh_a, mask_a, rot0, rot1);
                    }
                }
                #pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                    const int4  u0     = sh_y.u0[c][lane];
                    const int4  u1     = sh_y.u1[c][lane];
                    const float d8_0   = sh_y.d8_0[c][p_half];
                    const float d8_1   = sh_y.d8_1[c][p_half];
                    const float d8_su0 = even_l ? sh_y.d8_su0[c][p_half] : 0.0f;
                    const float d8_su1 = even_l ? sh_y.d8_su1[c][p_half] : 0.0f;
                    rdna4m_dot_q45k_col_mc(ux0, u0, u1, d8_0, d8_1, d8_su0, d8_su1, acc_x[r0][c]);
                    if constexpr (M_ROWS > 1) {
                        if (r0 + 1 < M_ROWS) {
                            rdna4m_dot_q45k_col_mc(ux1, u0, u1, d8_0, d8_1, d8_su0, d8_su1, acc_x[r0 + 1][c]);
                        }
                    }
                }
            }
        }
    };

    if (n_steps > 0) {
        Rdna4mQ45KMcStageBuf<TYPE_X, M_ROWS, FUSE_MODE> buf0, buf1;
        Rdna4mYBlockReg y_next[Y_ITERS];
        load_y_global(0, y_next, 32);
        __builtin_amdgcn_sched_barrier(0);
        load_stage(0, buf0);
        __builtin_amdgcn_sched_barrier(0);
        store_y_lds(y_next);
        __syncthreads();

        int st = 0;
        #pragma unroll 1
        for (; st + 2 < n_steps; st += 2) {
            load_y_global(st + 1, y_next, 32);
            __builtin_amdgcn_sched_barrier(0);
            load_stage(st + 1, buf1);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf0, 4);
            __builtin_amdgcn_sched_barrier(0);
            __syncthreads();
            store_y_lds(y_next);
            __syncthreads();

            load_y_global(st + 2, y_next, 32);
            __builtin_amdgcn_sched_barrier(0);
            load_stage(st + 2, buf0);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf1, 4);
            __builtin_amdgcn_sched_barrier(0);
            __syncthreads();
            store_y_lds(y_next);
            __syncthreads();
        }
        if (st + 1 < n_steps) {
            load_y_global(st + 1, y_next, 32);
            __builtin_amdgcn_sched_barrier(0);
            load_stage(st + 1, buf1);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf0, 4);
            __builtin_amdgcn_sched_barrier(0);
            __syncthreads();
            store_y_lds(y_next);
            __syncthreads();
            compute_stage(buf1, 4);
        } else {
            compute_stage(buf0, 4);
        }
    }

    if ((n_sb & 3) != 0) {
        const int rem_sb = n_sb & 3;
        if (n_steps > 0) {
            __syncthreads();
        }
        Rdna4mQ45KMcStageBuf<TYPE_X, M_ROWS, FUSE_MODE> tail_buf;
        Rdna4mYBlockReg y_tail[Y_ITERS];
        load_y_global(n_steps, y_tail, rem_sb * 8);
        load_stage(n_steps, tail_buf);
        store_y_lds(y_tail);
        __syncthreads();
        compute_stage(tail_buf, rem_sb);
    }

    if (row_base >= int(nrows_x)) {
        return;
    }

    const size_t dst_off = size_t(sample_dst) * stride_sample_dst + size_t(channel_dst) * stride_channel_dst + size_t(row_base);
    float * dst_out = dst + dst_off;
    const float * xb = (FUSE_MODE != RDNA4M_MMVQ_FUSE_NONE && fusion.x_bias)
        ? (reinterpret_cast<const float *>(fusion.x_bias) + dst_off) : nullptr;
    const float * gb = (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP && fusion.gate_bias)
        ? (reinterpret_cast<const float *>(fusion.gate_bias) + dst_off) : nullptr;

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        const size_t col_off = size_t(c) * stride_col_dst;
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            const float sum_x = warp_reduce_sum<32>(acc_x[r][c]);
            float sum_g = 0.0f;
            if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                sum_g = warp_reduce_sum<32>(acc_g[r][c]);
            }
            if (lane == 0 && (row_base + r) < int(nrows_x)) {
                float val = sum_x + (xb ? xb[col_off + r] : 0.0f);
                if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                    const float gval = sum_g + (gb ? gb[col_off + r] : 0.0f);
                    val = rdna4m_apply_glu(val, gval, fusion.glu_op, fusion.glu_limit);
                }
                dst_out[col_off + r] = val;
            }
        }
    }
#endif
}

struct Rdna4mUnpackedQ6K {
    uint2 v0;
    uint2 v1;
    float dsc0;
    float dsc1;
};

__device__ __forceinline__ Rdna4mUnpackedQ6K rdna4m_unpack_q6k_row_mc(
        const uint2 & vl, const uint2 & vh, uint32_t meta, uint32_t rot0, uint32_t rot1) {
    Rdna4mUnpackedQ6K u{};
#if defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    u.v0 = make_uint2(
        (__builtin_amdgcn_alignbit(vh.x, vh.x, rot0) & 0x30303030u) | (vl.x & 0x0F0F0F0Fu),
        (__builtin_amdgcn_alignbit(vh.y, vh.y, rot0) & 0x30303030u) | (vl.y & 0x0F0F0F0Fu));
    u.v1 = make_uint2(
        ((vh.x >> rot1) & 0x30303030u) | ((vl.x >> 4) & 0x0F0F0F0Fu),
        ((vh.y >> rot1) & 0x30303030u) | ((vl.y >> 4) & 0x0F0F0F0Fu));
    const int8_t * m_i8 = reinterpret_cast<const int8_t *>(&meta);
    const uint16_t d_u16 = uint16_t(meta & 0xFFFFu);
    const float d_w = __half2float(*reinterpret_cast<const half *>(&d_u16));
    u.dsc0 = d_w * float(m_i8[2]);
    u.dsc1 = d_w * float(m_i8[3]);
#else
    GGML_UNUSED_VARS(vl, vh, meta, rot0, rot1);
#endif
    return u;
}

__device__ __forceinline__ void rdna4m_dot_q6k_col_mc(
        const Rdna4mUnpackedQ6K & uw, const int2 & u0, const int2 & u1,
        int su0_m32, int su1_m32, float d8_0, float d8_1, float & acc) {
#if defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4)
    int dot0 = __builtin_amdgcn_sudot4(false, int(uw.v0.x), true, u0.x, su0_m32, false);
    dot0     = __builtin_amdgcn_sudot4(false, int(uw.v0.y), true, u0.y, dot0,    false);
    int dot1 = __builtin_amdgcn_sudot4(false, int(uw.v1.x), true, u1.x, su1_m32, false);
    dot1     = __builtin_amdgcn_sudot4(false, int(uw.v1.y), true, u1.y, dot1,    false);
    acc = fmaf(d8_0 * float(dot0), uw.dsc0, fmaf(d8_1 * float(dot1), uw.dsc1, acc));
#else
    GGML_UNUSED_VARS(uw, u0, u1, su0_m32, su1_m32, d8_0, d8_1, acc);
#endif
}

template <int NCOLS>
struct alignas(16) Rdna4mQ6KMcSharedY {
    int2  u0[NCOLS][32];
    int2  u1[NCOLS][32];
    float d8_0[NCOLS][8];
    float d8_1[NCOLS][8];
    int   su0_m32[NCOLS][16];
    int   su1_m32[NCOLS][16];
};

template <int M_ROWS, Rdna4mMmvqFuseMode FUSE_MODE>
struct Rdna4mQ6KMcStageBuf {
    uint2    vl_x[M_ROWS];
    uint2    vh_x[M_ROWS];
    uint32_t meta_x[M_ROWS];
    uint2    vl_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1];
    uint2    vh_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1];
    uint32_t meta_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1];
};

template <int NCOLS, int WARPS_M, int M_ROWS, Rdna4mMmvqFuseMode FUSE_MODE>
__global__ __launch_bounds__(WARPS_M * 32, 12 / WARPS_M)
static void rdna4m_mmvq_q6k_mc_vdr2(
        const char * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        uint32_t ncols_x, uint32_t nrows_x, uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        uint3 channel_ratio, uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint3 sample_ratio, uint32_t stride_sample_x, uint32_t stride_sample_y, uint32_t stride_sample_dst) {
#if !defined(RDNA3) && !defined(RDNA4_M) && !defined(RDNA4)
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                     channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
#else
    if (int(blockIdx.x) * WARPS_M * M_ROWS >= int(nrows_x)) {
        return;
    }
    constexpr size_t BS       = 210u;
    constexpr int    NTHREADS = WARPS_M * 32;
    constexpr int    Y_TOTAL  = 16 * NCOLS;
    constexpr int    Y_ITERS  = (Y_TOTAL + NTHREADS - 1) / NTHREADS;

    __shared__ Rdna4mQ6KMcSharedY<NCOLS> sh_y;

    const int lane     = threadIdx.x;
    const int warp_m   = __builtin_amdgcn_readfirstlane(int(threadIdx.y));
    const int tid      = warp_m * 32 + lane;
    const int row_base = (int(blockIdx.x) * WARPS_M + warp_m) * M_ROWS;

    const uint32_t channel_dst = blockIdx.y;
    const uint32_t channel_x   = fastdiv(channel_dst, channel_ratio);
    const uint32_t sample_dst  = blockIdx.z;
    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);

    const block_q8_1 * y_base = vy + size_t(sample_dst) * stride_sample_y + size_t(channel_dst) * stride_channel_y;
    const size_t x_chan_off   = (size_t(sample_x) * stride_sample_x + size_t(channel_x) * stride_channel_x) * BS;
    const char * x_base       = vx + x_chan_off;
    const char * g_base       = (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) ? (reinterpret_cast<const char *>(fusion.gate) + x_chan_off) : nullptr;

    const int s_blk = lane >> 4;
    const int t16   = lane & 15;
    const int n_hlf = t16 >> 3;
    const int l8    = t16 & 7;
    const int sub   = l8 >> 2;
    const int l4    = l8 & 3;

    const uint32_t rot0    = uint32_t((2 * sub - 4) & 31);
    const uint32_t rot1    = uint32_t(2 * sub);
    const size_t   ql_off  = 8u * size_t(t16);
    const size_t   qh_off  = 128u + 32u * size_t(n_hlf) + 8u * size_t(l4);
    const size_t   sc_off  = 8u * size_t(n_hlf) + size_t(l8 >> 1);
    const int      bq8_sub = 4 * n_hlf + sub;

    size_t row_byte_off[M_ROWS];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) {
        const uint32_t rr = uint32_t(min(row_base + r, int(nrows_x) - 1));
        row_byte_off[r] = size_t(rr) * stride_row_x * BS;
    }

    float acc_x[M_ROWS][NCOLS] = {{0.0f}};
    float acc_g[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1][NCOLS] = {{0.0f}};

    const int n_sb    = int(ncols_x >> 8);
    const int n_steps = n_sb >> 1;
    const int d_lane  = lane >> 2;
    const int s_lane  = lane >> 1;
    const bool even_l = (lane & 1) == 0;
    GGML_UNUSED(bq8_sub);
    GGML_UNUSED(l4);

    auto load_y_global = [&](int step, Rdna4mYBlockReg (&yb)[Y_ITERS], int max_blk16) __attribute__((always_inline)) {
        #pragma unroll
        for (int it = 0; it < Y_ITERS; ++it) {
            const int idx = it * NTHREADS + tid;
            if (idx < Y_TOTAL) {
                const int c     = idx >> 4;
                const int blk16 = idx & 15;
                if (blk16 < max_blk16) {
                    const block_q8_1 * bq8 = y_base + size_t(c) * stride_col_y + size_t(step * 16 + blk16);
                    yb[it].ds = *reinterpret_cast<const uint32_t *>(&bq8->ds);
                    const int * q0 = reinterpret_cast<const int *>(bq8->qs);
                    const int * q1 = reinterpret_cast<const int *>(bq8->qs + 16);
                    yb[it].q0 = make_int4(q0[0], q0[1], q0[2], q0[3]);
                    yb[it].q1 = make_int4(q1[0], q1[1], q1[2], q1[3]);
                } else {
                    yb[it].ds = 0u;
                    yb[it].q0 = make_int4(0, 0, 0, 0);
                    yb[it].q1 = make_int4(0, 0, 0, 0);
                }
            }
        }
    };

    auto store_y_lds = [&](const Rdna4mYBlockReg (&yb)[Y_ITERS]) __attribute__((always_inline)) {
        #pragma unroll
        for (int it = 0; it < Y_ITERS; ++it) {
            const int idx = it * NTHREADS + tid;
            if (idx < Y_TOTAL) {
                const int c     = idx >> 4;
                const int blk16 = idx & 15;
                const int bl    = ((blk16 & 8) << 1) | ((blk16 & 4) << 1) | ((blk16 & 1) << 2);
                const int di    = bl >> 2;
                const int si    = bl >> 1;
                int su_lo = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, yb[it].q0.x, 0,     false);
                su_lo     = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, yb[it].q0.y, su_lo, false);
                su_lo     = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, yb[it].q0.z, su_lo, false);
                su_lo     = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, yb[it].q0.w, su_lo, false);
                int su_hi = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, yb[it].q1.x, 0,     false);
                su_hi     = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, yb[it].q1.y, su_hi, false);
                su_hi     = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, yb[it].q1.z, su_hi, false);
                su_hi     = __builtin_amdgcn_sudot4(true, int(0xE0E0E0E0u), true, yb[it].q1.w, su_hi, false);
                const float d8 = __low2float(*reinterpret_cast<const half2 *>(&yb[it].ds));
                if ((blk16 & 2) == 0) {
                    sh_y.u0[c][bl]          = make_int2(yb[it].q0.x, yb[it].q0.y);
                    sh_y.u0[c][bl + 1]      = make_int2(yb[it].q0.z, yb[it].q0.w);
                    sh_y.u0[c][bl + 2]      = make_int2(yb[it].q1.x, yb[it].q1.y);
                    sh_y.u0[c][bl + 3]      = make_int2(yb[it].q1.z, yb[it].q1.w);
                    sh_y.d8_0[c][di]        = d8;
                    sh_y.su0_m32[c][si]     = su_lo;
                    sh_y.su0_m32[c][si + 1] = su_hi;
                } else {
                    sh_y.u1[c][bl]          = make_int2(yb[it].q0.x, yb[it].q0.y);
                    sh_y.u1[c][bl + 1]      = make_int2(yb[it].q0.z, yb[it].q0.w);
                    sh_y.u1[c][bl + 2]      = make_int2(yb[it].q1.x, yb[it].q1.y);
                    sh_y.u1[c][bl + 3]      = make_int2(yb[it].q1.z, yb[it].q1.w);
                    sh_y.d8_1[c][di]        = d8;
                    sh_y.su1_m32[c][si]     = su_lo;
                    sh_y.su1_m32[c][si + 1] = su_hi;
                }
            }
        }
    };

    auto load_stage = [&](int step, Rdna4mQ6KMcStageBuf<M_ROWS, FUSE_MODE> & b) __attribute__((always_inline)) {
        const int kbx = min(step * 2 + s_blk, max(n_sb - 1, 0));
        const size_t k_off = size_t(kbx) * BS;
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            const char * xp = x_base + row_byte_off[r] + k_off;
            b.vl_x[r]   = rdna4m_load_u64_align2(xp + ql_off);
            b.vh_x[r]   = rdna4m_load_u64_align2(xp + qh_off);
            b.meta_x[r] = rdna4m_load_q6k_meta(xp, sc_off);
            if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                const char * gp = g_base + row_byte_off[r] + k_off;
                b.vl_g[r]   = rdna4m_load_u64_align2(gp + ql_off);
                b.vh_g[r]   = rdna4m_load_u64_align2(gp + qh_off);
                b.meta_g[r] = rdna4m_load_q6k_meta(gp, sc_off);
            }
        }
    };

    auto compute_stage = [&](const Rdna4mQ6KMcStageBuf<M_ROWS, FUSE_MODE> & b, int valid_sb) __attribute__((always_inline)) {
        if (s_blk >= valid_sb) {
            return;
        }
        Rdna4mUnpackedQ6K ux[M_ROWS];
        Rdna4mUnpackedQ6K ug[FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP ? M_ROWS : 1];
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            ux[r] = rdna4m_unpack_q6k_row_mc(b.vl_x[r], b.vh_x[r], b.meta_x[r], rot0, rot1);
            if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                ug[r] = rdna4m_unpack_q6k_row_mc(b.vl_g[r], b.vh_g[r], b.meta_g[r], rot0, rot1);
            }
        }
        #pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const int2  u0      = sh_y.u0[c][lane];
            const int2  u1      = sh_y.u1[c][lane];
            const float d8_0    = sh_y.d8_0[c][d_lane];
            const float d8_1    = sh_y.d8_1[c][d_lane];
            const int   su0_m32 = even_l ? sh_y.su0_m32[c][s_lane] : 0;
            const int   su1_m32 = even_l ? sh_y.su1_m32[c][s_lane] : 0;
            #pragma unroll
            for (int r = 0; r < M_ROWS; ++r) {
                rdna4m_dot_q6k_col_mc(ux[r], u0, u1, su0_m32, su1_m32, d8_0, d8_1, acc_x[r][c]);
                if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                    rdna4m_dot_q6k_col_mc(ug[r], u0, u1, su0_m32, su1_m32, d8_0, d8_1, acc_g[r][c]);
                }
            }
        }
    };

    if (n_steps > 0) {
        Rdna4mQ6KMcStageBuf<M_ROWS, FUSE_MODE> buf0, buf1;
        Rdna4mYBlockReg y_next[Y_ITERS];
        load_y_global(0, y_next, 16);
        __builtin_amdgcn_sched_barrier(0);
        load_stage(0, buf0);
        __builtin_amdgcn_sched_barrier(0);
        store_y_lds(y_next);
        rdna4m_lds_barrier();

        int st = 0;
        #pragma unroll 1
        for (; st + 2 < n_steps; st += 2) {
            load_y_global(st + 1, y_next, 16);
            __builtin_amdgcn_sched_barrier(0);
            load_stage(st + 1, buf1);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf0, 2);
            __builtin_amdgcn_sched_barrier(0);
            rdna4m_lds_barrier();
            store_y_lds(y_next);
            rdna4m_lds_barrier();

            load_y_global(st + 2, y_next, 16);
            __builtin_amdgcn_sched_barrier(0);
            load_stage(st + 2, buf0);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf1, 2);
            __builtin_amdgcn_sched_barrier(0);
            rdna4m_lds_barrier();
            store_y_lds(y_next);
            rdna4m_lds_barrier();
        }
        if (st + 1 < n_steps) {
            load_y_global(st + 1, y_next, 16);
            __builtin_amdgcn_sched_barrier(0);
            load_stage(st + 1, buf1);
            __builtin_amdgcn_sched_barrier(0);
            compute_stage(buf0, 2);
            __builtin_amdgcn_sched_barrier(0);
            rdna4m_lds_barrier();
            store_y_lds(y_next);
            rdna4m_lds_barrier();
            compute_stage(buf1, 2);
        } else {
            compute_stage(buf0, 2);
        }
    }

    if ((n_sb & 1) != 0) {
        if (n_steps > 0) {
            rdna4m_lds_barrier();
        }
        Rdna4mQ6KMcStageBuf<M_ROWS, FUSE_MODE> tail_buf;
        Rdna4mYBlockReg y_tail[Y_ITERS];
        load_y_global(n_steps, y_tail, 8);
        load_stage(n_steps, tail_buf);
        store_y_lds(y_tail);
        rdna4m_lds_barrier();
        compute_stage(tail_buf, 1);
    }

    if (row_base >= int(nrows_x)) {
        return;
    }

    const size_t dst_off = size_t(sample_dst) * stride_sample_dst + size_t(channel_dst) * stride_channel_dst + size_t(row_base);
    float * dst_out = dst + dst_off;
    const float * xb = (FUSE_MODE != RDNA4M_MMVQ_FUSE_NONE && fusion.x_bias)
        ? (reinterpret_cast<const float *>(fusion.x_bias) + dst_off) : nullptr;
    const float * gb = (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP && fusion.gate_bias)
        ? (reinterpret_cast<const float *>(fusion.gate_bias) + dst_off) : nullptr;

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        const size_t col_off = size_t(c) * stride_col_dst;
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            const float sum_x = warp_reduce_sum<32>(acc_x[r][c]);
            float sum_g = 0.0f;
            if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                sum_g = warp_reduce_sum<32>(acc_g[r][c]);
            }
            if (lane == 0 && (row_base + r) < int(nrows_x)) {
                float val = sum_x + (xb ? xb[col_off + r] : 0.0f);
                if constexpr (FUSE_MODE == RDNA4M_MMVQ_FUSE_GATE_UP) {
                    const float gval = sum_g + (gb ? gb[col_off + r] : 0.0f);
                    val = rdna4m_apply_glu(val, gval, fusion.glu_op, fusion.glu_limit);
                }
                dst_out[col_off + r] = val;
            }
        }
    }
#endif
}

#endif // GGML_HIP_RDNA4M_OPT_MMVQ_MC

static inline bool ggml_cuda_try_mmvq_rdna4m(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        int ncols_x, int nrows_x, int ncols_dst,
        int stride_row_x, int stride_col_y, int stride_col_dst,
        int nchannels_x, int nchannels_y, int nchannels_dst,
        int stride_channel_x, int stride_channel_y, int stride_channel_dst,
        int nsamples_x, int nsamples_dst, int stride_sample_x, int stride_sample_y, int stride_sample_dst,
        cudaStream_t stream) {
    GGML_UNUSED_VARS(nchannels_y, stride_col_y, stride_col_dst);
    if (ncols_dst < 1 || ncols_dst > 8 || ids != nullptr || nrows_x <= 0 || (ncols_x & 255) != 0) {
        return false;
    }
    if (fusion.shared_up != nullptr || fusion.x_scale != nullptr || fusion.gate_scale != nullptr) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (ncols_dst >= 2) {
#if GGML_HIP_RDNA4M_OPT_MMVQ_MC
        if (!ggml_hip_rdna4m_mmvq_mc_arch_enabled(cc)) {
            return false;
        }
        const uint3 channel_ratio_fd = init_fastdiv_values(nchannels_dst / nchannels_x);
        const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst / nsamples_x);

        auto launch_mc_q45k = [&](auto type_tag, auto ncols_tag) -> bool {
            constexpr ggml_type TX = decltype(type_tag)::value;
            constexpr int       NC = decltype(ncols_tag)::value;
            if ((reinterpret_cast<uintptr_t>(vx) & 15u) != 0 ||
                (fusion.gate != nullptr && (reinterpret_cast<uintptr_t>(fusion.gate) & 15u) != 0)) {
                return false;
            }
            constexpr int WARPS_M = 4;
            const dim3 block(32, WARPS_M, 1);
            if (fusion.gate != nullptr) {
                constexpr int M_ROWS = (NC <= 4 && TX == GGML_TYPE_Q4_K) ? 2 : 1;
                const dim3 grid((nrows_x + WARPS_M * M_ROWS - 1) / (WARPS_M * M_ROWS), nchannels_dst, nsamples_dst);
                rdna4m_mmvq_q45k_mc_vdr4<TX, NC, WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_GATE_UP><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                return true;
            }
            constexpr int M_ROWS = (NC <= 4) ? ((TX == GGML_TYPE_Q4_K) ? 4 : 3) : 2;
            const dim3 grid((nrows_x + WARPS_M * M_ROWS - 1) / (WARPS_M * M_ROWS), nchannels_dst, nsamples_dst);
            if (fusion.x_bias != nullptr) {
                rdna4m_mmvq_q45k_mc_vdr4<TX, NC, WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_BIAS><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            } else {
                rdna4m_mmvq_q45k_mc_vdr4<TX, NC, WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_NONE><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            }
            return true;
        };

        auto launch_mc_q6k = [&](auto ncols_tag) -> bool {
            constexpr int NC = decltype(ncols_tag)::value;
            if ((reinterpret_cast<uintptr_t>(vx) & 1u) != 0 ||
                (fusion.gate != nullptr && (reinterpret_cast<uintptr_t>(fusion.gate) & 1u) != 0)) {
                return false;
            }
            constexpr int WARPS_M = (NC <= 4) ? 2 : 4;
            const dim3 block(32, WARPS_M, 1);
            if (fusion.gate != nullptr) {
                constexpr int M_ROWS = (NC <= 4) ? 2 : 1;
                const dim3 grid((nrows_x + WARPS_M * M_ROWS - 1) / (WARPS_M * M_ROWS), nchannels_dst, nsamples_dst);
                rdna4m_mmvq_q6k_mc_vdr2<NC, WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_GATE_UP><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
                return true;
            }
            constexpr int M_ROWS = (NC <= 4) ? 4 : 2;
            const dim3 grid((nrows_x + WARPS_M * M_ROWS - 1) / (WARPS_M * M_ROWS), nchannels_dst, nsamples_dst);
            if (fusion.x_bias != nullptr) {
                rdna4m_mmvq_q6k_mc_vdr2<NC, WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_BIAS><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            } else {
                rdna4m_mmvq_q6k_mc_vdr2<NC, WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_NONE><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            }
            return true;
        };

        auto dispatch_ncols = [&](auto fn) -> bool {
            switch (ncols_dst) {
                case 2: return fn(std::integral_constant<int, 2>{});
                case 3: return fn(std::integral_constant<int, 3>{});
                case 4: return fn(std::integral_constant<int, 4>{});
                case 5: return fn(std::integral_constant<int, 5>{});
                case 6: return fn(std::integral_constant<int, 6>{});
                case 7: return fn(std::integral_constant<int, 7>{});
                case 8: return fn(std::integral_constant<int, 8>{});
                default: return false;
            }
        };

        if (type_x == GGML_TYPE_Q4_K) {
            return dispatch_ncols([&](auto nc) { return launch_mc_q45k(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}, nc); });
        }
        if (type_x == GGML_TYPE_Q5_K) {
            return dispatch_ncols([&](auto nc) { return launch_mc_q45k(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}, nc); });
        }
        if (type_x == GGML_TYPE_Q6_K) {
            return dispatch_ncols([&](auto nc) { return launch_mc_q6k(nc); });
        }
        return false;
#else
        return false;
#endif // GGML_HIP_RDNA4M_OPT_MMVQ_MC
    }

#if GGML_HIP_RDNA4M_OPT_MMVQ
    if (!ggml_hip_rdna4m_mmvq_arch_enabled(cc)) {
        return false;
    }

    auto launch_q45k = [&](auto type_tag) -> bool {
        constexpr ggml_type TX = decltype(type_tag)::value;
        if ((reinterpret_cast<uintptr_t>(vx) & 15u) != 0 ||
            (fusion.gate != nullptr && (reinterpret_cast<uintptr_t>(fusion.gate) & 15u) != 0)) {
            return false;
        }
        const uint3 channel_ratio_fd = init_fastdiv_values(nchannels_dst / nchannels_x);
        const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst / nsamples_x);
        constexpr int WARPS_M = 2;
        const dim3 block(32, WARPS_M, 1);

        if (fusion.gate != nullptr) {
            constexpr int M_ROWS = (TX == GGML_TYPE_Q5_K) ? 1 : 2;
            const dim3 grid((nrows_x + WARPS_M * M_ROWS - 1) / (WARPS_M * M_ROWS), nchannels_dst, nsamples_dst);
            rdna4m_mmvq_q45k_vdr4<TX, WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_GATE_UP><<<grid, block, 0, stream>>>(
                reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                ncols_x, nrows_x, stride_row_x, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            return true;
        }
        if (nrows_x * nchannels_dst >= 512) {
            constexpr int M_ROWS = (TX == GGML_TYPE_Q5_K) ? 3 : 4;
            const dim3 grid((nrows_x + WARPS_M * M_ROWS - 1) / (WARPS_M * M_ROWS), nchannels_dst, nsamples_dst);
            if (fusion.x_bias != nullptr) {
                rdna4m_mmvq_q45k_vdr4<TX, WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_BIAS><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            } else {
                rdna4m_mmvq_q45k_vdr4<TX, WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_NONE><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            }
        } else {
            constexpr int M_ROWS = 1;
            const dim3 grid((nrows_x + WARPS_M * M_ROWS - 1) / (WARPS_M * M_ROWS), nchannels_dst, nsamples_dst);
            if (fusion.x_bias != nullptr) {
                rdna4m_mmvq_q45k_vdr4<TX, WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_BIAS><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            } else {
                rdna4m_mmvq_q45k_vdr4<TX, WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_NONE><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            }
        }
        return true;
    };

    if (type_x == GGML_TYPE_Q4_K) {
        return launch_q45k(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
    }
    if (type_x == GGML_TYPE_Q5_K) {
        return launch_q45k(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
    }
    if (type_x == GGML_TYPE_Q6_K) {
        if ((reinterpret_cast<uintptr_t>(vx) & 1u) != 0 ||
            (fusion.gate != nullptr && (reinterpret_cast<uintptr_t>(fusion.gate) & 1u) != 0)) {
            return false;
        }
        const uint3 channel_ratio_fd = init_fastdiv_values(nchannels_dst / nchannels_x);
        const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst / nsamples_x);
        constexpr int WARPS_M = 2;
        const dim3 block(32, WARPS_M, 1);

        if (fusion.gate != nullptr) {
            constexpr int M_ROWS = 2;
            const dim3 grid((nrows_x + WARPS_M * M_ROWS - 1) / (WARPS_M * M_ROWS), nchannels_dst, nsamples_dst);
            rdna4m_mmvq_q6k_vdr2<WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_GATE_UP><<<grid, block, 0, stream>>>(
                reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                ncols_x, nrows_x, stride_row_x, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            return true;
        }
        if (nrows_x * nchannels_dst >= 512) {
            constexpr int M_ROWS = 4;
            const dim3 grid((nrows_x + WARPS_M * M_ROWS - 1) / (WARPS_M * M_ROWS), nchannels_dst, nsamples_dst);
            if (fusion.x_bias != nullptr) {
                rdna4m_mmvq_q6k_vdr2<WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_BIAS><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            } else {
                rdna4m_mmvq_q6k_vdr2<WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_NONE><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            }
        } else {
            constexpr int M_ROWS = 1;
            const dim3 grid((nrows_x + WARPS_M * M_ROWS - 1) / (WARPS_M * M_ROWS), nchannels_dst, nsamples_dst);
            if (fusion.x_bias != nullptr) {
                rdna4m_mmvq_q6k_vdr2<WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_BIAS><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            } else {
                rdna4m_mmvq_q6k_vdr2<WARPS_M, M_ROWS, RDNA4M_MMVQ_FUSE_NONE><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const char *>(vx), reinterpret_cast<const block_q8_1 *>(vy), fusion, dst,
                    ncols_x, nrows_x, stride_row_x, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst);
            }
        }
        return true;
    }
    return false;
#else
    GGML_UNUSED_VARS(vx, type_x, vy, fusion, dst, ncols_x, nrows_x, stride_row_x,
                     nchannels_x, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                     nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream, cc);
    return false;
#endif // GGML_HIP_RDNA4M_OPT_MMVQ
}

#endif // GGML_HIP_RDNA4M_OPT_MMVQ || GGML_HIP_RDNA4M_OPT_MMVQ_MC
