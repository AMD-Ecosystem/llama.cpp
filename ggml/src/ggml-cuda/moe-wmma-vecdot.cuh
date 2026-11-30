#pragma once

#include "common.cuh"
#include "vecdotq.cuh"

// The vec_dot_*_q8_1 products of MMVQ on expert weights repacked by moe-wmma.cu. we is the expert, R its rows, U the
// blocks per row; the parts of block u of row row are in the planes of moe-wmma.cu at gk = (row/32)*U + u and
// r32 = row % 32. iqs and the arithmetic are those of the vec_dot_*_q8_1 function of the type.
template <ggml_type type>
static __device__ __forceinline__ float vec_dot_rp_q8_1(
        const uint8_t * __restrict__ we, const int R, const int U, const int row, const int u,
        const block_q8_1 * __restrict__ bq8_1, const int iqs) {
#if defined(GGML_USE_HIP)
    const size_t gk  = (size_t) (row / 32) * U + u;
    const int    r32 = row % 32;
    const size_t RU  = (size_t) R * U;

    if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const int ib = iqs / 2;
        const int2 q3_packed = make_int2(*(const int *) (we + ((gk * 2 + 0) * 32 + r32) * 32 + 4 * ib),
                                         *(const int *) (we + ((gk * 2 + 1) * 32 + r32) * 32 + 4 * ib));
        const uint8_t * q3 = (const uint8_t *) &q3_packed;
        const uint32_t aux32 = *(const uint32_t *) (we + RU * 64 + (gk * 32 + r32) * 32 + 4 * ib);
        const half     d     = *(const half *) (we + RU * 96 + (gk * 32 + r32) * 2);

        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
            const uint8_t  v      = aux32 >> (7*l0/2);
            const uint32_t s8     = v ^ (__popc(v) & 1) << 7;
            const int      grid_l = iq_grid_signed(grid_pos.x, s8);
            const int      grid_h = iq_grid_signed(grid_pos.y, s8 >> 4);
            sumi = ggml_cuda_dp4a(grid_l, get_int_b4(bq8_1[ib].qs, l0 + 0), sumi);
            sumi = ggml_cuda_dp4a(grid_h, get_int_b4(bq8_1[ib].qs, l0 + 1), sumi);
        }
        const int ls = aux32 >> 28;
        sumi = (ls*sumi + sumi/2)/2;
        return __half2float(d) * __low2float(bq8_1[ib].ds) * sumi;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        const int ib = iqs / 2;
        const uint32_t w0 = *(const uint32_t *) (we + ((gk * 2 + 0) * 32 + r32) * 32 + 4 * ib);
        const uint32_t w1 = *(const uint32_t *) (we + ((gk * 2 + 1) * 32 + r32) * 32 + 4 * ib);
        const uint32_t qs_packed    = (w0 & 0xFFFF) | (w1 << 16);
        const uint32_t signs_packed = (w0 >> 16) | (w1 & 0xFFFF0000);
        const uint8_t * qs             = (const uint8_t *) &qs_packed;
        const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed;
        const uint8_t * meta = we + RU * 64 + (gk * 32 + r32) * 16;
        const int  qh = meta[ib];
        const int  ls0 = meta[8 + ib] & 0x0F;
        const int  ls1 = meta[8 + ib] >> 4;
        const half d   = *(const half *) (we + RU * 80 + (gk * 32 + r32) * 2);

        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int * grid_pos = (const int *)(iq2s_grid + (qs[l0/2] | ((qh << (8-l0)) & 0x300)));
            const int grid_l = iq_grid_signed(grid_pos[0], signs_packed_8[l0/2]);
            const int grid_h = iq_grid_signed(grid_pos[1], signs_packed_8[l0/2] >> 4);
            const int u0 = get_int_b4(bq8_1[ib].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[ib].qs, l0 + 1);
            if (l0 < 4) {
                sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
                sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
            } else {
                sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
                sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
            }
        }
        const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
        return __half2float(d) * __low2float(bq8_1[ib].ds) * sumi;
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        // half h holds values 16 h + 8 w + j (low nibble of byte j of word w) and 16 h + 8 w + j + 4 (high nibble)
        const int ib = iqs / 4;
        const uint2 h0 = *(const uint2 *) (we + ((gk * 2 + 0) * 32 + r32) * 64 + 8 * ib);
        const uint2 h1 = *(const uint2 *) (we + ((gk * 2 + 1) * 32 + r32) * 64 + 8 * ib);
        const uint2 meta = *(const uint2 *) (we + RU * 128 + (gk * 32 + r32) * 8);
        const uint32_t * values = (const uint32_t *) kvalues_iq4nl;
        auto lut = [&](const uint32_t q) {
            const uint32_t lo = ggml_hip_perm(values[1], values[0], q & 0x07070707);
            const uint32_t hi = ggml_hip_perm(values[3], values[2], q & 0x07070707);
            return (int) ggml_hip_perm(hi, lo, 0x03020100 | ((q & 0x08080808) >> 1));
        };
        const uint32_t x[4] = { h0.x, h0.y, h1.x, h1.y };
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = ggml_cuda_dp4a(lut(x[j]),      get_int_b4(bq8_1[ib].qs, 2*j + 0), sumi);
            sumi = ggml_cuda_dp4a(lut(x[j] >> 4), get_int_b4(bq8_1[ib].qs, 2*j + 1), sumi);
        }
        const int ls = ((meta.y >> (4*ib)) & 0x0F) | (((meta.x >> (16 + 2*ib)) & 0x03) << 4);
        sumi *= ls - 32;
        return __half2float(__ushort_as_half((uint16_t) meta.x)) * __low2float(bq8_1[ib].ds) * sumi;
    } else if constexpr (type == GGML_TYPE_Q5_0) {
        const size_t gi = gk * 32 + r32;
        const int qh = *(const int *) (we + RU * 16 + gi * 4);
        int vl[VDR_Q5_0_Q8_1_MMVQ];
        int vh[VDR_Q5_0_Q8_1_MMVQ];
        int  u[2*VDR_Q5_0_Q8_1_MMVQ];
#pragma unroll
        for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
            vl[i]    = *(const int *) (we + gi * 16 + 4 * (iqs + i));
            vh[i]    = qh >> (4 * (iqs + i));
            u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
            u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
        }
        const float d = __half2float(*(const half *) (we + RU * 20 + gi * 2));
        return vec_dot_q5_0_q8_1_impl<VDR_Q5_0_Q8_1_MMVQ>(vl, vh, u, d, bq8_1->ds);
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {
        const size_t gi = gk * 32 + r32;
        const int * q8 = (const int *) bq8_1->qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
            const int2 v = get_int_from_table_16(*(const int *) (we + gi * 16 + 4 * (iqs + l)), kvalues_iq4nl);
            sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
            sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
        }
        return __half2float(*(const half *) (we + RU * 16 + gi * 2)) * __low2float(bq8_1->ds) * sumi;
    } else if constexpr (type == GGML_TYPE_Q2_0) {
        // word 2 iqs + h holds values 32 iqs + 16 h + v, v at bits 2 (v / 4) of byte v % 4
        const size_t gi = gk * 32 + r32;
        const uint2 x = *(const uint2 *) (we + gi * 16 + 8 * iqs);
        const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q0 = ggml_hip_perm(0x020100FF, 0x020100FF, (x.x >> (2 * i)) & 0x03030303);
            const int q1 = ggml_hip_perm(0x020100FF, 0x020100FF, (x.y >> (2 * i)) & 0x03030303);
            sumi = ggml_cuda_dp4a(get_int_b4(bq8_1_chunk->qs, i + 0), q0, sumi);
            sumi = ggml_cuda_dp4a(get_int_b4(bq8_1_chunk->qs, i + 4), q1, sumi);
        }
        const float d2 = __half2float(*(const half *) (we + RU * 16 + gi * 2));
        return d2 * __low2float(bq8_1_chunk->ds) * sumi;
    } else {
        static_assert(type == GGML_TYPE_COUNT, "unsupported type");
        return 0.0f;
    }
#else
    GGML_UNUSED_VARS(we, R, U, row, u, bq8_1, iqs);
    return 0.0f;
#endif // defined(GGML_USE_HIP)
}

// the VDR of the vec_dot_*_q8_1 functions for MMVQ
template <ggml_type type>
static constexpr __device__ int vec_dot_rp_vdr() {
    switch (type) {
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        default:                return 1;
    }
}

// row . y for the row of this lane alone, on an expert we repacked by moe-wmma.cu with nrows rows; the blocks of
// part ip of np equal parts of the row
template <ggml_type type>
static __device__ __forceinline__ float vec_dot_rp_row(
        const uint8_t * __restrict__ we, const block_q8_1 * __restrict__ y, const int row, const int nrows, const int ncols_x,
        const int ip = 0, const int np = 1) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = vec_dot_rp_vdr<type>();

    const int blocks_per_row_x = ncols_x / qk;
    const int kb0 = ip * blocks_per_row_x / np;
    const int kb1 = (ip + 1) * blocks_per_row_x / np;
    float tmp = 0.0f;
    for (int kbx = kb0; kbx < kb1; ++kbx) {
#pragma unroll
        for (int kqs = 0; kqs < qi; kqs += vdr) {
            tmp += vec_dot_rp_q8_1<type>(we, nrows, blocks_per_row_x, row, kbx, &y[kbx * (qk/QK8_1)], kqs);
        }
    }
    return tmp;
}
