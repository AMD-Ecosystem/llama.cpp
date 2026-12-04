#pragma once

#ifndef RDNA4M_STANDALONE_BENCH
#include "hip-rdna4m-config.cuh"
#endif

#if GGML_HIP_RDNA4M_MMQ || defined(RDNA4M_STANDALONE_BENCH)

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using int32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;
using halfx8_t  = __attribute__((ext_vector_type(8))) _Float16;
using floatx8_t = __attribute__((ext_vector_type(8))) float;

struct block_q4_K_rdna4m {
    half2   dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(block_q4_K_rdna4m) == 144, "block_q4_K_rdna4m size");

struct block_q5_K_rdna4m {
    half2   dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(block_q5_K_rdna4m) == 176, "block_q5_K_rdna4m size");

struct alignas(16) tile16_q8_rdna4m {
    uint4 qs[4][32];      // 2,048 B
    uint2 sums[16];       //   128 B (scaled by 1/64 to prevent FP16 overflow up to 4.19M)
    float d_pair[2][16];  //   128 B (K=64 per-pair FP32 scale -> 4x finer outlier isolation, 2,304 B total)
};
static_assert(sizeof(tile16_q8_rdna4m) == 2304, "tile16_q8_rdna4m size");

__device__ __forceinline__ int rdna4m_mad24(int a, int b, int c) {
    return __mul24(a, b) + c;
}

// Fast barrier-free K=64 pair-scale quantizer (1 Wave32 = 128 floats, 0 __syncthreads)
static __global__ void quantize_tile16_k256_rdna4m(
        const float * __restrict__ x, tile16_q8_rdna4m * __restrict__ y_tiles,
        int K, int64_t s11, int nt16, int N_actual) {
    const int col  = blockIdx.x, kh = blockIdx.y, lane = threadIdx.x;
    const int i0   = kh * 128 + lane * 4;
    const float4 xi = (col < N_actual)
        ? *reinterpret_cast<const float4 *>(x + (size_t)col * s11 + i0)
        : make_float4(0.f, 0.f, 0.f, 0.f);

    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));

    const float d_inv = (amax > 0.f) ? (127.0f / amax) : 0.f;
    const float d     = (amax > 0.f) ? (amax / 127.0f) : 0.f;
    char4 q{ (signed char)__float2int_rn(xi.x * d_inv), (signed char)__float2int_rn(xi.y * d_inv),
             (signed char)__float2int_rn(xi.z * d_inv), (signed char)__float2int_rn(xi.w * d_inv) };

    int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) sum_q += __shfl_xor(sum_q, off, 32);

    const int t16 = col >> 4, c16 = col & 15;
    const int s_loc = lane >> 3, hw = (lane >> 2) & 1, word = lane & 3;
    tile16_q8_rdna4m & out_t = y_tiles[kh * nt16 + t16];
    reinterpret_cast<char4 *>(&out_t.qs[s_loc][(hw << 4) | c16])[word] = q;
    if ((lane & 15) == 0) out_t.d_pair[lane >> 4][c16] = d;
    if ((lane & 7)  == 0) reinterpret_cast<_Float16 *>(&out_t.sums[c16])[s_loc] = (_Float16)(d * float(sum_q) * 0.015625f);
}

template <int NTILES_J>
struct alignas(16) SharedZBC_Q4K {
    tile16_q8_rdna4m y_tiles[NTILES_J]; // 4->9,216 B; 8->18,432 B
    uint4            x_packed[4 * 145]; // 9,280 B
    uint2            x_sc8[8][8];       //   512 B
    float4           x_drow[16];        //   256 B
    uint2            x_m[2][64];        // 1,024 B
};

template <typename ShT>
__device__ __forceinline__ void rdna4m_commit_meta_mad24(
        ShT * __restrict__ sh, int pf_m0, int pf_m1, int warp, int lane) {
    const int g4 = lane & 28;
    uint8_t * sc_b = reinterpret_cast<uint8_t *>(sh->x_sc8);
    float   * d_f  = reinterpret_cast<float *>(sh->x_drow);
    auto unpack_one = [&](int val, int r_base) {
        const int w0 = __shfl(val, g4 + 0, 32);
        const int s0 = __shfl(val, g4 + 1, 32);
        const int s1 = __shfl(val, g4 + 2, 32);
        const int s2 = __shfl(val, g4 + 3, 32);
        if ((lane & 3) < 2) {
            const int r   = r_base + (lane >> 2);
            const int ksc = lane & 1;
            const int sc32 = (ksc == 0) ? (s0 & 0x3F3F3F3F) : ((s2 & 0x0F0F0F0F) | ((s0 >> 2) & 0x30303030));
            const int  m32 = (ksc == 0) ? (s1 & 0x3F3F3F3F) : (((s2 >> 4) & 0x0F0F0F0F) | ((s1 >> 2) & 0x30303030));
            const uint8_t * sc8 = reinterpret_cast<const uint8_t *>(&sc32);
            const uint8_t *  m8 = reinterpret_cast<const uint8_t *>(&m32);
            const float2 dm = __half22float2(*reinterpret_cast<const half2 *>(&w0));
            if (ksc == 0) d_f[r] = dm.x;
            uint2 m_pack;
            _Float16 * m_h = reinterpret_cast<_Float16 *>(&m_pack);
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                sc_b[(4 * ksc + l) * 64 + r] = sc8[l];
                m_h[l]                       = (_Float16)(-dm.y * 64.0f * float(m8[l]));
            }
            sh->x_m[ksc][r] = m_pack;
        }
    };
    unpack_one(pf_m0, warp * 16 + 0);
    unpack_one(pf_m1, warp * 16 + 8);
}

// ============================================================================
// 1. Q4_K PairMad24 Kernel (J_TILE = 16/32/64/128, optional SwiGLU or Residual ADD)
// ============================================================================
template <int J_TILE, bool FUSE_SWIGLU_UP = false, bool HAS_RESIDUAL = false, int MIN_WG = 3, int GRP_J = 2>
__global__ __launch_bounds__(128, MIN_WG)
void rdna4m_q4k_pairmad24(
        const block_q4_K_rdna4m * __restrict__ x, const tile16_q8_rdna4m * __restrict__ y_tiles,
        float * __restrict__ dst, int M, int N, int K, int nt16,
        const float * __restrict__ aux_in = nullptr, int64_t aux_s1 = 0) {
#if defined(AMD_WMMA_128B_AVAILABLE) || defined(RDNA4_M)
    constexpr int NTILES_J  = J_TILE / 16;
    constexpr int EFF_GRP_J = (NTILES_J < GRP_J) ? NTILES_J : GRP_J;
    constexpr int Y_INTS    = NTILES_J * 576;
    constexpr int PF_Y_FULL = Y_INTS / 128;
    constexpr int PF_Y_REM  = Y_INTS % 128;
    constexpr int PF_Y_CNT  = (Y_INTS + 127) / 128;
    extern __shared__ char smem_raw[];
    SharedZBC_Q4K<NTILES_J> * sh = reinterpret_cast<SharedZBC_Q4K<NTILES_J> *>(smem_raw);

    const int it = blockIdx.x, jt = blockIdx.y;
    const int col_low = jt * J_TILE, row_low = it * 64;
    const int i_max = M - row_low - 1, j_sup = min(J_TILE, N - col_low);
    const int n_sb = K >> 8, n_halves = K >> 7, kbx_base = row_low * n_sb;
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int r_lane = lane & 15, half_w = lane >> 4, i0 = warp * 16;
    const uint32_t hw_mask = (half_w == 0) ? 0xFFFFFFFFu : 0u;
    const int x_read_off   = warp * 36 + half_w * 20 + r_lane;
    const int p_hw_word    = ((lane >> 3) * 145 + ((lane >> 2) & 1) * 20) * 4 + (lane & 3);

    floatx8_t acc[NTILES_J];
    #pragma unroll
    for (int j = 0; j < NTILES_J; ++j) acc[j] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    {
        int * x_i32 = reinterpret_cast<int *>(sh->x_packed);
        #pragma unroll
        for (int r_it = 0; r_it < 16; ++r_it) {
            const int r = r_it * 4 + warp;
            x_i32[((r >> 4) * 36 + (r & 15)) * 4 + p_hw_word] =
                reinterpret_cast<const int *>((x + kbx_base + min(r, i_max) * n_sb)->qs)[lane];
        }
        const int rm0 = warp * 16 + (lane >> 2), rm1 = rm0 + 8;
        const int m0  = reinterpret_cast<const int *>(x + kbx_base + min(rm0, i_max) * n_sb)[lane & 3];
        const int m1  = reinterpret_cast<const int *>(x + kbx_base + min(rm1, i_max) * n_sb)[lane & 3];
        rdna4m_commit_meta_mad24(sh, m0, m1, warp, lane);

        const int * y_src0 = reinterpret_cast<const int *>(&y_tiles[0 * nt16 + jt * NTILES_J]);
        int * y_dst = reinterpret_cast<int *>(sh->y_tiles);
        #pragma unroll
        for (int u = 0; u < PF_Y_FULL; ++u) y_dst[u * 128 + tid] = y_src0[u * 128 + tid];
        if constexpr (PF_Y_REM > 0) {
            if (tid < PF_Y_REM) y_dst[PF_Y_FULL * 128 + tid] = y_src0[PF_Y_FULL * 128 + tid];
        }
    }
    __syncthreads();

    for (int kh = 0; kh < n_halves; ++kh) {
        const int h = kh & 1, next_kh = kh + 1;
        int pf_y[PF_Y_CNT], pf_x[16], pf_m0 = 0, pf_m1 = 0;
        if (next_kh < n_halves) {
            const int * y_next = reinterpret_cast<const int *>(&y_tiles[next_kh * nt16 + jt * NTILES_J]);
            #pragma unroll
            for (int u = 0; u < PF_Y_FULL; ++u) pf_y[u] = y_next[u * 128 + tid];
            if constexpr (PF_Y_REM > 0) {
                if (tid < PF_Y_REM) pf_y[PF_Y_FULL] = y_next[PF_Y_FULL * 128 + tid];
            }
            if (h == 1) {
                const int next_kb = next_kh >> 1;
                #pragma unroll
                for (int r_it = 0; r_it < 16; ++r_it) {
                    const int r = r_it * 4 + warp;
                    pf_x[r_it] = reinterpret_cast<const int *>((x + kbx_base + next_kb + min(r, i_max) * n_sb)->qs)[lane];
                }
                const int rm0 = warp * 16 + (lane >> 2), rm1 = rm0 + 8;
                pf_m0 = reinterpret_cast<const int *>(x + kbx_base + next_kb + min(rm0, i_max) * n_sb)[lane & 3];
                pf_m1 = reinterpret_cast<const int *>(x + kbx_base + next_kb + min(rm1, i_max) * n_sb)[lane & 3];
            }
        }

        {
            uint2 ma_u = sh->x_m[h][i0 + r_lane];
            ma_u.x &= hw_mask; ma_u.y &= hw_mask;
            halfx8_t ma_h = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<uint2 *>(&ma_h) = ma_u;
            #pragma unroll
            for (int jt_sub = 0; jt_sub < NTILES_J; ++jt_sub) {
                uint2 sb_u = sh->y_tiles[jt_sub].sums[r_lane];
                sb_u.x &= hw_mask; sb_u.y &= hw_mask;
                halfx8_t sb_h = {0,0,0,0,0,0,0,0};
                *reinterpret_cast<uint2 *>(&sb_h) = sb_u;
                acc[jt_sub] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ma_h, sb_h, acc[jt_sub]);
            }
        }

        #pragma unroll 1
        for (int p_loc = 0; p_loc < 2; ++p_loc) {
            const int p = 2 * h + p_loc, s0 = 4 * h + 2 * p_loc, sl0 = 2 * p_loc;
            const uint4 qp = sh->x_packed[p * 145 + x_read_off];
            const int32x2_t a0_0 = { int(qp.x & 0x0F0F0F0Fu), int(qp.y & 0x0F0F0F0Fu) };
            const int32x2_t a1_0 = { int(qp.z & 0x0F0F0F0Fu), int(qp.w & 0x0F0F0F0Fu) };
            const int32x2_t a0_1 = { int((qp.x >> 4) & 0x0F0F0F0Fu), int((qp.y >> 4) & 0x0F0F0F0Fu) };
            const int32x2_t a1_1 = { int((qp.z >> 4) & 0x0F0F0F0Fu), int((qp.w >> 4) & 0x0F0F0F0Fu) };

            const uint2 scu0 = sh->x_sc8[s0 + 0][warp * 2 + half_w];
            const uint2 scu1 = sh->x_sc8[s0 + 1][warp * 2 + half_w];
            const uint8_t * scb0 = reinterpret_cast<const uint8_t *>(&scu0);
            const uint8_t * scb1 = reinterpret_cast<const uint8_t *>(&scu1);

            #pragma unroll
            for (int g0 = 0; g0 < NTILES_J; g0 += EFF_GRP_J) {
                __builtin_amdgcn_sched_barrier(0);
                int32x8_t sum2[EFF_GRP_J];
                #pragma unroll
                for (int g = 0; g < EFF_GRP_J; ++g) {
                    const uint4 bv0 = sh->y_tiles[g0 + g].qs[sl0 + 0][lane];
                    int32x8_t c = {0,0,0,0,0,0,0,0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_0, true, int32x2_t{int(bv0.x), int(bv0.y)}, c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_0, true, int32x2_t{int(bv0.z), int(bv0.w)}, c, false);
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) sum2[g][l] = __mul24(int(scb0[l]), c[l]);

                    const uint4 bv1 = sh->y_tiles[g0 + g].qs[sl0 + 1][lane];
                    c = {0,0,0,0,0,0,0,0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_1, true, int32x2_t{int(bv1.x), int(bv1.y)}, c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_1, true, int32x2_t{int(bv1.z), int(bv1.w)}, c, false);
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) sum2[g][l] = rdna4m_mad24(int(scb1[l]), c[l], sum2[g][l]);
                }
                const float4 dr0 = sh->x_drow[warp * 4 + 2 * half_w + 0];
                const float4 dr1 = sh->x_drow[warp * 4 + 2 * half_w + 1];
                const float d_row[8] = { dr0.x, dr0.y, dr0.z, dr0.w, dr1.x, dr1.y, dr1.z, dr1.w };
                #pragma unroll
                for (int g = 0; g < EFF_GRP_J; ++g) {
                    const float dy = sh->y_tiles[g0 + g].d_pair[p_loc][r_lane];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) acc[g0 + g][l] += (d_row[l] * dy) * float(sum2[g][l]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        if (next_kh < n_halves) {
            __syncthreads();
            int * y_dst = reinterpret_cast<int *>(sh->y_tiles);
            #pragma unroll
            for (int u = 0; u < PF_Y_FULL; ++u) y_dst[u * 128 + tid] = pf_y[u];
            if constexpr (PF_Y_REM > 0) {
                if (tid < PF_Y_REM) y_dst[PF_Y_FULL * 128 + tid] = pf_y[PF_Y_FULL];
            }
            if (h == 1) {
                int * x_i32 = reinterpret_cast<int *>(sh->x_packed);
                #pragma unroll
                for (int r_it = 0; r_it < 16; ++r_it) {
                    const int r = r_it * 4 + warp;
                    x_i32[((r >> 4) * 36 + (r & 15)) * 4 + p_hw_word] = pf_x[r_it];
                }
                rdna4m_commit_meta_mad24(sh, pf_m0, pf_m1, warp, lane);
            }
            __syncthreads();
        }
    }

    const int dst_row_base = row_low + i0 + 8 * half_w;
    #pragma unroll
    for (int jt_sub = 0; jt_sub < NTILES_J; ++jt_sub) {
        const int j = jt_sub * 16 + r_lane;
        if (j < j_sup) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                if (i0 + 8 * half_w + l <= i_max) {
                    const size_t out_idx = (size_t)(col_low + j) * M + dst_row_base + l;
                    float val = acc[jt_sub][l];
                    if constexpr (FUSE_SWIGLU_UP) {
                        const float g = aux_in[out_idx];
                        val *= (g / (1.0f + expf(-g)));
                    }
                    if constexpr (HAS_RESIDUAL) {
                        val += aux_in[(size_t)(col_low + j) * aux_s1 + dst_row_base + l];
                    }
                    dst[out_idx] = val;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y_tiles, dst, M, N, K, nt16, aux_in, aux_s1);
    NO_DEVICE_CODE;
#endif
}

template <int NTILES_J>
struct alignas(16) SharedZBC_Q5K {
    tile16_q8_rdna4m y_tiles[NTILES_J]; // 4->9,216 B; 8->18,432 B
    uint4            x_packed[4 * 145]; // 9,280 B
    uint4            x_qh[4 * 36];      // 2,304 B (0% read conflict 5th-bit mask)
    uint2            x_sc8[8][8];       //   512 B
    float4           x_drow[16];        //   256 B
    uint2            x_m[2][64];        // 1,024 B -> Total = 31,808 B (J=128)
};

// ============================================================================
// 2. Q5_K PairMad24 Kernel (J_TILE = 16/32/64/128, optional SwiGLU or Residual ADD)
// ============================================================================
template <int J_TILE, bool FUSE_SWIGLU_UP = false, bool HAS_RESIDUAL = false, int MIN_WG = 3, int GRP_J = 2>
__global__ __launch_bounds__(128, MIN_WG)
void rdna4m_q5k_pairmad24(
        const block_q5_K_rdna4m * __restrict__ x, const tile16_q8_rdna4m * __restrict__ y_tiles,
        float * __restrict__ dst, int M, int N, int K, int nt16,
        const float * __restrict__ aux_in = nullptr, int64_t aux_s1 = 0) {
#if defined(AMD_WMMA_128B_AVAILABLE) || defined(RDNA4_M)
    constexpr int NTILES_J  = J_TILE / 16;
    constexpr int EFF_GRP_J = (NTILES_J < GRP_J) ? NTILES_J : GRP_J;
    constexpr int Y_INTS    = NTILES_J * 576;
    constexpr int PF_Y_FULL = Y_INTS / 128;
    constexpr int PF_Y_REM  = Y_INTS % 128;
    constexpr int PF_Y_CNT  = (Y_INTS + 127) / 128;
    extern __shared__ char smem_raw[];
    SharedZBC_Q5K<NTILES_J> * sh = reinterpret_cast<SharedZBC_Q5K<NTILES_J> *>(smem_raw);

    const int it = blockIdx.x, jt = blockIdx.y;
    const int col_low = jt * J_TILE, row_low = it * 64;
    const int i_max = M - row_low - 1, j_sup = min(J_TILE, N - col_low);
    const int n_sb = K >> 8, n_halves = K >> 7, kbx_base = row_low * n_sb;
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int r_lane = lane & 15, half_w = lane >> 4, i0 = warp * 16;
    const uint32_t hw_mask = (half_w == 0) ? 0xFFFFFFFFu : 0u;
    const int x_read_off   = warp * 36 + half_w * 20 + r_lane;
    const int p_hw_word    = ((lane >> 3) * 145 + ((lane >> 2) & 1) * 20) * 4 + (lane & 3);

    floatx8_t acc[NTILES_J];
    #pragma unroll
    for (int j = 0; j < NTILES_J; ++j) acc[j] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    {
        int * x_i32  = reinterpret_cast<int *>(sh->x_packed);
        int * qh_i32 = reinterpret_cast<int *>(sh->x_qh);
        #pragma unroll
        for (int r_it = 0; r_it < 16; ++r_it) {
            const int r = r_it * 4 + warp;
            x_i32[((r >> 4) * 36 + (r & 15)) * 4 + p_hw_word] =
                reinterpret_cast<const int *>((x + kbx_base + min(r, i_max) * n_sb)->qs)[lane];
        }
        #pragma unroll
        for (int q_it = 0; q_it < 4; ++q_it) {
            const int idx = q_it * 128 + tid, r = idx >> 3, k8 = idx & 7;
            qh_i32[((r >> 4) * 36 + ((k8 >> 2) * 20) + (r & 15)) * 4 + (k8 & 3)] =
                reinterpret_cast<const int *>((x + kbx_base + min(r, i_max) * n_sb)->qh)[k8];
        }
        const int rm0 = warp * 16 + (lane >> 2), rm1 = rm0 + 8;
        const int m0  = reinterpret_cast<const int *>(x + kbx_base + min(rm0, i_max) * n_sb)[lane & 3];
        const int m1  = reinterpret_cast<const int *>(x + kbx_base + min(rm1, i_max) * n_sb)[lane & 3];
        rdna4m_commit_meta_mad24(sh, m0, m1, warp, lane);

        const int * y_src0 = reinterpret_cast<const int *>(&y_tiles[0 * nt16 + jt * NTILES_J]);
        int * y_dst = reinterpret_cast<int *>(sh->y_tiles);
        #pragma unroll
        for (int u = 0; u < PF_Y_FULL; ++u) y_dst[u * 128 + tid] = y_src0[u * 128 + tid];
        if constexpr (PF_Y_REM > 0) {
            if (tid < PF_Y_REM) y_dst[PF_Y_FULL * 128 + tid] = y_src0[PF_Y_FULL * 128 + tid];
        }
    }
    __syncthreads();

    for (int kh = 0; kh < n_halves; ++kh) {
        const int h = kh & 1, next_kh = kh + 1;
        int pf_y[PF_Y_CNT], pf_x[16], pf_qh[4], pf_m0 = 0, pf_m1 = 0;
        if (next_kh < n_halves) {
            const int * y_next = reinterpret_cast<const int *>(&y_tiles[next_kh * nt16 + jt * NTILES_J]);
            #pragma unroll
            for (int u = 0; u < PF_Y_FULL; ++u) pf_y[u] = y_next[u * 128 + tid];
            if constexpr (PF_Y_REM > 0) {
                if (tid < PF_Y_REM) pf_y[PF_Y_FULL] = y_next[PF_Y_FULL * 128 + tid];
            }
            if (h == 1) {
                const int next_kb = next_kh >> 1;
                #pragma unroll
                for (int r_it = 0; r_it < 16; ++r_it) {
                    const int r = r_it * 4 + warp;
                    pf_x[r_it] = reinterpret_cast<const int *>((x + kbx_base + next_kb + min(r, i_max) * n_sb)->qs)[lane];
                }
                #pragma unroll
                for (int q_it = 0; q_it < 4; ++q_it) {
                    const int idx = q_it * 128 + tid, r = idx >> 3, k8 = idx & 7;
                    pf_qh[q_it] = reinterpret_cast<const int *>((x + kbx_base + next_kb + min(r, i_max) * n_sb)->qh)[k8];
                }
                const int rm0 = warp * 16 + (lane >> 2), rm1 = rm0 + 8;
                pf_m0 = reinterpret_cast<const int *>(x + kbx_base + next_kb + min(rm0, i_max) * n_sb)[lane & 3];
                pf_m1 = reinterpret_cast<const int *>(x + kbx_base + next_kb + min(rm1, i_max) * n_sb)[lane & 3];
            }
        }

        {
            uint2 ma_u = sh->x_m[h][i0 + r_lane];
            ma_u.x &= hw_mask; ma_u.y &= hw_mask;
            halfx8_t ma_h = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<uint2 *>(&ma_h) = ma_u;
            #pragma unroll
            for (int jt_sub = 0; jt_sub < NTILES_J; ++jt_sub) {
                uint2 sb_u = sh->y_tiles[jt_sub].sums[r_lane];
                sb_u.x &= hw_mask; sb_u.y &= hw_mask;
                halfx8_t sb_h = {0,0,0,0,0,0,0,0};
                *reinterpret_cast<uint2 *>(&sb_h) = sb_u;
                acc[jt_sub] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ma_h, sb_h, acc[jt_sub]);
            }
        }

        #pragma unroll 1
        for (int p_loc = 0; p_loc < 2; ++p_loc) {
            const int p = 2 * h + p_loc, s0 = 4 * h + 2 * p_loc, sl0 = 2 * p_loc;
            const int qh_sh0 = 2 * p + 0, qh_sh1 = 2 * p + 1;
            const uint4 qp  = sh->x_packed[p * 145 + x_read_off];
            const uint4 qhw = sh->x_qh[x_read_off];

            const int32x2_t a0_0 = {
                int((qp.x & 0x0F0F0F0Fu) | (((qhw.x >> qh_sh0) << 4) & 0x10101010u)),
                int((qp.y & 0x0F0F0F0Fu) | (((qhw.y >> qh_sh0) << 4) & 0x10101010u))
            };
            const int32x2_t a1_0 = {
                int((qp.z & 0x0F0F0F0Fu) | (((qhw.z >> qh_sh0) << 4) & 0x10101010u)),
                int((qp.w & 0x0F0F0F0Fu) | (((qhw.w >> qh_sh0) << 4) & 0x10101010u))
            };
            const int32x2_t a0_1 = {
                int(((qp.x >> 4) & 0x0F0F0F0Fu) | (((qhw.x >> qh_sh1) << 4) & 0x10101010u)),
                int(((qp.y >> 4) & 0x0F0F0F0Fu) | (((qhw.y >> qh_sh1) << 4) & 0x10101010u))
            };
            const int32x2_t a1_1 = {
                int(((qp.z >> 4) & 0x0F0F0F0Fu) | (((qhw.z >> qh_sh1) << 4) & 0x10101010u)),
                int(((qp.w >> 4) & 0x0F0F0F0Fu) | (((qhw.w >> qh_sh1) << 4) & 0x10101010u))
            };

            const uint2 scu0 = sh->x_sc8[s0 + 0][warp * 2 + half_w];
            const uint2 scu1 = sh->x_sc8[s0 + 1][warp * 2 + half_w];
            const uint8_t * scb0 = reinterpret_cast<const uint8_t *>(&scu0);
            const uint8_t * scb1 = reinterpret_cast<const uint8_t *>(&scu1);

            #pragma unroll
            for (int g0 = 0; g0 < NTILES_J; g0 += EFF_GRP_J) {
                __builtin_amdgcn_sched_barrier(0);
                int32x8_t sum2[EFF_GRP_J];
                #pragma unroll
                for (int g = 0; g < EFF_GRP_J; ++g) {
                    const uint4 bv0 = sh->y_tiles[g0 + g].qs[sl0 + 0][lane];
                    int32x8_t c = {0,0,0,0,0,0,0,0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_0, true, int32x2_t{int(bv0.x), int(bv0.y)}, c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_0, true, int32x2_t{int(bv0.z), int(bv0.w)}, c, false);
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) sum2[g][l] = __mul24(int(scb0[l]), c[l]);

                    const uint4 bv1 = sh->y_tiles[g0 + g].qs[sl0 + 1][lane];
                    c = {0,0,0,0,0,0,0,0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_1, true, int32x2_t{int(bv1.x), int(bv1.y)}, c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_1, true, int32x2_t{int(bv1.z), int(bv1.w)}, c, false);
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) sum2[g][l] = rdna4m_mad24(int(scb1[l]), c[l], sum2[g][l]);
                }
                const float4 dr0 = sh->x_drow[warp * 4 + 2 * half_w + 0];
                const float4 dr1 = sh->x_drow[warp * 4 + 2 * half_w + 1];
                const float d_row[8] = { dr0.x, dr0.y, dr0.z, dr0.w, dr1.x, dr1.y, dr1.z, dr1.w };
                #pragma unroll
                for (int g = 0; g < EFF_GRP_J; ++g) {
                    const float dy = sh->y_tiles[g0 + g].d_pair[p_loc][r_lane];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) acc[g0 + g][l] += (d_row[l] * dy) * float(sum2[g][l]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        if (next_kh < n_halves) {
            __syncthreads();
            int * y_dst = reinterpret_cast<int *>(sh->y_tiles);
            #pragma unroll
            for (int u = 0; u < PF_Y_FULL; ++u) y_dst[u * 128 + tid] = pf_y[u];
            if constexpr (PF_Y_REM > 0) {
                if (tid < PF_Y_REM) y_dst[PF_Y_FULL * 128 + tid] = pf_y[PF_Y_FULL];
            }
            if (h == 1) {
                int * x_i32  = reinterpret_cast<int *>(sh->x_packed);
                int * qh_i32 = reinterpret_cast<int *>(sh->x_qh);
                #pragma unroll
                for (int r_it = 0; r_it < 16; ++r_it) {
                    const int r = r_it * 4 + warp;
                    x_i32[((r >> 4) * 36 + (r & 15)) * 4 + p_hw_word] = pf_x[r_it];
                }
                #pragma unroll
                for (int q_it = 0; q_it < 4; ++q_it) {
                    const int idx = q_it * 128 + tid, r = idx >> 3, k8 = idx & 7;
                    qh_i32[((r >> 4) * 36 + ((k8 >> 2) * 20) + (r & 15)) * 4 + (k8 & 3)] = pf_qh[q_it];
                }
                rdna4m_commit_meta_mad24(sh, pf_m0, pf_m1, warp, lane);
            }
            __syncthreads();
        }
    }

    const int dst_row_base = row_low + i0 + 8 * half_w;
    #pragma unroll
    for (int jt_sub = 0; jt_sub < NTILES_J; ++jt_sub) {
        const int j = jt_sub * 16 + r_lane;
        if (j < j_sup) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                if (i0 + 8 * half_w + l <= i_max) {
                    const size_t out_idx = (size_t)(col_low + j) * M + dst_row_base + l;
                    float val = acc[jt_sub][l];
                    if constexpr (FUSE_SWIGLU_UP) {
                        const float g = aux_in[out_idx];
                        val *= (g / (1.0f + expf(-g)));
                    }
                    if constexpr (HAS_RESIDUAL) {
                        val += aux_in[(size_t)(col_low + j) * aux_s1 + dst_row_base + l];
                    }
                    dst[out_idx] = val;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y_tiles, dst, M, N, K, nt16, aux_in, aux_s1);
    NO_DEVICE_CODE;
#endif
}

// ============================================================================
// 3. Fused Gate + Up + SwiGLU Q4_K PairMad24 Kernel (0 Extra Smem, 0 Extra VGPRs)
//   - Warps 0..1 compute 32 rows of W_gate; Warps 2..3 compute same 32 rows of W_up
//   - Shares y_tiles in LDS -> -50% Y loads, 1x quantizer, -75% global activation traffic
// ============================================================================
template <int J_TILE, int MIN_WG = 3, int GRP_J = 2>
__global__ __launch_bounds__(128, MIN_WG)
void rdna4m_q4k_swiglu_fused(
        const block_q4_K_rdna4m * __restrict__ w_gate,
        const block_q4_K_rdna4m * __restrict__ w_up,
        const tile16_q8_rdna4m  * __restrict__ y_tiles,
        float * __restrict__ dst, int M, int N, int K, int nt16) {
#if defined(AMD_WMMA_128B_AVAILABLE) || defined(RDNA4_M)
    constexpr int NTILES_J = J_TILE / 16;
    constexpr int PF_Y_CNT = (NTILES_J * 576) / 128;
    extern __shared__ char smem_raw[];
    SharedZBC_Q4K<NTILES_J> * sh = reinterpret_cast<SharedZBC_Q4K<NTILES_J> *>(smem_raw);

    const int it = blockIdx.x, jt = blockIdx.y;
    const int col_low = jt * J_TILE, row_low = it * 32;
    const int i_max = M - row_low - 1, j_sup = min(J_TILE, N - col_low);
    const int n_sb = K >> 8, n_halves = K >> 7, kbx_base = row_low * n_sb;
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int r_lane = lane & 15, half_w = lane >> 4, i0 = warp * 16;
    const uint32_t hw_mask = (half_w == 0) ? 0xFFFFFFFFu : 0u;
    const int x_read_off   = warp * 36 + half_w * 20 + r_lane;
    const int p_hw_word    = ((lane >> 3) * 145 + ((lane >> 2) & 1) * 20) * 4 + (lane & 3);

    const block_q4_K_rdna4m * w_my = (warp < 2) ? w_gate : w_up;
    const int warp_local           = warp & 1;

    floatx8_t acc[NTILES_J];
    #pragma unroll
    for (int j = 0; j < NTILES_J; ++j) acc[j] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    {
        int * x_i32 = reinterpret_cast<int *>(sh->x_packed);
        #pragma unroll
        for (int r_it = 0; r_it < 16; ++r_it) {
            const int r = r_it * 4 + warp;
            const block_q4_K_rdna4m * w_src = (r < 32) ? w_gate : w_up;
            const int r_loc = r & 31;
            x_i32[((r >> 4) * 36 + (r & 15)) * 4 + p_hw_word] =
                reinterpret_cast<const int *>((w_src + kbx_base + min(r_loc, i_max) * n_sb)->qs)[lane];
        }
        const int rm0 = warp_local * 16 + (lane >> 2), rm1 = rm0 + 8;
        const int m0  = reinterpret_cast<const int *>(w_my + kbx_base + min(rm0, i_max) * n_sb)[lane & 3];
        const int m1  = reinterpret_cast<const int *>(w_my + kbx_base + min(rm1, i_max) * n_sb)[lane & 3];
        rdna4m_commit_meta_mad24(sh, m0, m1, warp, lane);

        const int * y_src0 = reinterpret_cast<const int *>(&y_tiles[0 * nt16 + jt * NTILES_J]);
        int * y_dst = reinterpret_cast<int *>(sh->y_tiles);
        #pragma unroll
        for (int u = 0; u < PF_Y_CNT; ++u) y_dst[u * 128 + tid] = y_src0[u * 128 + tid];
    }
    __syncthreads();

    for (int kh = 0; kh < n_halves; ++kh) {
        const int h = kh & 1, next_kh = kh + 1;
        int pf_y[PF_Y_CNT], pf_x[16], pf_m0 = 0, pf_m1 = 0;
        if (next_kh < n_halves) {
            const int * y_next = reinterpret_cast<const int *>(&y_tiles[next_kh * nt16 + jt * NTILES_J]);
            #pragma unroll
            for (int u = 0; u < PF_Y_CNT; ++u) pf_y[u] = y_next[u * 128 + tid];
            if (h == 1) {
                const int next_kb = next_kh >> 1;
                #pragma unroll
                for (int r_it = 0; r_it < 16; ++r_it) {
                    const int r = r_it * 4 + warp;
                    const block_q4_K_rdna4m * w_src = (r < 32) ? w_gate : w_up;
                    const int r_loc = r & 31;
                    pf_x[r_it] = reinterpret_cast<const int *>((w_src + kbx_base + next_kb + min(r_loc, i_max) * n_sb)->qs)[lane];
                }
                const int rm0 = warp_local * 16 + (lane >> 2), rm1 = rm0 + 8;
                pf_m0 = reinterpret_cast<const int *>(w_my + kbx_base + next_kb + min(rm0, i_max) * n_sb)[lane & 3];
                pf_m1 = reinterpret_cast<const int *>(w_my + kbx_base + next_kb + min(rm1, i_max) * n_sb)[lane & 3];
            }
        }

        {
            uint2 ma_u = sh->x_m[h][i0 + r_lane];
            ma_u.x &= hw_mask; ma_u.y &= hw_mask;
            halfx8_t ma_h = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<uint2 *>(&ma_h) = ma_u;
            #pragma unroll
            for (int jt_sub = 0; jt_sub < NTILES_J; ++jt_sub) {
                uint2 sb_u = sh->y_tiles[jt_sub].sums[r_lane];
                sb_u.x &= hw_mask; sb_u.y &= hw_mask;
                halfx8_t sb_h = {0,0,0,0,0,0,0,0};
                *reinterpret_cast<uint2 *>(&sb_h) = sb_u;
                acc[jt_sub] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ma_h, sb_h, acc[jt_sub]);
            }
        }

        const float4 dr0 = sh->x_drow[warp * 4 + 2 * half_w + 0];
        const float4 dr1 = sh->x_drow[warp * 4 + 2 * half_w + 1];
        const float d_row[8] = { dr0.x, dr0.y, dr0.z, dr0.w, dr1.x, dr1.y, dr1.z, dr1.w };

        #pragma unroll 1
        for (int p_loc = 0; p_loc < 2; ++p_loc) {
            const int p = 2 * h + p_loc, s0 = 4 * h + 2 * p_loc, sl0 = 2 * p_loc;
            const uint4 qp = sh->x_packed[p * 145 + x_read_off];
            const int32x2_t a0_0 = { int(qp.x & 0x0F0F0F0Fu), int(qp.y & 0x0F0F0F0Fu) };
            const int32x2_t a1_0 = { int(qp.z & 0x0F0F0F0Fu), int(qp.w & 0x0F0F0F0Fu) };
            const int32x2_t a0_1 = { int((qp.x >> 4) & 0x0F0F0F0Fu), int((qp.y >> 4) & 0x0F0F0F0Fu) };
            const int32x2_t a1_1 = { int((qp.z >> 4) & 0x0F0F0F0Fu), int((qp.w >> 4) & 0x0F0F0F0Fu) };

            const uint2 scu0 = sh->x_sc8[s0 + 0][warp * 2 + half_w];
            const uint2 scu1 = sh->x_sc8[s0 + 1][warp * 2 + half_w];
            const uint8_t * scb0 = reinterpret_cast<const uint8_t *>(&scu0);
            const uint8_t * scb1 = reinterpret_cast<const uint8_t *>(&scu1);

            #pragma unroll
            for (int g0 = 0; g0 < NTILES_J; g0 += GRP_J) {
                __builtin_amdgcn_sched_barrier(0);
                int32x8_t sum2[GRP_J];
                #pragma unroll
                for (int g = 0; g < GRP_J; ++g) {
                    const uint4 bv0 = sh->y_tiles[g0 + g].qs[sl0 + 0][lane];
                    const uint4 bv1 = sh->y_tiles[g0 + g].qs[sl0 + 1][lane];
                    int32x8_t c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_0, true, int32x2_t{int(bv0.x), int(bv0.y)}, c0, false);
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_0, true, int32x2_t{int(bv0.z), int(bv0.w)}, c0, false);
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_1, true, int32x2_t{int(bv1.x), int(bv1.y)}, c1, false);
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_1, true, int32x2_t{int(bv1.z), int(bv1.w)}, c1, false);
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) sum2[g][l] = rdna4m_mad24(int(scb1[l]), c1[l], __mul24(int(scb0[l]), c0[l]));
                }
                #pragma unroll
                for (int g = 0; g < GRP_J; ++g) {
                    const float dy = sh->y_tiles[g0 + g].d_pair[p_loc][r_lane];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) acc[g0 + g][l] += (d_row[l] * dy) * float(sum2[g][l]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        if (next_kh < n_halves) {
            __syncthreads();
            int * y_dst = reinterpret_cast<int *>(sh->y_tiles);
            #pragma unroll
            for (int u = 0; u < PF_Y_CNT; ++u) y_dst[u * 128 + tid] = pf_y[u];
            if (h == 1) {
                int * x_i32 = reinterpret_cast<int *>(sh->x_packed);
                #pragma unroll
                for (int r_it = 0; r_it < 16; ++r_it) {
                    const int r = r_it * 4 + warp;
                    x_i32[((r >> 4) * 36 + (r & 15)) * 4 + p_hw_word] = pf_x[r_it];
                }
                rdna4m_commit_meta_mad24(sh, pf_m0, pf_m1, warp, lane);
            }
            __syncthreads();
        }
    }

    __syncthreads();
    float * s_gate = reinterpret_cast<float *>(sh->y_tiles);
    const int row_local_base = warp_local * 16 + 8 * half_w;
    if (warp < 2) {
        #pragma unroll
        for (int jt_sub = 0; jt_sub < NTILES_J; ++jt_sub) {
            const int j = jt_sub * 16 + r_lane;
            #pragma unroll
            for (int l = 0; l < 8; ++l) s_gate[j * 33 + row_local_base + l] = acc[jt_sub][l];
        }
    }
    __syncthreads();
    if (warp >= 2) {
        #pragma unroll
        for (int jt_sub = 0; jt_sub < NTILES_J; ++jt_sub) {
            const int j = jt_sub * 16 + r_lane;
            if (j < j_sup) {
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int rl = row_local_base + l;
                    if (rl <= i_max) {
                        const float g = s_gate[j * 33 + rl];
                        dst[(size_t)(col_low + j) * M + row_low + rl] = (g / (1.0f + expf(-g))) * acc[jt_sub][l];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_gate, w_up, y_tiles, dst, M, N, K, nt16);
    NO_DEVICE_CODE;
#endif
}

inline int rdna4m_pad_n32(int N) {
    return ((N + 31) & ~31);
}

template <bool FUSE_SWIGLU_UP = false, bool HAS_RESIDUAL = false>
inline void dispatch_rdna4m_q4k(const block_q4_K_rdna4m * w, const tile16_q8_rdna4m * y_tiles,
                                float * dst, int M, int N, int K, int nt16,
                                const float * aux_in = nullptr, int64_t aux_s1 = 0, hipStream_t stream = 0) {
    const int nti = (M + 63) >> 6;
    const dim3 blk(32, 4);
    const int64_t step_s1 = FUSE_SWIGLU_UP ? int64_t(M) : aux_s1;
    int col = 0, rem = N;
    if (rem >= 128) {
        const int n128 = rem / 128, take = n128 * 128;
        rdna4m_q4k_pairmad24<128, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, n128), blk, sizeof(SharedZBC_Q4K<8>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        col += take; rem -= take;
    }
    if (rem >= 65) {
        rdna4m_q4k_pairmad24<128, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q4K<8>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        return;
    }
    if (rem >= 33) {
        rdna4m_q4k_pairmad24<64, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q4K<4>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        return;
    }
    if (rem >= 17) {
        rdna4m_q4k_pairmad24<32, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q4K<2>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        return;
    }
    if (rem > 0) {
        rdna4m_q4k_pairmad24<16, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q4K<1>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
    }
}

template <bool FUSE_SWIGLU_UP = false, bool HAS_RESIDUAL = false>
inline void dispatch_rdna4m_q5k(const block_q5_K_rdna4m * w, const tile16_q8_rdna4m * y_tiles,
                                float * dst, int M, int N, int K, int nt16,
                                const float * aux_in = nullptr, int64_t aux_s1 = 0, hipStream_t stream = 0) {
    const int nti = (M + 63) >> 6;
    const dim3 blk(32, 4);
    const int64_t step_s1 = FUSE_SWIGLU_UP ? int64_t(M) : aux_s1;
    int col = 0, rem = N;
    if (rem >= 128) {
        const int n128 = rem / 128, take = n128 * 128;
        rdna4m_q5k_pairmad24<128, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, n128), blk, sizeof(SharedZBC_Q5K<8>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        col += take; rem -= take;
    }
    if (rem >= 97) {
        rdna4m_q5k_pairmad24<128, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q5K<8>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        return;
    }
    if (rem >= 65) {
        rdna4m_q5k_pairmad24<64, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q5K<4>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        col += 64; rem -= 64;
    }
    if (rem >= 33) {
        rdna4m_q5k_pairmad24<64, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q5K<4>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        return;
    }
    if (rem >= 17) {
        rdna4m_q5k_pairmad24<32, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q5K<2>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        return;
    }
    if (rem > 0) {
        rdna4m_q5k_pairmad24<16, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q5K<1>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
    }
}

#include "mmq-rdna4m-q6k.cuh"

#ifndef RDNA4M_STANDALONE_BENCH
inline bool ggml_cuda_rdna4m_enabled() {
    return ggml_hip_rdna4m_opt_enabled();
}

inline bool ggml_cuda_rdna4m_q6k_enabled() {
    return ggml_hip_rdna4m_q6k_enabled();
}

inline bool ggml_cuda_rdna4m_fuse_enabled() {
    return ggml_hip_rdna4m_fuse_enabled();
}

inline bool ggml_cuda_rdna4m_res_add_enabled() {
    return ggml_hip_rdna4m_res_add_enabled();
}

inline bool ggml_cuda_try_mul_mat_q_rdna4m(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion, int cc) {
    if (!ggml_hip_rdna4m_mmq_arch_enabled(cc)) return false;
    if (ids != nullptr) return false;
    const bool is_q6k = (src0->type == GGML_TYPE_Q6_K);
    if (is_q6k && !ggml_cuda_rdna4m_q6k_enabled()) return false;
    if (!is_q6k && src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K) return false;

    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    const int64_t min_n = ggml_hip_rdna4m_mmvq_mc_arch_enabled(cc) ? 5 : 9;
    if (N < min_n || (K & 255) != 0) return false;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s1  = dst->nb[1]  / ts_dst;
    const int64_t s2  = dst->nb[2]  / ts_dst;
    const int64_t s3  = dst->nb[3]  / ts_dst;

    if (s01 != (K >> 8) || s1 != M) return false;

    const ggml_tensor * gate   = fusion ? fusion->gate   : nullptr;
    const ggml_tensor * x_bias = fusion ? fusion->x_bias : nullptr;
    if (fusion) {
        if (fusion->gate_bias || fusion->x_scale || fusion->gate_scale) return false;
        if (gate) {
            if (x_bias || fusion->glu_op != GGML_GLU_OP_SWIGLU) return false;
        } else if (x_bias) {
            if (!ggml_cuda_rdna4m_res_add_enabled()) return false;
            if (x_bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(x_bias) || !ggml_are_same_shape(x_bias, dst)) return false;
        } else {
            return false;
        }
    }

    hipStream_t stream = ctx.stream();
    const int N_alloc  = (int(N) + 127) & ~127;
    const int nt16     = N_alloc >> 4;
    ggml_cuda_pool_alloc<tile16_q8_rdna4m>     y_rdna4m(ctx.pool());
    ggml_cuda_pool_alloc<tile16_q8_q6k_rdna4m> y_rdna4m_q6k(ctx.pool());
    if (is_q6k) y_rdna4m_q6k.alloc((size_t)(K >> 7) * nt16);
    else        y_rdna4m.alloc((size_t)(K >> 7) * nt16);
    ggml_cuda_pool_alloc<float> gate_tmp(ctx.pool());
    if (gate) gate_tmp.alloc((size_t)M * N);

    const char  * src0_d = (const char  *)src0->data;
    const char  * gate_d = gate   ? (const char  *)gate->data   : nullptr;
    const float * res_d  = x_bias ? (const float *)x_bias->data : nullptr;
    const float * src1_d = (const float *)src1->data;
    float       * dst_d  = (float       *)dst->data;

    const int64_t s_res1 = x_bias ? int64_t(x_bias->nb[1] / sizeof(float)) : 0;
    const int64_t s_res2 = x_bias ? int64_t(x_bias->nb[2] / sizeof(float)) : 0;
    const int64_t s_res3 = x_bias ? int64_t(x_bias->nb[3] / sizeof(float)) : 0;

    const int64_t r2 = src1->ne[2] / src0->ne[2];
    const int64_t r3 = src1->ne[3] / src0->ne[3];

    for (int64_t i13 = 0; i13 < src1->ne[3]; ++i13) {
        for (int64_t i12 = 0; i12 < src1->ne[2]; ++i12) {
            const int64_t i03 = i13 / r3, i02 = i12 / r2;
            const char  * w_up_s   = src0_d + (i03 * s03 + i02 * s02) * ts_src0;
            const char  * w_gate_s = gate_d ? (gate_d + (i03 * s03 + i02 * s02) * ts_src0) : nullptr;
            const float * res_s    = res_d  ? (res_d  + i13 * s_res3 + i12 * s_res2) : nullptr;
            const float * x_s      = src1_d + i13 * s13 + i12 * s12;
            float       * dst_s    = dst_d  + i13 * s3  + i12 * s2;

            if (is_q6k) {
                quantize_tile16_q6k_rdna4m<<<dim3(N_alloc, int(K >> 7)), dim3(32), 0, stream>>>(
                    x_s, y_rdna4m_q6k.get(), int(K), s11, nt16, int(N));
                if (w_gate_s) {
                    dispatch_rdna4m_q6k<false, false>((const block_q6_K_rdna4m *)w_gate_s, y_rdna4m_q6k.get(), gate_tmp.get(), int(M), int(N), int(K), nt16, nullptr, 0, stream);
                    dispatch_rdna4m_q6k<true,  false>((const block_q6_K_rdna4m *)w_up_s,   y_rdna4m_q6k.get(), dst_s,          int(M), int(N), int(K), nt16, gate_tmp.get(), 0, stream);
                } else if (res_s) {
                    dispatch_rdna4m_q6k<false, true >((const block_q6_K_rdna4m *)w_up_s,   y_rdna4m_q6k.get(), dst_s,          int(M), int(N), int(K), nt16, res_s, s_res1, stream);
                } else {
                    dispatch_rdna4m_q6k<false, false>((const block_q6_K_rdna4m *)w_up_s,   y_rdna4m_q6k.get(), dst_s,          int(M), int(N), int(K), nt16, nullptr, 0, stream);
                }
                continue;
            }

            quantize_tile16_k256_rdna4m<<<dim3(N_alloc, int(K >> 7)), dim3(32), 0, stream>>>(
                x_s, y_rdna4m.get(), int(K), s11, nt16, int(N));

            if (src0->type == GGML_TYPE_Q4_K) {
                if (w_gate_s) {
                    dispatch_rdna4m_q4k<false, false>((const block_q4_K_rdna4m *)w_gate_s, y_rdna4m.get(), gate_tmp.get(), int(M), int(N), int(K), nt16, nullptr, 0, stream);
                    dispatch_rdna4m_q4k<true,  false>((const block_q4_K_rdna4m *)w_up_s,   y_rdna4m.get(), dst_s,          int(M), int(N), int(K), nt16, gate_tmp.get(), 0, stream);
                } else if (res_s) {
                    dispatch_rdna4m_q4k<false, true >((const block_q4_K_rdna4m *)w_up_s,   y_rdna4m.get(), dst_s,          int(M), int(N), int(K), nt16, res_s, s_res1, stream);
                } else {
                    dispatch_rdna4m_q4k<false, false>((const block_q4_K_rdna4m *)w_up_s,   y_rdna4m.get(), dst_s,          int(M), int(N), int(K), nt16, nullptr, 0, stream);
                }
            } else {
                if (w_gate_s) {
                    dispatch_rdna4m_q5k<false, false>((const block_q5_K_rdna4m *)w_gate_s, y_rdna4m.get(), gate_tmp.get(), int(M), int(N), int(K), nt16, nullptr, 0, stream);
                    dispatch_rdna4m_q5k<true,  false>((const block_q5_K_rdna4m *)w_up_s,   y_rdna4m.get(), dst_s,          int(M), int(N), int(K), nt16, gate_tmp.get(), 0, stream);
                } else if (res_s) {
                    dispatch_rdna4m_q5k<false, true >((const block_q5_K_rdna4m *)w_up_s,   y_rdna4m.get(), dst_s,          int(M), int(N), int(K), nt16, res_s, s_res1, stream);
                } else {
                    dispatch_rdna4m_q5k<false, false>((const block_q5_K_rdna4m *)w_up_s,   y_rdna4m.get(), dst_s,          int(M), int(N), int(K), nt16, nullptr, 0, stream);
                }
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif // RDNA4M_STANDALONE_BENCH

#endif // GGML_HIP_RDNA4M_MMQ || defined(RDNA4M_STANDALONE_BENCH)
