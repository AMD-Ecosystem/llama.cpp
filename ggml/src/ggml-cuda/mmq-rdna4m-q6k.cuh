#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

struct __attribute__((packed, aligned(2))) block_q6_K_rdna4m {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};
static_assert(sizeof(block_q6_K_rdna4m) == 210, "block_q6_K_rdna4m must be 210 bytes");

__device__ __forceinline__ int rdna4m_load_i32_b2(const void * ptr, int idx32) {
    return reinterpret_cast<const int *>(ptr)[idx32];
}

__device__ __forceinline__ int rdna4m_u6_sub32_pack4(uint32_t u6) {
    return int(((u6 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

__device__ __forceinline__ int rdna4m_unpack_q6_word(uint32_t ql_w, uint32_t qh_w, int p_loc, int sub) {
    const uint32_t lo4 = (ql_w >> (4 * p_loc)) & 0x0F0F0F0Fu;
    const uint32_t hi2 = ((p_loc == 0) ? (qh_w << (4 - 2 * sub)) : (qh_w >> (2 * sub))) & 0x30303030u;
    return rdna4m_u6_sub32_pack4(lo4 | hi2);
}

struct alignas(16) tile16_q8_q6k_rdna4m {
    uint4 qs[4][32];      // 2,048 B
    float d_pair[2][16];  //   128 B
};
static_assert(sizeof(tile16_q8_q6k_rdna4m) == 2176, "tile16_q8_q6k_rdna4m must be 2176 bytes");

static __global__ void quantize_tile16_q6k_rdna4m(
        const float * __restrict__ x, tile16_q8_q6k_rdna4m * __restrict__ y_tiles,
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

    const int t16   = col >> 4, c16 = col & 15;
    const int s_loc = lane >> 3;
    const int hw    = (lane >> 1) & 1;
    const int word  = ((lane >> 1) & 2) | (lane & 1);
    tile16_q8_q6k_rdna4m & out_t = y_tiles[kh * nt16 + t16];
    reinterpret_cast<char4 *>(&out_t.qs[s_loc][(hw << 4) | c16])[word] = q;
    if ((lane & 15) == 0) out_t.d_pair[lane >> 4][c16] = d;
}

template <int NTILES_J>
struct alignas(16) SharedZBC_Q6K {
    tile16_q8_q6k_rdna4m y_tiles[NTILES_J]; // 17,408 B (J=128)
    uint4                x_ql[4 * 145];     //  9,280 B
    uint4                x_qh[2 * 145];     //  4,640 B
    uint2                x_sc8[16][8];      //  1,024 B
    float4               x_drow[16];        //    256 B -> 32,608 B <= 32,768 B (4 WG/WGP)
};
static_assert(sizeof(SharedZBC_Q6K<8>) == 32608, "SharedZBC_Q6K<8> size");

template <typename ShT>
__device__ __forceinline__ void rdna4m_commit_meta_q6k(
        ShT * __restrict__ sh, int pf_sc0, int pf_sc1, float pf_d, int warp, int lane, int tid) {
    int8_t * sc_b = reinterpret_cast<int8_t *>(sh->x_sc8);
    const int8_t * b0 = reinterpret_cast<const int8_t *>(&pf_sc0);
    const int8_t * b1 = reinterpret_cast<const int8_t *>(&pf_sc1);
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        sc_b[(4 * warp + l) * 64 + lane]      = b0[l];
        sc_b[(4 * warp + l) * 64 + lane + 32] = b1[l];
    }
    if (tid < 64) {
        reinterpret_cast<float *>(sh->x_drow)[tid] = pf_d;
    }
}

// ============================================================================
// RDNA4_M Q6_K QuadMad24 Kernel (J_TILE = 16/32/64/128, optional SwiGLU or Residual ADD)
// ============================================================================
template <int J_TILE, bool FUSE_SWIGLU_UP = false, bool HAS_RESIDUAL = false, int MIN_WG = 3, int GRP_J = 1>
__global__ __launch_bounds__(128, MIN_WG)
void rdna4m_q6k_quadmad24(
        const block_q6_K_rdna4m * __restrict__ x,
        const tile16_q8_q6k_rdna4m * __restrict__ y_tiles,
        float * __restrict__ dst, int M, int N, int K, int nt16,
        const float * __restrict__ aux_in = nullptr, int64_t aux_s1 = 0) {
#if defined(AMD_WMMA_128B_AVAILABLE) || defined(RDNA4_M)
    constexpr int NTILES_J  = J_TILE / 16;
    constexpr int EFF_GRP_J = (NTILES_J < GRP_J) ? NTILES_J : GRP_J;
    constexpr int Y_INTS    = NTILES_J * 544;
    constexpr int PF_Y_FULL = Y_INTS / 128;
    constexpr int PF_Y_REM  = Y_INTS % 128;
    constexpr int PF_Y_CNT  = (Y_INTS + 127) / 128;

    extern __shared__ char smem_raw[];
    SharedZBC_Q6K<NTILES_J> * sh = reinterpret_cast<SharedZBC_Q6K<NTILES_J> *>(smem_raw);

    const int it = blockIdx.x, jt = blockIdx.y;
    const int col_low = jt * J_TILE, row_low = it * 64;
    const int i_max = M - row_low - 1, j_sup = min(J_TILE, N - col_low);
    const int n_sb = K >> 8, n_halves = K >> 7, kbx_base = row_low * n_sb;

    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int r_lane = lane & 15, half_w = lane >> 4, i0 = warp * 16;
    const int x_read_off   = warp * 36 + half_w * 20 + r_lane;
    const int p_hw_word_q6 = ((lane >> 3) * 145 + ((lane >> 1) & 1) * 20) * 4 + (((lane >> 1) & 2) | (lane & 1));
    const int l16_qh       = lane & 15;
    const int qh_hw_word   = ((l16_qh >> 3) * 145 + ((l16_qh >> 1) & 1) * 20) * 4 + (((l16_qh >> 1) & 2) | (l16_qh & 1));

    floatx8_t acc[NTILES_J];
    #pragma unroll
    for (int j = 0; j < NTILES_J; ++j) acc[j] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    {
        int * ql_i32 = reinterpret_cast<int *>(sh->x_ql);
        int * qh_i32 = reinterpret_cast<int *>(sh->x_qh);
        #pragma unroll
        for (int r_it = 0; r_it < 16; ++r_it) {
            const int r = r_it * 4 + warp;
            ql_i32[((r >> 4) * 36 + (r & 15)) * 4 + p_hw_word_q6] =
                rdna4m_load_i32_b2((x + kbx_base + __mul24(min(r, i_max), n_sb))->ql, lane);
        }
        #pragma unroll
        for (int q_it = 0; q_it < 8; ++q_it) {
            const int r = q_it * 8 + warp * 2 + (lane >> 4);
            qh_i32[((r >> 4) * 36 + (r & 15)) * 4 + qh_hw_word] =
                rdna4m_load_i32_b2((x + kbx_base + __mul24(min(r, i_max), n_sb))->qh, l16_qh);
        }
        const int sc0 = rdna4m_load_i32_b2((x + kbx_base + __mul24(min(lane,      i_max), n_sb))->scales, warp);
        const int sc1 = rdna4m_load_i32_b2((x + kbx_base + __mul24(min(lane + 32, i_max), n_sb))->scales, warp);
        const float d0 = (tid < 64) ? __half2float((x + kbx_base + __mul24(min(tid, i_max), n_sb))->d) : 0.f;
        rdna4m_commit_meta_q6k(sh, sc0, sc1, d0, warp, lane, tid);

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
        int pf_y[PF_Y_CNT], pf_ql[16], pf_qh[8], pf_sc0 = 0, pf_sc1 = 0;
        float pf_d = 0.f;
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
                    pf_ql[r_it] = rdna4m_load_i32_b2((x + kbx_base + next_kb + __mul24(min(r, i_max), n_sb))->ql, lane);
                }
                #pragma unroll
                for (int q_it = 0; q_it < 8; ++q_it) {
                    const int r = q_it * 8 + warp * 2 + (lane >> 4);
                    pf_qh[q_it] = rdna4m_load_i32_b2((x + kbx_base + next_kb + __mul24(min(r, i_max), n_sb))->qh, l16_qh);
                }
                pf_sc0 = rdna4m_load_i32_b2((x + kbx_base + next_kb + __mul24(min(lane,      i_max), n_sb))->scales, warp);
                pf_sc1 = rdna4m_load_i32_b2((x + kbx_base + next_kb + __mul24(min(lane + 32, i_max), n_sb))->scales, warp);
                if (tid < 64) pf_d = __half2float((x + kbx_base + next_kb + __mul24(min(tid, i_max), n_sb))->d);
            }
        }
        #pragma unroll 1
        for (int p_loc = 0; p_loc < 2; ++p_loc) {
            const int s_base = 8 * h + 4 * p_loc, sl0 = 2 * p_loc;
            int32x2_t a00, a01, a10, a11;
            {
                const uint4 qhw = sh->x_qh[h * 145 + x_read_off];
                const uint4 qp0 = sh->x_ql[(2 * h + 0) * 145 + x_read_off];
                a00 = { rdna4m_unpack_q6_word(qp0.x, qhw.x, p_loc, 0), rdna4m_unpack_q6_word(qp0.y, qhw.y, p_loc, 0) };
                a01 = { rdna4m_unpack_q6_word(qp0.z, qhw.z, p_loc, 0), rdna4m_unpack_q6_word(qp0.w, qhw.w, p_loc, 0) };
                const uint4 qp1 = sh->x_ql[(2 * h + 1) * 145 + x_read_off];
                a10 = { rdna4m_unpack_q6_word(qp1.x, qhw.x, p_loc, 1), rdna4m_unpack_q6_word(qp1.y, qhw.y, p_loc, 1) };
                a11 = { rdna4m_unpack_q6_word(qp1.z, qhw.z, p_loc, 1), rdna4m_unpack_q6_word(qp1.w, qhw.w, p_loc, 1) };
            }

            const uint2 scu0 = sh->x_sc8[s_base + 0][warp * 2 + half_w];
            const uint2 scu1 = sh->x_sc8[s_base + 1][warp * 2 + half_w];
            const uint2 scu2 = sh->x_sc8[s_base + 2][warp * 2 + half_w];
            const uint2 scu3 = sh->x_sc8[s_base + 3][warp * 2 + half_w];
            const int8_t * sc0 = reinterpret_cast<const int8_t *>(&scu0);
            const int8_t * sc1 = reinterpret_cast<const int8_t *>(&scu1);
            const int8_t * sc2 = reinterpret_cast<const int8_t *>(&scu2);
            const int8_t * sc3 = reinterpret_cast<const int8_t *>(&scu3);

            #pragma unroll
            for (int g0 = 0; g0 < NTILES_J; g0 += EFF_GRP_J) {
                __builtin_amdgcn_sched_barrier(0);
                int32x8_t sum4[EFF_GRP_J];
                #pragma unroll
                for (int g = 0; g < EFF_GRP_J; ++g) {
                    const uint4 bv0 = sh->y_tiles[g0 + g].qs[sl0 + 0][lane];
                    int32x8_t c = {0,0,0,0,0,0,0,0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a00, true, int32x2_t{int(bv0.x), int(bv0.y)}, c, false);
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) sum4[g][l] = __mul24(int(sc0[l]), c[l]);

                    c = {0,0,0,0,0,0,0,0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a01, true, int32x2_t{int(bv0.z), int(bv0.w)}, c, false);
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) sum4[g][l] = rdna4m_mad24(int(sc1[l]), c[l], sum4[g][l]);

                    const uint4 bv1 = sh->y_tiles[g0 + g].qs[sl0 + 1][lane];
                    c = {0,0,0,0,0,0,0,0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a10, true, int32x2_t{int(bv1.x), int(bv1.y)}, c, false);
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) sum4[g][l] = rdna4m_mad24(int(sc2[l]), c[l], sum4[g][l]);

                    c = {0,0,0,0,0,0,0,0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a11, true, int32x2_t{int(bv1.z), int(bv1.w)}, c, false);
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) sum4[g][l] = rdna4m_mad24(int(sc3[l]), c[l], sum4[g][l]);
                }
                const float4 dr0 = sh->x_drow[warp * 4 + 2 * half_w + 0];
                const float4 dr1 = sh->x_drow[warp * 4 + 2 * half_w + 1];
                const float d_row[8] = { dr0.x, dr0.y, dr0.z, dr0.w, dr1.x, dr1.y, dr1.z, dr1.w };
                #pragma unroll
                for (int g = 0; g < EFF_GRP_J; ++g) {
                    const float dy = sh->y_tiles[g0 + g].d_pair[p_loc][r_lane];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) acc[g0 + g][l] += (d_row[l] * dy) * float(sum4[g][l]);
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
                int * ql_i32 = reinterpret_cast<int *>(sh->x_ql);
                int * qh_i32 = reinterpret_cast<int *>(sh->x_qh);
                #pragma unroll
                for (int r_it = 0; r_it < 16; ++r_it) {
                    const int r = r_it * 4 + warp;
                    ql_i32[((r >> 4) * 36 + (r & 15)) * 4 + p_hw_word_q6] = pf_ql[r_it];
                }
                #pragma unroll
                for (int q_it = 0; q_it < 8; ++q_it) {
                    const int r = q_it * 8 + warp * 2 + (lane >> 4);
                    qh_i32[((r >> 4) * 36 + (r & 15)) * 4 + qh_hw_word] = pf_qh[q_it];
                }
                rdna4m_commit_meta_q6k(sh, pf_sc0, pf_sc1, pf_d, warp, lane, tid);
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

template <bool FUSE_SWIGLU_UP = false, bool HAS_RESIDUAL = false>
inline void dispatch_rdna4m_q6k(
        const block_q6_K_rdna4m * w, const tile16_q8_q6k_rdna4m * y_tiles,
        float * dst, int M, int N, int K, int nt16,
        const float * aux_in = nullptr, int64_t aux_s1 = 0, hipStream_t stream = 0) {
    const int nti = (M + 63) >> 6;
    const dim3 blk(32, 4);
    const int64_t step_s1 = FUSE_SWIGLU_UP ? int64_t(M) : aux_s1;
    int col = 0, rem = N;
    if (rem >= 128) {
        const int n128 = rem / 128, take = n128 * 128;
        rdna4m_q6k_quadmad24<128, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, n128), blk, sizeof(SharedZBC_Q6K<8>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        col += take; rem -= take;
    }
    if (rem >= 97) {
        rdna4m_q6k_quadmad24<128, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q6K<8>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        return;
    }
    if (rem >= 65) {
        rdna4m_q6k_quadmad24<64, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q6K<4>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        col += 64; rem -= 64;
    }
    if (rem >= 33) {
        rdna4m_q6k_quadmad24<64, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q6K<4>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        return;
    }
    if (rem >= 17) {
        rdna4m_q6k_quadmad24<32, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q6K<2>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
        return;
    }
    if (rem > 0) {
        rdna4m_q6k_quadmad24<16, FUSE_SWIGLU_UP, HAS_RESIDUAL><<<dim3(nti, 1), blk, sizeof(SharedZBC_Q6K<1>), stream>>>(
            w, y_tiles + (col >> 4), dst + (size_t)col * M, M, rem, K, nt16,
            aux_in ? (aux_in + (size_t)col * step_s1) : nullptr, aux_s1);
    }
}
