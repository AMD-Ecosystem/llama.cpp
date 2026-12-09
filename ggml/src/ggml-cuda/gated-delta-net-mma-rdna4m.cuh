#pragma once

#include "gated-delta-net-mma.cuh"
#include "hip-rdna4m-config.cuh"
#include "mma.cuh"

#if GGML_HIP_RDNA4M_GDN_MMA

#include <climits>
#include <cstdlib>
#include <mutex>

namespace ggml_hip_rdna4m_gdn {

constexpr int D = 128;
using bf16      = nv_bfloat16;

__device__ __forceinline__ void gdn_lds_barrier() {
#if defined(__HIP_PLATFORM_AMD__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

template <int R, int C> struct matrix {
    bf16 hi[R * C], lo[R * C];

    static __device__ __forceinline__ int index(int r, int c) {
        constexpr int PAIRS = C / 2;
        constexpr int MASK  = PAIRS < 32 ? (PAIRS - 1) : 31;
        return r * C + (((c >> 1) ^ (r & MASK)) << 1) + (c & 1);
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int    i  = index(r, c);
        const auto   h  = __float22bfloat162_rn(make_float2(x, 0.0f));
        const float2 rf = __bfloat1622float2(h);
        hi[i]           = h.x;
        lo[i]           = __float22bfloat162_rn(make_float2(x - rf.x, 0.0f)).x;
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<V, C> delta_t;

    union {
        matrix<V, D> state_t;
        matrix<V, C> solved_t;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMD_WMMA_AVAILABLE)
using namespace ggml_cuda_mma;
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;

template <typename tile_t, bool TRANS = false, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        if constexpr (!TRANS) {
            t.x[i] = *reinterpret_cast<const nv_bfloat162 *>(data + m.index(r, c));
        } else {
            const uint16_t x      = *reinterpret_cast<const uint16_t *>(data + m.index(c, r));
            const uint16_t y      = *reinterpret_cast<const uint16_t *>(data + m.index(c + 1, r));
            const uint32_t packed = uint32_t(x) | (uint32_t(y) << 16);
            t.x[i]                = *reinterpret_cast<const nv_bfloat162 *>(&packed);
        }
    }
    return t;
}

template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll 1
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
        __builtin_amdgcn_sched_barrier(0);
    }
}

template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product2(
        acc & c0, acc & c1, const matrix<AR, AC> & a0, const matrix<AR, AC> & a1, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll 1
    for (int k = 0; k < K; k += 16) {
        const auto bh  = load<b_tile, TB>(b, col, k, false);
        const auto bl  = load<b_tile, TB>(b, col, k, true);
        const auto a0h = load<a_tile, TA>(a0, row, k, false);
        const auto a0l = load<a_tile, TA>(a0, row, k, true);
        mma(c0, a0l, bh);
        mma(c0, a0h, bl);
        mma(c0, a0h, bh);
        const auto a1h = load<a_tile, TA>(a1, row, k, false);
        const auto a1l = load<a_tile, TA>(a1, row, k, true);
        mma(c1, a1l, bh);
        mma(c1, a1h, bl);
        mma(c1, a1h, bh);
        __builtin_amdgcn_sched_barrier(0);
    }
}

template <int R, int C> __device__ __forceinline__ void store_transposed(matrix<R, C> & m, const acc & x, int r, int c) {
#if !defined(AMD_WMMA_256B_AVAILABLE)
    const int row_m  = c + (threadIdx.x & 15);
    const int col_m0 = r + ((threadIdx.x >> 4) << 3);
#pragma unroll
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(row_m, col_m0 + i, make_float2(x.x[i], x.x[i + 1]));
    }
#else
#pragma unroll
    for (int i = 0; i < acc::ne; ++i) {
        m.store(c + acc::get_j(i), r + acc::get_i(i), x.x[i]);
    }
#endif
}
#endif // defined(AMD_WMMA_AVAILABLE)

template <int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args a) {
#if defined(AMD_WMMA_AVAILABLE)
    static_assert(ggml_cuda_get_physical_warp_size() == 32, "RDNA4_M GDN WMMA requires Wave32");
    constexpr int WARPS = 8;
    constexpr int N     = 16;
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &                                         s     = *reinterpret_cast<shared<C, V> *>(bytes);
    const int                                      lane  = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int                                      slice = blockIdx.x % (D / V);
    const int                                      h     = (blockIdx.x / (D / V)) % a.H;
    const int                                      seq   = blockIdx.x / ((D / V) * a.H);
    const int                                      v0    = slice * V;
    const int64_t                                  soff  = ((int64_t) seq * a.H + h) * D * D;
    const int64_t                                  qoff  = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t                                  voff  = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t                                  goff  = seq * a.sb3 + h * a.sb1;
    float *                                        out   = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int                                  STATE_TILES = (D / 16) * (V / N);
    constexpr int                                  PER_WARP    = STATE_TILES / WARPS;
    static_assert(STATE_TILES % WARPS == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * WARPS, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        t += warp;
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * lane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off + 0], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off + 0], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };
    constexpr int  PROJ_TILES       = (C / 16) * (V / N);
    constexpr bool SPLIT_PROJECTION = C == 16 && PROJ_TILES <= 4;
    constexpr bool PREFETCH         = SPLIT_PROJECTION;
    float4         next_q, next_k;
    if constexpr (PREFETCH) {
        read_qk(0, next_q, next_k);
    }
#pragma unroll 1
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / 8; ++j) {
            const int t = warp + 8 * j, d = 4 * lane;
            float4    q, k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + 8 * j, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += 32) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, 32);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, 31, 32);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS;
            store_transposed(s.scratch.state_t, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        gdn_lds_barrier();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C, next_q, next_k);
            }
        }
        // SPLIT_PROJECTION overlaps Gram work (warps 0..3) with projection (warps 4..7).
        constexpr int BASE_TILES = (PROJ_TILES + (SPLIT_PROJECTION ? 4 : WARPS) - 1) / (SPLIT_PROJECTION ? 4 : WARPS);
        acc           base_output[BASE_TILES];
        auto          project = [&]() {
            if constexpr (SPLIT_PROJECTION) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < PROJ_TILES; ti += (SPLIT_PROJECTION ? 4 : WARPS)) {
                const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
                acc       qs, ks;
                product2<D, false, false>(qs, ks, s.q, s.k, s.scratch.state_t, r, c);
                const int bi = (BASE_TILES == 1) ? 0 : (ti / (SPLIT_PROJECTION ? 4 : WARPS));
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int   t = r + acc::get_i(i), v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
                    s.delta_t.store(v, t, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[bi].x[i] = decay * qs.x[i];
                }
            }
        };
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (!SPLIT_PROJECTION || warp < 4);
             ti += (SPLIT_PROJECTION ? 4 : WARPS)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            product<D>(x, gram ? s.k : s.q, s.k, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float g =
                    (rr < valid && cc <= rr) ? expf(fminf(s.prefix[rr] - s.prefix[cc], 0.f)) * x.x[i] : 0.f;
                if (gram) {
                    s.lower[s.lower_index(rr, cc)] = rr > cc ? s.beta[rr] * g : 0.f;
                } else {
                    s.p.store(rr, cc, g);
                }
            }
        }
        if constexpr (SPLIT_PROJECTION) {
            project();
        }
        gdn_lds_barrier();
        for (int row = warp; row < C; row += WARPS) {
            constexpr int X_LEN = (C + 31) / 32;
            float         x[X_LEN];
#pragma unroll
            for (int j = 0; j < X_LEN; ++j) {
                const int col = lane + 32 * j;
                x[j]          = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float src_val = (X_LEN == 1) ? x[0] : x[pivot / 32];
                const float xp      = ggml_cuda_shfl(src_val, pivot % 32, 32);
#pragma unroll
                for (int j = 0; j < X_LEN; ++j) {
                    const int col = lane + 32 * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < X_LEN; ++j) {
                if (lane + 32 * j < C) {
                    s.inverse.store(row, lane + 32 * j, x[j]);
                }
            }
        }
        if constexpr (!SPLIT_PROJECTION) {
            project();
        }
        gdn_lds_barrier();
        for (int ti = warp; ti < PROJ_TILES; ti += WARPS) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, false>(x, s.inverse, s.delta_t, r, c);
            store_transposed(s.scratch.solved_t, x, r, c);
        }
        gdn_lds_barrier();
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < PROJ_TILES && (!SPLIT_PROJECTION || warp >= 4);
             ti += (SPLIT_PROJECTION ? 4 : WARPS)) {
            const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, false>(x, s.p, s.scratch.solved_t, r, c);
            const int bi = (BASE_TILES == 1) ? 0 : (ti / (SPLIT_PROJECTION ? 4 : WARPS));
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i), v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[bi].x[i] + x.x[i];
                }
            }
        }
        for (int i = tid; i < C * V; i += 256) {
            const int   t = i % C, v = i / C, j = s.scratch.solved_t.index(v, t);
            const float x = __bfloat162float(s.scratch.solved_t.hi[j]) + __bfloat162float(s.scratch.solved_t.lo[j]);
            s.delta_t.store(v, t, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        auto & k_t = *reinterpret_cast<matrix<D, C> *>(&s.q);
#pragma unroll
        for (int i = tid; i < C * D; i += 256) {
            const int r_k   = i / D, c_k = i % D;
            const int src_i = s.k.index(r_k, c_k);
            const int dst_i = k_t.index(c_k, r_k);
            k_t.hi[dst_i]   = s.k.hi[src_i];
            k_t.lo[dst_i]   = s.k.lo[src_i];
        }
        gdn_lds_barrier();
        const float decay = expf(s.prefix[valid - 1]);
        if constexpr (C == 16 && (WARPS % (V / N)) == 0) {
            const int  c_fixed = (warp % (V / N)) * N;
            const auto bh      = load<b_tile, false>(s.delta_t, c_fixed, 0, false);
            const auto bl      = load<b_tile, false>(s.delta_t, c_fixed, 0, true);
#pragma unroll
            for (int j = 0; j < PER_WARP; ++j) {
                const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16;
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    state[j].x[i] *= decay;
                }
                const auto ah = load<a_tile, false>(k_t, r, 0, false);
                const auto al = load<a_tile, false>(k_t, r, 0, true);
                mma(state[j], al, bh);
                mma(state[j], ah, bl);
                mma(state[j], ah, bh);
            }
        } else {
#pragma unroll
            for (int j = 0; j < PER_WARP; ++j) {
                const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    state[j].x[i] *= decay;
                }
                product<C, false, false>(state[j], k_t, s.delta_t, r, c);
            }
        }
        gdn_lds_barrier();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * WARPS, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE)
}

template <int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        int       blocks    = 0;
        const int smem_size = sizeof(shared<C, V>);
        ggml_cuda_set_device(device);
        if (smem_size > (int) ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        if (cudaFuncSetAttribute((const void *) gdn_single<C, V, BLOCKS>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, gdn_single<C, V, BLOCKS>, 256, smem_size) ==
                cudaSuccess) {
            available[device] = blocks >= BLOCKS;
        } else {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

static bool try_launch(int device, const ggml_cuda_gdn_mma_args & a, cudaStream_t stream) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    const auto & info = ggml_cuda_info().devices[device];
    if (!ggml_hip_rdna4m_gdn_arch_enabled(info.cc) || info.warp_size != 32) {
        return false;
    }
    const bool head_ok = a.H_k > 0 && a.H > 0 && a.H <= 64 && (a.H % a.H_k) == 0;
    static const int min_tok = []() {
        const char * v = std::getenv("GGML_HIP_RDNA4M_GDN_MMA_MIN_TOK");
        return v ? std::atoi(v) : 64;
    }();
    static const int slice_v = []() {
        const char * v = std::getenv("GGML_HIP_RDNA4M_GDN_MMA_SLICE");
        return (v && std::atoi(v) == 32) ? 32 : 64;
    }();
    if (!a.eligible || !head_ok || a.n_tokens < 64 || a.n_tokens < min_tok ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return false;
    }
    if (slice_v == 32) {
        if (!init<16, 32>(device)) {
            return false;
        }
        gdn_single<16, 32><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        if (!init<16, 64>(device)) {
            return false;
        }
        gdn_single<16, 64><<<a.H * a.n_seqs * 2, dim3(32, 8), sizeof(shared<16, 64>), stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ggml_hip_rdna4m_gdn

#endif // GGML_HIP_RDNA4M_GDN_MMA
