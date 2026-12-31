// SPDX-License-Identifier: Apache-2.0
//
// The kernels flash_attn_ext_rows and flash_attn_ext_rows_nomask are derived from csrc/rocm/rdna_prefill_attn.cu of vLLM (https://github.com/vllm-project/vllm, ROCm fork, gfx11 branch),
// Copyright contributors to the vLLM project, licensed under the Apache License, Version 2.0. A copy of the license is in licenses/LICENSE-vllm.
// Changes: K and V are read in place from ggml's KV cache instead of from paged blocks, Q is FP32 and the output FP32 or FP16, the visible keys come from the
// ggml mask (classified per tile) instead of from sequence positions, and the head counts are run-time values.

#include "fattn-prefill.cuh"

#if defined(GGML_USE_HIP) && defined(RDNA3)
#define FR_DEVICE
#endif

#ifdef FR_DEVICE
typedef _Float16 fr_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 fr_h8  __attribute__((ext_vector_type(8)));
typedef _Float16 fr_h2  __attribute__((ext_vector_type(2)));
typedef float    fr_f8  __attribute__((ext_vector_type(8)));
typedef float    fr_f4  __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t fr_u4  __attribute__((ext_vector_type(4)));
typedef uint32_t fr_u8  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ void fr_lds_barrier() {
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// lane l takes the value of lane l ^ 16
static __device__ __forceinline__ uint32_t fr_xhalf_u(const uint32_t v) {
    return (uint32_t) __builtin_amdgcn_permlanex16((int) v, (int) v, 0x76543210u, 0xFEDCBA98u, true, false);
}

static __device__ __forceinline__ float fr_xhalf(const float v) {
    return __builtin_bit_cast(float, fr_xhalf_u(__builtin_bit_cast(uint32_t, v)));
}
#endif // FR_DEVICE

static constexpr int FR_GQ = 16; // queries per mask class

enum : uint8_t {
    FR_ZERO = 0, // all mask values are 0
    FR_INF  = 1, // all mask values are -inf
    FR_MIX  = 2,
};

// class of the mask values of FR_GQ queries x BK keys, one wave per class
template <int BK>
static __global__ void __launch_bounds__(256, 1) flash_attn_ext_rows_classify(
        const char * __restrict__ mask, uint8_t * __restrict__ cls, const int nq, const int nkv, const int64_t nbm1, const int64_t nbm3) {
    const int ntk = (nkv + BK - 1)/BK;
    const int ngq = (nq + FR_GQ - 1)/FR_GQ;
    const int id  = blockIdx.x*8 + threadIdx.x/32;
    const int lane = threadIdx.x % 32;
    const int t = id % ntk;
    const int g = id / ntk;
    if (g >= ngq) {
        return;
    }
    mask += blockIdx.y*nbm3;
    int nonzero = 0;
    int finite  = 0;
    constexpr int NCH = BK/8;
    for (int c = lane; c < FR_GQ*NCH; c += 32) {
        const int q = g*FR_GQ + c/NCH;
        const int k = t*BK + (c % NCH)*8;
        if (q >= nq || k >= nkv) {
            continue;
        }
        uint16_t x[8];
        *(uint4 *) x = *(const uint4 *) (mask + q*nbm1 + k*sizeof(uint16_t)); // nkv is a multiple of 16
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            nonzero |= (x[j] & 0x7FFF) != 0;
            finite  |= x[j] != 0xFC00;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
        nonzero |= __shfl_xor(nonzero, o, 32);
        finite  |= __shfl_xor(finite, o, 32);
    }
    if (lane == 0) {
        cls[((int64_t) blockIdx.y*ngq + g)*ntk + t] = !finite ? FR_INF : nonzero ? FR_MIX : FR_ZERO;
    }
}

struct fr_args {
    const char * Q;
    const char * K;
    const char * V;
    float      * dst;
    half       * dst16;    // if set: f16 output, stride16 values per query
    int64_t      stride16;
    int nq, nkv, nqh, nkvh, gqa;
    int head_group;   // KV heads whose blocks are interleaved in the grid
    float scale;
    int64_t nbq1, nbq2, nbq3;
    int64_t nbk1, nbk2, nbk3;
    int64_t nbv1, nbv2, nbv3;
    const char * mask;
    int64_t nbm1, nbm3;
    int     nbm;
    const uint8_t * cls;
};

// FlashAttention on WMMA 16x16x16. One workgroup per (KV head, tile of NR*16 rows); row r of a KV head is query r / gqa of head kvh*gqa + r % gqa.
// Each wave owns 16 rows over D/NS of the head dim; BK keys at a time are staged in LDS, the next ones are loaded while the current ones are used.
//   S^T[key][row]  = K[key][:] . Q[row][:]     A = K tile, B = Q^T
//   O^T[d][row]   += V[key][d] . P[row][key]   A = V^T,    B = P^T
// D 128: at least 6 waves per SIMD instead of 5, so that a WGP runs three blocks and not only two.
template <int D, int NS, int NR, int BK>
static __global__ void __launch_bounds__(NS*NR*32, D == 128 ? 6 : 1) flash_attn_ext_rows(const fr_args a) {
#ifdef FR_DEVICE
    constexpr int NW   = NS*NR;
    constexpr int NT   = NW*32;
    constexpr int BR   = NR*16;    // rows per block
    constexpr int NST  = BK/16;    // 16-key steps
    constexpr int DP   = (D + 15)/16*16; // head dim in LDS and in the WMMAs, zero-filled from D on
    constexpr int PD   = DP/NS;    // head dim per wave
    constexpr int NC   = PD/16;    // 16-dim chunks per wave
    constexpr int NCH  = D/8;      // 16 byte units per K/V row
    constexpr int KP   = DP + 8;   // LDS row pitches, padded against bank conflicts
    constexpr int VP   = BK == 16 ? 16 : BK + 16;
    constexpr int KU   = BK*NCH;   // load units of the K tile, of V: two keys each
    constexpr int VU   = BK/2*NCH;
    constexpr int NLK  = (KU + NT - 1)/NT;
    constexpr int NLV  = (VU + NT - 1)/NT;
    constexpr float log2e     = 1.44269504088896340736f;
    constexpr float max_slack = 8.0f;

    __shared__ __align__(16) _Float16 kt[BK][KP];
    __shared__ __align__(16) _Float16 vt[DP][VP];
    __shared__ __align__(16) float    sx[NS > 1 ? NW*NST*256 : 4];

    const int thread = threadIdx.x;
    const int lane   = thread & 31;
    const int wave   = __builtin_amdgcn_readfirstlane(thread / 32);
    const int lr     = lane & 15;
    const int hl     = lane >> 4;
    const int part   = wave % NS;
    const int rwave  = wave / NS;
    const int chunk0 = part*NC;

    // the last (longest) tiles of a causal mask first, head_group KV heads interleaved
    const int ntile  = (a.nq*a.gqa + BR - 1)/BR;
    const int groupb = a.head_group*ntile;
    const int within = (int) blockIdx.x % groupb;
    const int tile   = ntile - 1 - within/a.head_group;
    const int kvh    = (int) blockIdx.x/groupb*a.head_group + within % a.head_group;
    const int b      = blockIdx.y;

    const int nrows  = a.nq*a.gqa;
    const int row0   = tile*BR;
    const int tok0   = row0/a.gqa;
    const int tok1   = min(a.nq - 1, (row0 + BR - 1)/a.gqa);
    const int row    = min(row0 + rwave*16 + lr, nrows - 1);
    const int rtok   = row/a.gqa;
    const int rhead  = kvh*a.gqa + row % a.gqa;
    const int ntk    = (a.nkv + BK - 1)/BK;

    // classes of 64 key tiles for the queries of this block, as wave-wide bit masks
    const int ngq = (a.nq + FR_GQ - 1)/FR_GQ;
    const int g0  = tok0/FR_GQ;
    const int g1  = tok1/FR_GQ;
    const uint8_t * cl = a.cls + (int64_t) (a.nbm == 1 ? 0 : b)*ngq*ntk;
    int      cbase = 0;
    uint64_t cinf  = 0;
    uint64_t cmix  = 0;
    auto load_classes = [&](const int base) __attribute__((always_inline)) {
        if (a.cls == nullptr) { // no mask
            cbase = base;
            return;
        }
        constexpr int NG = BR/FR_GQ + 1;
        uint8_t v[NG][2];
        const int c0 = min(base + lane,      ntk - 1);
        const int c1 = min(base + lane + 32, ntk - 1);
#pragma unroll
        for (int i = 0; i < NG; ++i) {
            const int g = min(g0 + i, g1);
            v[i][0] = cl[(int64_t) g*ntk + c0];
            v[i][1] = cl[(int64_t) g*ntk + c1];
        }
        bool inf0 = true, inf1 = true, zero0 = true, zero1 = true;
#pragma unroll
        for (int i = 0; i < NG; ++i) {
            inf0  = inf0  && v[i][0] == FR_INF;
            inf1  = inf1  && v[i][1] == FR_INF;
            zero0 = zero0 && v[i][0] == FR_ZERO;
            zero1 = zero1 && v[i][1] == FR_ZERO;
        }
        cbase = base;
        cinf  = (uint64_t) __builtin_amdgcn_ballot_w32(inf0) | (uint64_t) __builtin_amdgcn_ballot_w32(inf1) << 32;
        cmix  = (uint64_t) __builtin_amdgcn_ballot_w32(!inf0 && !zero0) | (uint64_t) __builtin_amdgcn_ballot_w32(!inf1 && !zero1) << 32;
    };
    load_classes(0);
    bool mix_next = false;
    auto next_tile = [&](int t) __attribute__((always_inline)) {
        while (t < ntk) {
            if (t >= cbase + 64) {
                load_classes(t);
            }
            if (!((cinf >> (t - cbase)) & 1)) {
                mix_next = (cmix >> (t - cbase)) & 1;
                break;
            }
            ++t;
        }
        return t;
    };

    fr_h16 qop[NC];
    {
        const float * qr = (const float *) (a.Q + b*a.nbq3 + rhead*a.nbq2 + rtok*a.nbq1) + chunk0*16;
        fr_f4 x[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[c][k] = (chunk0 + c)*16 + k*4 < D ? ((const fr_f4 *) qr)[c*4 + k] : fr_f4{};
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                qop[c][k] = (_Float16) (x[c][k/4][k%4]*a.scale);
            }
        }
    }

    const char * Kh = a.K + b*a.nbk3 + kvh*a.nbk2;
    const char * Vh = a.V + b*a.nbv3 + kvh*a.nbv2;

    // V unit u: keys key and key + 2 (neighbours in the even-first V^T rows), one 8-dim column
    auto v_key = [](const int u) __attribute__((always_inline)) {
        const int p = u/(8*NCH)*8 + u % 8;
        return p/8*16 + (p % 8 >> 1)*4 + (p & 1);
    };
    auto v_col = [](const int u) __attribute__((always_inline)) { return u/8 % NCH*8; };
    // V^T row of a dim: a lane's results are consecutive dims
    auto vt_row = [](const int d) __attribute__((always_inline)) {
        const int p = d/PD, l = d % PD;
        return p*PD + (l % NC)*16 + l/NC;
    };

    // buffer loads: 32 bit offsets from the first key of the wave, the base in SGPRs
    auto koff = [&](const int i) __attribute__((always_inline)) {
        const int u = i*NT + thread;
        return (u/NCH - (i*NT + wave*32)/NCH)*(int) a.nbk1 + u % NCH*16;
    };
    auto voff = [&](const int i) __attribute__((always_inline)) {
        const int u = i*NT + thread;
        return (v_key(u) - v_key(i*NT + wave*32))*(int) a.nbv1 + v_col(u)*2;
    };
    auto load_buffer = [&](const char * base, const int64_t stride, const int key, const int off) __attribute__((always_inline)) {
        const __amdgpu_buffer_rsrc_t rsrc = __builtin_amdgcn_make_buffer_rsrc((void *) (base + key*stride), 0, 0x7fffffff, 0x31004000u);
        return __builtin_bit_cast(fr_u4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, off, 0, 0));
    };

    fr_u4 ks[NLK], vs[NLV][2];
    auto issue = [&](const int k0) __attribute__((always_inline)) {
        if (__builtin_expect(k0 + BK <= a.nkv, 1)) {
#pragma unroll
            for (int i = 0; i < NLK; ++i) {
                if (KU % NT == 0 || i*NT + thread < KU) {
                    ks[i] = load_buffer(Kh, a.nbk1, k0 + (i*NT + wave*32)/NCH, koff(i));
                }
            }
#pragma unroll
            for (int i = 0; i < NLV; ++i) {
                if (VU % NT == 0 || i*NT + thread < VU) {
#pragma unroll
                    for (int x = 0; x < 2; ++x) {
                        vs[i][x] = load_buffer(Vh, a.nbv1, k0 + v_key(i*NT + wave*32) + 2*x, voff(i));
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < NLK; ++i) {
                const int u = i*NT + thread;
                if (KU % NT == 0 || u < KU) {
                    ks[i] = *(const fr_u4 *) (Kh + min(k0 + u/NCH, a.nkv - 1)*a.nbk1 + u % NCH*16);
                }
            }
#pragma unroll
            for (int i = 0; i < NLV; ++i) {
                const int u = i*NT + thread;
                if (VU % NT == 0 || u < VU) {
#pragma unroll
                    for (int x = 0; x < 2; ++x) {
                        vs[i][x] = *(const fr_u4 *) (Vh + min(k0 + v_key(u) + 2*x, a.nkv - 1)*a.nbv1 + v_col(u)*2);
                    }
                }
            }
        }
    };
    // the values of keys that a row does not see have P = 0; keys of other sequences can hold any finite value, unused cells are zero-initialized
    auto stage_k = [&](const int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < NLK; ++i) {
            const int u = i*NT + thread;
            if (KU % NT == 0 || u < KU) {
                *(fr_u4 *) &kt[u/NCH][u % NCH*8] = k0 + u/NCH < a.nkv ? ks[i] : fr_u4{};
            }
        }
    };
    auto stage_v = [&](const int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < NLV; ++i) {
            const int u = i*NT + thread;
            if (VU % NT == 0 || u < VU) {
                const int key = v_key(u), col = v_col(u);
                const fr_u4 x = k0 + key     < a.nkv ? vs[i][0] : fr_u4{};
                const fr_u4 y = k0 + key + 2 < a.nkv ? vs[i][1] : fr_u4{};
                const int slot = key/16*16 + (key & 1)*8 + (key % 16 >> 1);
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    *(uint32_t *) &vt[vt_row(col + d)][slot] = __builtin_amdgcn_perm(y[d >> 1], x[d >> 1], (d & 1) ? 0x07060302u : 0x05040100u);
                }
            }
        }
    };

    if constexpr (DP > D) {
        static_assert(DP - D == 8 && NS == 1 && BK == 64);
        if (thread < 64) {
            *(fr_u4 *) &kt[thread][D] = fr_u4{};
            *(fr_u4 *) &vt[vt_row(D + thread/8)][thread % 8*8] = fr_u4{};
        }
    }

    float rmax = -INFINITY;
    float rsum = 0.0f;
    fr_f8 acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc[j] = fr_f8{};
    }
    // not kept in registers, only few key tiles need it
    auto mask_row = [&]() __attribute__((always_inline)) {
        const int q = min(row0 + (thread/32)/NS*16 + (thread & 15), nrows - 1)/a.gqa;
        return (const _Float16 *) (a.mask + (a.nbm == 1 ? 0 : b)*a.nbm3 + q*a.nbm1);
    };

    int  t    = next_tile(0);
    bool mix  = mix_next;
    int  tn   = ntk; // the tile after t
    bool mixn = false;
    if (t < ntk) {
        issue(t*BK);
        if (NS > 1) {
            stage_k(t*BK);
            stage_v(t*BK);
            tn   = next_tile(t + 1);
            mixn = mix_next;
            fr_lds_barrier();
            if (tn < ntk) {
                issue(tn*BK);
            }
        }
    }
    while (t < ntk) {
        const int k0 = t*BK;
        if (NS == 1) {
            fr_lds_barrier();
            stage_k(k0);
            stage_v(k0);
            fr_lds_barrier();
            tn   = next_tile(t + 1);
            mixn = mix_next;
            if (tn < ntk) {
                issue(tn*BK);
            }
        }

        // the last key tile of a causal mask: skip the second half if no row of the wave sees it
        bool half = false;
        if (D == 128 && __builtin_expect(mix, 0)) {
            const _Float16 * m = mask_row();
            bool any = false;
#pragma unroll
            for (int st = 2; st < NST; ++st) {
                if (k0 + st*16 < a.nkv) {
                    const uint4 x = *(const uint4 *) (m + k0 + st*16 + hl*8);
                    any = any || x.x != 0xFC00FC00u || x.y != 0xFC00FC00u || x.z != 0xFC00FC00u || x.w != 0xFC00FC00u;
                }
            }
            half = __builtin_amdgcn_ballot_w32(any) == 0;
        }

        fr_f8 s[NST];
#pragma unroll
        for (int st = 0; st < NST; ++st) {
            s[st] = fr_f8{};
        }
        auto qk = [&](auto nst) __attribute__((always_inline)) {
            constexpr int N = decltype(nst)::value;
            // consecutive WMMAs use different accumulators
#pragma unroll
            for (int c = 0; c < NC; ++c) {
#pragma unroll
                for (int st = 0; st < N; ++st) {
                    s[st] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*(const fr_h16 *) &kt[st*16 + lr][(chunk0 + c)*16], qop[c], s[st]);
                    if ((c*N + st + 1) % 4 == 0) {
                        __builtin_amdgcn_sched_group_barrier(0x0100, 8, 0); // LDS reads of the next four operands
                        __builtin_amdgcn_sched_group_barrier(0x0008, 4, 0); // four WMMAs
                    }
                }
            }
        };
        if (D == 128 && __builtin_expect(half, 0)) {
            qk(std::integral_constant<int, (NST + 1)/2>{});
        } else {
            qk(std::integral_constant<int, NST>{});
        }
        if constexpr (NS > 1) {
            // sum the parts in the same order in every wave, so that all compute the same softmax
#pragma unroll
            for (int st = 0; st < NST; ++st) {
                float * p = sx + (wave*NST + st)*256;
                *(fr_f4 *) (p + lane*4)       = __builtin_shufflevector(s[st], s[st], 0, 1, 2, 3);
                *(fr_f4 *) (p + 128 + lane*4) = __builtin_shufflevector(s[st], s[st], 4, 5, 6, 7);
            }
            fr_lds_barrier();
            if (tn < ntk) {
                stage_k(tn*BK);
            }
#pragma unroll
            for (int st = 0; st < NST; ++st) {
                s[st] = fr_f8{};
#pragma unroll
                for (int o = 0; o < NS; ++o) {
                    const float * p = sx + ((wave - part + o)*NST + st)*256;
                    const fr_f4 lo = *(const fr_f4 *) (p + lane*4);
                    const fr_f4 hi = *(const fr_f4 *) (p + 128 + lane*4);
                    s[st] += (fr_f8) __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
                }
            }
        }

        const bool edge = k0 + BK > a.nkv;
        if (__builtin_expect(mix || edge, 0)) {
#pragma unroll
            for (int st = 0; st < NST; ++st) {
                const int k = k0 + st*16;
                if (a.cls == nullptr) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (k + 2*e + hl >= a.nkv) {
                            s[st][e] = -INFINITY;
                        }
                    }
                } else if (k < a.nkv) { // with a mask nkv is a multiple of 16
                    const _Float16 * mrow = mask_row();
                    uint32_t mw[8];
                    ((uint4 *) mw)[0] = ((const uint4 *) (mrow + k))[0];
                    ((uint4 *) mw)[1] = ((const uint4 *) (mrow + k))[1];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const uint16_t bits = hl ? mw[e] >> 16 : mw[e] & 0xFFFF;
                        s[st][e] += (float) __builtin_bit_cast(_Float16, bits) ;
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s[st][e] = -INFINITY;
                    }
                }
            }
        }

        float tmax = -INFINITY;
#pragma unroll
        for (int st = 0; st < NST; ++st) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                tmax = fmaxf(tmax, s[st][e]);
            }
        }
        tmax = fmaxf(tmax, fr_xhalf(tmax)) * log2e;
        // the reference of a row moves only when it is exceeded by max_slack (log2)
        const float nmax    = tmax > rmax + max_slack ? tmax : rmax;
        const float safe    = nmax == -INFINITY ? 0.0f : nmax;
        const float rescale = __builtin_amdgcn_exp2f(rmax - safe);
        rmax = nmax;
        if (__builtin_amdgcn_ballot_w32(rescale != 1.0f)) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                acc[j] *= rescale;
            }
        }
        fr_h16 p[NST];
        float tsum = 0.0f;
#pragma unroll
        for (int st = 0; st < NST; ++st) {
            fr_u8 w;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float p0 = __builtin_amdgcn_exp2f(__builtin_fmaf(s[st][2*i + 0], log2e, -safe));
                const float p1 = __builtin_amdgcn_exp2f(__builtin_fmaf(s[st][2*i + 1], log2e, -safe));
                tsum += p0;
                tsum += p1;
                w[i]     = __builtin_bit_cast(uint32_t, fr_h2{(_Float16) p0, (_Float16) p1});
                w[i + 4] = NS == 1 ? (uint32_t) __builtin_amdgcn_ds_bpermute((int) ((lane ^ 16) << 2), (int) w[i]) : fr_xhalf_u(w[i]);
            }
            p[st] = __builtin_bit_cast(fr_h16, w);
        }
        rsum = rsum*rescale + tsum + fr_xhalf(tsum);

#pragma unroll
        for (int st = 0; st < NST; ++st) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                // the keys of this half-wave first, as in p
                const _Float16 * vr = &vt[part*PD + j*16 + lr][st*16];
                const fr_h8 own   = *(const fr_h8 *) (vr + hl*8);
                const fr_h8 other = *(const fr_h8 *) (vr + (1 - hl)*8);
                const fr_h16 vop  = __builtin_shufflevector(own, other, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                if (st < 2 || !half) {
                    acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vop, p[st], acc[j]);
                }
            }
        }
        if constexpr (NS > 1) {
            fr_lds_barrier();
        }
        t   = tn;
        mix = mixn;
        if constexpr (NS > 1) {
            if (t < ntk) {
                stage_v(t*BK);
                tn   = next_tile(t + 1);
                mixn = mix_next;
                if (tn < ntk) {
                    issue(tn*BK);
                }
            }
            fr_lds_barrier();
        }
    }

    // NC consecutive dims from d on, in stores of up to 16 bytes. A row of the output spans several cache lines, so one store per
    // value costs an access per value and row
    auto store_dims = [&](auto * o, const int d, const auto (&x)[NC]) __attribute__((always_inline)) {
        if constexpr (DP == D && NC % 4 == 0) {
            constexpr int N = 16/sizeof(*o) <= NC ? 16/sizeof(*o) : NC;
            typedef __typeof__(*o) V __attribute__((ext_vector_type(N), aligned(sizeof(*o))));
#pragma unroll
            for (int j = 0; j < NC; j += N) {
                V y;
#pragma unroll
                for (int i = 0; i < N; ++i) {
                    y[i] = x[j + i];
                }
                *(V *) (o + d + j) = y;
            }
        } else {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (d + j < D) {
                    o[d + j] = x[j];
                }
            }
        }
    };

    if (row0 + rwave*16 + lr < nrows) {
        const float inv = rsum == 0.0f ? 0.0f : 1.0f/rsum;
        const int64_t q = (int64_t) b*a.nq + rtok;
        if (a.dst16) {
            _Float16 * o = (_Float16 *) a.dst16 + q*a.stride16 + rhead*D + part*PD;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                _Float16 x[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    float v = acc[j][e]*inv;
                    asm volatile("" : "+v"(v)); // round to f32 first, as when the output is converted later
                    x[j] = (_Float16) v;
                }
                store_dims(o, NC*(2*e + hl), x);
            }
        } else {
            float * o = a.dst + (q*a.nqh + rhead)*D + part*PD;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float x[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    x[j] = acc[j][e]*inv;
                }
                store_dims(o, NC*(2*e + hl), x);
            }
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // FR_DEVICE
}

// The same for image encoders: no mask, D 72 or 80 (padded to 80) and two groups of 16 rows per wave, so that the keys and values are loaded half as often.
// Each block has NW*32 rows. At least 5 waves per SIMD: otherwise the compiler spills registers although it does not need them.
template <int D, int NW>
static __global__ void __launch_bounds__(NW*32, 5) flash_attn_ext_rows_nomask(const fr_args a) {
#ifdef FR_DEVICE
    constexpr int NT  = NW*32;
    constexpr int BR  = NW*32;      // rows per block
    constexpr int BK  = 32;         // keys per tile
    constexpr int NST = BK/16;      // 16-key steps
    constexpr int DP  = (D + 15)/16*16; // head dim in LDS and in the WMMAs, zero-filled from D on
    constexpr int NC  = DP/16;      // 16-dim chunks
    constexpr int NCH = D/8;        // 16 byte units per K/V row
    constexpr int KP  = DP + 8;     // LDS row pitches, padded against bank conflicts
    constexpr int VP  = BK + 16;
    constexpr int KU  = BK*NCH;     // load units of the K tile, of V: two keys each
    constexpr int VU  = BK/2*NCH;
    constexpr int NLK = (KU + NT - 1)/NT;
    constexpr int NLV = (VU + NT - 1)/NT;
    constexpr float log2e     = 1.44269504088896340736f;
    constexpr float max_slack = 8.0f;
    static_assert(NC == 5 && BK <= NT);

    __shared__ __align__(16) _Float16 kt[BK][KP];
    __shared__ __align__(16) _Float16 vt[DP][VP];

    const int thread = threadIdx.x;
    const int lane   = thread & 31;
    const int wave   = __builtin_amdgcn_readfirstlane(thread / 32);
    const int lr     = lane & 15;
    const int hl     = lane >> 4;

    // head_group KV heads interleaved
    const int nrows  = a.nq*a.gqa;
    const int ntile  = (nrows + BR - 1)/BR;
    const int groupb = a.head_group*ntile;
    const int within = (int) blockIdx.x % groupb;
    const int tile   = within/a.head_group;
    const int kvh    = (int) blockIdx.x/groupb*a.head_group + within % a.head_group;
    const int b      = blockIdx.y;
    const int row0   = tile*BR + wave*32 + lr; // the second group is 16 rows later
    const int ntk    = (a.nkv + BK - 1)/BK;

    fr_h16 qop[2][NC];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int row = min(row0 + g*16, nrows - 1);
        const float * qr = (const float *) (a.Q + b*a.nbq3 + (kvh*a.gqa + row % a.gqa)*a.nbq2 + row/a.gqa*a.nbq1);
        fr_f4 x[NC][4];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[c][k] = c*16 + k*4 < D ? ((const fr_f4 *) qr)[c*4 + k] : fr_f4{};
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                qop[g][c][k] = (_Float16) (x[c][k/4][k%4]*a.scale);
            }
        }
    }

    const char * Kh = a.K + b*a.nbk3 + kvh*a.nbk2;
    const char * Vh = a.V + b*a.nbv3 + kvh*a.nbv2;

    // the units of V and the rows of V^T are those of flash_attn_ext_rows
    auto v_key = [](const int u) __attribute__((always_inline)) {
        const int p = u/(8*NCH)*8 + u % 8;
        return p/8*16 + (p % 8 >> 1)*4 + (p & 1);
    };
    auto v_col  = [](const int u) __attribute__((always_inline)) { return u/8 % NCH*8; };
    auto vt_row = [](const int d) __attribute__((always_inline)) { return (d % NC)*16 + d/NC; };

    fr_u4 ks[NLK], vs[NLV][2];
    auto issue = [&](const int k0) __attribute__((always_inline)) {
        auto load = [](const char * base, const int64_t stride, const int key, const int off) __attribute__((always_inline)) {
            const __amdgpu_buffer_rsrc_t rsrc = __builtin_amdgcn_make_buffer_rsrc((void *) (base + key*stride), 0, 0x7fffffff, 0x31004000u);
            return __builtin_bit_cast(fr_u4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, off, 0, 0));
        };
        const bool full = k0 + BK <= a.nkv;
#pragma unroll
        for (int i = 0; i < NLK; ++i) {
            const int u = i*NT + thread;
            if (KU % NT == 0 || u < KU) {
                const int kw = (i*NT + wave*32)/NCH; // first key of the wave
                ks[i] = __builtin_expect(full, 1) ? load(Kh, a.nbk1, k0 + kw, (u/NCH - kw)*(int) a.nbk1 + u % NCH*16) :
                    *(const fr_u4 *) (Kh + min(k0 + u/NCH, a.nkv - 1)*a.nbk1 + u % NCH*16);
            }
        }
#pragma unroll
        for (int i = 0; i < NLV; ++i) {
            const int u = i*NT + thread;
            if (VU % NT == 0 || u < VU) {
                const int kw = v_key(i*NT + wave*32);
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    vs[i][x] = __builtin_expect(full, 1) ? load(Vh, a.nbv1, k0 + kw + 2*x, (v_key(u) - kw)*(int) a.nbv1 + v_col(u)*2) :
                        *(const fr_u4 *) (Vh + min(k0 + v_key(u) + 2*x, a.nkv - 1)*a.nbv1 + v_col(u)*2);
                }
            }
        }
    };
    auto stage = [&](const int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < NLK; ++i) {
            const int u = i*NT + thread;
            if (KU % NT == 0 || u < KU) {
                *(fr_u4 *) &kt[u/NCH][u % NCH*8] = k0 + u/NCH < a.nkv ? ks[i] : fr_u4{};
            }
        }
#pragma unroll
        for (int i = 0; i < NLV; ++i) {
            const int u = i*NT + thread;
            if (VU % NT == 0 || u < VU) {
                const int key = v_key(u), col = v_col(u);
                const fr_u4 x = k0 + key     < a.nkv ? vs[i][0] : fr_u4{};
                const fr_u4 y = k0 + key + 2 < a.nkv ? vs[i][1] : fr_u4{};
                const int slot = key/16*16 + (key & 1)*8 + (key % 16 >> 1);
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    *(uint32_t *) &vt[vt_row(col + d)][slot] = __builtin_amdgcn_perm(y[d >> 1], x[d >> 1], (d & 1) ? 0x07060302u : 0x05040100u);
                }
            }
        }
    };

    if constexpr (DP > D) {
        if (thread < BK) {
            *(fr_u4 *) &kt[thread][D] = fr_u4{};
            *(fr_u4 *) &vt[vt_row(D + thread/(BK/8))][thread % (BK/8)*8] = fr_u4{};
        }
    }

    float rmax[2] = { -INFINITY, -INFINITY };
    float rsum[2] = { 0.0f, 0.0f };
    fr_f8 acc[2][NC];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            acc[g][j] = fr_f8{};
        }
    }

    issue(0);
    for (int t = 0; t < ntk; ++t) {
        const int k0 = t*BK;
        fr_lds_barrier();
        stage(k0);
        fr_lds_barrier();
        if (t + 1 < ntk) {
            issue(k0 + BK);
        }

        fr_f8 s[2][NST];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int st = 0; st < NST; ++st) {
                s[g][st] = fr_f8{};
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int st = 0; st < NST; ++st) {
                const fr_h16 kop = *(const fr_h16 *) &kt[st*16 + lr][c*16];
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    s[g][st] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kop, qop[g][c], s[g][st]);
                }
            }
        }
        if (__builtin_expect(k0 + BK > a.nkv, 0)) {
#pragma unroll
            for (int i = 0; i < NST*8; ++i) {
                if (k0 + i/8*16 + 2*(i % 8) + hl >= a.nkv) {
                    s[0][i/8][i % 8] = -INFINITY;
                    s[1][i/8][i % 8] = -INFINITY;
                }
            }
        }

        // see flash_attn_ext_rows
        fr_h16 p[2][NST];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            float tmax = -INFINITY;
#pragma unroll
            for (int i = 0; i < NST*8; ++i) {
                tmax = fmaxf(tmax, s[g][i/8][i % 8]);
            }
            tmax = fmaxf(tmax, fr_xhalf(tmax)) * log2e;
            const float nmax    = tmax > rmax[g] + max_slack ? tmax : rmax[g];
            const float safe    = nmax == -INFINITY ? 0.0f : nmax;
            const float rescale = __builtin_amdgcn_exp2f(rmax[g] - safe);
            rmax[g] = nmax;
            if (__builtin_amdgcn_ballot_w32(rescale != 1.0f)) {
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    acc[g][j] *= rescale;
                }
            }
            float tsum = 0.0f;
#pragma unroll
            for (int st = 0; st < NST; ++st) {
                fr_u8 w;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p0 = __builtin_amdgcn_exp2f(__builtin_fmaf(s[g][st][2*i + 0], log2e, -safe));
                    const float p1 = __builtin_amdgcn_exp2f(__builtin_fmaf(s[g][st][2*i + 1], log2e, -safe));
                    tsum += p0;
                    tsum += p1;
                    w[i]     = __builtin_bit_cast(uint32_t, fr_h2{(_Float16) p0, (_Float16) p1});
                    w[i + 4] = (uint32_t) __builtin_amdgcn_ds_bpermute((int) ((lane ^ 16) << 2), (int) w[i]);
                }
                p[g][st] = __builtin_bit_cast(fr_h16, w);
            }
            rsum[g] = rsum[g]*rescale + tsum + fr_xhalf(tsum);
        }

#pragma unroll
        for (int st = 0; st < NST; ++st) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const _Float16 * vr = &vt[j*16 + lr][st*16];
                const fr_h8 own   = *(const fr_h8 *) (vr + hl*8);
                const fr_h8 other = *(const fr_h8 *) (vr + (1 - hl)*8);
                const fr_h16 vop  = __builtin_shufflevector(own, other, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    acc[g][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vop, p[g][st], acc[g][j]);
                }
            }
        }
    }

#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int row = row0 + g*16;
        if (row >= nrows) {
            continue;
        }
        const float   inv   = rsum[g] == 0.0f ? 0.0f : 1.0f/rsum[g];
        const int64_t q     = (int64_t) b*a.nq + row/a.gqa;
        const int     rhead = kvh*a.gqa + row % a.gqa;
        // written so that the compiler joins the stores of neighbouring dims
        if (a.dst16) {
            _Float16 * o = (_Float16 *) a.dst16 + q*a.stride16 + rhead*D;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                _Float16 x[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    float v = acc[g][j][e]*inv;
                    asm volatile("" : "+v"(v)); // round to f32 first, as when the output is converted later
                    x[j] = (_Float16) v;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int d = NC*(2*e + hl) + j;
                    if (DP == D || d < D) {
                        o[d] = x[j];
                    }
                }
            }
        } else {
            float * o = a.dst + (q*a.nqh + rhead)*D;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int d = NC*(2*e + hl) + j;
                    if (DP == D || d < D) {
                        o[d] = acc[g][j][e]*inv;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // FR_DEVICE
}

// keys per tile
static int fr_bk(const int64_t D) {
    return D >= 256 ? 16 : 64;
}

bool ggml_cuda_flash_attn_ext_rows_supported(const int cc, const ggml_tensor * dst) {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_FATTN_ROWS"); return !e || atoi(e) != 0; }();
    // the shape and type checks are those of ggml_cuda_flash_attn_ext_prefill_supported
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    return enabled && GGML_CUDA_CC_IS_RDNA3_5(cc) && K->nb[1] < (1u << 24) && V->nb[1] < (1u << 24) &&
        (Q->ne[0] == 64 || Q->ne[0] == 72 || Q->ne[0] == 80 || Q->ne[0] == 128 || Q->ne[0] == 256 || Q->ne[0] == 512);
}

size_t ggml_cuda_flash_attn_ext_rows_cls_size(const ggml_tensor * dst) {
    const int bk = fr_bk(dst->src[0]->ne[0]);
    return (size_t) ((dst->src[0]->ne[1] + FR_GQ - 1)/FR_GQ)*((dst->src[1]->ne[1] + bk - 1)/bk)*dst->src[3]->ne[3];
}

void ggml_cuda_flash_attn_ext_rows_key(const ggml_tensor * dst, int64_t key[7]) {
    const ggml_tensor * m = dst->src[3];
    key[0] = dst->src[0]->ne[1];
    key[1] = dst->src[1]->ne[1];
    key[2] = -FR_GQ;
    key[3] = fr_bk(dst->src[0]->ne[0]);
    key[4] = m->ne[3];
    key[5] = m->nb[1];
    key[6] = m->nb[3];
}

void ggml_cuda_flash_attn_ext_rows(ggml_tensor * dst, uint8_t * cls, const bool classify, cudaStream_t stream, half * dst16, const int64_t stride16) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    const int64_t D  = Q->ne[0];
    const int     bk = fr_bk(D);

    fr_args a;
    a.Q = (const char *) Q->data; a.K = (const char *) K->data; a.V = (const char *) V->data; a.dst = (float *) dst->data;
    a.dst16 = dst16; a.stride16 = stride16;
    a.nq = Q->ne[1]; a.nkv = K->ne[1]; a.nqh = Q->ne[2]; a.nkvh = K->ne[2]; a.gqa = a.nqh/a.nkvh;
    a.head_group = 1;
    for (int g = 8; g > 1; --g) {
        if (a.nkvh % g == 0) {
            a.head_group = g;
            break;
        }
    }
    memcpy(&a.scale, (const float *) dst->op_params + 0, sizeof(float));
    a.nbq1 = Q->nb[1]; a.nbq2 = Q->nb[2]; a.nbq3 = Q->nb[3];
    a.nbk1 = K->nb[1]; a.nbk2 = K->nb[2]; a.nbk3 = K->nb[3];
    a.nbv1 = V->nb[1]; a.nbv2 = V->nb[2]; a.nbv3 = V->nb[3];
    a.mask = M ? (const char *) M->data : nullptr; a.nbm1 = M ? M->nb[1] : 0; a.nbm3 = M ? M->nb[3] : 0; a.nbm = M ? M->ne[3] : 1;
    a.cls  = M ? cls : nullptr;

    if (M && classify) {
        const int64_t n = (int64_t) ((a.nq + FR_GQ - 1)/FR_GQ)*((a.nkv + bk - 1)/bk);
        const dim3 grid((n + 7)/8, M->ne[3], 1);
        if (bk == 16) {
            flash_attn_ext_rows_classify<16><<<grid, 256, 0, stream>>>(a.mask, cls, a.nq, a.nkv, a.nbm1, a.nbm3);
        } else {
            flash_attn_ext_rows_classify<64><<<grid, 256, 0, stream>>>(a.mask, cls, a.nq, a.nkv, a.nbm1, a.nbm3);
        }
    }

    // D 128: 3 blocks fit on a WGP. Each runs slower than with 2, which pays off unless the last round of blocks leaves too much of the GPU idle. Only
    // tiles of similar length come in rounds. A block that asks for more LDS than it uses keeps the third one out.
    size_t smem = 0;
    if (D == 128 && a.nkv >= 2*a.nq) {
        const int ntiles = (a.nq*a.gqa + 127)/128*a.nkvh;
        const int nwgp   = std::max(1, ggml_cuda_info().devices[ggml_cuda_get_device()].nsm);
        const int n2     = (ntiles + 2*nwgp - 1)/(2*nwgp);
        const int n3     = (ntiles + 3*nwgp - 1)/(3*nwgp);
        smem = 1.35f*n3 > n2 ? 8*1024 : 0;
    }

#define FR_LAUNCH(D_, NS_, NR_, BK_) \
    flash_attn_ext_rows<D_, NS_, NR_, BK_><<<dim3((a.nq*a.gqa + (NR_)*16 - 1)/((NR_)*16)*a.nkvh, Q->ne[3], 1), (NS_)*(NR_)*32, smem, stream>>>(a)
    // image encoders: blocks with two groups of rows per wave are 10 to 15% faster, unless their last round leaves too much of the GPU idle
    if (!M && (D == 72 || D == 80)) {
        const int nwgp = std::max(1, ggml_cuda_info().devices[ggml_cuda_get_device()].nsm);
        // rounds of blocks times the time of one, relative to a block of 128 rows
        auto time = [&](const int rows, const int blocks_per_wgp, const float t) {
            const int nblocks = (a.nq*a.gqa + rows - 1)/rows*a.nkvh;
            return (nblocks + blocks_per_wgp*nwgp - 1)/(blocks_per_wgp*nwgp)*t;
        };
        const float t128 = time(128, 3, 1.00f);
        const float t256 = time(256, 2, 1.16f);
        const float t512 = time(512, 1, 1.13f);
        if (std::min(t256, t512) < t128) {
#define FR_LAUNCH_NOMASK(D_, NW_) \
    flash_attn_ext_rows_nomask<D_, NW_><<<dim3((a.nq*a.gqa + (NW_)*32 - 1)/((NW_)*32)*a.nkvh, Q->ne[3], 1), (NW_)*32, 0, stream>>>(a)
            if (D == 72) {
                if (t512 <= t256) { FR_LAUNCH_NOMASK(72, 16); } else { FR_LAUNCH_NOMASK(72, 8); }
            } else {
                if (t512 <= t256) { FR_LAUNCH_NOMASK(80, 16); } else { FR_LAUNCH_NOMASK(80, 8); }
            }
#undef FR_LAUNCH_NOMASK
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    switch (D) {
        case  64: FR_LAUNCH( 64, 1, 8, 64); break;
        case  72: FR_LAUNCH( 72, 1, 8, 64); break;
        case  80: FR_LAUNCH( 80, 1, 8, 64); break;
        case 128: FR_LAUNCH(128, 1, 8, 64); break;
        case 256: FR_LAUNCH(256, 2, 4, 16); break;
        case 512: FR_LAUNCH(512, 4, 4, 16); break;
        default: GGML_ABORT("fatal error");
    }
#undef FR_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}
