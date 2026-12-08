#include "fattn-rows.cuh"

#if defined(RDNA3)
typedef _Float16 fattn_rows_half16 __attribute__((ext_vector_type(16)));
typedef float    fattn_rows_float8 __attribute__((ext_vector_type(8)));
typedef uint32_t fattn_rows_u32x4  __attribute__((ext_vector_type(4)));

// the value of lane l ^ 16
static __device__ __forceinline__ float fattn_rows_swap_halves(const float x) {
    const int i = __float_as_int(x);
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false));
}
#endif // defined(RDNA3)

// One token's attention to its own list of K/V rows for one K/V head and the G <= 16 query heads that share it. A block
// is NW waves, each taking D/NW of the dimensions: per step of 16 rows each wave multiplies its part of S^T = K Q^T,
// the parts are summed through LDS in a fixed order, all waves run the same online softmax (lane l holds head l % 16,
// keys 2v + l / 16 of the step) and each accumulates its part of O^T = V^T P^T. The rows of a step are loaded into registers
// during the previous step and staged in LDS: K with the 32-byte chunks of row r rotated by r, so that the fragment
// reads of 16 rows hit distinct banks, V as is, read down the columns.
template <int D, int NW>
static __global__ __launch_bounds__(NW*32)
void fattn_rows_f16(const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
                    const char * __restrict__ mask, const char * __restrict__ rows, char * __restrict__ dst,
                    const int n_rows, const int G, const float scale_log2,
                    const int64_t nbq2, const int64_t nbq3, const int64_t nbk1, const int64_t nbk2,
                    const int64_t nbv1, const int64_t nbv2, const int64_t nbm3, const int64_t nbr1,
                    const int64_t nbd1, const int64_t nbd3) {
#if defined(RDNA3)
    static_assert(D == 256, "the K rotation takes 16 chunks of 16 dimensions");
    constexpr int NT    = NW*32;
    constexpr int DW    = D/NW;        // dimensions of a wave
    constexpr int NCW   = DW/16;       // 16-dimension chunks of a wave
    constexpr int CROW  = D/8;         // 16-byte chunks of a row
    constexpr int NLOAD = 16*CROW/NT;  // 16-byte chunks of K (and of V, Q) per thread and step

    const int t   = blockIdx.x;
    const int g   = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    const int col = lane & 15, hi = lane >> 4;

    __shared__ _Float16 Ks[16][D];
    __shared__ _Float16 Vs[16][D];
    __shared__ float    Sx[NW][32][8];

    const int  * rows_t = (const int  *) (rows + t*nbr1);
    const half * mask_t = (const half *) (mask + t*nbm3);
    K += g*nbk2;
    V += g*nbv2;

    // Q^T fragments of the wave's dimensions: lane l the head l % 16, zero past G
    fattn_rows_half16 qf[NCW];
    {
        const float4 * q = (const float4 *) (Q + t*nbq3 + (int64_t) (g*G + min(col, G - 1))*nbq2) + wv*DW/4;
#pragma unroll
        for (int c = 0; c < NCW; ++c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 x = col < G ? q[4*c + i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                qf[c][4*i + 0] = (_Float16) x.x;
                qf[c][4*i + 1] = (_Float16) x.y;
                qf[c][4*i + 2] = (_Float16) x.z;
                qf[c][4*i + 3] = (_Float16) x.w;
            }
        }
    }

    const int nsteps = n_rows/16;

    // the K/V chunks of this thread: row q/CROW of the step, bytes 16*(q % CROW) of it, for q = tid + NT*i; the row
    // numbers are read a step ahead of the rows, which then wait for one load only
    fattn_rows_u32x4 rk[NLOAD], rv[NLOAD];
    int  rid[NLOAD];
    half rm[8];
#pragma unroll
    for (int i = 0; i < NLOAD; ++i) {
        const int q   = tid + NT*i;
        const int row = max(rows_t[q/CROW], 0); // the masked padding reads row 0
        rk[i]  = *(const fattn_rows_u32x4 *) (K + row*nbk1 + (q % CROW)*16);
        rv[i]  = *(const fattn_rows_u32x4 *) (V + row*nbv1 + (q % CROW)*16);
        rid[i] = max(rows_t[16*min(1, nsteps - 1) + q/CROW], 0);
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        rm[v] = mask_t[2*v + hi];
    }

    fattn_rows_float8 o[NCW];
#pragma unroll
    for (int c = 0; c < NCW; ++c) {
        o[c] = fattn_rows_float8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    float m = -INFINITY, l = 0.0f;

    for (int step = 0; step < nsteps; ++step) {
        float mk[8];
        bool  live = false;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            mk[v] = __half2float(rm[v])*1.4426950408889634f;
            live  = live || mk[v] != -INFINITY;
        }
        // the same in all waves: they hold the same mask values
        live = __any(live);

        __syncthreads(); // the previous step is done with Ks, Vs and Sx
#pragma unroll
        for (int i = 0; i < NLOAD; ++i) {
            const int q   = tid + NT*i;
            const int key = q/CROW, c = q % CROW;
            *(fattn_rows_u32x4 *) &Ks[key][(((c/2) ^ key)*2 + c % 2)*8] = rk[i];
            *(fattn_rows_u32x4 *) &Vs[key][c*8] = rv[i];
        }
        __syncthreads();

        // the next step and the row numbers of the one after, the last one again at the end
        const int j1 = 16*min(step + 1, nsteps - 1);
        const int j2 = 16*min(step + 2, nsteps - 1);
#pragma unroll
        for (int i = 0; i < NLOAD; ++i) {
            const int q = tid + NT*i;
            rk[i]  = *(const fattn_rows_u32x4 *) (K + rid[i]*nbk1 + (q % CROW)*16);
            rv[i]  = *(const fattn_rows_u32x4 *) (V + rid[i]*nbv1 + (q % CROW)*16);
            rid[i] = max(rows_t[j2 + q/CROW], 0);
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            rm[v] = mask_t[j1 + 2*v + hi];
        }

        if (!live) {
            continue;
        }

        fattn_rows_float8 s = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int c = 0; c < NCW; ++c) {
            const int p = wv*NCW + c;
            const fattn_rows_half16 a = *(const fattn_rows_half16 *) &Ks[col][((p ^ col)*2)*8];
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, qf[c], s);
        }
        *(fattn_rows_float8 *) &Sx[wv][lane][0] = s;
        __syncthreads();
        s = *(const fattn_rows_float8 *) &Sx[0][lane][0];
#pragma unroll
        for (int w = 1; w < NW; ++w) {
            s += *(const fattn_rows_float8 *) &Sx[w][lane][0];
        }

        float mx = -INFINITY;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            s[v] = s[v]*scale_log2 + mk[v];
            mx   = fmaxf(mx, s[v]);
        }
        mx = fmaxf(mx, fattn_rows_swap_halves(mx));
        const float m_new = fmaxf(m, mx);
        const float alpha = exp2f(m - m_new);
        m = m_new;

        float p[8], ps = 0.0f;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            p[v] = exp2f(s[v] - m);
            ps  += p[v];
        }
        l = l*alpha + ps;
#pragma unroll
        for (int c = 0; c < NCW; ++c) {
            o[c] *= alpha;
        }

        // P^T fragment: lane l holds head l % 16 for all 16 keys, half of them from lane l ^ 16
        fattn_rows_half16 pf;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float q = fattn_rows_swap_halves(p[v]);
            pf[2*v + 0] = (_Float16) (hi ? q : p[v]);
            pf[2*v + 1] = (_Float16) (hi ? p[v] : q);
        }

#pragma unroll
        for (int c = 0; c < NCW; ++c) {
            const int d = wv*DW + 16*c + col;
            fattn_rows_half16 a;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                a[j] = Vs[j][d];
            }
            o[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, pf, o[c]);
        }
    }

    // lanes l and l ^ 16 summed different keys of the same head
    l += fattn_rows_swap_halves(l);
    const float inv = 1.0f/l;
    if (col < G) {
        float * d = (float *) (dst + t*nbd3 + (int64_t) (g*G + col)*nbd1) + wv*DW;
#pragma unroll
        for (int c = 0; c < NCW; ++c) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                d[16*c + 2*v + hi] = o[c][v]*inv;
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, rows, dst, n_rows, G, scale_log2, nbq2, nbq3, nbk1, nbk2, nbv1, nbv2, nbm3, nbr1,
        nbd1, nbd3);
    NO_DEVICE_CODE;
#endif // defined(RDNA3)
}

bool ggml_cuda_fattn_rows_supported(const ggml_tensor * dst, int cc) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    static const bool enabled = [] { // TEMP fattn-rows: LLAMA_FA_ROWS=0 disables
        const char * e = getenv("LLAMA_FA_ROWS");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!enabled || !GGML_CUDA_CC_IS_RDNA3(cc) || rows == nullptr || mask == nullptr || dst->src[4] != nullptr) {
        return false;
    }
    float max_bias = 0.0f, softcap = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    // a block per token and K/V head: worth it for prompt batches only
    return max_bias == 0.0f && softcap == 0.0f && dst->type == GGML_TYPE_F32 &&
        Q->type == GGML_TYPE_F32 && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
        mask->type == GGML_TYPE_F16 && rows->type == GGML_TYPE_I32 &&
        Q->ne[0] == 256 && K->ne[0] == 256 && V->ne[0] == 256 && Q->ne[1] == 1 && K->ne[3] == 1 && V->ne[3] == 1 &&
        Q->ne[3] == rows->ne[1] && rows->ne[1] >= 64 && rows->ne[0] % 16 == 0 &&
        mask->ne[0] == rows->ne[0] && mask->ne[1] == 1 && mask->ne[2] == 1 && mask->ne[3] == rows->ne[1] &&
        K->ne[2] == V->ne[2] && Q->ne[2] % K->ne[2] == 0 && Q->ne[2]/K->ne[2] <= 16 &&
        Q->nb[0] == sizeof(float) && Q->nb[2] % 16 == 0 && Q->nb[3] % 16 == 0 && (uintptr_t) Q->data % 16 == 0 &&
        K->nb[0] == sizeof(half) && K->nb[1] % 16 == 0 && K->nb[2] % 16 == 0 && (uintptr_t) K->data % 16 == 0 &&
        V->nb[0] == sizeof(half) && V->nb[1] % 16 == 0 && V->nb[2] % 16 == 0 && (uintptr_t) V->data % 16 == 0 &&
        mask->nb[0] == sizeof(half) && rows->nb[0] == sizeof(int32_t) &&
        dst->nb[0] == sizeof(float) && dst->ne[0] == 256 && dst->ne[1] == Q->ne[2] && dst->ne[2] == 1;
}

void ggml_cuda_fattn_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int n_tokens = rows->ne[1];
    const int G        = Q->ne[2]/K->ne[2];
    const dim3 grid(n_tokens, K->ne[2]);
    fattn_rows_f16<256, 4><<<grid, 4*32, 0, ctx.stream()>>>(
        (const char *) Q->data, (const char *) K->data, (const char *) V->data, (const char *) mask->data,
        (const char *) rows->data, (char *) dst->data, rows->ne[0], G, scale*1.4426950408889634f,
        Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], V->nb[1], V->nb[2], mask->nb[3], rows->nb[1], dst->nb[1], dst->nb[3]);
    CUDA_CHECK(cudaGetLastError());
}
