// QSA prompt attention on RDNA3: each token attends to the cells of its top pools and its tail only.
//
// The mask path writes a [n_kv, n_tokens] mask and the flash attention skips the KV tiles that a query tile does not
// see, but a tile of a few queries sees the union of their picks, most of a long cache. Here the TOP_K_MASK writes the
// kept cells of each token as a list (in pool order, -1 padded) into its own buffer, and four waves per (token, KV head)
// gather the K/V rows of the list: the GQA heads of the KV head are the 16 columns of the WMMA tiles, the waves split
// the head dimension, sum their parts of the scores through LDS and accumulate their parts of the output.

#include "qsa-attn.cuh"

#include <cmath>
#include <cstdlib>

#if defined(GGML_USE_HIP)

// prompt batches only: the decode and draft verification batches keep the mask path
static constexpr int QSA_ATTN_MIN_TOKENS = 64;

// cells per list: the picks times the pool size plus the tail, padded to the 16 keys of a step
static int64_t qsa_list_len(const ggml_tensor * mask) {
    const ggml_tensor * top_k  = mask->src[1];
    const ggml_tensor * blocks = mask->src[3];
    const ggml_tensor * extra  = mask->src[4];
    return GGML_PAD(top_k->ne[0] * blocks->ne[0] + extra->ne[0], 16);
}

// the views from fa->src[3] down to t, and no other reader of t or of them
static bool qsa_only_reader(const ggml_cgraph * cgraph, const ggml_tensor * t, const ggml_tensor * fa) {
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    const ggml_tensor * chain[8];
    int nc = 0;
    for (const ggml_tensor * c = fa->src[3]; c != t; c = c->src[0]) {
        if (nc == 8 || (c->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
        chain[nc++] = c;
    }
    auto in_chain = [&](const ggml_tensor * x) {
        for (int k = 0; k < nc; ++k) {
            if (x == chain[k]) {
                return true;
            }
        }
        return false;
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->view_src == t && !in_chain(n)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * x = n->src[s];
            if (x != nullptr && (x == t || in_chain(x)) && n != fa && !in_chain(n)) {
                return false;
            }
        }
    }
    return true;
}

void ggml_cuda_qsa_attn_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    static const bool off = getenv("GGML_CUDA_NO_QSA_ATTN") != nullptr;
    ctx.qsa_fa.clear();
    ctx.qsa_masks.clear();
    if (off || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * fa = cgraph->nodes[i];
        if (fa->op != GGML_OP_FLASH_ATTN_EXT || fa->src[3] == nullptr || fa->src[4] != nullptr || fa->src[5] != nullptr) {
            continue;
        }
        const ggml_tensor * t = fa->src[3];
        while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        if (t == nullptr || t->op != GGML_OP_TOP_K_MASK) {
            continue;
        }
        const ggml_tensor * Q = fa->src[0];
        const ggml_tensor * K = fa->src[1];
        const ggml_tensor * V = fa->src[2];
        float params[3];
        memcpy(params, fa->op_params, sizeof(params));
        if (params[1] != 0.0f || params[2] != 0.0f || fa->type != GGML_TYPE_F32 || !ggml_is_contiguous(fa)) {
            continue;
        }
        if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 ||
                Q->ne[0] != 256 || K->ne[0] != 256 || V->ne[0] != 256 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 ||
                K->ne[2] != V->ne[2] || K->ne[1] != V->ne[1] || Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] > 16) {
            continue;
        }
        if (Q->ne[1] < QSA_ATTN_MIN_TOKENS || Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) ||
                Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 || K->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 ||
                V->nb[1] % 16 != 0 || V->nb[2] % 16 != 0) {
            continue;
        }
        const ggml_tensor * keep   = t->src[0];
        const ggml_tensor * top_k  = t->src[1];
        const ggml_tensor * score  = t->src[2];
        const ggml_tensor * blocks = t->src[3];
        const ggml_tensor * extra  = t->src[4];
        if (t->type != GGML_TYPE_F16 || t->ne[0] != K->ne[1] || t->ne[1] != Q->ne[1] || t->ne[2] != 1 || t->ne[3] != 1 ||
                t->nb[0] != sizeof(half) || t->nb[1] % sizeof(int32_t) != 0) {
            continue;
        }
        if (score == nullptr || blocks == nullptr || extra == nullptr || top_k->type != GGML_TYPE_I32 ||
                score->type != GGML_TYPE_F32 || blocks->type != GGML_TYPE_I32 || extra->type != GGML_TYPE_I32 ||
                top_k->ne[1] != Q->ne[1] || score->ne[1] != Q->ne[1] || extra->ne[1] != Q->ne[1] ||
                top_k->ne[2] != 1 || score->ne[2] != 1 || extra->ne[2] != 1 || blocks->ne[2] != 1) {
            continue;
        }
        // the kept cells take the value of keep: zero adds nothing to the scores
        if (keep->op != GGML_OP_FILL || ggml_get_op_params_f32(keep, 0) != 0.0f) {
            continue;
        }
        if (qsa_list_len(t) * (int64_t) sizeof(int32_t) > (int64_t) t->nb[1] || !qsa_only_reader(cgraph, t, fa)) {
            continue;
        }
        ctx.qsa_fa[fa] = t;
        ctx.qsa_masks.insert(t);
    }
}

// one block per token: the live picks into a bitmap of the pools, then their cells in pool order, then the tail
static __global__ void qsa_select_kernel(
        const int32_t * __restrict__ top_k, const float * __restrict__ score, const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra, int32_t * __restrict__ lists,
        const int n_top, const int n_pool, const int kpool, const int n_extra, const int n_kv, const int len,
        const int64_t sk0, const int64_t sk1, const int64_t ss0, const int64_t ss1, const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t sl) {
    extern __shared__ uint32_t qsa_bits[];
    const int t = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int nw = (n_pool + 31) / 32;
    uint32_t * cnt = qsa_bits + nw;

    for (int w = tid; w < nw; w += nt) {
        qsa_bits[w] = 0;
    }
    __syncthreads();
    for (int i = tid; i < n_top; i += nt) {
        const int p = top_k[i*sk0 + (int64_t) t*sk1];
        if (p >= 0 && p < n_pool && score[p*ss0 + (int64_t) t*ss1] > -INFINITY) {
            atomicOr(&qsa_bits[p >> 5], 1u << (p & 31));
        }
    }
    __syncthreads();

    const int per = (nw + nt - 1) / nt;
    const int w0 = min(nw, tid * per), w1 = min(nw, w0 + per);
    int c = 0;
    for (int w = w0; w < w1; ++w) {
        c += __popc(qsa_bits[w]);
    }
    cnt[tid] = c;
    __syncthreads();
    if (tid == 0) {
        uint32_t s = 0;
        for (int i = 0; i < nt; ++i) {
            const uint32_t x = cnt[i];
            cnt[i] = s;
            s += x;
        }
        cnt[nt] = s;
    }
    __syncthreads();

    int32_t * row = lists + (int64_t) t * sl;
    int pos = cnt[tid];
    for (int w = w0; w < w1; ++w) {
        uint32_t b = qsa_bits[w];
        while (b != 0) {
            const int p = 32*w + __ffs(b) - 1;
            b &= b - 1;
            for (int k = 0; k < kpool; ++k) {
                const int cell = blocks[k*sb0 + (int64_t) p*sb1];
                row[pos*kpool + k] = cell >= 0 && cell < n_kv ? cell : -1;
            }
            ++pos;
        }
    }
    const int nl = cnt[nt] * kpool;
    for (int j = nl + tid; j < len; j += nt) {
        int v = -1;
        if (j - nl < n_extra) {
            const int cell = extra[(j - nl)*se0 + (int64_t) t*se1];
            v = cell >= 0 && cell < n_kv ? cell : -1;
        }
        row[j] = v;
    }
}

void ggml_cuda_qsa_select(ggml_backend_cuda_context & ctx, ggml_tensor * mask) {
    const ggml_tensor * top_k  = mask->src[1];
    const ggml_tensor * score  = mask->src[2];
    const ggml_tensor * blocks = mask->src[3];
    const ggml_tensor * extra  = mask->src[4];
    const int n_tokens = mask->ne[1];
    const int n_pool   = blocks->ne[1];
    const int nt = 256;
    const size_t nbytes_shared = ((size_t) (n_pool + 31) / 32 + nt + 1) * sizeof(uint32_t);
    GGML_ASSERT(nbytes_shared <= ggml_cuda_info().devices[ctx.device].smpb);
    const size_t si = sizeof(int32_t), sf = sizeof(float);
    qsa_select_kernel<<<n_tokens, nt, nbytes_shared, ctx.stream()>>>(
        (const int32_t *) top_k->data, (const float *) score->data, (const int32_t *) blocks->data,
        (const int32_t *) extra->data, (int32_t *) mask->data,
        top_k->ne[0], n_pool, blocks->ne[0], extra->ne[0], mask->ne[0], qsa_list_len(mask),
        top_k->nb[0]/si, top_k->nb[1]/si, score->nb[0]/sf, score->nb[1]/sf, blocks->nb[0]/si, blocks->nb[1]/si,
        extra->nb[0]/si, extra->nb[1]/si, mask->nb[1]/si);
    CUDA_CHECK(cudaGetLastError());
}

typedef _Float16 qsa_half16 __attribute__((ext_vector_type(16)));
typedef float    qsa_float8 __attribute__((ext_vector_type(8)));

// A block of 4 waves per (token, KV head) pair, wave q takes dimensions 64 q .. 64 q + 63 of D = 256.
// WMMA (wave32): A lane holds row lane % 16, B lane holds column lane % 16, each with 16 values of the K dimension; D lane
// holds column lane % 16 and rows 2*i + lane / 16. The kernel works on transposes so that the head is the column:
// S^T = K Q^T (keys x heads), O^T = V^T P^T (dimensions x heads), the GQA heads of the KV head are the 16 columns.
// A D tile turns into an A/B operand of its transpose with the other half of the wave: lane l holds the even (l < 16)
// or odd (l >= 16) rows of column l % 16, permlanex16 brings the other half. V^T comes from V rows (keys as the A rows)
// times the identity, which is exact.

// the other half of the wave, same column
static __device__ __forceinline__ float qsa_xhalf(const float v) {
    return __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xFEDCBA98u, false, false));
}

// the 16 rows of column lane % 16 of a D tile, in row order, as an F16 operand: r[i] holds row 2*i + lane / 16 in its
// low 16 bits; sel = 0x05040100 in lanes 0..15 and 0x01000504 in lanes 16..31 puts the other half's row next to it
static __device__ __forceinline__ qsa_half16 qsa_d_to_op(const uint32_t * r, const uint32_t sel) {
    uint32_t w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = __builtin_amdgcn_perm(__builtin_amdgcn_permlanex16(r[i], r[i], 0x76543210u, 0xFEDCBA98u, false, false), r[i], sel);
    }
    qsa_half16 o;
    __builtin_memcpy(&o, w, sizeof(o));
    return o;
}

// a barrier that orders the LDS accesses only: __syncthreads also waits for the global loads in flight
static __device__ __forceinline__ void qsa_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

static __global__ void __launch_bounds__(128) qsa_attn_kernel(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const int32_t * __restrict__ lists, float * __restrict__ dst,
        const int n_head, const int gqa, const int len, const float scale_log2,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbk1, const int64_t nbk2, const int64_t nbv1, const int64_t nbv2,
        const int64_t sl, const int n_head_kv) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    constexpr int D = 256, NW = 4, DW = D / NW, KS = DW / 16, NJ = DW / 16, QS = DW + 8;
    __shared__ __align__(16) float sx[2][NW][32][8];  // [buffer][wave][lane][i]: the parts of S^T
    __shared__ __align__(16) _Float16 sq[NW][16][QS]; // [wave][GQA head][dimension]: Q, rows padded against bank conflicts

    const int lane = threadIdx.x, q = __builtin_amdgcn_readfirstlane(threadIdx.y);
    const int r16 = lane % 16, hi = lane / 16;
    const int t = blockIdx.x / n_head_kv, g = blockIdx.x % n_head_kv;

    // Q as F16 in LDS, each wave its dimensions; Q^T is the B operand of the k-steps (column = GQA head r16)
#pragma unroll
    for (int e = lane; e < 16*DW/4; e += 32) {
        const int n = e / (DW/4), d = 4*(e % (DW/4));
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (n < gqa) {
            v = *(const float4 *) (Q + t*nbq1 + (int64_t) (g*gqa + n)*nbq2 + (q*DW + d)*sizeof(float));
        }
        sq[q][n][d + 0] = (_Float16) v.x;
        sq[q][n][d + 1] = (_Float16) v.y;
        sq[q][n][d + 2] = (_Float16) v.z;
        sq[q][n][d + 3] = (_Float16) v.w;
    }
    qsa_half16 eye;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        eye[e] = (_Float16) (e == r16 ? 1.0f : 0.0f);
    }
    const qsa_half16 zero16 = {};
    const uint32_t sel = hi == 0 ? 0x05040100u : 0x01000504u;
    __syncthreads();

    const int32_t * lrow = lists + (int64_t) t * sl;
    const _Float16 * qrow = &sq[q][r16][0];
    qsa_float8 o[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        o[j] = qsa_float8{};
    }
    float m = -INFINITY, lacc = 0.0f;

    // software pipeline: the K rows of the next step are loaded after the QK of a step, its V rows after the PV
    const int64_t koff = (int64_t) g*nbk2 + q*DW*sizeof(half), voff = (int64_t) g*nbv2 + q*DW*sizeof(half);
    uint4 kx[KS][2], vx[NJ][2];
    auto load_k = [&](const int i) {
        const uint4 * p = (const uint4 *) (K + (int64_t) max(i, 0)*nbk1 + koff);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            kx[ks][0] = p[2*ks + 0];
            kx[ks][1] = p[2*ks + 1];
        }
    };
    auto load_v = [&](const int i) {
        const uint4 * p = (const uint4 *) (V + (int64_t) max(i, 0)*nbv1 + voff);
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            vx[j][0] = p[2*j + 0];
            vx[j][1] = p[2*j + 1];
        }
    };
    int idx = lrow[r16];
    int idx_next = len > 16 ? lrow[16 + r16] : -1;
    load_k(idx);
    load_v(idx);
    for (int c = 0; c < len; c += 16) {
        const int buf = (c / 16) & 1;
        const uint32_t vmask = (uint32_t) __ballot(idx >= 0) & 0xFFFFu;
        const bool more = c + 16 < len;

        // this wave's part of S^T: A = the K rows of the 16 keys (key r16 in this lane)
        qsa_float8 s = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            qsa_half16 ka, qb;
            __builtin_memcpy(&ka, kx[ks], sizeof(ka));
            __builtin_memcpy(&qb, qrow + 16*ks, sizeof(qb));
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, qb, s);
        }
        if (more) {
            load_k(idx_next);
        }
        *(qsa_float8 *) sx[buf][q][lane] = s;
        qsa_lds_barrier();

        // online softmax of head r16 over the keys 2*i + hi of this lane and the others of the other half; all
        // waves add the parts in the same order
        qsa_float8 sp[NW];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            sp[w] = *(const qsa_float8 *) sx[buf][w][lane];
        }
        float v[8];
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sum = (sp[0][i] + sp[1][i]) + (sp[2][i] + sp[3][i]);
            v[i] = (vmask >> (2*i + hi)) & 1 ? sum * scale_log2 : -INFINITY;
            mx = fmaxf(mx, v[i]);
        }
        mx = fmaxf(mx, qsa_xhalf(mx));
        const float mn = fmaxf(m, mx);
        const float mb = mn == -INFINITY ? 0.0f : mn; // no live key yet: a = p = 0
        const float a  = __builtin_amdgcn_exp2f(m - mb);
        uint32_t ph[8];
        float ps = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = __builtin_amdgcn_exp2f(v[i] - mb);
            ps += p;
            ph[i] = __builtin_bit_cast(uint16_t, (_Float16) p);
        }
        lacc = lacc * a + ps;
        m = mn;
        if (__ballot(a != 1.0f)) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                o[j] *= a;
            }
        }

        // P^T as the B operand: column = head r16, the 16 keys
        const qsa_half16 pb = qsa_d_to_op(ph, sel);

        // per 16 dimensions: V rows of the keys times the identity (F16 result in the low halves) -> V^T as the
        // A operand, then O^T += V^T P^T
        qsa_half16 va[NJ];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            qsa_half16 x;
            __builtin_memcpy(&x, vx[j], sizeof(x));
            const qsa_half16 vd = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(x, eye, zero16, false);
            uint32_t vr[8];
            __builtin_memcpy(vr, &vd, sizeof(vr));
            va[j] = qsa_d_to_op(vr, sel);
        }
        if (more) {
            idx = idx_next;
            load_v(idx);
            idx_next = c + 32 < len ? lrow[c + 32 + r16] : -1;
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            o[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va[j], pb, o[j]);
        }
    }

    const float l = lacc + qsa_xhalf(lacc);
    if (r16 >= gqa) {
        return;
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float * orow = dst + ((int64_t) t * n_head + g*gqa + r16) * D + q*DW;
    // O^T: lane holds head r16 and dimensions 16*j + 2*i + hi; lanes 0..15 store the pairs i < 4, lanes 16..31 i >= 4
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x  = o[j][i] * inv;
            const float xo = qsa_xhalf(x);
            if ((hi == 0) == (i < 4)) {
                *(float2 *) (orow + 16*j + 2*i) = hi == 0 ? make_float2(x, xo) : make_float2(xo, x);
            }
        }
    }
#else
    GGML_UNUSED(Q); GGML_UNUSED(K); GGML_UNUSED(V); GGML_UNUSED(lists); GGML_UNUSED(dst); GGML_UNUSED(n_head);
    GGML_UNUSED(gqa); GGML_UNUSED(len); GGML_UNUSED(scale_log2);
    GGML_UNUSED(nbq1); GGML_UNUSED(nbq2); GGML_UNUSED(nbk1); GGML_UNUSED(nbk2); GGML_UNUSED(nbv1); GGML_UNUSED(nbv2);
    GGML_UNUSED(sl); GGML_UNUSED(n_head_kv);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_256B_AVAILABLE)
}

void ggml_cuda_qsa_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * mask) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));
    const int n_tokens  = Q->ne[1];
    const int n_head    = Q->ne[2];
    const int n_head_kv = K->ne[2];
    const dim3 grid(n_tokens * n_head_kv, 1, 1);
    const dim3 block(32, 4, 1);
    qsa_attn_kernel<<<grid, block, 0, ctx.stream()>>>(
        (const char *) Q->data, (const char *) K->data, (const char *) V->data, (const int32_t *) mask->data, (float *) dst->data,
        n_head, n_head / n_head_kv, qsa_list_len(mask), scale * 1.4426950408889634f,
        Q->nb[1], Q->nb[2], K->nb[1], K->nb[2], V->nb[1], V->nb[2], mask->nb[1] / sizeof(int32_t), n_head_kv);
    CUDA_CHECK(cudaGetLastError());
}

#else

void ggml_cuda_qsa_attn_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph *) {
    ctx.qsa_fa.clear();
    ctx.qsa_masks.clear();
}

void ggml_cuda_qsa_select(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("fatal error");
}

void ggml_cuda_qsa_attn(ggml_backend_cuda_context &, ggml_tensor *, const ggml_tensor *) {
    GGML_ABORT("fatal error");
}

#endif // defined(GGML_USE_HIP)
