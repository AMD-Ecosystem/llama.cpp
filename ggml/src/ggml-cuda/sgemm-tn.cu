#include "sgemm-tn.cuh"

// The hipBLAS kernel for these shapes (Tensile Cijk_Alik_Bljk_SB_MT32x32x8, GSU1, StaggerU 32 with a 256 B stride) sums
// the K products of every output with fma in k order, starting for output row i at k = ((i / 32) % 32) * 64 and
// wrapping around. This kernel keeps that order per output and gets the speed from larger tiles: 32 rows (one start
// offset) x 256 columns per block, 4 x 8 outputs per thread, K in chunks of 32, the next chunk loaded during the FMAs.

static constexpr int SGEMM_TN_TM = 32;
static constexpr int SGEMM_TN_TN = 256;
static constexpr int SGEMM_TN_KC = 32;

static __global__ void __launch_bounds__(256) sgemm_tn_kernel(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C, const int M, const int N, const int K) {
    __shared__ float As[SGEMM_TN_KC][SGEMM_TN_TM + 4];
    __shared__ float Bs[SGEMM_TN_KC][SGEMM_TN_TN + 4];

    const int nti = M / SGEMM_TN_TM;
    const int ti  = blockIdx.x % nti;   // row tiles innermost: the blocks of a column tile run together and share B
    const int tj  = blockIdx.x / nti;
    const int i0  = ti*SGEMM_TN_TM;
    const int j0  = tj*SGEMM_TN_TN;
    const int tid = threadIdx.x;
    const int r0  = (tid % 8)*4;        // rows r0 .. r0 + 3 of the tile
    const int t0  = (tid / 8)*8;        // columns t0 .. t0 + 7
    const int nkc = K / SGEMM_TN_KC;
    const int c0  = (2*(ti % 32)) % nkc; // first chunk: k = (ti % 32) * 64

    const int a_row = tid / 8;
    const int a_kq  = (tid % 8)*4;
    float4 ra;
    float4 rb[8];
    auto load = [&](const int c) {
        const int k0 = c*SGEMM_TN_KC;
        ra = *(const float4 *) (A + int64_t(i0 + a_row)*K + k0 + a_kq);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int id = tid + n*256;
            const int j  = id / 8;
            const int kq = (id % 8)*4;
            rb[n] = j0 + j < N ? *(const float4 *) (B + int64_t(j0 + j)*K + k0 + kq) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };

    float acc[4][8] = {{0.0f}};
    load(c0);
    for (int cc = 0; cc < nkc; ++cc) {
        As[a_kq + 0][a_row] = ra.x;
        As[a_kq + 1][a_row] = ra.y;
        As[a_kq + 2][a_row] = ra.z;
        As[a_kq + 3][a_row] = ra.w;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int id = tid + n*256;
            const int j  = id / 8;
            const int kq = (id % 8)*4;
            Bs[kq + 0][j] = rb[n].x;
            Bs[kq + 1][j] = rb[n].y;
            Bs[kq + 2][j] = rb[n].z;
            Bs[kq + 3][j] = rb[n].w;
        }
        __syncthreads();

        if (cc + 1 < nkc) {
            int c = c0 + cc + 1;
            if (c >= nkc) {
                c -= nkc;
            }
            load(c);
        }

#pragma unroll 8
        for (int kk = 0; kk < SGEMM_TN_KC; ++kk) {
            const float4 a  = *(const float4 *) &As[kk][r0];
            const float4 b0 = *(const float4 *) &Bs[kk][t0];
            const float4 b1 = *(const float4 *) &Bs[kk][t0 + 4];
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    acc[r][t] = __builtin_fmaf(av[r], bv[t], acc[r][t]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int j = j0 + t0 + t;
        if (j < N) {
            *(float4 *) (C + int64_t(j)*M + i0 + r0) = make_float4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]);
        }
    }
}

bool ggml_cuda_should_use_sgemm_tn(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
#if defined(GGML_USE_HIP)
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_nrows(src0) != src0->ne[1] || ggml_nrows(src1) != src1->ne[1]) {
        return false;
    }
    if (((uintptr_t) src0->data | (uintptr_t) src1->data | (uintptr_t) dst->data) % 16 != 0) {
        return false;
    }
    // the verified shapes: below 256 columns hipBLAS is as fast
    return src0->ne[0] == 3584 && src0->ne[1] == 512 && src1->ne[1] >= 256 && src1->ne[1] <= 2048;
#else
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_mul_mat_sgemm_tn(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int M = src0->ne[1];
    const int K = src0->ne[0];
    const int N = src1->ne[1];
    GGML_ASSERT(M % SGEMM_TN_TM == 0 && K % SGEMM_TN_KC == 0 && src1->ne[0] == K);

    const int nblocks = (M / SGEMM_TN_TM) * ((N + SGEMM_TN_TN - 1) / SGEMM_TN_TN);
    sgemm_tn_kernel<<<nblocks, 256, 0, ctx.stream()>>>(
        (const float *) src0->data, (const float *) src1->data, (float *) dst->data, M, N, K);
}
