#pragma once

#include "common-gfx11.cuh"
#include "mm.cuh"

// Prefill matmul for quantized weights (dense Q4_K/Q6_K/Q5_0/Q8_0, MoE Q4_K/Q5_K/Q6_K/Q5_1) on RDNA3.5: fp16 activations, weights dequantized to fp16 in the kernel, fp16 WMMA.
// Enabled by default on RDNA3.5 (set a flag to 0 to disable). Env:
//   GGML_CUDA_MMDQ           default 1 (0 = disable dense MMDQ)
//   GGML_CUDA_MMDQ_MIN_BATCH minimum src1 columns (tokens) to use it, default 64 for Q4_K, 32 for Q6_K
//   GGML_CUDA_MMDQ_NO_Q6K    non-zero = keep Q6_K on the old path (default 0)
//   GGML_CUDA_MMDQ_Q5_0      default 1 (0 = disable dense Q5_0 MMDQ incl. GLU fusion; needs GGML_CUDA_MMDQ)
//   GGML_CUDA_MMDQ_Q8_0      default 1 (0 = disable dense Q8_0 MMDQ; needs GGML_CUDA_MMDQ), GGML_CUDA_MMDQ_Q8_0_MIN_BATCH default 96, only for >= 512 rows
//   GGML_CUDA_MMDQ_Q4_0, GGML_CUDA_MMDQ_Q5_K  default 1 (0 = keep dense Q4_0 / Q5_K on the old path)
//   GGML_CUDA_MMDQ_16BIT      default 1 (0 = F16 and BF16 weights with hipBLASLt instead of dense MMDQ)
//   GGML_CUDA_MMDQ_GLU        default 1 (0 = disable fused gate + up + SWIGLU + down, dense or MoE; MoE needs GGML_CUDA_MMDQ_MOE)
//   GGML_CUDA_MMDQ_GEGLU      default 1 (0 = disable dense GEGLU fusion)
//   GGML_CUDA_MMDQ_FUSE_BIAS  default 1 (0 = disable fusing a following bias add into dense MMDQ)
//   GGML_CUDA_MMDQ_CFG        0-3 = force one tile shape for dense MMDQ (default: picked by shape)
//   GGML_CUDA_MMDQ_IQ4       default 1 (0 = keep IQ4_XS and IQ4_NL weights on the other paths)
//   GGML_CUDA_MMDQ_F32       default 0 (1 = also F32 weights, they are rounded to FP16 and overflow above 65504)
//   GGML_CUDA_MMDQ_SHARE_SRC1 default 1 (0 = disable reusing one f16 src1 conversion across nearby dense MMDQ matmuls)
//   GGML_CUDA_MMDQ_DIRECT_SRC1 default 1 (0 = norms and attention always write F32, also when only dense MMDQ matmuls read it)
//   GGML_CUDA_MMDQ_SWIZZLE    token tiles per group of the dense tile order (default 4)
//   GGML_CUDA_MMDQ_MOE        default 1 (0 = disable MUL_MAT_ID streaming kernel for Q4_K/Q5_K/Q6_K/Q5_1, independent of GGML_CUDA_MMDQ)
//   GGML_CUDA_MMDQ_MOE_MIN_BATCH minimum number of tokens for it, default 16; used only with >= 16 tokens per expert on average,
//                             >= 32 for K-quant rows shorter than 2048, GGML_CUDA_MMDQ_MOE_ALL non-zero = for every shape (tests)
// Other paths for RDNA3.5 that can be switched off:
//   GGML_CUDA_FATTN_ROWS      default 1 (0 = prefill and encoder attention with the kernels of fattn-vision.cu)
//   GGML_CUDA_GDN_WMMA        default 1 (0 = chunked gated delta net without WMMA)

bool ggml_cuda_should_use_mmdq(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

// bias: [ne01] added to every column, res: same shape as dst, added to the output (dst may be the buffer of res)
// dst_rows: dst is F16 and column i of the result goes to its row dst_rows[i] (SET_ROWS), only if ggml_cuda_mmdq_can_write_rows, without res
bool ggml_cuda_mmdq_can_write_rows(const ggml_tensor * src0);

void ggml_cuda_mul_mat_dq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const float * bias = nullptr, const ggml_tensor * res = nullptr, const int64_t * dst_rows = nullptr);

// Dense matmul with F16/BF16 weights: y holds n rows of w->ne[0] values in the type of w.
//   w_up:              dst = act(y*w + bias) * (y*w_up + bias_up) in the type of w, act SILU or GELU, both biases required
//   act GELU:          dst = gelu(y*w + bias) in the type of w, bias required
//   act COUNT (none):  dst = y*w + bias + res in F32, bias and res optional
bool ggml_cuda_should_use_mmdq_16bit(const ggml_tensor * w, int64_t n, int cc);

void ggml_cuda_mul_mat_dq_16bit(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * w_up, const void * y, int64_t stride_y,
    int64_t n, ggml_unary_op act, const float * bias, const float * bias_up, const float * res, void * dst, int64_t stride_dst);

// converts src1 of mm (once if ggml_cuda_mmdq_src1_share found more readers) and writes mm (+ bias + res) to dst, or half(mm + bias) to dst16
void ggml_cuda_mul_mat_dq_16bit(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const float * bias, const float * res, float * dst, half * dst16 = nullptr);

// row stride of temporary 16-bit activations with ne0 values per row: padded if packed rows alias in the cache
int64_t ggml_cuda_mmdq_row_stride(const ggml_backend_cuda_context & ctx, int64_t ne0);

// contiguous F32 tensor to 16-bit rows
void ggml_cuda_mmdq_convert_16bit(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_type type, void * dst, int64_t stride);

bool ggml_cuda_should_use_mmdq_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_id_dq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

// glu: SWIGLU (dense or MoE) or dense GEGLU of two matching MUL_MAT/MUL_MAT_ID nodes sharing src1; down: matching MUL_MAT/MUL_MAT_ID of glu
bool ggml_cuda_should_use_mmdq_glu(const ggml_tensor * glu, const ggml_tensor * down, int cc);

void ggml_cuda_mul_mat_dq_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, const ggml_tensor * down, ggml_tensor * dst, const ggml_tensor * res = nullptr);

// GGML_CUDA_MMDQ_SHARE_SRC1 (default on on RDNA3.5, 0 to disable): if node i of cgraph is an mmdq matmul and later mmdq matmuls read the same src1, convert src1 to f16 once for all of them
void ggml_cuda_mmdq_src1_share(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int max_j = -1);

// If node idx is only read by dense mmdq matmuls (directly or through one reshape), which convert it to f16: returns the shared f16 rows for them, *stride values apart.
// The caller writes these rows instead of the node. nullptr if there is any other reader. GGML_CUDA_MMDQ_DIRECT_SRC1=0 disables it. max_j: as above
half * ggml_cuda_mmdq_src1_direct(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int idx, int max_j, int64_t * stride);

// same for readers that the caller has checked: starts the shared rows of x (type F16 or BF16) with n_readers readers, the last one is node last_idx
half * ggml_cuda_mmdq_src1_begin_direct(ggml_backend_cuda_context & ctx, const ggml_tensor * x, ggml_type type, int n_readers, int last_idx, int64_t * stride);

bool ggml_cuda_mmdq_direct_src1_enabled();

// 16 bit rows of x for one reader: the shared ones, or converted to local. Call done after the matmul is launched and local is freed
const half * ggml_cuda_mmdq_src1_get(ggml_backend_cuda_context & ctx, const ggml_tensor * x, ggml_type type, ggml_cuda_pool_alloc<half> & local, int64_t * stride);
void ggml_cuda_mmdq_src1_done(ggml_backend_cuda_context & ctx, const ggml_tensor * x, ggml_type type);

// drop the shared f16 src1 (end of the graph)
void ggml_cuda_mmdq_src1_release(ggml_backend_cuda_context & ctx);
