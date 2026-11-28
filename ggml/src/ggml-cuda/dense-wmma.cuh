#pragma once

#include "common.cuh"

// the most MUL_MATs of the same activations that one launch of ggml_cuda_dense_wmma computes
#define GGML_CUDA_DENSE_GROUP_MAX 4

// dst = src0 * src1 of a prompt batch with BF16 WMMA (RDNA3), with the tiled BF16 copies that ggml_cuda_prepare_dense_bf16
// makes of BF16 weights and of the K-quant weights that would otherwise go to hipBLAS; F32 weights (routers, gates) are
// read in place and split into BF16 high and residual parts
bool ggml_cuda_dense_wmma_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * dst);

// the MUL_MATs dsts[0..n-1] of the same src1 in one launch
void ggml_cuda_dense_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * const * dsts, int n);

// a weight of a MUL_MAT that is to get a tiled BF16 copy in ctx.dense_bf16 (not yet made); GGML_CUDA_NO_DENSE_WMMA
// disables the copies and the kernel
bool ggml_cuda_dense_wmma_wants_copy(const ggml_backend_cuda_context & ctx, const ggml_tensor * w);

// whether the product of w goes to the F32 variant (no copy, products to about FP32 precision); the MUL_MATs of one
// launch are all of one variant
bool ggml_cuda_dense_wmma_is_f32(const ggml_tensor * w);

// records in ctx.dense_f32_bf16 whether the F32 weight w holds BF16 values only (once per weight, synchronizes), which
// lets the F32 variant skip their residual parts
void ggml_cuda_dense_wmma_prepare_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * w);

// the tiled copy (see dense-wmma.cu) of rows x K BF16 values with a row stride of s values
void ggml_cuda_dense_wmma_retile(const void * src, int64_t s, void * dst, int64_t rows, int K, cudaStream_t stream);

// ctx.dense_x_buf with at least the given bytes, for the BF16 activations
void * ggml_cuda_dense_x_reserve(ggml_backend_cuda_context & ctx, size_t size);
