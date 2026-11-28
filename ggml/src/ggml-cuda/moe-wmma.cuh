#pragma once

#include "common.cuh"

// MoE experts repacked in place for BF16 WMMA kernels (RDNA3), see moe-wmma.cu.
// Enabled with GGML_CUDA_MOE_WMMA=1 for the expert weights of a model (=2: any buffer, for tests).

// whether the expert weights w were repacked; every MUL_MAT_ID with them must go through this file then
bool ggml_cuda_moe_wmma_is_repacked(const ggml_tensor * w);

// repacks the eligible expert weights read by the MUL_MAT_ID nodes of cgraph that are not repacked yet
void ggml_cuda_moe_wmma_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

void ggml_cuda_moe_wmma_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// gate and up MUL_MAT_ID with repacked weights followed by glu = swiglu(gate, up), in one kernel
bool ggml_cuda_moe_wmma_can_fuse_glu(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu);
// bf16: glu holds the result as BF16 (in its first half), only for the repacked MUL_MAT_ID that reads it next as src1
void ggml_cuda_moe_wmma_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu,
                            bool bf16 = false);
