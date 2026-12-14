#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

struct ggml_cuda_cublas_16bit_fusion {
    const void * src1 = nullptr;
    void * dst = nullptr;
    const ggml_tensor * dst_bias = nullptr;
    const ggml_tensor * dst_residual = nullptr;
};

void ggml_cuda_mul_mat_cublas_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_tensor * dst_clamp = nullptr, const ggml_tensor * src1_clamp = nullptr,
        const ggml_tensor * src1_glu = nullptr, const ggml_cuda_cublas_16bit_fusion * fusion = nullptr);
