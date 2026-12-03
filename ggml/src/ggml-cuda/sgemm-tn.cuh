#pragma once

#include "common.cuh"

// F32 x F32 products of prompt batches that ggml_cuda_mul_mat_cublas would give to hipBLAS SGEMM (OP_T, OP_N), on RDNA3.5,
// for the shapes where the summation order of the SGEMM kernel hipBLAS picks has been verified, so that the results stay
// bit-identical. Used for the F32 MoE router of MAI-Code (512 x 3584).
bool ggml_cuda_should_use_sgemm_tn(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_sgemm_tn(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
