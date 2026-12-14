#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_mul_add_rms_norm_mul_fused(ggml_backend_cuda_context & ctx,
                                                      ggml_tensor *               pre_add_tensor,
                                                      ggml_tensor *               rms1_tensor,
                                                      ggml_tensor *               mul1_tensor,
                                                      ggml_tensor *               add_tensor,
                                                      ggml_tensor *               post_mul_tensor,
                                                      ggml_tensor *               rms2_tensor,
                                                      ggml_tensor *               scale2_tensor,
                                                      ggml_tensor *               mul2_tensor,
                                                      bool                        write_res);

void ggml_cuda_op_rms_norm_mul_silu_fused(ggml_backend_cuda_context & ctx,
                                          ggml_tensor *               rms_tensor,
                                          ggml_tensor *               mul1_tensor,
                                          ggml_tensor *               silu_tensor,
                                          ggml_tensor *               mul2_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

template <typename T>
void ggml_cuda_rms_norm_mul_to_16bit(const ggml_tensor * x, const ggml_tensor * weight, T * dst, float eps, cudaStream_t stream);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
