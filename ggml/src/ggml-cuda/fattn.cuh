#include "common-context.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// write the result as f16 rows (one per query, stride16 values apart) to dst16 instead of to dst, only if ggml_cuda_flash_attn_ext_can_write_f16
bool ggml_cuda_flash_attn_ext_can_write_f16(int device, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst, half * dst16, int64_t stride16);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);
