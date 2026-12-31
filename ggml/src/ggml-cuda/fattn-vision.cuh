#pragma once

#include "common-gfx11.cuh"

// Both paths run the kernels of fattn-prefill.cu if these take the op, which is always the case unless GGML_CUDA_FATTN_ROWS=0 or a row stride of K or V is
// 16 MiB or more. The kernels of fattn-vision.cu are the fallback.

// RDNA3.5 WMMA flash attention for vision encoders (no mask, no GQA, D 64/72/80); default on (GGML_CUDA_FATTN_VISION=0 to disable)
bool ggml_cuda_flash_attn_ext_vision_supported(int cc, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_vision(ggml_backend_cuda_context & ctx, ggml_tensor * dst, half * dst16 = nullptr, int64_t stride16 = 0);

// RDNA3.5 WMMA flash attention with f16 mask and GQA for LLM prefill (D 64/128/256/512); default on (GGML_CUDA_FATTN_PREFILL=0 to disable)
bool ggml_cuda_flash_attn_ext_prefill_supported(int cc, const ggml_tensor * dst);

// dst16, stride16: see ggml_cuda_flash_attn_ext_rows, which must support dst
void ggml_cuda_flash_attn_ext_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst, half * dst16 = nullptr, int64_t stride16 = 0);


void ggml_cuda_flash_attn_ext_prefill_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
void ggml_cuda_flash_attn_ext_prefill_release(ggml_backend_cuda_context & ctx);
