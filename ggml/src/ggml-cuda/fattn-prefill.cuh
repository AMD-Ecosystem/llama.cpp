#pragma once

#include "common-gfx11.cuh"

// Prefill and encoder attention for RDNA3.5 with any attention mask or none, head sizes 64/72/80/128/256/512, derived from vLLM's RDNA prefill attention
// kernel (see fattn-prefill.cu). GGML_CUDA_FATTN_ROWS=0 uses the kernels of fattn-vision.cu instead.
bool ggml_cuda_flash_attn_ext_rows_supported(int cc, const ggml_tensor * dst);

// bytes for the mask classes of dst
size_t ggml_cuda_flash_attn_ext_rows_cls_size(const ggml_tensor * dst);

// cls: buffer for the mask classes; classify: compute them (false: they are already in cls for this mask and shape)
// dst16: write dst as f16 rows (one per query, stride16 values apart) there instead of to dst->data
void ggml_cuda_flash_attn_ext_rows(ggml_tensor * dst, uint8_t * cls, bool classify, cudaStream_t stream, half * dst16 = nullptr, int64_t stride16 = 0);

// key of the classes in cls: calls with equal keys and the same mask share them
void ggml_cuda_flash_attn_ext_rows_key(const ggml_tensor * dst, int64_t key[7]);
