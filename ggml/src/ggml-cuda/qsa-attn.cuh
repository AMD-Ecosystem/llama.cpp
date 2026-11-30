#pragma once

#include "common.cuh"

// QSA prompt attention: a TOP_K_MASK whose only reader is a FLASH_ATTN_EXT writes per token the list of the cells it
// keeps into its own buffer instead of the [n_kv, n_tokens] mask, and the attention gathers just those K/V rows.

// finds the TOP_K_MASK -> FLASH_ATTN_EXT pairs of the graph that the gather kernels handle, see ctx.qsa_fa
// (GGML_CUDA_NO_QSA_ATTN keeps the mask path)
void ggml_cuda_qsa_attn_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// the cell lists of the tokens into the memory of the TOP_K_MASK dst
void ggml_cuda_qsa_select(ggml_backend_cuda_context & ctx, ggml_tensor * mask);

// the attention of a FLASH_ATTN_EXT dst over the cell lists of its TOP_K_MASK
void ggml_cuda_qsa_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * mask);
