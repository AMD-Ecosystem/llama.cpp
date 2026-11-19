#pragma once

#include "common-context.cuh"

struct ggml_tensor;

bool ggml_cuda_flash_attn_ext_ck(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
