#pragma once

#include "common.cuh"

// Flash attention of prompt batches over per-token K/V row lists (kv_rows, one query per list) on RDNA3.
bool ggml_cuda_fattn_rows_supported(const ggml_tensor * dst, int cc);

void ggml_cuda_fattn_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
