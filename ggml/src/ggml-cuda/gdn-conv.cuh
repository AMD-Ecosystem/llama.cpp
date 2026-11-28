#pragma once

#include "common.cuh"

// The convolution in front of the gated delta net of a prompt batch, as the graph builds it:
// CONCAT(conv state, transposed raw input) -> SSM_CONV -> SILU, whose views are v and, through RMS_NORM -> SCALE (the L2
// norm of each head and token), q and k.
struct ggml_cuda_gdn_conv_nodes {
    const ggml_tensor * concat;
    const ggml_tensor * conv;
    const ggml_tensor * silu;
    const ggml_tensor * rms[2];   // of q, of k
    const ggml_tensor * scale[2];
};

// whether ggml_cuda_op_gdn_conv computes those nodes (GGML_CUDA_NO_GDN_CONV turns it off)
bool ggml_cuda_gdn_conv_supported(const ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_nodes & n);

// all of them in one kernel, reading the raw input and the conv state in place: v in the SILU output, q and k in the
// SCALE outputs (the q and k parts of the SILU output are not written), with the results of the nodes bit for bit
void ggml_cuda_op_gdn_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_conv_nodes & n);
