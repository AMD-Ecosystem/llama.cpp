#pragma once

#include "common.cuh"

// The hyper-connection up product of a prompt batch and the gated pre-mix after it in one kernel (RDNA3 BF16 WMMA):
// pre = DSV4_HC_PRE(x, gate) with gate = mm = w_up . lo, w_up Q8_0. The gate is not written.
bool ggml_cuda_hc_up_pre_supported(const ggml_tensor * mm, const ggml_tensor * pre);
void ggml_cuda_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre);

// The whole hyper-connection mix of a prompt batch at the RMS_NORM node i, without the normalized streams xn:
// xn = RESHAPE(MUL(RMS_NORM(x), gamma)), inject = SCALE(MUL_MAT(w_inject F32, xn)), lo = SILU(SCALE(MUL_MAT(w_down Q8_0, xn))),
// pre = DSV4_HC_PRE(RESHAPE(xn), RESHAPE(MUL_MAT(w_up Q8_0, lo))), in any order with nothing else in between.
struct ggml_cuda_hc_mix_nodes {
    ggml_tensor * rms, * xn, * xn3, * inj_mm, * inject, * dn_mm, * dn_scale, * lo, * up_mm, * gate, * pre;
};
// the index of the last node of the mix, -1 if the nodes at i are not one
int  ggml_cuda_hc_mix_match(const ggml_cgraph * cgraph, int i, ggml_cuda_hc_mix_nodes & m);
// with post, the DSV4_HC_POST node right before the mix that the mix's streams are, computed in the mix as well
bool ggml_cuda_hc_post_mix_supported(const ggml_tensor * post, const ggml_cuda_hc_mix_nodes & m);
void ggml_cuda_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_nodes & m, const ggml_tensor * post = nullptr);

// ctx.hc_bf16_buf with room for n values (ggml-cuda.cu)
uint16_t * ggml_cuda_hc_bf16_reserve(ggml_backend_cuda_context & ctx, size_t n);
