#pragma once

#include "common.cuh"

// Prompt batches of quantized matrix multiplications on RDNA3.5: src1 converted to F16 once, the weights dequantized
// into LDS per K step and multiplied with WMMA in large block tiles; for experts each block takes a tile of the tokens
// of one expert.
bool ggml_cuda_should_use_mmpf(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

bool ggml_cuda_should_use_mmpf_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                  const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_pf(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

void ggml_cuda_mul_mat_pf_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                             const ggml_tensor * ids, ggml_tensor * dst);

// The expert gate and up products of the same input and ids with their SWIGLU in one pass: silu(gate) * up.
bool ggml_cuda_should_use_mmpf_id_glu(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu, int cc);

void ggml_cuda_mul_mat_pf_id_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                                 ggml_tensor * glu);

// The dense gate and up products of the same input with their SWIGLU in one pass (the shared expert).
bool ggml_cuda_should_use_mmpf_glu(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * glu, int cc);

void ggml_cuda_mul_mat_pf_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                              ggml_tensor * glu);

// The Q8_0 or Q6_K hyper-connection gate product of a prompt batch with the gated DSV4_HC_PRE that reads it: the gate
// stays in registers, hc_pre gets the pre-mix.
bool ggml_cuda_should_use_mmpf_hc_pre(const ggml_tensor * mm, const ggml_tensor * hc_pre, int cc);

void ggml_cuda_mul_mat_pf_hc_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * hc_pre);

// The Q8_0 hyper-connection down product of a prompt batch and the F32 injection product of the same normalized streams
// in one pass over them; the injection goes to inject_dst, contiguous like inject.
bool ggml_cuda_should_use_mmpf_hc_down(const ggml_tensor * down, const ggml_tensor * inject, int cc);

void ggml_cuda_mul_mat_pf_hc_down(ggml_backend_cuda_context & ctx, ggml_tensor * down, const ggml_tensor * inject,
                                  float * inject_dst);

// The F16 copy of an activation is kept for the next products of the same tensor (the gate, up, shared expert and
// router products of one input): a graph evaluation starts without it, and a node writing over the tensor drops it.
void ggml_cuda_mmpf_reset(ggml_backend_cuda_context & ctx);
void ggml_cuda_mmpf_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

int ggml_cuda_mmpf_cache_mode(); // TEMP

void ggml_cuda_mmpf_check(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst); // TEMP
