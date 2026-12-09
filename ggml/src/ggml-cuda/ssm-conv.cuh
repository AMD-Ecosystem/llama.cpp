#include "common.cuh"
#include "hip-rdna4m-config.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

#if GGML_HIP_RDNA4M_SSM_CONV
struct ggml_cuda_ssm_conv_concat_args {
    const ggml_tensor * s_in           = nullptr;
    const ggml_tensor * x_in           = nullptr;
    ggml_tensor *       state_dst      = nullptr;
    int64_t             n_state_slots  = 0;
    size_t              state_slot_nb1 = 0;
    size_t              state_chan_nb2 = 0;
    size_t              state_seq_nb3  = 0;
};

void ggml_cuda_op_ssm_conv_fused_concat(
    ggml_backend_cuda_context & ctx,
    ggml_tensor * dst,
    const ggml_cuda_ssm_conv_concat_args & concat_args,
    ggml_tensor * bias_add_node = nullptr,
    ggml_tensor * silu_dst = nullptr);
#endif // GGML_HIP_RDNA4M_SSM_CONV
