#include "dispatch-mul-mat-id.h"

#include "dispatch-mul-mat-common.h"
#include "dispatch-mul-mat-id-common.h"
#include "ggml.h"
#include "graph/graph-matcher.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

static constexpr KernelCatalogRef kMulMatIdTiledF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_tiled_input_f32_publish_f32");
static constexpr KernelCatalogRef kMulMatIdSkinnyF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_skinny_input_f32_publish_f32");
static constexpr KernelCatalogRef kMulMatIdTiledScaledF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_tiled_input_f32_scaled_publish_f32");
static constexpr KernelCatalogRef kMulMatIdSkinnyScaledF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_skinny_input_f32_scaled_publish_f32");
static constexpr KernelCatalogRef kMulMatIdGroupedMxfp4F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_grouped_mxfp4_f32");
static constexpr KernelCatalogRef kMulMatIdVectorMxfp4Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_vector_mxfp4_f32");
static constexpr KernelCatalogRef kMulMatIdVectorMxfp4Q8Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_vector_mxfp4_q8");
static constexpr KernelCatalogRef kMulMatIdPairedMxfp4Q8Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_paired_mxfp4_q8");
static constexpr KernelCatalogRef kMulMatIdPackF32Kernel = GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_pack_f32");
static constexpr KernelCatalogRef kMulMatIdMxfp4BatchedF32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_batched_mxfp4_f32");
static constexpr KernelCatalogRef kMulMatIdMxfp4PrefillPrefetchKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_mxfp4_prefill_prefetch");
static constexpr KernelCatalogRef kMulMatIdTiledPostOpsF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_tiled_input_f32_postops_publish_f32");
static constexpr KernelCatalogRef kMulMatIdSkinnyPostOpsF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_skinny_input_f32_postops_publish_f32");
static constexpr KernelCatalogRef kMulMatIdTiledPostOpsNextRmsNormF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_tiled_input_f32_postops_next_rmsnorm_publish_f32");
static constexpr KernelCatalogRef kMulMatIdSkinnyPostOpsNextRmsNormF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_skinny_input_f32_postops_next_rmsnorm_publish_f32");

static bool postops_lacks_routed_codebook(CommonMulMatWeightFormat format) {
    switch (format) {
        case CommonMulMatWeightFormat::IQ1_S:
        case CommonMulMatWeightFormat::IQ1_M:
        case CommonMulMatWeightFormat::IQ2_XXS:
        case CommonMulMatWeightFormat::IQ2_XS:
        case CommonMulMatWeightFormat::IQ3_XXS:
            return true;
        default:
            return false;
    }
}

struct MulMatIdPostOpsMatch {
    CommonMulMatIdMatch            root;
    const Value *                  bias              = nullptr;
    const Value *                  residual_input    = nullptr;
    const Value *                  residual_output   = nullptr;
    const Value *                  norm_weight       = nullptr;
    const Value *                  normalized_output = nullptr;
    std::vector<const GraphNode *> add_nodes;
    const GraphNode *              rms_node     = nullptr;
    const GraphNode *              mul_node     = nullptr;
    KernelCatalogRef               kernel       = {};
    float                          epsilon      = 0.0f;
    bool                           has_bias     = false;
    bool                           has_residual = false;
    bool                           has_rmsnorm  = false;

    bool matched() const {
        return root.matched() && residual_output != nullptr && kernel.id != kUncatalogedKernelId &&
               (has_bias || has_residual);
    }
};

struct MulMatIdExpertScaleMatch {
    CommonMulMatIdMatch root;
    const Value *        scale        = nullptr;
    const Value *        output       = nullptr;
    const GraphNode *    repeat       = nullptr;
    const GraphNode *    gather       = nullptr;
    const GraphNode *    multiply     = nullptr;
    int64_t              route_stride = 0;

    bool matched() const {
        return root.matched() && scale != nullptr && output != nullptr && repeat != nullptr && gather != nullptr &&
               multiply != nullptr;
    }
};

static bool is_bias_shape(const Value & value, int64_t output_size) {
    if (value.type != GGML_TYPE_F32 || !value.contiguous || value.ne[0] != output_size) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] != 1) {
            return false;
        }
    }
    return true;
}

static bool common_mul_mat_id_is_skinny_route(const CommonMulMatIdMatch & match) {
    return match.matched() && match.token_count <= 5;
}

static KernelCatalogRef common_mul_mat_id_f32_kernel(const CommonMulMatIdMatch & match) {
    return common_mul_mat_id_is_skinny_route(match) ? kMulMatIdSkinnyF32F32Kernel : kMulMatIdTiledF32F32Kernel;
}

static KernelCatalogRef common_mul_mat_id_postops_f32_kernel(const CommonMulMatIdMatch & match, bool has_rmsnorm) {
    if (has_rmsnorm) {
        return common_mul_mat_id_is_skinny_route(match) ? kMulMatIdSkinnyPostOpsNextRmsNormF32F32Kernel :
                                                          kMulMatIdTiledPostOpsNextRmsNormF32F32Kernel;
    }
    return common_mul_mat_id_is_skinny_route(match) ? kMulMatIdSkinnyPostOpsF32F32Kernel :
                                                      kMulMatIdTiledPostOpsF32F32Kernel;
}

static MulMatIdPostOpsMatch match_mul_mat_id_postops(const DispatchMatchContext & context) {
    MulMatIdPostOpsMatch      match;
    const CommonMulMatIdMatch root = common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!root.matched() || !context.graph.has_index()) {
        return match;
    }

    const Value * current = root.output;
    for (int add_index = 0; add_index < 2; ++add_index) {
        const GraphNode * add_node =
            common_mul_mat_id_find_only_consumer_with_op(context.graph, current->id, GGML_OP_ADD);
        if (add_node == nullptr || !common_mul_mat_id_binary_node_is_add(*add_node)) {
            break;
        }

        const bool current_is_lhs = add_node->inputs[0] == current->id;
        const bool current_is_rhs = add_node->inputs[1] == current->id;
        if (!current_is_lhs && !current_is_rhs) {
            return {};
        }

        const ValueId other_id = current_is_lhs ? add_node->inputs[1] : add_node->inputs[0];
        const Value * other    = common_mul_mat_id_graph_value(context.graph, other_id);
        const Value * output   = common_mul_mat_id_graph_value(context.graph, add_node->output);
        if (other == nullptr || output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
            !common_mul_mat_id_same_shape(*root.output, *output)) {
            return {};
        }

        if (!match.has_bias && is_bias_shape(*other, root.output_size)) {
            match.bias = other;
            match.add_nodes.push_back(add_node);
            match.has_bias = true;
            current        = output;
            continue;
        }

        if (!match.has_residual && other->type == GGML_TYPE_F32 && other->contiguous &&
            common_mul_mat_id_same_shape(*root.output, *other)) {
            match.residual_input = other;
            match.add_nodes.push_back(add_node);
            match.has_residual = true;
            current            = output;
            continue;
        }

        break;
    }

    if (!match.has_bias && !match.has_residual) {
        return {};
    }

    match.residual_output = current;

    const bool may_match_next_rmsnorm =
        match.has_residual && common_mul_mat_id_supported_rmsnorm_hidden_size(root.output_size);
    if (may_match_next_rmsnorm) {
        const GraphNode * rms_node =
            common_mul_mat_id_find_single_consumer_with_op(context.graph, current->id, GGML_OP_RMS_NORM);
        if (rms_node != nullptr && rms_node->inputs.size() == 1) {
            const RmsNormParams * rms_params = op_params_as<RmsNormParams>(rms_node->params);
            const Value *         rms_output = common_mul_mat_id_graph_value(context.graph, rms_node->output);
            if (rms_params != nullptr && std::isfinite(rms_params->eps) && rms_params->eps > 0.0f &&
                rms_output != nullptr && rms_output->type == GGML_TYPE_F32 && rms_output->contiguous &&
                common_mul_mat_id_same_shape(*current, *rms_output)) {
                const GraphNode * mul_node =
                    common_mul_mat_id_find_single_consumer_with_op(context.graph, rms_node->output, GGML_OP_MUL);
                if (mul_node != nullptr && common_mul_mat_id_binary_node_is_mul(*mul_node)) {
                    const bool rms_is_lhs = mul_node->inputs[0] == rms_node->output;
                    const bool rms_is_rhs = mul_node->inputs[1] == rms_node->output;
                    if (rms_is_lhs || rms_is_rhs) {
                        const ValueId norm_weight_id = rms_is_lhs ? mul_node->inputs[1] : mul_node->inputs[0];
                        const Value * norm_weight    = common_mul_mat_id_graph_value(context.graph, norm_weight_id);
                        const Value * normalized_output =
                            common_mul_mat_id_graph_value(context.graph, mul_node->output);
                        if (norm_weight != nullptr && normalized_output != nullptr &&
                            norm_weight->type == GGML_TYPE_F32 && normalized_output->type == GGML_TYPE_F32 &&
                            norm_weight->contiguous && normalized_output->contiguous &&
                            common_mul_mat_id_is_weight_shape(*norm_weight, root.output_size) &&
                            common_mul_mat_id_same_shape(*current, *normalized_output)) {
                            match.norm_weight       = norm_weight;
                            match.normalized_output = normalized_output;
                            match.rms_node          = rms_node;
                            match.mul_node          = mul_node;
                            match.epsilon           = rms_params->eps;
                            match.has_rmsnorm       = true;
                        }
                    }
                }
            }
        }
    }

    match.root   = root;
    match.kernel = common_mul_mat_id_postops_f32_kernel(root, match.has_rmsnorm);
    return match;
}

}  // namespace

static bool build_mul_mat_id_mxfp4_q8_dispatch(const DispatchMatchContext & context,
                                               const CommonMulMatIdMatch &  match,
                                               DispatchMatch &              dispatch_match) {
    Dispatch        dispatch;
    DispatchBinding activation{ match.input->id, 0, match.input->byte_count };
    if (!common_prepare_q8_1_x4_input(context, *match.input, match.input_size,
                                      match.input_route_count * match.token_count, dispatch_match, activation,
                                      CommonQ8ActivationPolicy::AllowStandaloneQuantize)) {
        return false;
    }
    const bool pair_tokens =
        match.token_count > 1 && match.route_count <= 8 && match.input_size >= 2048 && match.output_size >= 1024;
    dispatch.kernel =
        make_kernel_specialization(pair_tokens ? kMulMatIdPairedMxfp4Q8Kernel : kMulMatIdVectorMxfp4Q8Kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    const std::pair<const char *, int64_t> parameters[] = {
        { "input_size",        match.input_size        },
        { "output_size",       match.output_size       },
        { "route_count",       match.route_count       },
        { "input_route_count", match.input_route_count },
        { "route_stride",      match.route_stride()    },
        { "expert_count",      match.expert_count      }
    };
    for (const auto & parameter : parameters) {
        dispatch.kernel.compile_parameters.emplace(std::string("ggml.mxfp4_vector.") + parameter.first,
                                                   std::to_string(parameter.second));
    }
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ match.route_ids->id, 0, match.route_ids->byte_count });
    if (pair_tokens) {
        const ValueId pairs(context.next_plan_value.value + static_cast<int32_t>(dispatch_match.transients.size()));
        const size_t  bytes = static_cast<size_t>(match.token_count * match.route_count) * sizeof(int32_t);
        dispatch_match.transients.push_back({ pairs, "common.mul_mat_id.pairs", bytes, 256 });
        Dispatch prepare;
        prepare.kernel = make_kernel_specialization(GGML_HRX_KERNEL_REF("loom_libs", "ggml_mxfp4_prepare_pairs"));
        prepare.kernel.integer_parameters = dispatch.kernel.integer_parameters;
        prepare.kernel.compile_parameters = dispatch.kernel.compile_parameters;
        prepare.bindings                  = {
            { match.route_ids->id, 0, match.route_ids->byte_count },
            { pairs,               0, bytes                       }
        };
        dispatch_match.dispatches.push_back(std::move(prepare));
        dispatch.bindings.push_back({ pairs, 0, bytes });
    }
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_mul_mat_id_vector_mxfp4(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const CommonMulMatIdMatch match =
        common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!match.matched() || match.weight_format != CommonMulMatWeightFormat::MXFP4 || match.token_count > 8 ||
        match.input_size % 256 != 0) {
        return false;
    }
    if (match.input_size % 512 == 0 && common_mul_mat_allows_q8_input(*context.root_node)) {
        return build_mul_mat_id_mxfp4_q8_dispatch(context, match, dispatch_match);
    }
    const std::pair<const char *, int64_t> parameters[] = {
        { "input_size",        match.input_size        },
        { "output_size",       match.output_size       },
        { "route_count",       match.route_count       },
        { "input_route_count", match.input_route_count },
        { "expert_count",      match.expert_count      }
    };
    const bool group_tokens =
        match.token_count > 1 && match.route_count <= 8 && match.input_size >= 2048 && match.output_size >= 1024;
    if (group_tokens) {
        Dispatch dispatch;
        dispatch.kernel = make_kernel_specialization(kMulMatIdGroupedMxfp4F32Kernel);
        dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
        for (const auto & parameter : parameters) {
            dispatch.kernel.compile_parameters.emplace(std::string("ggml.mxfp4_vector.") + parameter.first,
                                                       std::to_string(parameter.second));
        }
        dispatch.kernel.compile_parameters.emplace("ggml.mxfp4_vector.route_stride",
                                                   std::to_string(match.route_stride()));
        const ValueId groups(context.next_plan_value.value + static_cast<int32_t>(dispatch_match.transients.size()));
        const size_t  bytes = static_cast<size_t>(match.token_count * match.route_count) * 4 * sizeof(int32_t);
        dispatch_match.transients.push_back({ groups, "common.mul_mat_id.groups", bytes, 256 });
        Dispatch prepare;
        prepare.kernel = make_kernel_specialization(GGML_HRX_KERNEL_REF("loom_libs", "ggml_mxfp4_prepare_groups"));
        prepare.kernel.integer_parameters = dispatch.kernel.integer_parameters;
        prepare.kernel.compile_parameters = dispatch.kernel.compile_parameters;
        prepare.bindings                  = {
            { match.route_ids->id, 0, match.route_ids->byte_count },
            { groups,              0, bytes                       }
        };
        dispatch_match.dispatches.push_back(std::move(prepare));
        dispatch.bindings = {
            { match.input->id,     0, match.input->byte_count     },
            { match.route_ids->id, 0, match.route_ids->byte_count },
            { groups,              0, bytes                       },
            { match.weight->id,    0, match.weight->byte_count    },
            { match.output->id,    0, match.output->byte_count    }
        };
        dispatch_match.dispatches.push_back(std::move(dispatch));
        dispatch_match.covered_nodes.push_back(context.root_index);
        return true;
    }
    for (int64_t token = 0; token < match.token_count; ++token) {
        Dispatch dispatch;
        dispatch.kernel = make_kernel_specialization(kMulMatIdVectorMxfp4Kernel);
        dispatch.kernel.integer_parameters.emplace("token_count", 1);
        for (const auto & parameter : parameters) {
            dispatch.kernel.compile_parameters.emplace(std::string("ggml.mxfp4_vector.") + parameter.first,
                                                       std::to_string(parameter.second));
        }
        dispatch.bindings = {
            { match.input->id,     token * match.input->nb[2],     match.input->nb[2]       },
            { match.route_ids->id, token * match.route_ids->nb[1],
             static_cast<size_t>(match.route_count) * sizeof(int32_t)                       },
            { match.weight->id,    0,                              match.weight->byte_count },
            { match.output->id,    token * match.output->nb[2],    match.output->nb[2]      }
        };
        dispatch_match.dispatches.push_back(std::move(dispatch));
    }
    dispatch_match.covered_nodes.push_back(context.root_index);
    return true;
}

static bool match_mul_mat_id_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const CommonMulMatIdMatch match =
        common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!match.matched()) {
        return false;
    }
    if (routed_weight_lacks_decoder(match.weight_format)) {
        return false;
    }

    CommandPlanMoeRoutingBundle routing_bundle;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, match, dispatch_match, routing_bundle)) {
        return false;
    }

    Dispatch dispatch;
    const bool mxfp4_prefetch = match.weight_format == CommonMulMatWeightFormat::MXFP4 && match.token_count >= 32 &&
                                match.input_size % 256 == 0 && match.output_size % 64 == 0 &&
                                match.input_size * match.input_route_count <= 32768 &&
                                common_mul_mat_allows_q8_input(*context.root_node);
    const bool mxfp4_batched  = match.weight_format == CommonMulMatWeightFormat::MXFP4 && match.token_count >= 32 &&
                                match.input_size % 256 == 0;
    DispatchBinding activation{ match.input->id, 0, match.input->byte_count };
    if (mxfp4_prefetch) {
        if (!common_prepare_q8_1_x4_input(context, *match.input, match.input_size * match.input_route_count,
                                          match.token_count, dispatch_match, activation,
                                          CommonQ8ActivationPolicy::AllowStandaloneQuantize)) {
            return false;
        }
    } else if (mxfp4_batched) {
        constexpr size_t bytes_per_block = 144;
        const size_t     bytes           = static_cast<size_t>(match.token_count) * match.input_route_count *
                                           (match.input_size / 32) * bytes_per_block;
        const ValueId prepared(context.next_plan_value.value + static_cast<int32_t>(dispatch_match.transients.size()));
        dispatch_match.transients.push_back({ prepared, "common.mul_mat_id.f32_parts", bytes, 256 });
        Dispatch pack;
        pack.kernel = make_kernel_specialization(kMulMatIdPackF32Kernel);
        pack.kernel.integer_parameters.emplace("token_count", match.token_count);
        pack.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_mul_mat_id_to_config_value(match.token_count));
        pack.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_size",
                                               common_mul_mat_id_to_config_value(match.input_size));
        pack.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_route_count",
                                               common_mul_mat_id_to_config_value(match.input_route_count));
        pack.bindings.push_back({ match.input->id, 0, match.input->byte_count });
        pack.bindings.push_back({ prepared, 0, bytes });
        dispatch_match.dispatches.push_back(std::move(pack));
        activation = { prepared, 0, bytes };
    }
    dispatch.kernel = make_kernel_specialization(mxfp4_prefetch ? kMulMatIdMxfp4PrefillPrefetchKernel :
                                                 mxfp4_batched  ? kMulMatIdMxfp4BatchedF32Kernel :
                                                                  common_mul_mat_id_f32_kernel(match));
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_mul_mat_id_to_config_value(match.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_size",
                                               common_mul_mat_id_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.output_size",
                                               common_mul_mat_id_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.expert_count",
                                               common_mul_mat_id_to_config_value(match.expert_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.route_count",
                                               common_mul_mat_id_to_config_value(match.route_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_route_count",
                                               common_mul_mat_id_to_config_value(match.input_route_count));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_id.weight_format",
        common_mul_mat_id_to_config_value(common_mul_mat_format_config_value(match.weight_format)));
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ routing_bundle.expert_table, 0, routing_bundle.expert_table_byte_count });
    dispatch.bindings.push_back({ routing_bundle.partition_table, 0, routing_bundle.partition_table_byte_count });
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    if (!mxfp4_prefetch && !mxfp4_batched &&
        !bind_routed_weight_codebook(context, dispatch_match, dispatch, match.weight_format, *match.input)) {
        return false;
    }

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static MulMatIdExpertScaleMatch match_mul_mat_id_expert_scale(const DispatchMatchContext & context) {
    MulMatIdExpertScaleMatch match;
    const CommonMulMatIdMatch root =
        common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!root.matched()) {
        return match;
    }

    const bool has_gemma_experts = root.expert_count == 128;
    const bool has_eight_routes = root.route_count == 8;
    const bool has_gemma_routing = has_gemma_experts && has_eight_routes;
    const bool has_supported_format = root.weight_format == CommonMulMatWeightFormat::Q4K ||
                                      root.weight_format == CommonMulMatWeightFormat::Q6K ||
                                      root.weight_format == CommonMulMatWeightFormat::Q5_1 ||
                                      root.weight_format == CommonMulMatWeightFormat::Q8_0;
    const bool has_transient_matmul_output = root.output->kind == ValueKind::Transient;
    const bool has_eligible_root = has_gemma_routing && has_supported_format && has_transient_matmul_output;
    if (!has_eligible_root) {
        return {};
    }

    const GraphNode * multiply =
        common_mul_mat_id_find_only_consumer_with_op(context.graph, root.output->id, GGML_OP_MUL);
    const bool has_multiply = multiply != nullptr && common_mul_mat_id_binary_node_is_mul(*multiply) &&
                              multiply->inputs[0] == root.output->id;
    if (!has_multiply) {
        return {};
    }

    const Value * selected = common_mul_mat_id_graph_value(context.graph, multiply->inputs[1]);
    const Value * output = common_mul_mat_id_graph_value(context.graph, multiply->output);
    const bool has_values = selected != nullptr && output != nullptr;
    if (!has_values) {
        return {};
    }
    const GraphNode * gather = context.graph.index().producer(selected->id);
    const bool has_gather = gather != nullptr && gather->op == GGML_OP_GET_ROWS && gather->inputs.size() == 2;
    const bool has_selected_shape = selected->type == GGML_TYPE_F32 &&
                                    common_mul_mat_id_is_shape(*selected, 1, 8, root.token_count, 1);
    const bool has_output_shape = output->type == GGML_TYPE_F32 && output->contiguous &&
                                  output->element_count <= 134217728 &&
                                  common_mul_mat_id_same_shape(*output, *root.output);
    const bool has_selected_consumer =
        context.graph.index().consumers(selected->id).size() == 1 &&
        context.graph.index().consumers(selected->id).front() == multiply;
    const bool has_scale_gather = has_gather && has_selected_shape && has_output_shape && has_selected_consumer;
    if (!has_scale_gather) {
        return {};
    }
    const bool uses_same_ids = gather->inputs[1] == root.route_ids->id;
    if (!uses_same_ids) {
        return {};
    }

    const Value * repeated = common_mul_mat_id_graph_value(context.graph, gather->inputs[0]);
    const GraphNode * repeat = repeated == nullptr ? nullptr : context.graph.index().producer(repeated->id);
    const bool has_repeat = repeat != nullptr && repeat->op == GGML_OP_REPEAT && repeat->inputs.size() == 1;
    const bool has_repeat_shape = repeated != nullptr && repeated->type == GGML_TYPE_F32 &&
                                  common_mul_mat_id_is_shape(*repeated, 1, 128, root.token_count, 1) &&
                                  repeated->kind == ValueKind::Transient;
    const bool has_repeat_consumer = repeated != nullptr &&
                                     context.graph.index().consumers(repeated->id).size() == 1 &&
                                     context.graph.index().consumers(repeated->id).front() == gather;
    const bool has_scale_repeat = has_repeat && has_repeat_shape && has_repeat_consumer;
    if (!has_scale_repeat) {
        return {};
    }

    const Value * scale = common_mul_mat_id_graph_value(context.graph, repeat->inputs[0]);
    const bool has_scale_shape = scale != nullptr && scale->type == GGML_TYPE_F32 && scale->contiguous &&
                                 common_mul_mat_id_is_shape(*scale, 1, 128, 1, 1) &&
                                 scale->byte_count == 128 * sizeof(float);
    const bool has_contiguous_repeat = repeated->contiguous;
    const bool has_scale_source = has_scale_shape && has_contiguous_repeat;
    if (!has_scale_source) {
        return {};
    }

    const size_t expected_id_bytes =
        static_cast<size_t>((root.token_count - 1) * root.route_stride() + root.route_count) * sizeof(int32_t);
    if (root.route_ids->byte_count != expected_id_bytes) {
        return {};
    }

    match.root = root;
    match.scale = scale;
    match.output = output;
    match.repeat = repeat;
    match.gather = gather;
    match.multiply = multiply;
    match.route_stride = root.route_stride();
    return match;
}

static bool match_mul_mat_id_expert_scale_dispatch(const DispatchMatchContext & context,
                                                   DispatchMatch & dispatch_match) {
    const MulMatIdExpertScaleMatch match = match_mul_mat_id_expert_scale(context);
    if (!match.matched()) {
        return false;
    }

    CommandPlanMoeRoutingBundle routing_bundle;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, match.root, dispatch_match, routing_bundle)) {
        return false;
    }

    // The routing table omits invalid expert IDs, so the matmul cannot publish
    // those rows. Initialize the output before publishing the valid rows.
    Dispatch clear_output;
    clear_output.kernel = make_kernel_specialization(GGML_HRX_KERNEL_REF("loom_libs", "ggml_fill"));
    clear_output.kernel.integer_parameters.emplace("element_count", match.output->element_count);
    clear_output.kernel.compile_parameters.emplace("ggml.fill.value", "0.0");
    clear_output.kernel.compile_parameters.emplace("ggml.fill.format", "32");
    clear_output.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    dispatch_match.dispatches.push_back(std::move(clear_output));

    Dispatch dispatch;
    const bool skinny_route = common_mul_mat_id_is_skinny_route(match.root);
    dispatch.kernel = make_kernel_specialization(skinny_route ? kMulMatIdSkinnyScaledF32F32Kernel :
                                                                kMulMatIdTiledScaledF32F32Kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.root.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_mul_mat_id_to_config_value(match.root.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_size",
                                               common_mul_mat_id_to_config_value(match.root.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.output_size",
                                               common_mul_mat_id_to_config_value(match.root.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.expert_count",
                                               common_mul_mat_id_to_config_value(match.root.expert_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.route_count",
                                               common_mul_mat_id_to_config_value(match.root.route_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_route_count",
                                               common_mul_mat_id_to_config_value(match.root.input_route_count));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_id.weight_format",
        common_mul_mat_id_to_config_value(common_mul_mat_format_config_value(match.root.weight_format)));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.scale.route_stride",
                                               common_mul_mat_id_to_config_value(match.route_stride));
    dispatch.bindings.push_back({ match.root.input->id, 0, match.root.input->byte_count });
    dispatch.bindings.push_back({ routing_bundle.expert_table, 0, routing_bundle.expert_table_byte_count });
    dispatch.bindings.push_back({ routing_bundle.partition_table, 0, routing_bundle.partition_table_byte_count });
    dispatch.bindings.push_back({ match.root.weight->id, 0, match.root.weight->byte_count });
    dispatch.bindings.push_back({ match.scale->id, 0, match.scale->byte_count });
    dispatch.bindings.push_back({ match.root.route_ids->id, 0, match.root.route_ids->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    for (const GraphNode * covered_node : { context.root_node, match.repeat, match.gather, match.multiply }) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, covered_node,
                                            dispatch_match.covered_nodes)) {
            return false;
        }
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_mul_mat_id_postops_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const MulMatIdPostOpsMatch match = match_mul_mat_id_postops(context);
    if (!match.matched()) {
        return false;
    }
    if (postops_lacks_routed_codebook(match.root.weight_format)) {
        return false;
    }

    CommandPlanMoeRoutingBundle routing_bundle;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, match.root, dispatch_match, routing_bundle)) {
        return false;
    }

    const int64_t completion_counter_count =
        match.has_rmsnorm ? common_mul_mat_id_partition_descriptor_capacity(
                                match.root.token_count, match.root.route_count, match.root.expert_count) :
                            0;
    const ValueId completion_counters(context.next_plan_value.value +
                                      static_cast<int32_t>(dispatch_match.transients.size()));

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(match.kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.root.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_mul_mat_id_to_config_value(match.root.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.input_size",
                                               common_mul_mat_id_to_config_value(match.root.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.output_size",
                                               common_mul_mat_id_to_config_value(match.root.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.expert_count",
                                               common_mul_mat_id_to_config_value(match.root.expert_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.route_count",
                                               common_mul_mat_id_to_config_value(match.root.route_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.input_route_count",
                                               common_mul_mat_id_to_config_value(match.root.input_route_count));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_id_postops.weight_format",
        common_mul_mat_id_to_config_value(common_mul_mat_format_config_value(match.root.weight_format)));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.has_bias", match.has_bias ? "1" : "0");
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.has_residual", match.has_residual ? "1" : "0");
    if (match.has_rmsnorm) {
        dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.rms_epsilon",
                                                   common_mul_mat_id_to_config_value(match.epsilon));
    }

    dispatch.bindings.push_back({ match.root.input->id, 0, match.root.input->byte_count });
    dispatch.bindings.push_back({ routing_bundle.expert_table, 0, routing_bundle.expert_table_byte_count });
    dispatch.bindings.push_back({ routing_bundle.partition_table, 0, routing_bundle.partition_table_byte_count });
    dispatch.bindings.push_back({ match.root.weight->id, 0, match.root.weight->byte_count });
    if (match.has_bias) {
        dispatch.bindings.push_back({ match.bias->id, 0, match.bias->byte_count });
    } else {
        dispatch.bindings.push_back({ match.residual_output->id, 0, match.residual_output->byte_count });
    }
    if (match.has_residual) {
        dispatch.bindings.push_back({ match.residual_input->id, 0, match.residual_input->byte_count });
    } else {
        dispatch.bindings.push_back({ match.residual_output->id, 0, match.residual_output->byte_count });
    }
    dispatch.bindings.push_back({ match.residual_output->id, 0, match.residual_output->byte_count });
    if (match.has_rmsnorm) {
        dispatch.bindings.push_back({ match.norm_weight->id, 0, match.norm_weight->byte_count });
        dispatch.bindings.push_back({ match.normalized_output->id, 0, match.normalized_output->byte_count });
        dispatch.bindings.push_back(
            { completion_counters, 0, static_cast<size_t>(completion_counter_count) * sizeof(int32_t) });
    }

    if (!append_covered_node_index_once(context.graph, context.covered_nodes, context.root_node,
                                        dispatch_match.covered_nodes)) {
        return false;
    }
    for (const GraphNode * add_node : match.add_nodes) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, add_node,
                                            dispatch_match.covered_nodes)) {
            return false;
        }
    }
    if (match.has_rmsnorm && (!append_covered_node_index_once(context.graph, context.covered_nodes, match.rms_node,
                                                              dispatch_match.covered_nodes) ||
                              !append_covered_node_index_once(context.graph, context.covered_nodes, match.mul_node,
                                                              dispatch_match.covered_nodes))) {
        return false;
    }

    if (match.has_rmsnorm) {
        dispatch_match.completion_counter_requests.push_back({ completion_counters,
                                                               "common.mul_mat_id_postops.completion_counters",
                                                               static_cast<uint32_t>(completion_counter_count) });
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

void register_mul_mat_id_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.mul_mat_id.expert_scale.f32_f32_wmma",
        GGML_OP_MUL_MAT_ID,
        DispatchMatchKind::Fused,
        190,
        DispatchSource::Common,
        match_mul_mat_id_expert_scale_dispatch,
    });
    registry.add({
        "common.mul_mat_id.vector_mxfp4",
        GGML_OP_MUL_MAT_ID,
        DispatchMatchKind::SingleOp,
        125,
        DispatchSource::Common,
        match_mul_mat_id_vector_mxfp4,
    });
    registry.add({
        "common.mul_mat_id_postops.f32_f32_wmma",
        GGML_OP_MUL_MAT_ID,
        DispatchMatchKind::Fused,
        180,
        DispatchSource::Common,
        match_mul_mat_id_postops_dispatch,
    });
    registry.add({
        "common.mul_mat_id.f32_f32_wmma",
        GGML_OP_MUL_MAT_ID,
        DispatchMatchKind::SingleOp,
        100,
        DispatchSource::Common,
        match_mul_mat_id_dispatch,
    });
}

}  // namespace ggml::hrx
