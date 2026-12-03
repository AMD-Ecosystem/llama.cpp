#include "backend-context.h"
#include "backend-buffer-binding.h"
#include "dispatch/dispatch-scheduler.h"
#include "dispatch_registration/common/dispatch-gated-mul-mat-id.h"
#include "dispatch_registration/common/dispatch-mul-mat-id.h"
#include "dispatch_registration/common/dispatch-activation-publication.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-hrx.h"
#include "hrx-interop-utils.h"
#include "hrx_runtime.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "ggml.h"
#include "graph/graph.h"
#include "kernel-corpus/kernel-corpus.h"
#include "runtime/graph-executor.h"
#include "testing_suite.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define REQUIRE(condition)                                                                           \
    do {                                                                                             \
        if (!(condition)) {                                                                          \
            std::fprintf(stderr, "%s:%d: requirement failed: %s\n", __FILE__, __LINE__, #condition); \
            std::abort();                                                                            \
        }                                                                                            \
    } while (false)

static void restore_environment_value(const char * name, bool had_value, const std::string & value) {
    if (had_value) {
        REQUIRE(setenv(name, value.c_str(), 1) == 0);
    } else {
        REQUIRE(unsetenv(name) == 0);
    }
}

static std::string expected_config_value(float value) {
    std::ostringstream out;
    out.precision(9);
    out << value;
    return out.str();
}

static constexpr float   kQwenRmsNormEps        = 0.000001f;
static constexpr int64_t kQwenFlashHeadSize     = 128;
static constexpr int64_t kQwenRouterExpertCount = 128;
static constexpr int64_t kQwenRouterRouteCount  = 8;
static constexpr int64_t kQwenHiddenSize        = 2048;
static constexpr int64_t kQwenMoeIntermediate   = 768;
static constexpr int64_t kQwenVocabularyCount   = 151936;
static constexpr int64_t kGemmaHiddenSize       = 3840;
static constexpr int64_t kGemmaPromptTokenCount = 18;
static constexpr float   kGemmaRmsNormEps       = 0.000001f;

static ggml::hrx::Value make_test_value(ggml::hrx::ValueId        id,
                                        ggml::hrx::ValueStorageId storage,
                                        ggml::hrx::ValueId        storage_root,
                                        ggml::hrx::ValueId        alias_source,
                                        size_t                    storage_offset,
                                        size_t                    storage_byte_count,
                                        ggml_type                 type,
                                        int64_t                   element_count) {
    ggml::hrx::Value value   = {};
    value.id                 = id;
    value.kind               = ggml::hrx::ValueKind::Transient;
    value.storage            = storage;
    value.storage_root       = storage_root;
    value.alias_source       = alias_source;
    value.storage_offset     = storage_offset;
    value.storage_byte_count = storage_byte_count;
    value.type               = type;
    value.ne                 = { element_count, 1, 1, 1 };
    value.nb                 = { ggml_type_size(type), ggml_type_size(type) * static_cast<size_t>(element_count),
                                 ggml_type_size(type) * static_cast<size_t>(element_count),
                                 ggml_type_size(type) * static_cast<size_t>(element_count) };
    value.element_count      = element_count;
    value.byte_count         = ggml_row_size(type, element_count);
    value.contiguous         = true;
    return value;
}

static std::vector<float> make_input(int64_t hidden_size, int64_t token_count) {
    std::vector<float> data(hidden_size * token_count);
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
        data[i] = static_cast<float>((i % 29) - 14) * 0.125f;
    }
    return data;
}

static std::vector<float> make_weight(int64_t hidden_size) {
    std::vector<float> data(hidden_size);
    for (int64_t i = 0; i < hidden_size; ++i) {
        data[i] = 0.5f + static_cast<float>(i % 17) * 0.03125f;
    }
    return data;
}

static const char * expected_plain_rmsnorm_binary_kernel(int64_t hidden_size, int64_t token_count) {
    return token_count < 6 && hidden_size >= 2048 && hidden_size <= 5120 ?
               "loom_libs:ggml_rmsnorm_binary_f32_lowtoken_striped" :
               "loom_libs:ggml_rmsnorm_binary_f32";
}

static std::vector<float> make_router_input(int64_t hidden_size, int64_t token_count) {
    std::vector<float> data(hidden_size * token_count);
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
        data[i] = static_cast<float>((i % 41) - 20) * 0.01f;
    }
    return data;
}

static std::vector<float> make_router_weight(int64_t hidden_size, int64_t expert_count) {
    std::vector<float> data(hidden_size * expert_count);
    for (int64_t expert = 0; expert < expert_count; ++expert) {
        for (int64_t column = 0; column < hidden_size; ++column) {
            data[expert * hidden_size + column] = static_cast<float>(((expert + column) % 31) - 15) * 0.0025f;
        }
    }
    return data;
}

static std::vector<float> make_router_logits(int64_t token_count) {
    std::vector<float> data(kQwenRouterExpertCount * token_count);
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
        data[i] = static_cast<float>(i % kQwenRouterRouteCount);
    }
    return data;
}

static std::vector<float> make_flash_query(int64_t token_count, int64_t head_size = kQwenFlashHeadSize) {
    std::vector<float> data(static_cast<size_t>(head_size) * static_cast<size_t>(token_count));
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
        data[i] = static_cast<float>((i % 37) - 18) * 0.01f;
    }
    return data;
}

static std::vector<ggml_fp16_t> make_flash_key_value(int64_t token_count,
                                                     int     offset,
                                                     int64_t head_size = kQwenFlashHeadSize) {
    std::vector<ggml_fp16_t> data(static_cast<size_t>(head_size) * static_cast<size_t>(token_count));
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
        const float value = static_cast<float>(((i + offset) % 31) - 15) * 0.015f;
        data[i]           = ggml_fp32_to_fp16(value);
    }
    return data;
}

static std::vector<ggml_fp16_t> make_flash_mask(int64_t query_token_count, int64_t key_value_token_count) {
    std::vector<ggml_fp16_t> data(query_token_count * key_value_token_count);
    for (int64_t query = 0; query < query_token_count; ++query) {
        for (int64_t key = 0; key < key_value_token_count; ++key) {
            const float value                         = key <= query + 1 ? 0.0f : -10000.0f;
            data[query * key_value_token_count + key] = ggml_fp32_to_fp16(value);
        }
    }
    return data;
}

static std::vector<float> rmsnorm_mul_reference(const std::vector<float> & input,
                                                const std::vector<float> & weight,
                                                int64_t                    hidden_size,
                                                int64_t                    token_count) {
    std::vector<float> output(input.size());
    for (int64_t token = 0; token < token_count; ++token) {
        float sum_squares = 0.0f;
        for (int64_t column = 0; column < hidden_size; ++column) {
            const float value = input[token * hidden_size + column];
            sum_squares += value * value;
        }
        const float scale = 1.0f / std::sqrt(sum_squares / static_cast<float>(hidden_size) + kQwenRmsNormEps);
        for (int64_t column = 0; column < hidden_size; ++column) {
            output[token * hidden_size + column] = input[token * hidden_size + column] * scale * weight[column];
        }
    }
    return output;
}

static std::vector<float> rmsnorm_reference(const std::vector<float> & input,
                                            int64_t                    hidden_size,
                                            int64_t                    token_count,
                                            float                      epsilon) {
    std::vector<float> output(input.size());
    for (int64_t token = 0; token < token_count; ++token) {
        float sum_squares = 0.0f;
        for (int64_t column = 0; column < hidden_size; ++column) {
            const float value = input[token * hidden_size + column];
            sum_squares += value * value;
        }
        const float scale = 1.0f / std::sqrt(sum_squares / static_cast<float>(hidden_size) + epsilon);
        for (int64_t column = 0; column < hidden_size; ++column) {
            output[token * hidden_size + column] = input[token * hidden_size + column] * scale;
        }
    }
    return output;
}

static std::vector<float> router_projection_reference(const std::vector<float> & input,
                                                      const std::vector<float> & weight,
                                                      int64_t                    hidden_size,
                                                      int64_t                    expert_count,
                                                      int64_t                    token_count) {
    std::vector<float> output(expert_count * token_count);
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t expert = 0; expert < expert_count; ++expert) {
            float sum = 0.0f;
            for (int64_t column = 0; column < hidden_size; ++column) {
                sum += input[token * hidden_size + column] * weight[expert * hidden_size + column];
            }
            output[token * expert_count + expert] = sum;
        }
    }
    return output;
}

struct RouterTop8Reference {
    std::vector<int32_t> ids;
    std::vector<float>   weights;
};

static RouterTop8Reference router_top8_reference(const std::vector<float> & logits, int64_t token_count) {
    RouterTop8Reference reference;
    reference.ids.resize(kQwenRouterRouteCount * token_count);
    reference.weights.resize(kQwenRouterRouteCount * token_count);
    for (int64_t token = 0; token < token_count; ++token) {
        bool    used[kQwenRouterExpertCount]    = {};
        int64_t selected[kQwenRouterRouteCount] = {};
        for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
            int64_t best_expert = -1;
            float   best_value  = -std::numeric_limits<float>::infinity();
            for (int64_t expert = 0; expert < kQwenRouterExpertCount; ++expert) {
                const float value = logits[token * kQwenRouterExpertCount + expert];
                if (!used[expert] &&
                    (best_expert < 0 || value > best_value || (value == best_value && expert < best_expert))) {
                    best_value  = value;
                    best_expert = expert;
                }
            }
            selected[route]   = best_expert;
            used[best_expert] = true;
            reference.ids[token * kQwenRouterRouteCount + route] = static_cast<int32_t>(best_expert);
        }

        float max_selected = -std::numeric_limits<float>::infinity();
        for (const int64_t expert : selected) {
            max_selected = std::max(max_selected, logits[token * kQwenRouterExpertCount + expert]);
        }
        float sum = 0.0f;
        for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
            const float value = std::exp(logits[token * kQwenRouterExpertCount + selected[route]] - max_selected);
            reference.weights[token * kQwenRouterRouteCount + route] = value;
            sum += value;
        }
        for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
            reference.weights[token * kQwenRouterRouteCount + route] /= sum;
        }
    }
    return reference;
}

static std::vector<float> flash_attention_reference(const std::vector<float> &       query,
                                                    const std::vector<ggml_fp16_t> & key,
                                                    const std::vector<ggml_fp16_t> & value,
                                                    const std::vector<ggml_fp16_t> & mask,
                                                    int64_t                          query_token_count,
                                                    int64_t                          key_value_token_count,
                                                    int64_t                          qk_head_size = kQwenFlashHeadSize,
                                                    int64_t                          value_head_size = -1,
                                                    float                            scale           = 0.0f) {
    const int64_t      actual_value_head_size = value_head_size > 0 ? value_head_size : qk_head_size;
    std::vector<float> output(static_cast<size_t>(query_token_count) * static_cast<size_t>(actual_value_head_size));
    const float        actual_scale = scale == 0.0f ? 1.0f / std::sqrt(static_cast<float>(qk_head_size)) : scale;
    for (int64_t query_token = 0; query_token < query_token_count; ++query_token) {
        std::vector<float> scores(key_value_token_count);
        float              max_score = -std::numeric_limits<float>::infinity();
        for (int64_t key_token = 0; key_token < key_value_token_count; ++key_token) {
            float dot = 0.0f;
            for (int64_t channel = 0; channel < qk_head_size; ++channel) {
                dot += query[query_token * qk_head_size + channel] *
                       ggml_fp16_to_fp32(key[key_token * qk_head_size + channel]);
            }
            const float score =
                dot * actual_scale + ggml_fp16_to_fp32(mask[query_token * key_value_token_count + key_token]);
            scores[key_token] = score;
            max_score         = std::max(max_score, score);
        }

        float sum = 0.0f;
        for (float & score : scores) {
            score = std::exp(score - max_score);
            sum += score;
        }
        for (int64_t channel = 0; channel < actual_value_head_size; ++channel) {
            float weighted_sum = 0.0f;
            for (int64_t key_token = 0; key_token < key_value_token_count; ++key_token) {
                const float probability = scores[key_token] / sum;
                weighted_sum += probability * ggml_fp16_to_fp32(value[key_token * actual_value_head_size + channel]);
            }
            output[query_token * actual_value_head_size + channel] = weighted_sum;
        }
    }
    return output;
}

static ggml_tensor * build_rmsnorm_mul_graph(ggml_context * ctx,
                                             ggml_tensor *  input,
                                             ggml_tensor *  weight,
                                             float          eps = kQwenRmsNormEps) {
    ggml_tensor * rms = ggml_rms_norm(ctx, input, eps);
    REQUIRE(rms != nullptr);
    ggml_tensor * output = ggml_mul(ctx, rms, weight);
    REQUIRE(output != nullptr);
    return output;
}

static ggml_tensor * build_qwen_flash_attention_graph(ggml_context * ctx,
                                                      ggml_tensor *  query,
                                                      ggml_tensor *  key,
                                                      ggml_tensor *  value,
                                                      ggml_tensor *  mask,
                                                      int64_t        head_size = kQwenFlashHeadSize,
                                                      float          scale     = 0.0f) {
    const float   actual_scale = scale == 0.0f ? 1.0f / std::sqrt(static_cast<float>(head_size)) : scale;
    ggml_tensor * output       = ggml_flash_attn_ext(ctx, query, key, value, mask, actual_scale, 0.0f, 0.0f);
    REQUIRE(output != nullptr);
    return output;
}

static ggml_tensor * build_qwen_router_top8_graph(ggml_context * ctx,
                                                  ggml_tensor *  logits,
                                                  ggml_tensor ** route_ids = nullptr) {
    ggml_tensor * probs = ggml_soft_max(ctx, logits);
    REQUIRE(probs != nullptr);
    ggml_tensor * probs_reshaped = ggml_reshape_3d(ctx, probs, 1, logits->ne[0], logits->ne[1]);
    REQUIRE(probs_reshaped != nullptr);
    ggml_tensor * argsort = ggml_argsort(ctx, probs, GGML_SORT_ORDER_DESC);
    REQUIRE(argsort != nullptr);
    ggml_tensor * topk = ggml_view_2d(ctx, argsort, kQwenRouterRouteCount, logits->ne[1], argsort->nb[1], 0);
    REQUIRE(topk != nullptr);
    if (route_ids != nullptr) {
        *route_ids = topk;
    }
    ggml_tensor * selected = ggml_get_rows(ctx, probs_reshaped, topk);
    REQUIRE(selected != nullptr);
    ggml_tensor * selected_reshaped = ggml_reshape_2d(ctx, selected, kQwenRouterRouteCount, logits->ne[1]);
    REQUIRE(selected_reshaped != nullptr);
    ggml_tensor * sum = ggml_sum_rows(ctx, selected_reshaped);
    REQUIRE(sum != nullptr);
    ggml_tensor * clamped_sum = ggml_clamp(ctx, sum, 1.0e-7f, std::numeric_limits<float>::infinity());
    REQUIRE(clamped_sum != nullptr);
    ggml_tensor * normalized = ggml_div(ctx, selected_reshaped, clamped_sum);
    REQUIRE(normalized != nullptr);
    ggml_tensor * output = ggml_reshape_3d(ctx, normalized, 1, kQwenRouterRouteCount, logits->ne[1]);
    REQUIRE(output != nullptr);
    return output;
}

static std::string kernel_name_for_id(uint64_t kernel_id, const std::string & architecture = "gfx1151") {
    const ggml::hrx::KernelResolveResult resolved =
        ggml::hrx::resolve_kernel_definition(ggml::hrx::get_qwen_kernel_corpus(), architecture, kernel_id);
    REQUIRE(resolved.found());
    return ggml::hrx::kernel_definition_name(*resolved.definition);
}

static std::vector<std::string> scheduled_kernel_sequence(
    ggml_cgraph * graph, const ggml::hrx::DispatchTarget & target = { "gfx1151" }) {
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler           scheduler;
    ggml::hrx::DispatchScheduleDiagnostics diagnostics;
    if (!scheduler.schedule_graph(imported.graph, target, &diagnostics)) {
        for (const std::string & error : scheduler.plan().status.errors()) {
            std::fprintf(stderr, "scheduler error: %s\n", error.c_str());
        }
        std::fprintf(stderr, "unsupported: %s\n", diagnostics.unsupported_message.c_str());
        for (const ggml::hrx::DispatchRegistrationAttempt & attempt : diagnostics.match.attempts) {
            std::fprintf(stderr, "  attempt %s matched=%d\n", attempt.name.c_str(), attempt.matched ? 1 : 0);
            if (!attempt.covered_nodes.empty()) {
                std::fprintf(stderr, "    covered:");
                for (size_t node : attempt.covered_nodes) {
                    std::fprintf(stderr, " %zu", node);
                }
                std::fprintf(stderr, "\n");
            }
            for (const std::string & error : attempt.errors) {
                std::fprintf(stderr, "    %s\n", error.c_str());
            }
        }
        std::abort();
    }
    REQUIRE(scheduler.plan().valid());

    std::vector<std::string> names;
    names.reserve(scheduler.plan().dispatches.size());
    for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
        names.push_back(kernel_name_for_id(dispatch.kernel.kernel_id, target.architecture));
    }
    return names;
}

/// Check every weight use, optionally requiring a specific kernel and exact binding count.
static void require_weight_layout(ggml_cgraph * graph, const std::vector<ggml_tensor *> & weights,
                                  const std::string & expected_layout, const ggml::hrx::DispatchTarget & target,
                                  const char * expected_kernel = nullptr, size_t expected_binding_count = 0) {
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, target));
    for (ggml_tensor * weight : weights) {
        const ggml::hrx::Value * value = imported.graph.values().find_tensor(weight);
        REQUIRE(value != nullptr);
        size_t binding_count = 0;
        for (const auto & dispatch : scheduler.plan().dispatches) {
            for (const auto & binding : dispatch.bindings) {
                if (binding.value == value->id) {
                    REQUIRE(binding.layout == expected_layout);
                    if (expected_kernel != nullptr) {
                        REQUIRE(kernel_name_for_id(dispatch.kernel.kernel_id, target.architecture) == expected_kernel);
                    }
                    ++binding_count;
                }
            }
        }
        REQUIRE(binding_count > 0);
        if (expected_binding_count != 0) {
            REQUIRE(binding_count == expected_binding_count);
        }
    }
}

static void require_native_weight_bindings(ggml_cgraph * graph, const std::vector<ggml_tensor *> & weights) {
    for (ggml_tensor * weight : weights) {
        REQUIRE(!ggml_backend_hrx_weight_has_repackable_source(weight));
    }
    require_weight_layout(graph, weights, ggml::hrx::kNativeWeightLayout, { "gfx1151" });
}

static void require_packed_weight_bindings(ggml_cgraph * graph, const std::vector<ggml_tensor *> & weights) {
    for (ggml_tensor * weight : weights) {
        REQUIRE(ggml_backend_hrx_weight_has_repackable_source(weight));
    }
    require_weight_layout(graph, weights, ggml::hrx::kQ4KPackedK256Row64Layout, { "gfx1151" });
}

static ggml::hrx::KernelSpecialization scheduled_kernel_specialization(ggml_cgraph * graph,
                                                                        const char *  kernel_name) {
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
    REQUIRE(scheduler.plan().valid());
    for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
        if (kernel_name_for_id(dispatch.kernel.kernel_id) == kernel_name) {
            return dispatch.kernel;
        }
    }
    REQUIRE(false);
    return {};
}

static size_t producer_index_for_tensor(const ggml::hrx::Graph & graph, const ggml_tensor * tensor) {
    const ggml::hrx::Value * value = graph.values().find_tensor(tensor);
    REQUIRE(value != nullptr);
    const ggml::hrx::GraphNode * producer = graph.index().producer(value->id);
    REQUIRE(producer != nullptr);
    size_t index = 0;
    REQUIRE(graph.index().node_index(producer, index));
    return index;
}

static ggml::hrx::ValueId next_plan_value(const ggml::hrx::Graph & graph, const ggml::hrx::CommandPlan & plan) {
    return ggml::hrx::ValueId(
        static_cast<int32_t>(graph.values().size() + plan.transients.size() + plan.completion_counter_requests.size()));
}

static void append_match_to_plan(ggml::hrx::CommandPlan &   plan,
                                 ggml::hrx::DispatchMatch & match,
                                 std::vector<bool> &        covered_nodes) {
    for (ggml::hrx::Dispatch & dispatch : match.initialization_dispatches) {
        plan.initialization_dispatches.push_back(std::move(dispatch));
    }
    for (ggml::hrx::Dispatch & dispatch : match.dispatches) {
        plan.dispatches.push_back(std::move(dispatch));
    }
    for (ggml::hrx::CommandPlanTransient & transient : match.transients) {
        plan.transients.push_back(std::move(transient));
    }
    for (ggml::hrx::CommandPlanConstantInitialization & initialization : match.constant_initializations) {
        plan.constant_initializations.push_back(std::move(initialization));
    }
    for (ggml::hrx::CommandPlanCompletionCounterRequest & request : match.completion_counter_requests) {
        plan.completion_counter_requests.push_back(std::move(request));
    }
    REQUIRE(plan.metadata.append(std::move(match.metadata), plan.status));
    plan.status.append(match.status);
    for (size_t covered_node : match.covered_nodes) {
        REQUIRE(covered_node < covered_nodes.size());
        REQUIRE(!covered_nodes[covered_node]);
        covered_nodes[covered_node] = true;
    }
}

static void match_dispatch_at_index(const ggml::hrx::Graph &            graph,
                                    const ggml::hrx::DispatchRegistry & registry,
                                    ggml::hrx::CommandPlan &            plan,
                                    std::vector<bool> &                 covered_nodes,
                                    size_t                              root_index,
                                    ggml::hrx::DispatchMatch &          match) {
    REQUIRE(root_index < graph.nodes().size());
    const ggml::hrx::DispatchMatchContext context = {
        graph, &graph.nodes()[root_index], root_index, covered_nodes, plan, next_plan_value(graph, plan), &registry,
    };
    ggml::hrx::DispatchMatchDiagnostics diagnostics;
    if (!registry.match(context, match, &diagnostics)) {
        std::fprintf(stderr, "manual matcher failed for node %zu %s\n", root_index,
                     ggml_op_name(graph.nodes()[root_index].op));
        const ggml::hrx::GraphNode & node = graph.nodes()[root_index];
        for (size_t input_index = 0; input_index < node.inputs.size(); ++input_index) {
            const ggml::hrx::Value * input = graph.values().find(node.inputs[input_index]);
            if (input != nullptr) {
                std::fprintf(stderr,
                             "  input %zu value=%d type=%d ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64
                             "] nb=[%zu,%zu,%zu,%zu]\n",
                             input_index, input->id.value, static_cast<int>(input->type), input->ne[0], input->ne[1],
                             input->ne[2], input->ne[3], input->nb[0], input->nb[1], input->nb[2], input->nb[3]);
            }
        }
        const ggml::hrx::Value * output = graph.values().find(node.output);
        if (output != nullptr) {
            std::fprintf(stderr,
                         "  output value=%d type=%d ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64
                         "] nb=[%zu,%zu,%zu,%zu]\n",
                         output->id.value, static_cast<int>(output->type), output->ne[0], output->ne[1], output->ne[2],
                         output->ne[3], output->nb[0], output->nb[1], output->nb[2], output->nb[3]);
        }
        for (const ggml::hrx::CommandPlanAlternateValue & alternate : plan.metadata.alternate_values()) {
            std::fprintf(stderr, "  alternate graph=%d value=%d type=%d bytes=%zu name=%s\n",
                         alternate.graph_value.value, alternate.alternate_value.value, static_cast<int>(alternate.type),
                         alternate.byte_count, alternate.name.c_str());
        }
        for (const ggml::hrx::DispatchRegistrationAttempt & attempt : diagnostics.attempts) {
            std::fprintf(stderr, "  attempt %s matched=%d\n", attempt.name.c_str(), attempt.matched ? 1 : 0);
            for (const std::string & error : attempt.errors) {
                std::fprintf(stderr, "    %s\n", error.c_str());
            }
        }
        std::abort();
    }
    append_match_to_plan(plan, match, covered_nodes);
    REQUIRE(plan.valid());
}

static void require_kernel_subsequence(const std::vector<std::string> & sequence,
                                       const std::vector<std::string> & expected) {
    size_t sequence_index = 0;
    for (const std::string & name : expected) {
        while (sequence_index < sequence.size() && sequence[sequence_index] != name) {
            ++sequence_index;
        }
        if (sequence_index >= sequence.size()) {
            std::fprintf(stderr, "missing expected kernel: %s\nscheduled kernels:\n", name.c_str());
            for (const std::string & scheduled : sequence) {
                std::fprintf(stderr, "  %s\n", scheduled.c_str());
            }
            std::abort();
        }
        ++sequence_index;
    }
}

static void run_alternate_value_alias_lookup_checks() {
    constexpr int64_t element_count   = 2048;
    const size_t      full_bytes      = ggml_row_size(GGML_TYPE_F32, element_count);
    const size_t      f16_bytes       = ggml_row_size(GGML_TYPE_F16, element_count);
    const size_t      q8_bytes        = ggml_row_size(GGML_TYPE_Q8_1, element_count);
    const size_t      symmetric_bytes = 1536;

    ggml::hrx::Graph       graph;
    ggml::hrx::Status      status;
    ggml::hrx::CommandPlan plan;

    const ggml::hrx::ValueId        root(0);
    const ggml::hrx::ValueId        full_alias(1);
    const ggml::hrx::ValueId        partial_alias(2);
    const ggml::hrx::ValueId        reordered_alias(3);
    const ggml::hrx::ValueId        unrelated_same_storage(4);
    const ggml::hrx::ValueId        different_shape_alias(5);
    const ggml::hrx::ValueId        incompatible_q8_shape_alias(6);
    const ggml::hrx::ValueId        f16_alternate(99);
    const ggml::hrx::ValueId        q8_alternate(100);
    const ggml::hrx::ValueStorageId storage(0);

    status = graph.values().add_snapshot_storage({ storage, root, full_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_test_value(root, storage, root, ggml::hrx::ValueId(), 0, full_bytes, GGML_TYPE_F32, element_count));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_test_value(full_alias, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_test_value(partial_alias, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count / 2));
    REQUIRE(status.success());
    ggml::hrx::Value reordered =
        make_test_value(reordered_alias, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count);
    reordered.contiguous = false;
    status               = graph.values().add_snapshot_value(std::move(reordered));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_test_value(unrelated_same_storage, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count));
    REQUIRE(status.success());
    ggml::hrx::Value different_shape =
        make_test_value(different_shape_alias, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count);
    different_shape.ne = { element_count / 2, 2, 1, 1 };
    different_shape.nb = { sizeof(float), static_cast<size_t>(element_count / 2) * sizeof(float), full_bytes,
                           full_bytes };
    status             = graph.values().add_snapshot_value(std::move(different_shape));
    REQUIRE(status.success());
    ggml::hrx::Value incompatible_q8_shape =
        make_test_value(incompatible_q8_shape_alias, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count);
    incompatible_q8_shape.ne = { 64, element_count / 64, 1, 1 };
    incompatible_q8_shape.nb = { sizeof(float), 64 * sizeof(float), full_bytes, full_bytes };
    status = graph.values().add_snapshot_value(std::move(incompatible_q8_shape));
    REQUIRE(status.success());

    graph.add_node(GGML_OP_RESHAPE, full_alias, { root });
    graph.add_node(GGML_OP_VIEW, partial_alias, { root });
    graph.add_node(GGML_OP_TRANSPOSE, reordered_alias, { root });
    graph.add_node(GGML_OP_CPY, unrelated_same_storage, { root });
    graph.add_node(GGML_OP_RESHAPE, different_shape_alias, { root });
    graph.add_node(GGML_OP_RESHAPE, incompatible_q8_shape_alias, { root });
    status = graph.build_index();
    REQUIRE(status.success());

    REQUIRE(plan.metadata.append_alternate_value({ root, q8_alternate, GGML_TYPE_Q8_1, q8_bytes, "q8" }, status));
    REQUIRE(plan.metadata.append_alternate_value({ root, f16_alternate, GGML_TYPE_F16, f16_bytes, "f16" }, status));
    REQUIRE(plan.metadata.append_alternate_value(
        { root, ggml::hrx::ValueId(104), GGML_TYPE_COUNT, symmetric_bytes, "symmetric-i4" }, status));

    const ggml::hrx::CommandPlanAlternateValue * exact =
        ggml::hrx::find_alternate_value(graph, plan, root, GGML_TYPE_Q8_1, q8_bytes);
    REQUIRE(exact != nullptr);
    REQUIRE(exact->alternate_value == q8_alternate);

    const ggml::hrx::CommandPlanAlternateValue * through_full_alias =
        ggml::hrx::find_alternate_value(graph, plan, full_alias, GGML_TYPE_Q8_1, q8_bytes);
    REQUIRE(through_full_alias != nullptr);
    REQUIRE(through_full_alias->alternate_value == q8_alternate);

    const ggml::hrx::CommandPlanAlternateValue * through_partial_alias =
        ggml::hrx::find_alternate_value(graph, plan, partial_alias, GGML_TYPE_Q8_1, q8_bytes);
    REQUIRE(through_partial_alias == nullptr);

    const ggml::hrx::CommandPlanAlternateValue * through_reordered_alias =
        ggml::hrx::find_alternate_value(graph, plan, reordered_alias, GGML_TYPE_Q8_1, q8_bytes);
    REQUIRE(through_reordered_alias == nullptr);

    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, unrelated_same_storage, GGML_TYPE_Q8_1, q8_bytes) == nullptr);
    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, different_shape_alias, GGML_TYPE_Q8_1, q8_bytes) != nullptr);
    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, incompatible_q8_shape_alias, GGML_TYPE_Q8_1, q8_bytes) ==
            nullptr);

    const ggml::hrx::CommandPlanAlternateValue * f16_exact =
        ggml::hrx::find_alternate_value(graph, plan, root, GGML_TYPE_F16, f16_bytes);
    REQUIRE(f16_exact != nullptr);
    REQUIRE(f16_exact->alternate_value == f16_alternate);
    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, different_shape_alias, GGML_TYPE_F16, f16_bytes) != nullptr);
    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, full_alias, GGML_TYPE_COUNT, symmetric_bytes) != nullptr);
    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, different_shape_alias, GGML_TYPE_COUNT, symmetric_bytes) ==
            nullptr);

    ggml::hrx::Status conflict_status;
    REQUIRE(!plan.metadata.append_alternate_value(
        { root, ggml::hrx::ValueId(101), GGML_TYPE_Q8_1, q8_bytes, "q8-conflict" }, conflict_status));

    ggml::hrx::Status        generated_status;
    const ggml::hrx::ValueId k16_value(102);
    REQUIRE(plan.metadata.append_generated_resource(
        { root, ggml::hrx::GeneratedResourceRole::F16K16Major, k16_value, f16_bytes, {} }, generated_status));
    const ggml::hrx::CommandPlanGeneratedResource * generated_through_alias = ggml::hrx::find_generated_resource(
        graph, plan, full_alias, ggml::hrx::GeneratedResourceRole::F16K16Major, f16_bytes);
    REQUIRE(generated_through_alias != nullptr);
    REQUIRE(generated_through_alias->generated_value == k16_value);
    REQUIRE(ggml::hrx::find_generated_resource(graph, plan, partial_alias,
                                               ggml::hrx::GeneratedResourceRole::F16K16Major, f16_bytes) == nullptr);
    REQUIRE(ggml::hrx::find_generated_resource(graph, plan, reordered_alias,
                                               ggml::hrx::GeneratedResourceRole::F16K16Major, f16_bytes) == nullptr);
    REQUIRE(ggml::hrx::find_generated_resource(graph, plan, different_shape_alias,
                                               ggml::hrx::GeneratedResourceRole::F16K16Major, f16_bytes) == nullptr);
}

static bool publication_accepts_add(const ggml::hrx::DispatchMatchContext &,
                                    const ggml::hrx::GraphNode & consumer,
                                    const ggml::hrx::Value &     input) {
    return consumer.op == GGML_OP_ADD &&
           std::find(consumer.inputs.begin(), consumer.inputs.end(), input.id) != consumer.inputs.end();
}

static bool publication_accepts_mul(const ggml::hrx::DispatchMatchContext &,
                                    const ggml::hrx::GraphNode & consumer,
                                    const ggml::hrx::Value &     input) {
    return consumer.op == GGML_OP_MUL &&
           std::find(consumer.inputs.begin(), consumer.inputs.end(), input.id) != consumer.inputs.end();
}

static bool publication_accepts_mul_output_13(const ggml::hrx::DispatchMatchContext & context,
                                              const ggml::hrx::GraphNode &            consumer,
                                              const ggml::hrx::Value &                input) {
    return consumer.output == ggml::hrx::ValueId(13) && publication_accepts_mul(context, consumer, input);
}

static bool publication_accepts_mul_output_15(const ggml::hrx::DispatchMatchContext & context,
                                              const ggml::hrx::GraphNode &            consumer,
                                              const ggml::hrx::Value &                input) {
    return consumer.output == ggml::hrx::ValueId(15) && publication_accepts_mul(context, consumer, input);
}

static void run_activation_publication_contract_checks() {
    constexpr int64_t row_size  = 2048;
    constexpr int64_t row_count = 2;
    constexpr int64_t elements  = row_size * row_count;
    const size_t      f32_bytes = ggml_row_size(GGML_TYPE_F32, elements);

    auto make_activation = [&](ggml::hrx::ValueId id, ggml::hrx::ValueStorageId storage, ggml::hrx::ValueId root,
                               ggml::hrx::ValueId alias, int64_t element_count = elements) {
        ggml::hrx::Value value = make_test_value(id, storage, root, alias, 0, f32_bytes, GGML_TYPE_F32, element_count);
        if (element_count == elements) {
            value.ne = { row_size, row_count, 1, 1 };
            value.nb = { sizeof(float), static_cast<size_t>(row_size) * sizeof(float), f32_bytes, f32_bytes };
        }
        return value;
    };

    ggml::hrx::Graph         graph;
    ggml::hrx::Status        status;
    const ggml::hrx::ValueId root(0);
    const ggml::hrx::ValueId reshaped(1);
    const ggml::hrx::ValueId partial(2);
    const ggml::hrx::ValueId transposed(3);
    const ggml::hrx::ValueId different_shape(8);
    const ggml::hrx::ValueId incompatible_q8_shape(10);
    const ggml::hrx::ValueId shape_back(12);
    const ggml::hrx::ValueId mismatched_alias_source(14);
    status = graph.values().add_snapshot_storage({ ggml::hrx::ValueStorageId(0), root, f32_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_activation(root, ggml::hrx::ValueStorageId(0), root, ggml::hrx::ValueId()));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(make_activation(reshaped, ggml::hrx::ValueStorageId(0), root, root));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_activation(partial, ggml::hrx::ValueStorageId(0), root, root, elements / 2));
    REQUIRE(status.success());
    ggml::hrx::Value reordered = make_activation(transposed, ggml::hrx::ValueStorageId(0), root, root);
    reordered.contiguous       = false;
    status                     = graph.values().add_snapshot_value(std::move(reordered));
    REQUIRE(status.success());

    for (int32_t value = 4; value < 8; ++value) {
        const ggml::hrx::ValueStorageId storage(value - 3);
        const ggml::hrx::ValueId        id(value);
        status = graph.values().add_snapshot_storage({ storage, id, f32_bytes });
        REQUIRE(status.success());
        status = graph.values().add_snapshot_value(make_activation(id, storage, id, ggml::hrx::ValueId()));
        REQUIRE(status.success());
    }
    ggml::hrx::Value different = make_activation(different_shape, ggml::hrx::ValueStorageId(0), root, root);
    different.ne               = { row_size / 2, row_count * 2, 1, 1 };
    different.nb = { sizeof(float), static_cast<size_t>(row_size / 2) * sizeof(float), f32_bytes, f32_bytes };
    status       = graph.values().add_snapshot_value(std::move(different));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_storage({ ggml::hrx::ValueStorageId(5), ggml::hrx::ValueId(9), f32_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(make_activation(ggml::hrx::ValueId(9), ggml::hrx::ValueStorageId(5),
                                                               ggml::hrx::ValueId(9), ggml::hrx::ValueId()));
    REQUIRE(status.success());
    ggml::hrx::Value incompatible = make_activation(incompatible_q8_shape, ggml::hrx::ValueStorageId(0), root, root);
    incompatible.ne               = { 64, elements / 64, 1, 1 };
    incompatible.nb               = { sizeof(float), 64 * sizeof(float), f32_bytes, f32_bytes };
    status                        = graph.values().add_snapshot_value(std::move(incompatible));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_storage({ ggml::hrx::ValueStorageId(6), ggml::hrx::ValueId(11), f32_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(make_activation(ggml::hrx::ValueId(11), ggml::hrx::ValueStorageId(6),
                                                               ggml::hrx::ValueId(11), ggml::hrx::ValueId()));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_activation(shape_back, ggml::hrx::ValueStorageId(0), root, different_shape));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_storage({ ggml::hrx::ValueStorageId(7), ggml::hrx::ValueId(13), f32_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(make_activation(ggml::hrx::ValueId(13), ggml::hrx::ValueStorageId(7),
                                                               ggml::hrx::ValueId(13), ggml::hrx::ValueId()));
    REQUIRE(status.success());
    ggml::hrx::Value mismatched = make_activation(
        mismatched_alias_source, ggml::hrx::ValueStorageId(0), root, root);
    mismatched.ne = { row_size / 2, row_count * 2, 1, 1 };
    mismatched.nb = { sizeof(float), static_cast<size_t>(row_size / 2) * sizeof(float), f32_bytes, f32_bytes };
    status = graph.values().add_snapshot_value(std::move(mismatched));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_storage({ ggml::hrx::ValueStorageId(8), ggml::hrx::ValueId(15), f32_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(make_activation(ggml::hrx::ValueId(15), ggml::hrx::ValueStorageId(8),
                                                               ggml::hrx::ValueId(15), ggml::hrx::ValueId()));
    REQUIRE(status.success());

    graph.add_node(GGML_OP_RESHAPE, reshaped, { root });
    graph.add_node(GGML_OP_VIEW, partial, { root });
    graph.add_node(GGML_OP_TRANSPOSE, transposed, { root });
    graph.add_node(GGML_OP_ADD, ggml::hrx::ValueId(4), { root, root });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(5), { reshaped, reshaped });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(6), { partial, partial });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(7), { transposed, transposed });
    graph.add_node(GGML_OP_RESHAPE, different_shape, { root });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(9), { different_shape, different_shape });
    graph.add_node(GGML_OP_RESHAPE, incompatible_q8_shape, { root });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(11), { incompatible_q8_shape, incompatible_q8_shape });
    graph.add_node(GGML_OP_RESHAPE, shape_back, { different_shape });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(13), { shape_back, shape_back });
    graph.add_node(GGML_OP_RESHAPE, mismatched_alias_source, { different_shape });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(15), { mismatched_alias_source, mismatched_alias_source });
    status = graph.build_index();
    REQUIRE(status.success());

    ggml::hrx::DispatchRegistryBuilder publication_registry_builder;
    publication_registry_builder.add_activation_consumer({
        "test.q8.mul",
        GGML_OP_MUL,
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationConsumerUse::BandwidthLimited,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_mul,
    });
    publication_registry_builder.add_activation_consumer({
        "test.f16-row.add",
        GGML_OP_ADD,
        ggml::hrx::DispatchActivationInputF16Row,
        ggml::hrx::DispatchActivationConsumerUse::Row,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_add,
    });
    const ggml::hrx::DispatchRegistry publication_registry = publication_registry_builder.build();
    const std::vector<bool>               covered(graph.nodes().size(), false);
    ggml::hrx::CommandPlan                plan;
    const ggml::hrx::DispatchMatchContext context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(100), &publication_registry,
    };
    const ggml::hrx::Value * produced = graph.values().find(root);
    REQUIRE(produced != nullptr);

    const ggml::hrx::CommonActivationPublicationCapabilities direct_only = {
        ggml::hrx::DispatchActivationInputQ8_1X4,
    };
    const ggml::hrx::CommonActivationPublicationPlan direct_only_plan =
        ggml::hrx::common_select_activation_publication_plan(context, *produced, direct_only);
    REQUIRE(!direct_only_plan.matched());
    REQUIRE(direct_only_plan.fallback_reason ==
            ggml::hrx::CommonActivationPublicationFallbackReason::NoQualifiedConsumer);

    const ggml::hrx::CommonActivationPublicationCapabilities q8_capabilities = {
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationInputQ8_1X4,
    };
    const ggml::hrx::CommonActivationPublicationPlan q8_plan =
        ggml::hrx::common_select_activation_publication_plan(context, *produced, q8_capabilities);
    REQUIRE(q8_plan.matched());
    const ggml::hrx::CommonActivationPublicationDemand q8_demand = q8_plan.preferred();
    REQUIRE(q8_demand.format == ggml::hrx::CommonActivationPublicationFormat::Q8_1X4);
    REQUIRE(q8_demand.consumer_value->id == reshaped);
    REQUIRE(q8_demand.alias_depth == 1);
    REQUIRE(q8_demand.mixed_fanout);

    const ggml::hrx::CommonActivationPublicationCapabilities f16_capabilities = {
        ggml::hrx::DispatchActivationInputF16Row,
    };
    const ggml::hrx::CommonActivationPublicationPlan f16_plan =
        ggml::hrx::common_select_activation_publication_plan(context, *produced, f16_capabilities);
    REQUIRE(f16_plan.matched());
    const ggml::hrx::CommonActivationPublicationDemand f16_demand = f16_plan.preferred();
    REQUIRE(f16_demand.format == ggml::hrx::CommonActivationPublicationFormat::F16Row);
    REQUIRE(f16_demand.consumer_value->id == root);
    REQUIRE(f16_demand.alias_depth == 0);
    REQUIRE(f16_demand.mixed_fanout);

    ggml::hrx::DispatchRegistryBuilder direct_k16_registry_builder;
    direct_k16_registry_builder.add_activation_consumer({
        "test.k16.mul",
        GGML_OP_MUL,
        ggml::hrx::DispatchActivationInputF16K16Major,
        ggml::hrx::DispatchActivationConsumerUse::Tiled,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_mul,
    });
    const ggml::hrx::DispatchRegistry direct_k16_registry = direct_k16_registry_builder.build();
    const ggml::hrx::DispatchMatchContext direct_k16_context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(100), &direct_k16_registry,
    };
    const ggml::hrx::CommonActivationPublicationCapabilities mixed_alias_capabilities = {
        ggml::hrx::DispatchActivationInputQ8_1X4 | ggml::hrx::DispatchActivationInputF16K16Major,
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationProducerRequirementNone,
    };
    const ggml::hrx::CommonActivationPublicationDemand direct_k16_through_q8_alias =
        ggml::hrx::common_select_activation_publication_plan(
            direct_k16_context, *produced, mixed_alias_capabilities).publications.front();
    REQUIRE(!direct_k16_through_q8_alias.matched());

    ggml::hrx::DispatchRegistryBuilder shape_back_registry_builder;
    shape_back_registry_builder.add_activation_consumer({
        "test.k16.shape-back",
        GGML_OP_MUL,
        ggml::hrx::DispatchActivationInputF16K16Major,
        ggml::hrx::DispatchActivationConsumerUse::Tiled,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_mul_output_13,
    });
    const ggml::hrx::DispatchRegistry shape_back_registry = shape_back_registry_builder.build();
    const ggml::hrx::DispatchMatchContext shape_back_context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(100), &shape_back_registry,
    };
    REQUIRE(!ggml::hrx::common_select_activation_publication_plan(
                 shape_back_context, *produced, mixed_alias_capabilities).matched());

    ggml::hrx::CommonActivationPublicationCapabilities multiple_capabilities = {
        ggml::hrx::DispatchActivationInputQ8_1X4 | ggml::hrx::DispatchActivationInputF16Row,
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchActivationInputQ8_1X4 | ggml::hrx::DispatchActivationInputF16Row,
    };
    ggml::hrx::DispatchRegistryBuilder mismatched_alias_registry_builder;
    mismatched_alias_registry_builder.add_activation_consumer({
        "test.q8.mismatched-alias-source",
        GGML_OP_MUL,
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationConsumerUse::BandwidthLimited,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_mul_output_15,
    });
    const ggml::hrx::DispatchRegistry mismatched_alias_registry = mismatched_alias_registry_builder.build();
    const ggml::hrx::DispatchMatchContext mismatched_alias_context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(100), &mismatched_alias_registry,
    };
    REQUIRE(!ggml::hrx::common_select_activation_publication_plan(
                 mismatched_alias_context, *produced, multiple_capabilities).matched());

    const ggml::hrx::CommonActivationPublicationPlan multiple_plan =
        ggml::hrx::common_select_activation_publication_plan(context, *produced, multiple_capabilities);
    REQUIRE(multiple_plan.publication_count == 2);
    REQUIRE(multiple_plan.publications[0].format == ggml::hrx::CommonActivationPublicationFormat::Q8_1X4);
    REQUIRE(multiple_plan.publications[1].format == ggml::hrx::CommonActivationPublicationFormat::F16Row);
    ggml::hrx::DispatchRegistryBuilder q8_only_registry_builder;
    q8_only_registry_builder.add_activation_consumer({
        "test.q8.only",
        GGML_OP_MUL,
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationConsumerUse::BandwidthLimited,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_mul,
    });
    const ggml::hrx::DispatchRegistry q8_only_registry = q8_only_registry_builder.build();
    const ggml::hrx::DispatchMatchContext q8_only_context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(100), &q8_only_registry,
    };
    const ggml::hrx::CommonActivationPublicationPlan companion_plan =
        ggml::hrx::common_select_activation_publication_plan(q8_only_context, *produced, multiple_capabilities);
    REQUIRE(companion_plan.publication_count == 2);
    REQUIRE(companion_plan.publications[0].format == ggml::hrx::CommonActivationPublicationFormat::Q8_1X4);
    REQUIRE(companion_plan.publications[1].format == ggml::hrx::CommonActivationPublicationFormat::F16Row);
    REQUIRE(companion_plan.publications[1].consumer == companion_plan.publications[0].consumer);
    multiple_capabilities.co_publication_formats = ggml::hrx::DispatchActivationInputNone;
    REQUIRE(ggml::hrx::common_select_activation_publication_plan(context, *produced, multiple_capabilities)
                .publication_count == 1);

    const ggml::hrx::CommonActivationPublicationCapabilities disabled_capabilities;
    const ggml::hrx::CommonActivationPublicationPlan disabled_plan =
        ggml::hrx::common_select_activation_publication_plan(context, *produced, disabled_capabilities);
    REQUIRE(!disabled_plan.matched());
    REQUIRE(disabled_plan.fallback_reason ==
            ggml::hrx::CommonActivationPublicationFallbackReason::NoEnabledCandidates);

    ggml::hrx::DispatchMatch match;
    match.completion_counter_requests.push_back({ ggml::hrx::ValueId(100), "existing.counter", 1 });
    const ggml::hrx::CommonActivationPublicationDemand symmetric_demand = {
        ggml::hrx::CommonActivationPublicationFormat::SymmetricI4K32,
        produced,
        &graph.nodes()[3],
    };
    ggml::hrx::CommonActivationPublication symmetric;
    ggml::hrx::CommonActivationPublication q8;
    ggml::hrx::CommonActivationPublication f16;
    ggml::hrx::CommonActivationPublication k16;
    REQUIRE(ggml::hrx::common_reserve_activation_publication(context, match, *produced, symmetric_demand,
                                                             "test.symmetric_i4", symmetric));
    REQUIRE(ggml::hrx::common_append_activation_publication(match, symmetric, "test.symmetric_i4"));
    REQUIRE(ggml::hrx::common_reserve_activation_publication(context, match, *produced, q8_demand, "test.q8", q8));
    REQUIRE(ggml::hrx::common_append_activation_publication(match, q8, "test.q8"));
    REQUIRE(ggml::hrx::common_reserve_activation_publication(context, match, *produced, f16_demand, "test.f16", f16));
    REQUIRE(ggml::hrx::common_append_activation_publication(match, f16, "test.f16"));
    const ggml::hrx::CommonActivationPublicationDemand k16_demand = {
        ggml::hrx::CommonActivationPublicationFormat::F16K16Major,
        q8_demand.consumer_value,
        q8_demand.consumer,
    };
    REQUIRE(ggml::hrx::common_reserve_activation_publication(context, match, *produced, k16_demand, "test.k16", k16));
    REQUIRE(ggml::hrx::common_append_activation_publication(match, k16, "test.k16"));

    ggml::hrx::DispatchMatch              invalid_id_match;
    const ggml::hrx::DispatchMatchContext invalid_id_context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(-1),
    };
    ggml::hrx::CommonActivationPublication invalid_id_publication;
    REQUIRE(!ggml::hrx::common_reserve_activation_publication(invalid_id_context, invalid_id_match, *produced,
                                                              f16_demand, "test.invalid_id", invalid_id_publication));
    REQUIRE(invalid_id_match.transients.empty());

    ggml::hrx::DispatchMatch conflict_match;
    REQUIRE(ggml::hrx::common_append_activation_publication(conflict_match, q8, "test.q8"));
    ggml::hrx::CommonActivationPublication conflicting_q8 = q8;
    conflicting_q8.alternate_value                        = ggml::hrx::ValueId(200);
    REQUIRE(!ggml::hrx::common_append_activation_publication(conflict_match, conflicting_q8, "test.q8.conflict"));
    REQUIRE(!conflict_match.status.success());

    REQUIRE(match.status.success());
    REQUIRE(match.transients.size() == 4);
    REQUIRE(symmetric.alternate_value == ggml::hrx::ValueId(101));
    REQUIRE(q8.alternate_value == ggml::hrx::ValueId(102));
    REQUIRE(f16.alternate_value == ggml::hrx::ValueId(103));
    REQUIRE(k16.alternate_value == ggml::hrx::ValueId(104));
    REQUIRE(symmetric.payload_bytes == static_cast<size_t>(elements) / 2);
    REQUIRE(symmetric.scales_offset % 256 == 0);
    REQUIRE(symmetric.sums_offset % 256 == 0);
    REQUIRE(q8.byte_count == static_cast<size_t>(row_count) * ggml_row_size(GGML_TYPE_Q8_1, row_size));
    REQUIRE(f16.byte_count == static_cast<size_t>(elements) * sizeof(ggml_fp16_t));
    REQUIRE(symmetric.binding(symmetric.scales_offset, symmetric.scales_bytes).value == symmetric.alternate_value);

    ggml::hrx::CommandPlan recorded;
    recorded.metadata = std::move(match.metadata);
    const std::vector<ggml::hrx::CommandPlanActivationPublicationDiagnostic> & diagnostics =
        recorded.metadata.activation_publication_diagnostics();
    REQUIRE(diagnostics.size() == 4);
    REQUIRE(diagnostics[1].source_value == root);
    REQUIRE(diagnostics[1].alternate_value == q8.alternate_value);
    REQUIRE(diagnostics[1].consumer_value == reshaped);
    REQUIRE(diagnostics[1].requested_format == "q8-1-x4");
    REQUIRE(diagnostics[1].publication_name == "test.q8");
    REQUIRE(diagnostics[1].publication_stage == "published");
    REQUIRE(diagnostics[1].fallback_reason == "none");
    REQUIRE(diagnostics[1].alias_depth == 1);
    REQUIRE(diagnostics[1].mixed_fanout);
    REQUIRE(ggml::hrx::find_alternate_value(graph, recorded, reshaped, GGML_TYPE_Q8_1, q8.byte_count) != nullptr);
    REQUIRE(ggml::hrx::find_alternate_value(graph, recorded, reshaped, GGML_TYPE_F16, f16.byte_count) != nullptr);
    REQUIRE(ggml::hrx::find_generated_resource(graph, recorded, reshaped, ggml::hrx::GeneratedResourceRole::F16K16Major,
                                               k16.byte_count) != nullptr);
}

static std::vector<float> make_pattern_f32(size_t element_count, int seed, float scale = 0.01f) {
    std::vector<float> data(element_count);
    for (size_t i = 0; i < element_count; ++i) {
        const int value = static_cast<int>((i * 17 + static_cast<size_t>(seed) * 29) % 97) - 48;
        data[i]         = static_cast<float>(value) * scale;
    }
    return data;
}

static std::vector<float> make_gemma_scaled_embedding_input(int64_t hidden_size, int64_t token_count) {
    std::vector<float> data            = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 29, 0.0005f);
    const float        embedding_scale = std::sqrt(static_cast<float>(hidden_size));
    for (float & value : data) {
        value *= embedding_scale;
    }
    return data;
}

static std::vector<int32_t> make_i32_mod_data(size_t element_count, int32_t modulo) {
    std::vector<int32_t> data(element_count);
    for (size_t i = 0; i < element_count; ++i) {
        data[i] = static_cast<int32_t>(i % static_cast<size_t>(modulo));
    }
    return data;
}

static std::vector<int64_t> make_i64_mod_data(size_t element_count, int64_t modulo) {
    std::vector<int64_t> data(element_count);
    for (size_t i = 0; i < element_count; ++i) {
        data[i] = static_cast<int64_t>(i % static_cast<size_t>(modulo));
    }
    return data;
}

static std::vector<ggml_fp16_t> make_pattern_f16(size_t element_count, int seed, float scale = 0.01f) {
    const std::vector<float> f32 = make_pattern_f32(element_count, seed, scale);
    std::vector<ggml_fp16_t> data(element_count);
    for (size_t i = 0; i < element_count; ++i) {
        data[i] = ggml_fp32_to_fp16(f32[i]);
    }
    return data;
}

static std::vector<uint8_t> make_quantized_rows(ggml_type type, int64_t row_length, int64_t row_count, int seed) {
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    REQUIRE(traits != nullptr);
    ggml_quantize_init(type);
    const size_t         row_size = ggml_row_size(type, row_length);
    std::vector<uint8_t> data(static_cast<size_t>(row_count) * row_size);
    if (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS) {
        std::vector<float> source(static_cast<size_t>(row_length * row_count));
        std::vector<float> importance(static_cast<size_t>(row_length), 1.0f);
        for (int64_t r = 0; r < row_count; ++r) {
            for (int64_t c = 0; c < row_length; ++c) {
                const int value = static_cast<int>((r * 13 + c * 7 + seed * 31) % 101) - 50;
                source[static_cast<size_t>(r * row_length + c)] = static_cast<float>(value) * 0.005f;
            }
        }
        const size_t bytes_written = type == GGML_TYPE_IQ2_XXS ?
                                         quantize_iq2_xxs(source.data(), data.data(), row_count, row_length,
                                                          importance.data()) :
                                         quantize_iq2_xs(source.data(), data.data(), row_count, row_length,
                                                         importance.data());
        REQUIRE(bytes_written == data.size());
        return data;
    }
    REQUIRE(traits->from_float_ref != nullptr);
    std::vector<float>   row(static_cast<size_t>(row_length));
    for (int64_t r = 0; r < row_count; ++r) {
        for (int64_t c = 0; c < row_length; ++c) {
            const int value             = static_cast<int>((r * 13 + c * 7 + seed * 31) % 101) - 50;
            row[static_cast<size_t>(c)] = static_cast<float>(value) * 0.005f;
        }
        traits->from_float_ref(row.data(), data.data() + static_cast<size_t>(r) * row_size, row_length);
    }
    return data;
}

static std::vector<uint8_t> make_q2_k_pattern_rows(int64_t row_length, int64_t row_count) {
    REQUIRE(row_length % QK_K == 0);
    std::vector<block_q2_K> blocks(static_cast<size_t>(row_length * row_count / QK_K));
    for (size_t block_index = 0; block_index < blocks.size(); ++block_index) {
        block_q2_K & block = blocks[block_index];
        for (int scale = 0; scale < QK_K / 16; ++scale) {
            const uint8_t d = static_cast<uint8_t>(1 + (block_index * 3 + scale * 5) % 15);
            const uint8_t m = static_cast<uint8_t>((block_index * 7 + scale * 11) % 16);
            block.scales[scale] = static_cast<uint8_t>(d | (m << 4));
        }
        for (int code = 0; code < QK_K / 4; ++code) {
            block.qs[code] = static_cast<uint8_t>(block_index * 29 + code * 37);
        }
        block.d    = ggml_fp32_to_fp16(0.0078125f);
        block.dmin = ggml_fp32_to_fp16(0.00390625f);
    }
    std::vector<uint8_t> bytes(blocks.size() * sizeof(block_q2_K));
    std::memcpy(bytes.data(), blocks.data(), bytes.size());
    return bytes;
}

static std::vector<uint8_t> make_iq1_rows(ggml_type type, int64_t row_length, int64_t row_count, int seed) {
    REQUIRE(type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M);
    REQUIRE(row_length % 256 == 0);
    const size_t row_size   = ggml_row_size(type, row_length);
    const size_t block_size = type == GGML_TYPE_IQ1_S ? 50 : 56;
    REQUIRE(row_size == static_cast<size_t>(row_length / 256) * block_size);
    std::vector<uint8_t> data(static_cast<size_t>(row_count) * row_size);
    for (int64_t row = 0; row < row_count; ++row) {
        uint8_t * row_data = data.data() + static_cast<size_t>(row) * row_size;
        for (int64_t block = 0; block < row_length / 256; ++block) {
            uint8_t * dst = row_data + static_cast<size_t>(block) * block_size;
            if (type == GGML_TYPE_IQ1_S) {
                const ggml_fp16_t d = ggml_fp32_to_fp16(0.015625f);
                std::memcpy(dst, &d, sizeof(d));
                for (int i = 0; i < 32; ++i) {
                    dst[2 + i] = static_cast<uint8_t>((row * 13 + block * 29 + i * 37 + seed) & 0xff);
                }
                for (int group = 0; group < 8; ++group) {
                    uint16_t qh = 0;
                    for (int entry = 0; entry < 4; ++entry) {
                        qh |= static_cast<uint16_t>(((row + block + group + entry + seed) & 7) << (3 * entry));
                    }
                    qh |= static_cast<uint16_t>(((row + block + group) & 7) << 12);
                    qh |= static_cast<uint16_t>(((row + group) & 1) << 15);
                    std::memcpy(dst + 34 + 2 * group, &qh, sizeof(qh));
                }
            } else {
                for (int i = 0; i < 32; ++i) {
                    dst[i] = static_cast<uint8_t>((row * 17 + block * 31 + i * 41 + seed) & 0xff);
                }
                for (int i = 0; i < 16; ++i) {
                    const uint8_t low  = static_cast<uint8_t>((row + block + i + seed) & 7);
                    const uint8_t high = static_cast<uint8_t>((row + block + i + seed + 3) & 7);
                    dst[32 + i] = static_cast<uint8_t>(low | ((i & 1) ? 0x08 : 0) | (high << 4) |
                                                        ((i & 2) ? 0x80 : 0));
                }
                const uint16_t base_bits = ggml_fp32_to_fp16(0.015625f);
                for (int word = 0; word < 4; ++word) {
                    const uint16_t local_scales = static_cast<uint16_t>(1 | (2 << 3) | (3 << 6) | (4 << 9));
                    const uint16_t base_nibble  = static_cast<uint16_t>((base_bits >> (4 * word)) & 0xf);
                    const uint16_t scales       = static_cast<uint16_t>(local_scales | (base_nibble << 12));
                    std::memcpy(dst + 48 + 2 * word, &scales, sizeof(scales));
                }
            }
        }
    }
    return data;
}

static std::vector<uint8_t> make_matmul_weight_bytes(ggml_type type, int64_t row_length, int64_t row_count, int seed) {
    if (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) {
        return make_iq1_rows(type, row_length, row_count, seed);
    }
    if (type == GGML_TYPE_F32) {
        (void) seed;
        const std::vector<float> weights(static_cast<size_t>(row_length * row_count), 0.00390625f);
        std::vector<uint8_t>     bytes(weights.size() * sizeof(float));
        std::memcpy(bytes.data(), weights.data(), bytes.size());
        return bytes;
    }

    if (type == GGML_TYPE_F16) {
        (void) seed;
        const std::vector<ggml_fp16_t> weights(static_cast<size_t>(row_length * row_count),
                                               ggml_fp32_to_fp16(0.00390625f));
        std::vector<uint8_t>           bytes(weights.size() * sizeof(ggml_fp16_t));
        std::memcpy(bytes.data(), weights.data(), bytes.size());
        return bytes;
    }

    if (type == GGML_TYPE_BF16) {
        (void) seed;
        const std::vector<ggml_bf16_t> weights(static_cast<size_t>(row_length * row_count),
                                               ggml_fp32_to_bf16(0.00390625f));
        std::vector<uint8_t>           bytes(weights.size() * sizeof(ggml_bf16_t));
        std::memcpy(bytes.data(), weights.data(), bytes.size());
        return bytes;
    }

    return make_quantized_rows(type, row_length, row_count, seed);
}

static void set_tensor_bytes(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t byte_count) {
    REQUIRE(tensor != nullptr);
    REQUIRE(ggml_nbytes(tensor) == byte_count);
    ggml_backend_tensor_set(tensor, data, 0, byte_count);
    ggml_backend_synchronize(backend);
}

static void set_tensor_pair_bytes(ggml_backend_t cpu_backend,
                                  ggml_tensor *  cpu_tensor,
                                  ggml_backend_t hrx_backend,
                                  ggml_tensor *  hrx_tensor,
                                  const void *   data,
                                  size_t         byte_count) {
    set_tensor_bytes(cpu_backend, cpu_tensor, data, byte_count);
    set_tensor_bytes(hrx_backend, hrx_tensor, data, byte_count);
}

static std::vector<float> get_f32_tensor(ggml_backend_t backend, ggml_tensor * tensor) {
    REQUIRE(tensor != nullptr);
    const size_t       element_count = static_cast<size_t>(ggml_nelements(tensor));
    std::vector<float> data(element_count);
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, data.data(), 0, data.size() * sizeof(float));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> f16(element_count);
        ggml_backend_tensor_get(tensor, f16.data(), 0, f16.size() * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < element_count; ++i) {
            data[i] = ggml_fp16_to_fp32(f16[i]);
        }
    } else {
        REQUIRE(false);
    }
    ggml_backend_synchronize(backend);
    return data;
}

static void require_close(const std::vector<float> & actual,
                          const std::vector<float> & expected,
                          float                      abs_tolerance,
                          float                      rel_tolerance = 0.0f) {
    REQUIRE(actual.size() == expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff    = std::fabs(actual[i] - expected[i]);
        const float allowed = abs_tolerance + rel_tolerance * std::fabs(expected[i]);
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) || diff > allowed) {
            std::fprintf(stderr, "value mismatch at %zu: actual=%g expected=%g diff=%g allowed=%g\n", i, actual[i],
                         expected[i], diff, allowed);
            std::abort();
        }
    }
}

static ggml_backend_t init_cpu_backend() {
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    REQUIRE(backend != nullptr);
    return backend;
}

struct AttentionPostprocessGraph {
    ggml_tensor * input               = nullptr;
    ggml_tensor * hidden_state        = nullptr;
    ggml_tensor * attention_weight    = nullptr;
    ggml_tensor * query_weight        = nullptr;
    ggml_tensor * key_weight          = nullptr;
    ggml_tensor * value_weight        = nullptr;
    ggml_tensor * query_norm_weight   = nullptr;
    ggml_tensor * key_norm_weight     = nullptr;
    ggml_tensor * positions           = nullptr;
    ggml_tensor * freq_factors        = nullptr;
    ggml_tensor * key_cache           = nullptr;
    ggml_tensor * value_cache         = nullptr;
    ggml_tensor * key_cache_indices   = nullptr;
    ggml_tensor * value_cache_indices = nullptr;
    ggml_tensor * attention_mask      = nullptr;
    ggml_tensor * query_reshape       = nullptr;
    ggml_tensor * query_output        = nullptr;
    ggml_tensor * key_output          = nullptr;
    ggml_tensor * value_output        = nullptr;
};

static AttentionPostprocessGraph build_attention_postprocess_graph(ggml_context * ctx,
                                                                   int64_t        token_count,
                                                                   int64_t        query_head_count,
                                                                   int64_t        key_value_head_count,
                                                                   int64_t        cache_row_count,
                                                                   bool           explicit_factors = true,
                                                                   ggml_type      value_type = GGML_TYPE_Q6_K) {
    AttentionPostprocessGraph graph;
    const int64_t             query_size     = query_head_count * kQwenFlashHeadSize;
    const int64_t             key_value_size = key_value_head_count * kQwenFlashHeadSize;

    graph.input        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, token_count);
    graph.query_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, kQwenHiddenSize, query_size);
    graph.key_weight   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, kQwenHiddenSize, key_value_size);
    graph.value_weight = ggml_new_tensor_2d(ctx, value_type, kQwenHiddenSize, key_value_size);
    REQUIRE(graph.input != nullptr);
    REQUIRE(graph.query_weight != nullptr);
    REQUIRE(graph.key_weight != nullptr);
    REQUIRE(graph.value_weight != nullptr);

    ggml_tensor * query_raw = ggml_mul_mat(ctx, graph.query_weight, graph.input);
    ggml_tensor * key_raw   = ggml_mul_mat(ctx, graph.key_weight, graph.input);
    ggml_tensor * value_raw = ggml_mul_mat(ctx, graph.value_weight, graph.input);
    REQUIRE(query_raw != nullptr);
    REQUIRE(key_raw != nullptr);
    REQUIRE(value_raw != nullptr);

    ggml_tensor * query_reshape = ggml_reshape_3d(ctx, query_raw, kQwenFlashHeadSize, query_head_count, token_count);
    ggml_tensor * key_reshape   = ggml_reshape_3d(ctx, key_raw, kQwenFlashHeadSize, key_value_head_count, token_count);
    ggml_tensor * value_reshape =
        ggml_reshape_3d(ctx, value_raw, kQwenFlashHeadSize, key_value_head_count, token_count);
    REQUIRE(query_reshape != nullptr);
    REQUIRE(key_reshape != nullptr);
    REQUIRE(value_reshape != nullptr);
    graph.query_reshape = query_reshape;

    graph.query_norm_weight   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize);
    graph.key_norm_weight     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize);
    graph.positions           = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, token_count);
    graph.freq_factors        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize / 2);
    REQUIRE(graph.query_norm_weight != nullptr);
    REQUIRE(graph.key_norm_weight != nullptr);
    REQUIRE(graph.positions != nullptr);
    REQUIRE(graph.freq_factors != nullptr);

    ggml_tensor * query_norm = ggml_rms_norm(ctx, query_reshape, kQwenRmsNormEps);
    ggml_tensor * query_mul  = ggml_mul(ctx, query_norm, graph.query_norm_weight);
    REQUIRE(query_norm != nullptr);
    REQUIRE(query_mul != nullptr);
    graph.query_output = ggml_rope_ext(ctx, query_mul, graph.positions,
                                       explicit_factors ? graph.freq_factors : nullptr, kQwenFlashHeadSize,
                                       GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    REQUIRE(graph.query_output != nullptr);

    ggml_tensor * key_norm = ggml_rms_norm(ctx, key_reshape, kQwenRmsNormEps);
    ggml_tensor * key_mul  = ggml_mul(ctx, key_norm, graph.key_norm_weight);
    REQUIRE(key_norm != nullptr);
    REQUIRE(key_mul != nullptr);
    ggml_tensor * key_rope = ggml_rope_ext(ctx, key_mul, graph.positions,
                                           explicit_factors ? graph.freq_factors : nullptr, kQwenFlashHeadSize,
                                           GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    REQUIRE(key_rope != nullptr);

    ggml_tensor * key_cache_rows   = ggml_reshape_2d(ctx, key_rope, key_value_size, token_count);
    ggml_tensor * value_cache_rows = ggml_reshape_2d(ctx, value_reshape, key_value_size, token_count);
    REQUIRE(key_cache_rows != nullptr);
    REQUIRE(value_cache_rows != nullptr);

    graph.key_cache           = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_value_size, cache_row_count);
    graph.value_cache         = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_value_size, cache_row_count);
    graph.key_cache_indices   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, token_count);
    graph.value_cache_indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, token_count);
    REQUIRE(graph.key_cache != nullptr);
    REQUIRE(graph.value_cache != nullptr);
    REQUIRE(graph.key_cache_indices != nullptr);
    REQUIRE(graph.value_cache_indices != nullptr);

    graph.key_output   = ggml_set_rows(ctx, graph.key_cache, key_cache_rows, graph.key_cache_indices);
    graph.value_output = ggml_set_rows(ctx, graph.value_cache, value_cache_rows, graph.value_cache_indices);
    REQUIRE(graph.key_output != nullptr);
    REQUIRE(graph.value_output != nullptr);
    return graph;
}

static ggml_tensor * append_qwen_full_cache_flash_attention_consumer(ggml_context *              ctx,
                                                                     AttentionPostprocessGraph & graph,
                                                                     int64_t                     token_count,
                                                                     int64_t                     query_head_count,
                                                                     int64_t                     key_value_head_count,
                                                                     int64_t                     cache_row_count) {
    ggml_tensor * query_layout =
        ggml_reshape_3d(ctx, graph.query_output, kQwenFlashHeadSize, query_head_count, token_count);
    ggml_tensor * query_permute = ggml_permute(ctx, query_layout, 0, 2, 1, 3);
    ggml_tensor * key_cache_layout =
        ggml_reshape_3d(ctx, graph.key_cache, kQwenFlashHeadSize, key_value_head_count, cache_row_count);
    ggml_tensor * key_permute = ggml_permute(ctx, key_cache_layout, 0, 2, 1, 3);
    ggml_tensor * value_cache_layout =
        ggml_reshape_3d(ctx, graph.value_cache, kQwenFlashHeadSize, key_value_head_count, cache_row_count);
    ggml_tensor * value_permute = ggml_permute(ctx, value_cache_layout, 0, 2, 1, 3);
    graph.attention_mask        = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cache_row_count, token_count);
    REQUIRE(query_layout != nullptr);
    REQUIRE(query_permute != nullptr);
    REQUIRE(key_cache_layout != nullptr);
    REQUIRE(key_permute != nullptr);
    REQUIRE(value_cache_layout != nullptr);
    REQUIRE(value_permute != nullptr);
    REQUIRE(graph.attention_mask != nullptr);
    return build_qwen_flash_attention_graph(ctx, query_permute, key_permute, value_permute, graph.attention_mask);
}

struct QwenFlashAttentionLayoutGraph {
    ggml_tensor * query  = nullptr;
    ggml_tensor * key    = nullptr;
    ggml_tensor * value  = nullptr;
    ggml_tensor * mask   = nullptr;
    ggml_tensor * output = nullptr;
};

static QwenFlashAttentionLayoutGraph build_qwen_flash_attention_layout_graph(
    ggml_context * ctx,
    int64_t        query_token_count,
    int64_t        key_value_token_count,
    int64_t        qk_head_size    = kQwenFlashHeadSize,
    int64_t        value_head_size = kQwenFlashHeadSize,
    float          scale           = 0.0f) {
    QwenFlashAttentionLayoutGraph graph;
    constexpr int64_t             query_head_count     = 32;
    constexpr int64_t             key_value_head_count = 4;

    ggml_tensor * query_storage =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, qk_head_size, query_head_count, query_token_count);
    ggml_tensor * key_storage =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F16, qk_head_size, key_value_head_count, key_value_token_count);
    ggml_tensor * value_storage =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F16, value_head_size, key_value_head_count, key_value_token_count);
    REQUIRE(query_storage != nullptr);
    REQUIRE(key_storage != nullptr);
    REQUIRE(value_storage != nullptr);

    graph.query = ggml_permute(ctx, query_storage, 0, 2, 1, 3);
    graph.key   = ggml_permute(ctx, key_storage, 0, 2, 1, 3);
    graph.value = ggml_permute(ctx, value_storage, 0, 2, 1, 3);
    graph.mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_value_token_count, query_token_count);
    REQUIRE(graph.query != nullptr);
    REQUIRE(graph.key != nullptr);
    REQUIRE(graph.value != nullptr);
    REQUIRE(graph.mask != nullptr);

    graph.output =
        build_qwen_flash_attention_graph(ctx, graph.query, graph.key, graph.value, graph.mask, qk_head_size, scale);
    return graph;
}

static AttentionPostprocessGraph build_decode_attention_qkv_graph(ggml_context * ctx,
                                                                 ggml_type value_type = GGML_TYPE_Q6_K,
                                                                 bool key_alias = false) {
    constexpr int64_t         token_count          = 1;
    constexpr int64_t         query_head_count     = 32;
    constexpr int64_t         key_value_head_count = 4;
    constexpr int64_t         cache_row_count      = 1024;
    AttentionPostprocessGraph graph =
        build_attention_postprocess_graph(ctx, token_count, query_head_count, key_value_head_count, cache_row_count,
                                          true, value_type);
    if (key_alias) {
        graph.key_weight = ggml_view_2d(ctx, graph.key_weight, kQwenHiddenSize,
                                       key_value_head_count * kQwenFlashHeadSize, graph.key_weight->nb[1], 0);
        REQUIRE(graph.key_weight != nullptr);
    }

    graph.hidden_state     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, token_count);
    graph.attention_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
    REQUIRE(graph.hidden_state != nullptr);
    REQUIRE(graph.attention_weight != nullptr);
    ggml_tensor * attention_rms = ggml_rms_norm(ctx, graph.hidden_state, kQwenRmsNormEps);
    REQUIRE(attention_rms != nullptr);
    graph.input = ggml_mul(ctx, attention_rms, graph.attention_weight);
    REQUIRE(graph.input != nullptr);

    const int64_t key_value_size = key_value_head_count * kQwenFlashHeadSize;
    ggml_tensor * query_raw      = ggml_mul_mat(ctx, graph.query_weight, graph.input);
    ggml_tensor * key_raw        = ggml_mul_mat(ctx, graph.key_weight, graph.input);
    ggml_tensor * value_raw      = ggml_mul_mat(ctx, graph.value_weight, graph.input);
    REQUIRE(query_raw != nullptr);
    REQUIRE(key_raw != nullptr);
    REQUIRE(value_raw != nullptr);

    ggml_tensor * query_reshape = ggml_reshape_3d(ctx, query_raw, kQwenFlashHeadSize, query_head_count, token_count);
    ggml_tensor * key_reshape   = ggml_reshape_3d(ctx, key_raw, kQwenFlashHeadSize, key_value_head_count, token_count);
    ggml_tensor * value_reshape =
        ggml_reshape_3d(ctx, value_raw, kQwenFlashHeadSize, key_value_head_count, token_count);
    REQUIRE(query_reshape != nullptr);
    REQUIRE(key_reshape != nullptr);
    REQUIRE(value_reshape != nullptr);

    ggml_tensor * query_norm = ggml_rms_norm(ctx, query_reshape, kQwenRmsNormEps);
    ggml_tensor * query_mul  = ggml_mul(ctx, query_norm, graph.query_norm_weight);
    REQUIRE(query_norm != nullptr);
    REQUIRE(query_mul != nullptr);
    graph.query_output = ggml_rope_ext(ctx, query_mul, graph.positions, graph.freq_factors, kQwenFlashHeadSize,
                                       GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    REQUIRE(graph.query_output != nullptr);

    ggml_tensor * key_norm = ggml_rms_norm(ctx, key_reshape, kQwenRmsNormEps);
    ggml_tensor * key_mul  = ggml_mul(ctx, key_norm, graph.key_norm_weight);
    REQUIRE(key_norm != nullptr);
    REQUIRE(key_mul != nullptr);
    ggml_tensor * key_rope = ggml_rope_ext(ctx, key_mul, graph.positions, graph.freq_factors, kQwenFlashHeadSize,
                                           GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    REQUIRE(key_rope != nullptr);

    ggml_tensor * key_cache_rows   = ggml_reshape_2d(ctx, key_rope, key_value_size, token_count);
    ggml_tensor * value_cache_rows = ggml_reshape_2d(ctx, value_reshape, key_value_size, token_count);
    REQUIRE(key_cache_rows != nullptr);
    REQUIRE(value_cache_rows != nullptr);
    graph.key_output   = ggml_set_rows(ctx, graph.key_cache, key_cache_rows, graph.key_cache_indices);
    graph.value_output = ggml_set_rows(ctx, graph.value_cache, value_cache_rows, graph.value_cache_indices);
    REQUIRE(graph.key_output != nullptr);
    REQUIRE(graph.value_output != nullptr);
    return graph;
}

struct RoutedMoeGraph {
    ggml_tensor * logits       = nullptr;
    ggml_tensor * input        = nullptr;
    ggml_tensor * gate_weight  = nullptr;
    ggml_tensor * up_weight    = nullptr;
    ggml_tensor * down_weight  = nullptr;
    ggml_tensor * gate_output  = nullptr;
    ggml_tensor * down_output  = nullptr;
    ggml_tensor * hidden_state = nullptr;
    ggml_tensor * norm_weight  = nullptr;
    ggml_tensor * output       = nullptr;
};

static RoutedMoeGraph build_routed_moe_graph(ggml_context * ctx,
                                             ggml_type      down_weight_type,
                                             bool           include_next_rmsnorm,
                                             ggml_type      gate_weight_type = GGML_TYPE_Q4_K,
                                             ggml_type      up_weight_type = GGML_TYPE_Q4_K) {
    RoutedMoeGraph    graph;
    constexpr int64_t token_count = 1;
    graph.logits                  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenRouterExpertCount, token_count);
    REQUIRE(graph.logits != nullptr);
    ggml_tensor * route_ids     = nullptr;
    ggml_tensor * route_weights = build_qwen_router_top8_graph(ctx, graph.logits, &route_ids);
    REQUIRE(route_weights != nullptr);
    REQUIRE(route_ids != nullptr);

    graph.input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kQwenHiddenSize, 1, token_count);
    graph.gate_weight =
        ggml_new_tensor_3d(ctx, gate_weight_type, kQwenHiddenSize, kQwenMoeIntermediate, kQwenRouterExpertCount);
    graph.up_weight =
        ggml_new_tensor_3d(ctx, up_weight_type, kQwenHiddenSize, kQwenMoeIntermediate, kQwenRouterExpertCount);
    graph.down_weight =
        ggml_new_tensor_3d(ctx, down_weight_type, kQwenMoeIntermediate, kQwenHiddenSize, kQwenRouterExpertCount);
    graph.hidden_state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, token_count);
    REQUIRE(graph.input != nullptr);
    REQUIRE(graph.gate_weight != nullptr);
    REQUIRE(graph.up_weight != nullptr);
    REQUIRE(graph.down_weight != nullptr);
    REQUIRE(graph.hidden_state != nullptr);

    ggml_tensor * gate = ggml_mul_mat_id(ctx, graph.gate_weight, graph.input, route_ids);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, graph.up_weight, graph.input, route_ids);
    REQUIRE(gate != nullptr);
    REQUIRE(up != nullptr);
    ggml_tensor * glu = ggml_glu_split(ctx, gate, up, GGML_GLU_OP_SWIGLU);
    REQUIRE(glu != nullptr);
    ggml_tensor * down = ggml_mul_mat_id(ctx, graph.down_weight, glu, route_ids);
    REQUIRE(down != nullptr);
    graph.gate_output = gate;
    graph.down_output = down;
    ggml_tensor * weighted = ggml_mul(ctx, down, route_weights);
    REQUIRE(weighted != nullptr);

    std::vector<ggml_tensor *> route_views;
    route_views.reserve(kQwenRouterRouteCount);
    for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
        ggml_tensor * view = ggml_view_2d(ctx, weighted, kQwenHiddenSize, token_count, weighted->nb[2],
                                          static_cast<size_t>(route) * weighted->nb[1]);
        REQUIRE(view != nullptr);
        route_views.push_back(view);
    }

    ggml_tensor * reduced = route_views.front();
    for (size_t i = 1; i < route_views.size(); ++i) {
        reduced = ggml_add(ctx, reduced, route_views[i]);
        REQUIRE(reduced != nullptr);
    }

    ggml_tensor * residual = ggml_add(ctx, graph.hidden_state, reduced);
    REQUIRE(residual != nullptr);
    graph.output = residual;

    if (include_next_rmsnorm) {
        graph.norm_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
        REQUIRE(graph.norm_weight != nullptr);
        ggml_tensor * rms = ggml_rms_norm(ctx, residual, kQwenRmsNormEps);
        REQUIRE(rms != nullptr);
        graph.output = ggml_mul(ctx, rms, graph.norm_weight);
        REQUIRE(graph.output != nullptr);
    }

    return graph;
}

static void run_routed_codebook_admission_checks() {
    ggml::hrx::DispatchRegistryBuilder pair_builder;
    ggml::hrx::register_gated_mul_mat_id_dispatches(pair_builder);
    const ggml::hrx::DispatchRegistry pair_registry = pair_builder.build();
    ggml::hrx::DispatchRegistryBuilder plain_builder;
    ggml::hrx::register_mul_mat_id_dispatches(plain_builder);
    const ggml::hrx::DispatchRegistry plain_registry = plain_builder.build();
    auto match_root = [](const ggml::hrx::Graph & graph, const ggml_tensor * root,
                         const ggml::hrx::DispatchRegistry & registry, ggml::hrx::DispatchMatch & match) {
        const size_t root_index = producer_index_for_tensor(graph, root);
        std::vector<bool> covered(graph.nodes().size(), false);
        // Probe this dispatch with its incoming router results already available.
        for (const ggml_tensor * input : root->src) {
            if (input != nullptr && input->op != GGML_OP_NONE) {
                covered[producer_index_for_tensor(graph, input)] = true;
            }
        }
        ggml::hrx::CommandPlan plan;
        const ggml::hrx::DispatchMatchContext context = {
            graph, &graph.nodes()[root_index], root_index, covered, plan, next_plan_value(graph, plan), &registry,
        };
        return registry.match(context, match);
    };
    auto find_pair = [](const ggml::hrx::DispatchMatch & match) -> const ggml::hrx::Dispatch * {
        for (const ggml::hrx::Dispatch & dispatch : match.dispatches) {
            const std::string name = kernel_name_for_id(dispatch.kernel.kernel_id);
            if (name.find("pair_input") != std::string::npos) {
                return &dispatch;
            }
        }
        return nullptr;
    };

    const std::array<ggml_type, 4> formats = { GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS };
    for (const ggml_type format : formats) {
        ggml_init_params params = {};
        params.mem_size = 8 * 1024 * 1024;
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        REQUIRE(ctx != nullptr);
        RoutedMoeGraph routed = build_routed_moe_graph(ctx, format, true, format, format);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        REQUIRE(graph != nullptr);
        ggml_tensor * residual = ggml_dup_tensor(ctx, routed.down_output);
        REQUIRE(residual != nullptr);
        ggml_tensor * postops = ggml_add(ctx, routed.down_output, residual);
        REQUIRE(postops != nullptr);
        ggml_build_forward_expand(graph, postops);
        const ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchMatch match;
        REQUIRE(match_root(imported.graph, routed.gate_output, pair_registry, match));
        const ggml::hrx::Dispatch * pair = find_pair(match);
        REQUIRE(pair != nullptr);
        REQUIRE(pair->bindings.size() == 8);
        ggml::hrx::DispatchMatch plain_match;
        REQUIRE(match_root(imported.graph, routed.gate_output, plain_registry, plain_match));
        ggml::hrx::DispatchMatch postops_match;
        REQUIRE(match_root(imported.graph, routed.down_output, plain_registry, postops_match));
        for (const auto & dispatch : postops_match.dispatches) {
            REQUIRE(kernel_name_for_id(dispatch.kernel.kernel_id).find("postops") == std::string::npos);
        }
        ggml_free(ctx);
    }

    for (const bool iq3_is_gate : { false, true }) {
        ggml_init_params params = {};
        params.mem_size = 8 * 1024 * 1024;
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        REQUIRE(ctx != nullptr);
        const ggml_type gate_type = iq3_is_gate ? GGML_TYPE_IQ3_XXS : GGML_TYPE_Q4_K;
        const ggml_type up_type = iq3_is_gate ? GGML_TYPE_Q4_K : GGML_TYPE_IQ3_XXS;
        RoutedMoeGraph routed = build_routed_moe_graph(ctx, GGML_TYPE_Q4_K, false, gate_type, up_type);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        REQUIRE(graph != nullptr);
        ggml_build_forward_expand(graph, routed.output);
        const ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchMatch pair_match;
        REQUIRE(match_root(imported.graph, routed.gate_output, pair_registry, pair_match));
        const ggml::hrx::Dispatch * pair = find_pair(pair_match);
        REQUIRE(pair != nullptr);
        REQUIRE(pair->bindings.size() == 8);
        ggml_free(ctx);
    }

    ggml_init_params params = {};
    params.mem_size = 8 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    RoutedMoeGraph routed = build_routed_moe_graph(ctx, GGML_TYPE_Q4_K, true);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_tensor * residual = ggml_dup_tensor(ctx, routed.down_output);
    REQUIRE(residual != nullptr);
    ggml_tensor * postops = ggml_add(ctx, routed.down_output, residual);
    REQUIRE(postops != nullptr);
    ggml_build_forward_expand(graph, postops);
    const ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchMatch postops_match;
    REQUIRE(match_root(imported.graph, routed.down_output, plain_registry, postops_match));
    bool found_postops = false;
    for (const ggml::hrx::Dispatch & dispatch : postops_match.dispatches) {
        const std::string name = kernel_name_for_id(dispatch.kernel.kernel_id);
        found_postops |= name.find("postops") != std::string::npos;
    }
    REQUIRE(found_postops);
    ggml_free(ctx);
}

static void run_rmsnorm_support_checks() {
    ggml_backend_hrx_device_context device_context  = {};
    ggml_backend_hrx_context        backend_context = {};
    device_context.architecture                     = "gfx1151";
    backend_context.device                          = &device_context;
    const ggml::hrx::GraphExecutor executor(backend_context);

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    REQUIRE(input != nullptr);
    REQUIRE(weight != nullptr);
    ggml_tensor * output = build_rmsnorm_mul_graph(ctx, input, weight);
    ggml_cgraph * graph  = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);
    const ggml::hrx::GraphSupportResult support = executor.can_execute(*graph);
    REQUIRE(support.supported);
    REQUIRE(support.status.success());

    ggml_tensor * wrong_eps_output = build_rmsnorm_mul_graph(ctx, input, weight, 1.0e-5f);
    ggml_cgraph * wrong_eps_graph  = ggml_new_graph(ctx);
    REQUIRE(wrong_eps_graph != nullptr);
    ggml_build_forward_expand(wrong_eps_graph, wrong_eps_output);
    const ggml::hrx::GraphSupportResult wrong_eps_support = executor.can_execute(*wrong_eps_graph);
    REQUIRE(wrong_eps_support.supported);
    REQUIRE(wrong_eps_support.status.success());
    require_kernel_subsequence(scheduled_kernel_sequence(wrong_eps_graph), { "loom_libs:ggml_rmsnorm_binary_f32" });

    ggml_tensor * standalone_output = ggml_rms_norm(ctx, input, 1.0e-5f);
    REQUIRE(standalone_output != nullptr);
    ggml_cgraph * standalone_graph = ggml_new_graph(ctx);
    REQUIRE(standalone_graph != nullptr);
    ggml_build_forward_expand(standalone_graph, standalone_output);
    const ggml::hrx::GraphSupportResult standalone_support = executor.can_execute(*standalone_graph);
    REQUIRE(standalone_support.supported);
    REQUIRE(standalone_support.status.success());
    require_kernel_subsequence(scheduled_kernel_sequence(standalone_graph), { "loom_libs:ggml_rmsnorm_f32" });

    ggml_tensor * q8_input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, 1);
    ggml_tensor * q8_rhs    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
    ggml_tensor * q8_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, kQwenHiddenSize, kQwenVocabularyCount);
    REQUIRE(q8_input != nullptr);
    REQUIRE(q8_rhs != nullptr);
    REQUIRE(q8_weight != nullptr);
    ggml_tensor * q8_rms    = ggml_rms_norm(ctx, q8_input, 1.0e-5f);
    ggml_tensor * q8_binary = ggml_add(ctx, q8_rms, q8_rhs);
    ggml_tensor * q8_output = ggml_mul_mat(ctx, q8_weight, q8_binary);
    REQUIRE(q8_output != nullptr);
    ggml_cgraph * q8_graph = ggml_new_graph(ctx);
    REQUIRE(q8_graph != nullptr);
    ggml_build_forward_expand(q8_graph, q8_output);
    require_kernel_subsequence(scheduled_kernel_sequence(q8_graph),
                               { "loom_libs:ggml_rmsnorm_binary_f32", "loom_libs:ggml_mul_mat_vector_q6_f32_f32" });

    ggml_tensor * wrong_type_input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 1);
    ggml_tensor * wrong_type_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 256);
    REQUIRE(wrong_type_input != nullptr);
    REQUIRE(wrong_type_weight != nullptr);
    ggml_tensor * wrong_type_output = build_rmsnorm_mul_graph(ctx, wrong_type_input, wrong_type_weight);
    ggml_cgraph * wrong_type_graph  = ggml_new_graph(ctx);
    REQUIRE(wrong_type_graph != nullptr);
    ggml_build_forward_expand(wrong_type_graph, wrong_type_output);
    const ggml::hrx::GraphSupportResult wrong_type_support = executor.can_execute(*wrong_type_graph);
    REQUIRE(!wrong_type_support.supported);

    ggml_tensor * wrong_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
    REQUIRE(wrong_weight != nullptr);
    ggml_tensor * wrong_weight_output = build_rmsnorm_mul_graph(ctx, input, wrong_weight);
    ggml_cgraph * wrong_weight_graph  = ggml_new_graph(ctx);
    REQUIRE(wrong_weight_graph != nullptr);
    ggml_build_forward_expand(wrong_weight_graph, wrong_weight_output);
    const ggml::hrx::GraphSupportResult wrong_weight_support = executor.can_execute(*wrong_weight_graph);
    REQUIRE(!wrong_weight_support.supported);

    ggml_free(ctx);
}

static void run_rmsnorm_mul_case(int64_t hidden_size, int64_t token_count) {
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(hidden_size * token_count * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_size);
    REQUIRE(input != nullptr);
    REQUIRE(weight != nullptr);
    ggml_tensor * output = build_rmsnorm_mul_graph(ctx, input, weight);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph),
                               { expected_plain_rmsnorm_binary_kernel(hidden_size, token_count) });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float> input_data  = make_input(hidden_size, token_count);
    const std::vector<float> weight_data = make_weight(hidden_size);
    const std::vector<float> expected    = rmsnorm_mul_reference(input_data, weight_data, hidden_size, token_count);

    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        REQUIRE(diff <= 5.0e-4f);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_rmsnorm_binary_add_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    constexpr int64_t hidden_size = 256;
    constexpr int64_t token_count = 4;
    constexpr float   epsilon     = 1.0e-5f;

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * cpu_rhs   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, hidden_size);
    ggml_tensor * hrx_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * hrx_rhs   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, hidden_size);
    REQUIRE(cpu_input != nullptr);
    REQUIRE(cpu_rhs != nullptr);
    REQUIRE(hrx_input != nullptr);
    REQUIRE(hrx_rhs != nullptr);

    ggml_tensor * cpu_rms    = ggml_rms_norm(cpu_ctx, cpu_input, epsilon);
    ggml_tensor * hrx_rms    = ggml_rms_norm(hrx_ctx, hrx_input, epsilon);
    ggml_tensor * cpu_output = ggml_add(cpu_ctx, cpu_rms, cpu_rhs);
    ggml_tensor * hrx_output = ggml_add(hrx_ctx, hrx_rms, hrx_rhs);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input = make_pattern_f32(hidden_size * token_count, 17, 0.02f);
    const std::vector<float> rhs   = make_pattern_f32(hidden_size, 18, 0.03f);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_rhs, hrx_backend, hrx_rhs, rhs.data(), rhs.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gemma_post_proj_cpu_reference_case(int64_t token_count, bool normalized_add = false) {
    constexpr int64_t hidden_size = 640;
    constexpr float   epsilon     = 1.0e-6f;
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    struct GraphTensors {
        ggml_tensor * input;
        ggml_tensor * weight;
        ggml_tensor * residual;
        ggml_tensor * raw;
        ggml_tensor * raw_side;
        ggml_tensor * output;
    };

    auto build = [&](ggml_context * ctx) {
        GraphTensors g = {};
        g.input         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, token_count);
        g.weight        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_size);
        g.residual      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, token_count);
        g.raw           = ggml_add(ctx, g.input, g.residual);
        ggml_tensor * normalized = ggml_rms_norm(ctx, g.raw, epsilon);
        ggml_tensor * scaled     = normalized_add ? ggml_add(ctx, normalized, g.weight) :
                                                   ggml_mul(ctx, normalized, g.weight);
        g.output        = ggml_add(ctx, scaled, g.residual);
        g.raw_side      = ggml_mul(ctx, g.raw, g.residual);
        REQUIRE(g.output != nullptr);
        REQUIRE(g.raw_side != nullptr);
        return g;
    };
    GraphTensors cpu = build(cpu_ctx);
    GraphTensors hrx = build(hrx_ctx);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu.output);
    ggml_build_forward_expand(cpu_graph, cpu.raw_side);
    ggml_build_forward_expand(hrx_graph, hrx.output);
    ggml_build_forward_expand(hrx_graph, hrx.raw_side);
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_mul_add_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    const std::vector<float> input    = make_pattern_f32(hidden_size * token_count, 37, 0.02f);
    const std::vector<float> residual = make_pattern_f32(hidden_size * token_count, 43, 0.04f);
    const std::vector<float> weight   = make_weight(hidden_size);
    set_tensor_pair_bytes(cpu_backend, cpu.input, hrx_backend, hrx.input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.residual, hrx_backend, hrx.residual, residual.data(),
                          residual.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.weight, hrx_backend, hrx.weight, weight.data(),
                          weight.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx.output), get_f32_tensor(cpu_backend, cpu.output), 5.0e-4f);
    require_close(get_f32_tensor(hrx_backend, hrx.raw_side), get_f32_tensor(cpu_backend, cpu.raw_side), 1.0e-5f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gemma_post_proj_matcher_negatives() {
    constexpr int64_t hidden_size = 640;
    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    const ggml::hrx::DispatchRegistry * registry = ggml::hrx::find_dispatch_registry({ "gfx1151" });
    REQUIRE(registry != nullptr);

    for (const int variant : { 0, 1, 2, 3, 4 }) {
        ggml_context * ctx = ggml_init(params);
        REQUIRE(ctx != nullptr);
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, 3);
        ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_size);
        ggml_tensor * rhs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, 3);
        ggml_tensor * raw = ggml_add(ctx, input, rhs);
        ggml_tensor * residual = variant == 2 ? ggml_view_2d(ctx, raw, hidden_size, 3, raw->nb[1], 0) :
                                 variant == 3 ? ggml_mul(ctx, raw, rhs) :
                                                rhs;
        ggml_tensor * rms = ggml_rms_norm(ctx, raw, 1.0e-6f);
        ggml_tensor * scaled = variant == 4 ? ggml_add(ctx, rms, weight) : ggml_mul(ctx, rms, weight);
        ggml_tensor * output = ggml_add(ctx, scaled, residual);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        REQUIRE(graph != nullptr);
        ggml_build_forward_expand(graph, output);
        if (variant == 1) {
            ggml_build_forward_expand(graph, ggml_mul(ctx, scaled, rhs));
        }
        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        const size_t rms_index = producer_index_for_tensor(imported.graph, rms);
        const size_t raw_index = producer_index_for_tensor(imported.graph, raw);
        ggml::hrx::CommandPlan plan;
        std::vector<bool> covered(imported.graph.nodes().size(), false);
        auto kernel = [&]() {
            ggml::hrx::DispatchMatch match;
            const ggml::hrx::DispatchMatchContext context = {
                imported.graph, &imported.graph.nodes()[rms_index],    rms_index, covered,
                plan,           next_plan_value(imported.graph, plan),
            };
            if (!registry->match(context, match)) {
                return std::string();
            }
            REQUIRE(match.dispatches.size() == 1);
            const auto & specialization = match.dispatches[0].kernel;
            const std::string name = kernel_name_for_id(specialization.kernel_id);
            if (name == "loom_libs:ggml_rmsnorm_mul_add_f32") {
                const auto normalized_op = variant == 4 ? ggml::hrx::BinaryKind::Add : ggml::hrx::BinaryKind::Mul;
                REQUIRE(specialization.compile_parameters.at("ggml.rmsnorm_mul_add_f32.normalized_op") ==
                        std::to_string(ggml::hrx::binary_kind_config_value(normalized_op)));
                REQUIRE(specialization.compile_parameters.at("ggml.rmsnorm_mul_add_f32.output_op") ==
                        std::to_string(ggml::hrx::binary_kind_config_value(ggml::hrx::BinaryKind::Add)));
                REQUIRE(specialization.compile_parameters.at("ggml.rmsnorm_mul_add_f32.binary_lhs") == "1");
                const std::vector<size_t> expected_covered = {
                    rms_index, producer_index_for_tensor(imported.graph, scaled),
                    producer_index_for_tensor(imported.graph, output),
                };
                REQUIRE(match.covered_nodes == expected_covered);
            }
            return name;
        };
        REQUIRE(kernel().empty());
        covered[raw_index] = true;
        if (variant == 3) {
            REQUIRE(kernel() == "loom_libs:ggml_rmsnorm_binary_f32");
            covered[producer_index_for_tensor(imported.graph, residual)] = true;
        }
        if (variant == 2) {
            const size_t view_index = producer_index_for_tensor(imported.graph, residual);
            covered[view_index] = true;
            const ggml::hrx::Value * raw_value = imported.graph.values().find_tensor(raw);
            const ggml::hrx::Value * residual_value = imported.graph.values().find_tensor(residual);
            REQUIRE(raw_value != nullptr);
            REQUIRE(residual_value != nullptr);
            REQUIRE(raw_value->storage_root == residual_value->storage_root);
        }
        const bool shared_scaled = variant == 1;
        const bool aliases_input = variant == 2;
        const bool blocks_fusion = shared_scaled || aliases_input;
        REQUIRE(kernel() == (blocks_fusion ? "loom_libs:ggml_rmsnorm_binary_f32" :
                                            "loom_libs:ggml_rmsnorm_mul_add_f32"));
        ggml_free(ctx);
    }
}

static void run_rmsnorm_gate_cpu_reference_case(int64_t hidden_size,
                                               int64_t head_count,
                                               int64_t token_count,
                                               ggml_unary_op gate_op) {
    ggml_backend_t cpu = init_cpu_backend();
    ggml_backend_t hrx = ggml_backend_hrx_init(0);
    REQUIRE(hrx != nullptr);
    const int64_t elements = hidden_size * head_count * token_count;
    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(elements * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr && hrx_ctx != nullptr);

    struct Graph {
        ggml_tensor * input;
        ggml_tensor * weight;
        ggml_tensor * gate;
        ggml_tensor * output;
        ggml_cgraph * graph;
    };

    auto build = [&](ggml_context * ctx) {
        Graph g;
        g.input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, head_count, token_count);
        g.weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_size);
        g.gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size * head_count, token_count);
        ggml_tensor * normalized = build_rmsnorm_mul_graph(ctx, g.input, g.weight);
        ggml_tensor * reshaped_gate = ggml_reshape_3d(ctx, g.gate, hidden_size, head_count, token_count);
        g.output = ggml_mul(ctx, normalized, ggml_unary(ctx, reshaped_gate, gate_op));
        g.graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(g.graph, g.output);
        return g;
    };
    Graph a = build(cpu_ctx);
    Graph b = build(hrx_ctx);
    require_kernel_subsequence(scheduled_kernel_sequence(b.graph), { "loom_libs:ggml_rmsnorm_gate_f32_publish" });
    ggml_backend_buffer_t a_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu);
    ggml_backend_buffer_t b_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx);
    REQUIRE(a_buffer != nullptr && b_buffer != nullptr);
    const auto input = make_pattern_f32(elements, 23, 0.05f);
    const auto weight = make_pattern_f32(hidden_size, 11, 0.075f);
    const auto gate = make_pattern_f32(elements, 29, 0.125f);
    set_tensor_pair_bytes(cpu, a.input, hrx, b.input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu, a.weight, hrx, b.weight, weight.data(), weight.size() * sizeof(float));
    set_tensor_pair_bytes(cpu, a.gate, hrx, b.gate, gate.data(), gate.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu, a.graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx, b.graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu);
    ggml_backend_synchronize(hrx);
    const auto actual = get_f32_tensor(hrx, b.output);
    const auto cpu_output = get_f32_tensor(cpu, a.output);
    if (gate_op == GGML_UNARY_OP_GELU) {
        // The CPU GELU route uses an F16 lookup table. Keep the tighter HRX
        // check against the defining function instead of inheriting its rounding.
        auto expected = rmsnorm_mul_reference(input, weight, hidden_size, head_count * token_count);
        for (size_t i = 0; i < expected.size(); ++i) {
            const double x = gate[i];
            const double gelu = 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x)));
            expected[i] *= static_cast<float>(gelu);
        }
        require_close(actual, expected, 2.0e-5f);
        require_close(cpu_output, expected, 2.0e-5f, 5.0e-4f);
    } else {
        require_close(actual, cpu_output, 2.0e-5f);
    }

    ggml_backend_buffer_free(a_buffer);
    ggml_backend_buffer_free(b_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu);
    ggml_backend_free(hrx);
}

static void run_rmsnorm_cpu_reference_case(int64_t hidden_size = 256,
                                           int64_t token_count = 4,
                                           float   epsilon     = 1.0e-5f) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(hidden_size * token_count * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * hrx_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
    REQUIRE(cpu_input != nullptr);
    REQUIRE(hrx_input != nullptr);

    ggml_tensor * cpu_output = ggml_rms_norm(cpu_ctx, cpu_input, epsilon);
    ggml_tensor * hrx_output = ggml_rms_norm(hrx_ctx, hrx_input, epsilon);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_f32" });
    REQUIRE(scheduled_kernel_specialization(hrx_graph, "loom_libs:ggml_rmsnorm_f32").workload_specialization ==
            ggml::hrx::WorkloadSpecialization::Dynamic);

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input    = make_pattern_f32(hidden_size * token_count, 19, 0.02f);
    const std::vector<float> expected = rmsnorm_reference(input, hidden_size, token_count, epsilon);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(cpu_backend, cpu_output), expected, 5.0e-4f);
    require_close(get_f32_tensor(hrx_backend, hrx_output), expected, 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_strided_rmsnorm_cpu_reference_case(int64_t token_count) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    constexpr int64_t hidden_size  = 256;
    constexpr int64_t input_stride = 512;
    constexpr float   epsilon      = 1.0e-5f;
    constexpr size_t  input_offset = 4 * sizeof(float);
    const size_t      storage_elements =
        input_offset / sizeof(float) + static_cast<size_t>((token_count - 1) * input_stride + hidden_size);

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_storage = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * cpu_input =
        ggml_view_2d(cpu_ctx, cpu_storage, hidden_size, token_count, input_stride * sizeof(float), input_offset);
    ggml_tensor * cpu_output  = ggml_rms_norm(cpu_ctx, cpu_input, epsilon);
    ggml_tensor * hrx_storage = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * hrx_input =
        ggml_view_2d(hrx_ctx, hrx_storage, hidden_size, token_count, input_stride * sizeof(float), input_offset);
    ggml_tensor * hrx_output = ggml_rms_norm(hrx_ctx, hrx_input, epsilon);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> rows = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 53, 0.015f);
    std::vector<float>       storage(storage_elements, -19.0f);
    for (int64_t token = 0; token < token_count; ++token) {
        std::memcpy(storage.data() + input_offset / sizeof(float) + static_cast<size_t>(token * input_stride),
                    rows.data() + static_cast<size_t>(token * hidden_size),
                    static_cast<size_t>(hidden_size) * sizeof(float));
    }
    const std::vector<float> expected = rmsnorm_reference(rows, hidden_size, token_count, epsilon);
    set_tensor_pair_bytes(cpu_backend, cpu_storage, hrx_backend, hrx_storage, storage.data(),
                          storage.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(cpu_backend, cpu_output), expected, 5.0e-4f);
    require_close(get_f32_tensor(hrx_backend, hrx_output), expected, 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_strided_rmsnorm_binary_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    constexpr int64_t hidden_size  = 256;
    constexpr int64_t token_count  = 64;
    constexpr int64_t input_stride = 288;
    constexpr float   epsilon      = 1.0e-5f;
    const size_t      storage_elements = static_cast<size_t>((token_count - 1) * input_stride + hidden_size);

    ggml_init_params params = {};
    params.mem_size         = 2 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_storage = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * cpu_input =
        ggml_view_2d(cpu_ctx, cpu_storage, hidden_size, token_count, input_stride * sizeof(float), 0);
    ggml_tensor * cpu_scale   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, hidden_size);
    ggml_tensor * cpu_output  = ggml_mul(cpu_ctx, ggml_rms_norm(cpu_ctx, cpu_input, epsilon), cpu_scale);
    ggml_tensor * hrx_storage = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * hrx_input =
        ggml_view_2d(hrx_ctx, hrx_storage, hidden_size, token_count, input_stride * sizeof(float), 0);
    ggml_tensor * hrx_scale  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, hidden_size);
    ggml_tensor * hrx_output = ggml_mul(hrx_ctx, ggml_rms_norm(hrx_ctx, hrx_input, epsilon), hrx_scale);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_binary_strided_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> rows  = make_pattern_f32(hidden_size * token_count, 54, 0.015f);
    const std::vector<float> scale = make_pattern_f32(hidden_size, 55, 0.03f);
    std::vector<float>       storage(storage_elements, -19.0f);
    for (int64_t token = 0; token < token_count; ++token) {
        std::memcpy(storage.data() + static_cast<size_t>(token * input_stride),
                    rows.data() + static_cast<size_t>(token * hidden_size),
                    static_cast<size_t>(hidden_size) * sizeof(float));
    }
    set_tensor_pair_bytes(cpu_backend, cpu_storage, hrx_backend, hrx_storage, storage.data(),
                          storage.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_scale, hrx_backend, hrx_scale, scale.data(), scale.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_strided_cont_cpu_reference_case(int64_t token_count) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    constexpr int64_t width        = 64;
    constexpr int64_t row_count    = 40;
    constexpr int64_t token_stride = 4096;
    constexpr size_t  view_offset  = 8 * sizeof(float);
    const size_t      storage_elements =
        view_offset / sizeof(float) + static_cast<size_t>((token_count - 1) * token_stride + width * row_count);

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_storage = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * cpu_view    = ggml_view_3d(cpu_ctx, cpu_storage, width, row_count, token_count, width * sizeof(float),
                                             token_stride * sizeof(float), view_offset);
    ggml_tensor * cpu_output  = ggml_cont(cpu_ctx, cpu_view);
    ggml_tensor * hrx_storage = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * hrx_view    = ggml_view_3d(hrx_ctx, hrx_storage, width, row_count, token_count, width * sizeof(float),
                                             token_stride * sizeof(float), view_offset);
    ggml_tensor * hrx_output  = ggml_cont(hrx_ctx, hrx_view);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_copy_strided_source_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> rows = make_pattern_f32(static_cast<size_t>(width * row_count * token_count), 59, 0.01f);
    std::vector<float>       storage(storage_elements, -37.0f);
    for (int64_t token = 0; token < token_count; ++token) {
        std::memcpy(storage.data() + view_offset / sizeof(float) + static_cast<size_t>(token * token_stride),
                    rows.data() + static_cast<size_t>(token * width * row_count),
                    static_cast<size_t>(width * row_count) * sizeof(float));
    }
    set_tensor_pair_bytes(cpu_backend, cpu_storage, hrx_backend, hrx_storage, storage.data(),
                          storage.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(cpu_backend, cpu_output), rows, 0.0f);
    require_close(get_f32_tensor(hrx_backend, hrx_output), rows, 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_rmsnorm_mul_cpu_reference_case(int64_t hidden_size,
                                               int64_t token_count,
                                               float   epsilon,
                                               bool    adversarial = false) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(hidden_size * token_count * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * cpu_weight = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, hidden_size);
    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * hrx_weight = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, hidden_size);
    REQUIRE(cpu_input != nullptr);
    REQUIRE(cpu_weight != nullptr);
    REQUIRE(hrx_input != nullptr);
    REQUIRE(hrx_weight != nullptr);

    ggml_tensor * cpu_output = build_rmsnorm_mul_graph(cpu_ctx, cpu_input, cpu_weight, epsilon);
    ggml_tensor * hrx_output = build_rmsnorm_mul_graph(hrx_ctx, hrx_input, hrx_weight, epsilon);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { expected_plain_rmsnorm_binary_kernel(hidden_size, token_count) });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    std::vector<float> input = make_pattern_f32(hidden_size * token_count, 23, 0.02f);
    if (adversarial) {
        for (size_t i = 0; i < input.size(); ++i) {
            switch (i % 8) {
                case 0: input[i] = 0.0f; break;
                case 1: input[i] = 1.0e-6f; break;
                case 2: input[i] = -1.0e-6f; break;
                case 3: input[i] = 8.0f; break;
                case 4: input[i] = -8.0f; break;
                case 5: input[i] = 0.125f; break;
                case 6: input[i] = -0.25f; break;
                default: input[i] = 1.5f; break;
            }
        }
    }
    const std::vector<float> weight = make_weight(hidden_size);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(),
                          weight.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gemma_scaled_rmsnorm_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    ggml_tensor * hrx_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    REQUIRE(cpu_input != nullptr);
    REQUIRE(hrx_input != nullptr);

    ggml_tensor * cpu_output = ggml_rms_norm(cpu_ctx, cpu_input, kGemmaRmsNormEps);
    ggml_tensor * hrx_output = ggml_rms_norm(hrx_ctx, hrx_input, kGemmaRmsNormEps);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input = make_gemma_scaled_embedding_input(kGemmaHiddenSize, kGemmaPromptTokenCount);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gemma_scaled_rmsnorm_mul_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    ggml_tensor * cpu_weight = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, kGemmaHiddenSize);
    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    ggml_tensor * hrx_weight = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, kGemmaHiddenSize);
    REQUIRE(cpu_input != nullptr);
    REQUIRE(cpu_weight != nullptr);
    REQUIRE(hrx_input != nullptr);
    REQUIRE(hrx_weight != nullptr);

    ggml_tensor * cpu_output = build_rmsnorm_mul_graph(cpu_ctx, cpu_input, cpu_weight, kGemmaRmsNormEps);
    ggml_tensor * hrx_output = build_rmsnorm_mul_graph(hrx_ctx, hrx_input, hrx_weight, kGemmaRmsNormEps);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input  = make_gemma_scaled_embedding_input(kGemmaHiddenSize, kGemmaPromptTokenCount);
    const std::vector<float> weight = make_weight(kGemmaHiddenSize);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(),
                          weight.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_copy_f32_i32_cpu_reference_case(int64_t count, bool scale) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);
    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr && hrx_ctx != nullptr);
    ggml_tensor * cpu_input = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, count + 2);
    ggml_tensor * hrx_input = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, count + 2);
    ggml_tensor * cpu_copy_target = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, count + 4);
    ggml_tensor * hrx_copy_target = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, count + 4);
    ggml_tensor * cpu_cast_target = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, count + 4);
    ggml_tensor * hrx_cast_target = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, count + 4);
    auto build = [count, scale](ggml_context * ctx, ggml_tensor * input, ggml_tensor * copy_target,
                               ggml_tensor * cast_target) {
        ggml_tensor * source = ggml_view_1d(ctx, input, count, sizeof(float));
        if (scale) {
            source = ggml_scale_bias(ctx, source, -1.0f, 3.0f);
        }
        // Use both specializations at the same element count in one kernel cache.
        ggml_tensor * copy = ggml_cpy(ctx, source, ggml_view_1d(ctx, copy_target, count, 2 * sizeof(float)));
        ggml_tensor * cast = ggml_cpy(ctx, source, ggml_view_1d(ctx, cast_target, count, 2 * sizeof(int32_t)));
        ggml_set_output(copy);
        ggml_set_output(cast);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, copy);
        ggml_build_forward_expand(graph, cast);
        return graph;
    };
    ggml_cgraph * cpu_graph = build(cpu_ctx, cpu_input, cpu_copy_target, cpu_cast_target);
    ggml_cgraph * hrx_graph = build(hrx_ctx, hrx_input, hrx_copy_target, hrx_cast_target);
    const auto kernels = scheduled_kernel_sequence(hrx_graph);
    REQUIRE(kernels.size() == (scale ? 3 : 2));
    REQUIRE(std::count(kernels.begin(), kernels.end(), "loom_libs:ggml_copy_f32") == 2);
    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr && hrx_buffer != nullptr);
    const std::vector<float> copy_sentinel(count + 4, -123.5f);
    const std::vector<int32_t> cast_sentinel(count + 4, -1234567);
    for (int trial = 0; trial < 2; ++trial) {
        std::vector<float> values(count + 2);
        for (int64_t i = 0; i < count + 2; ++i) {
            values[i] = static_cast<float>((i + trial * 3) % 19 - 9) * 0.75f;
        }
        set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, values.data(), values.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_copy_target, hrx_backend, hrx_copy_target,
                              copy_sentinel.data(), copy_sentinel.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_cast_target, hrx_backend, hrx_cast_target,
                              cast_sentinel.data(), cast_sentinel.size() * sizeof(int32_t));
        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        const auto copy_actual = get_f32_tensor(hrx_backend, hrx_copy_target);
        REQUIRE(copy_actual == get_f32_tensor(cpu_backend, cpu_copy_target));
        REQUIRE(copy_actual.front() == copy_sentinel.front() && copy_actual.back() == copy_sentinel.back());
        std::vector<int32_t> expected(count + 4), actual(count + 4);
        ggml_backend_tensor_get(cpu_cast_target, expected.data(), 0, expected.size() * sizeof(int32_t));
        ggml_backend_tensor_get(hrx_cast_target, actual.data(), 0, actual.size() * sizeof(int32_t));
        REQUIRE(actual == expected);
        REQUIRE(actual.front() == cast_sentinel.front() && actual.back() == cast_sentinel.back());
    }
    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_scheduled_hrx_scale_rmsnorm_case() {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    ggml_backend_t cpu_backend = init_cpu_backend();
    REQUIRE(hrx_backend != nullptr);

    ggml_backend_t       backends[] = { hrx_backend, cpu_backend };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    REQUIRE(sched != nullptr);

    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    REQUIRE(input != nullptr);
    ggml_backend_sched_set_tensor_backend(sched, input, hrx_backend);

    ggml_tensor * scaled = ggml_scale(ctx, input, std::sqrt(static_cast<float>(kGemmaHiddenSize)));
    ggml_tensor * output = ggml_rms_norm(ctx, scaled, kGemmaRmsNormEps);
    REQUIRE(scaled != nullptr);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    const ggml::hrx::KernelSpecialization scale_specialization =
        scheduled_kernel_specialization(graph, "loom_libs:ggml_scale_f32");
    REQUIRE(scale_specialization.workload_specialization == ggml::hrx::WorkloadSpecialization::Dynamic);

    REQUIRE(ggml_backend_sched_alloc_graph(sched, graph));
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, scaled) == hrx_backend);
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, output) == hrx_backend);

    const std::vector<float> input_data =
        make_pattern_f32(static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount), 31, 0.0005f);
    std::vector<float> scaled_input    = input_data;
    const float        embedding_scale = std::sqrt(static_cast<float>(kGemmaHiddenSize));
    for (float & value : scaled_input) {
        value *= embedding_scale;
    }
    const std::vector<float> expected =
        rmsnorm_reference(scaled_input, kGemmaHiddenSize, kGemmaPromptTokenCount, kGemmaRmsNormEps);

    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    REQUIRE(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_sched_synchronize(sched);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    require_close(actual, expected, 5.0e-4f);

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_free(hrx_backend);
    ggml_backend_free(cpu_backend);
}

static void run_scheduled_hrx_rmsnorm_scale_case() {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    ggml_backend_t cpu_backend = init_cpu_backend();
    REQUIRE(hrx_backend != nullptr);

    ggml_backend_t       backends[] = { hrx_backend, cpu_backend };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    REQUIRE(sched != nullptr);

    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    REQUIRE(input != nullptr);
    ggml_backend_sched_set_tensor_backend(sched, input, hrx_backend);

    ggml_tensor * normalized = ggml_rms_norm(ctx, input, kGemmaRmsNormEps);
    ggml_tensor * output     = ggml_scale(ctx, normalized, 0.5f);
    REQUIRE(normalized != nullptr);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    REQUIRE(ggml_backend_sched_alloc_graph(sched, graph));
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, normalized) == hrx_backend);
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, output) == hrx_backend);

    const std::vector<float> input_data =
        make_pattern_f32(static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount), 37, 0.0005f);
    std::vector<float> expected =
        rmsnorm_reference(input_data, kGemmaHiddenSize, kGemmaPromptTokenCount, kGemmaRmsNormEps);
    for (float & value : expected) {
        value *= 0.5f;
    }

    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    REQUIRE(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_sched_synchronize(sched);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    require_close(actual, expected, 5.0e-4f);

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_free(hrx_backend);
    ggml_backend_free(cpu_backend);
}

static void run_scheduled_hrx_rmsnorm_view_scale_case() {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    ggml_backend_t cpu_backend = init_cpu_backend();
    REQUIRE(hrx_backend != nullptr);

    ggml_backend_t       backends[] = { hrx_backend, cpu_backend };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    REQUIRE(sched != nullptr);

    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    REQUIRE(input != nullptr);
    ggml_backend_sched_set_tensor_backend(sched, input, hrx_backend);

    ggml_tensor * normalized = ggml_rms_norm(ctx, input, kGemmaRmsNormEps);
    ggml_tensor * view       = ggml_reshape_2d(ctx, normalized, kGemmaHiddenSize, kGemmaPromptTokenCount);
    ggml_tensor * output     = ggml_scale(ctx, view, 0.25f);
    REQUIRE(normalized != nullptr);
    REQUIRE(view != nullptr);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    REQUIRE(ggml_backend_sched_alloc_graph(sched, graph));
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, normalized) == hrx_backend);
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, output) == hrx_backend);

    const std::vector<float> input_data =
        make_pattern_f32(static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount), 41, 0.0005f);
    std::vector<float> expected =
        rmsnorm_reference(input_data, kGemmaHiddenSize, kGemmaPromptTokenCount, kGemmaRmsNormEps);
    for (float & value : expected) {
        value *= 0.25f;
    }

    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    REQUIRE(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_sched_synchronize(sched);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    require_close(actual, expected, 5.0e-4f);

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_free(hrx_backend);
    ggml_backend_free(cpu_backend);
}

static void run_external_view_input_rmsnorm_case() {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    static constexpr int64_t kHeadSize  = 256;
    static constexpr int64_t kHeadCount = 16;
    const int64_t            row_count  = kHeadCount * kGemmaPromptTokenCount;

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(kHeadSize * row_count * sizeof(float) * 4 + 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * root = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kHeadSize, kHeadCount, kGemmaPromptTokenCount, 1);
    REQUIRE(root != nullptr);
    ggml_tensor * input_view = ggml_view_4d(ctx, root, kHeadSize, kHeadCount, kGemmaPromptTokenCount, 1, root->nb[1],
                                            root->nb[2], root->nb[3], 0);
    REQUIRE(input_view != nullptr);
    ggml_tensor * output = ggml_rms_norm(ctx, input_view, kGemmaRmsNormEps);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    output->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_graph_add_node(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_rmsnorm_f32" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, hrx_backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float> input    = make_pattern_f32(static_cast<size_t>(kHeadSize * row_count), 29, 0.0025f);
    const std::vector<float> expected = rmsnorm_reference(input, kHeadSize, row_count, kGemmaRmsNormEps);

    ggml_backend_tensor_set(root, input.data(), 0, input.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(hrx_backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, output), expected, 5.0e-4f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(hrx_backend);
}

static void run_split_local_view_alias_import_case() {
    static constexpr int64_t kHeadSize       = 256;
    static constexpr int64_t kKeyValueHeads  = 8;
    static constexpr int64_t kKeyValueHidden = kHeadSize * kKeyValueHeads;
    static constexpr int64_t kRootHeads      = kKeyValueHeads + 1;
    const size_t             split_offset    = static_cast<size_t>(kHeadSize * sizeof(float));

    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size =
        static_cast<size_t>(kHeadSize * kRootHeads * kGemmaPromptTokenCount * sizeof(float) * 4 + 1024 * 1024);
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * root = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kHeadSize, kRootHeads, kGemmaPromptTokenCount, 1);
    REQUIRE(root != nullptr);
    ggml_tensor * split_input = ggml_view_4d(ctx, root, kHeadSize, kKeyValueHeads, kGemmaPromptTokenCount, 1,
                                             root->nb[1], root->nb[2], root->nb[3], split_offset);
    REQUIRE(split_input != nullptr);
    ggml_tensor * flattened =
        ggml_view_2d(ctx, split_input, kKeyValueHidden, kGemmaPromptTokenCount, split_input->nb[2], 0);
    REQUIRE(flattened != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    flattened->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_graph_add_node(graph, flattened);

    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    REQUIRE(imported.graph.nodes().size() == 1);
    REQUIRE(ggml::hrx::is_layout_alias_node(imported.graph, imported.graph.nodes().front()));

    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
    REQUIRE(scheduler.plan().dispatches.empty());

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, hrx_backend);
    REQUIRE(buffer != nullptr);

    const size_t             root_element_count = static_cast<size_t>(kHeadSize * kRootHeads * kGemmaPromptTokenCount);
    const std::vector<float> root_data          = make_pattern_f32(root_element_count, 37, 0.001f);
    ggml_backend_tensor_set(root, root_data.data(), 0, root_data.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(hrx_backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(hrx_backend);

    std::vector<float> actual(static_cast<size_t>(kKeyValueHidden * kGemmaPromptTokenCount));
    ggml_backend_tensor_get(flattened, actual.data(), 0, actual.size() * sizeof(float));
    const float * expected = root_data.data() + split_offset / sizeof(float);
    require_close(actual, std::vector<float>(expected, expected + actual.size()), 0.0f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(hrx_backend);
}

static void run_router_projection_case(int64_t token_count) {
    static constexpr int64_t kHiddenSize  = 2048;
    static constexpr int64_t kExpertCount = 128;

    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(
        (kHiddenSize * token_count + kHiddenSize * kExpertCount + kExpertCount * token_count) * sizeof(float) * 4 +
        1024 * 1024);
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHiddenSize, kExpertCount);
    ggml_tensor * input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHiddenSize, token_count);
    REQUIRE(weight != nullptr);
    REQUIRE(input != nullptr);
    ggml_tensor * output = ggml_mul_mat(ctx, weight, input);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph),
                               { "qwen3_moe:qwen3_moe_router_projection_f32_four_row_wave32" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float> input_data  = make_router_input(kHiddenSize, token_count);
    const std::vector<float> weight_data = make_router_weight(kHiddenSize, kExpertCount);
    const std::vector<float> expected =
        router_projection_reference(input_data, weight_data, kHiddenSize, kExpertCount, token_count);

    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        REQUIRE(diff <= 1.0e-2f);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_imported_native_weight_case() {
    static constexpr int64_t kInputSize  = 2048;
    static constexpr int64_t kOutputSize = 128;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    auto * backend_state = static_cast<ggml_backend_hrx_context *>(backend->context);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kInputSize, kOutputSize);
    ggml_tensor * weight_alias = ggml_view_2d(ctx, weight, kInputSize, kOutputSize, weight->nb[1], 0);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kInputSize, 1);
    ggml_tensor * output = ggml_mul_mat(ctx, weight_alias, input);
    ggml_tensor * reshaped_weight = ggml_view_2d(
        ctx, weight, kInputSize / 2, kOutputSize * 2, kInputSize / 2 * sizeof(float), 0);
    ggml_tensor * reshaped_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kInputSize / 2, 1);
    ggml_tensor * reshaped_output = ggml_mul_mat(ctx, reshaped_weight, reshaped_input);
    REQUIRE(output != nullptr);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);
    graph->uid = 950001;
    ggml_cgraph * reshaped_graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(reshaped_graph, reshaped_output);
    reshaped_graph->uid = 950002;

    std::vector<float> weight_data = make_router_weight(kInputSize, kOutputSize);
    const std::vector<float> input_data = make_router_input(kInputSize, 1);
    const std::vector<float> expected =
        router_projection_reference(input_data, weight_data, kInputSize, kOutputSize, 1);
    const auto reshaped_input_data = make_router_input(kInputSize / 2, 1);
    const auto reshaped_expected = router_projection_reference(
        reshaped_input_data, weight_data, kInputSize / 2, kOutputSize * 2, 1);
    ggml_backend_buffer_t imported = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), weight_data.data(), weight_data.size() * sizeof(float),
        weight_data.size() * sizeof(float));
    REQUIRE(imported != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(imported, weight, weight_data.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t transient = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(transient != nullptr);
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(reshaped_input, reshaped_input_data.data(), 0, reshaped_input_data.size() * sizeof(float));

    ggml_backend_hrx_retained_region region = {};
    REQUIRE(ggml_backend_hrx_get_retained_region(weight, region));
    REQUIRE(region.offset == 0);
    ggml_backend_hrx_retained_region alias_region = {};
    REQUIRE(ggml_backend_hrx_get_retained_region(weight_alias, alias_region));
    REQUIRE(alias_region.identity == region.identity);
    REQUIRE(alias_region.offset == region.offset);
    REQUIRE(alias_region.length == region.length);
    const auto before = backend_state->host_weights.stats();
    for (int run = 0; run < 2; ++run) {
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        std::vector<float> actual(expected.size());
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
        require_close(actual, expected, 1.0e-2f);
    }
    // Graph geometry changes how the same native bytes are interpreted, not their resident representation.
    for (int run = 0; run < 2; ++run) {
        REQUIRE(ggml_backend_graph_compute(backend, reshaped_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, reshaped_output), reshaped_expected, 1.0e-2f);
    }
    const auto after = backend_state->host_weights.stats();
    REQUIRE(after.misses == before.misses + 1);
    REQUIRE(after.allocation_count == before.allocation_count + 1);
    ggml_backend_hrx_cache_stats cache = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &cache));
    REQUIRE(cache.prepared_program_hits >= 1);
    std::vector<float> readback(weight_data.size());
    ggml_backend_tensor_get(weight, readback.data(), 0, readback.size() * sizeof(float));
    REQUIRE(readback == weight_data);

    ggml_backend_buffer_free(transient);
    ggml_backend_buffer_free(imported);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_mutable_host_input_after_writeback_case(bool hrx_host) {
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    auto * backend_state = static_cast<ggml_backend_hrx_context *>(backend->context);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    constexpr int64_t count = 128;
    ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, count);
    ggml_tensor * written = ggml_scale_inplace(ctx, input, 1.0f);
    ggml_tensor * output = ggml_scale(ctx, input, 2.0f);
    ggml_cgraph * writer = ggml_new_graph(ctx);
    ggml_cgraph * reader = ggml_new_graph(ctx);
    REQUIRE(written != nullptr);
    REQUIRE(output != nullptr);
    REQUIRE(writer != nullptr);
    REQUIRE(reader != nullptr);
    ggml_build_forward_expand(writer, written);
    ggml_build_forward_expand(reader, output);
    writer->uid = 950011;
    reader->uid = 950012;

    ggml_backend_buffer_type_t host_type = hrx_host ?
        ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)) : ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_t host = ggml_backend_buft_alloc_buffer(host_type, ggml_nbytes(input));
    REQUIRE(host != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(host, input, ggml_backend_buffer_get_base(host)) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_t device = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(device != nullptr);

    const std::vector<float> previous = make_pattern_f32(count, 21, 0.01f);
    const std::vector<float> current = make_pattern_f32(count, 42, 0.03f);
    std::vector<float> expected = current;
    for (float & value : expected) {
        value *= 2.0f;
    }
    ggml_backend_hrx_cache_stats cold = {};
    for (int run = 0; run < 2; ++run) {
        ggml_backend_tensor_set(input, previous.data(), 0, ggml_nbytes(input));
        hrx_timeline_point_t before_writer = {};
        REQUIRE(!ggml::hrx::take_status(hrx_stream_get_timeline_position(backend_state->stream, &before_writer)));
        REQUIRE(ggml_backend_graph_compute_async(backend, writer) == GGML_STATUS_SUCCESS);
        REQUIRE(backend_state->graph_replay_state.has_pending_host_writebacks());
        hrx_timeline_point_t after_writer = {};
        REQUIRE(!ggml::hrx::take_status(hrx_stream_get_timeline_position(backend_state->stream, &after_writer)));
        const char * replay_setting = std::getenv("GGML_HRX_DISABLE_GRAPH_REPLAY");
        const bool replay_enabled = replay_setting == nullptr || replay_setting[0] == '0';
        if (replay_enabled) {
            // The recorded launch advances once; the queued host-download tail must advance again.
            REQUIRE(after_writer.value >= before_writer.value + 2);
        }
        REQUIRE(backend_state->graph_replay_state.has_pending_host_writebacks());
        // Finish reading registered host memory without draining the backend's deferred writebacks.
        REQUIRE(!ggml::hrx::take_status(hrx_stream_synchronize(backend_state->stream, HRX_WAIT_FLAG_NONE)));
        REQUIRE(backend_state->graph_replay_state.has_pending_host_writebacks());
        // Qwen's metadata initialization writes staged inputs; the next microbatch supplies new host values.
        ggml_backend_tensor_set(input, current.data(), 0, ggml_nbytes(input));
        REQUIRE(ggml_backend_graph_compute_async(backend, reader) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, output), expected, 1.0e-6f);
        if (run == 0) {
            REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &cold));
        } else {
            ggml_backend_hrx_cache_stats warm = {};
            REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &warm));
            REQUIRE(warm.graph_program_builds == cold.graph_program_builds);
            REQUIRE(warm.prepared_program_builds == cold.prepared_program_builds);
            REQUIRE(warm.prepared_program_hits >= cold.prepared_program_hits + 2);
        }
    }

    ggml_backend_buffer_free(device);
    ggml_backend_buffer_free(host);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

enum class PackedWeightSourceKind { Imported, CpuHost, HrxHost, CoherentSubregion };

static void run_weight_persistence_sequence_case() {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 64;
    ggml_backend_t cpu = init_cpu_backend();
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(cpu != nullptr && backend != nullptr);
    auto * state = static_cast<ggml_backend_hrx_context *>(backend->context);
    state->graph_programs.set_row64_weight_policy(false);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr && hrx_ctx != nullptr);
    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q4_K, input_size, output_size);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q4_K, input_size, output_size);
    ggml_tensor * cpu_second_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q4_K, input_size, output_size);
    ggml_tensor * hrx_second_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q4_K, input_size, output_size);
    ggml_tensor * cpu_third_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q4_K, input_size, output_size);
    ggml_tensor * hrx_third_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q4_K, input_size, output_size);
    ggml_tensor * cpu_ids = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, 3);
    ggml_tensor * hrx_ids = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, 3);
    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, 3);
    ggml_tensor * hrx_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, 3);
    ggml_tensor * cpu_rows = ggml_get_rows(cpu_ctx, cpu_weight, cpu_ids);
    ggml_tensor * cpu_second_rows = ggml_get_rows(cpu_ctx, cpu_second_weight, cpu_ids);
    ggml_tensor * cpu_third_rows = ggml_get_rows(cpu_ctx, cpu_third_weight, cpu_ids);
    ggml_tensor * cpu_matmul = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_input);
    ggml_tensor * cpu_third_matmul = ggml_mul_mat(cpu_ctx, cpu_third_weight, cpu_input);
    ggml_tensor * cpu_no_weight_output = ggml_add(cpu_ctx, cpu_input, cpu_input);
    ggml_cgraph * cpu_native = ggml_new_graph(cpu_ctx);
    ggml_cgraph * cpu_packed = ggml_new_graph(cpu_ctx);
    ggml_cgraph * cpu_third_packed = ggml_new_graph(cpu_ctx);
    ggml_cgraph * cpu_second_native = ggml_new_graph(cpu_ctx);
    ggml_cgraph * cpu_no_weight = ggml_new_graph(cpu_ctx);
    ggml_build_forward_expand(cpu_native, cpu_rows);
    ggml_build_forward_expand(cpu_packed, cpu_matmul);
    ggml_build_forward_expand(cpu_third_packed, cpu_third_matmul);
    ggml_build_forward_expand(cpu_second_native, cpu_second_rows);
    ggml_build_forward_expand(cpu_no_weight, cpu_no_weight_output);
    ggml_cgraph * cpu_two_weights = ggml_new_graph(cpu_ctx);
    ggml_build_forward_expand(cpu_two_weights, cpu_rows);
    ggml_build_forward_expand(cpu_two_weights, cpu_third_rows);

    ggml_tensor * hrx_rows = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_tensor * hrx_matmul = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_tensor * hrx_third_matmul = ggml_mul_mat(hrx_ctx, hrx_third_weight, hrx_input);
    ggml_tensor * hrx_rows_structural = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_tensor * hrx_matmul_structural = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_tensor * hrx_second_rows = ggml_get_rows(hrx_ctx, hrx_second_weight, hrx_ids);
    ggml_tensor * hrx_third_rows = ggml_get_rows(hrx_ctx, hrx_third_weight, hrx_ids);
    ggml_tensor * hrx_two_first = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_tensor * hrx_two_second = ggml_get_rows(hrx_ctx, hrx_third_weight, hrx_ids);
    ggml_tensor * hrx_no_weight_output = ggml_add(hrx_ctx, hrx_input, hrx_input);
    ggml_cgraph * hrx_native = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_packed = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_third_packed = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_native_structural = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_packed_structural = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_second_native = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_empty = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_no_weight = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_two_weights = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_two_weights_structural = ggml_new_graph(hrx_ctx);
    ggml_build_forward_expand(hrx_native, hrx_rows);
    ggml_build_forward_expand(hrx_packed, hrx_matmul);
    ggml_build_forward_expand(hrx_third_packed, hrx_third_matmul);
    ggml_build_forward_expand(hrx_native_structural, hrx_rows_structural);
    ggml_build_forward_expand(hrx_packed_structural, hrx_matmul_structural);
    ggml_build_forward_expand(hrx_second_native, hrx_second_rows);
    ggml_build_forward_expand(hrx_no_weight, hrx_no_weight_output);
    ggml_build_forward_expand(hrx_two_weights, hrx_rows);
    ggml_build_forward_expand(hrx_two_weights, hrx_third_rows);
    ggml_build_forward_expand(hrx_two_weights_structural, hrx_two_first);
    ggml_build_forward_expand(hrx_two_weights_structural, hrx_two_second);
    hrx_native->uid = 951061;
    hrx_packed->uid = 951062;
    hrx_third_packed->uid = 951069;
    hrx_native_structural->uid = 951063;
    hrx_packed_structural->uid = 951064;
    hrx_second_native->uid = 951067;
    hrx_no_weight->uid = 951068;
    hrx_two_weights->uid = 951065;
    hrx_two_weights_structural->uid = 951066;

    std::vector<uint8_t> weight = make_matmul_weight_bytes(GGML_TYPE_Q4_K, input_size, output_size, 11);
    std::vector<uint8_t> second_weight = make_matmul_weight_bytes(GGML_TYPE_Q4_K, input_size, output_size, 23);
    std::vector<uint8_t> source_storage(weight.size() + second_weight.size());
    std::copy(weight.begin(), weight.end(), source_storage.begin());
    std::copy(second_weight.begin(), second_weight.end(), source_storage.begin() + weight.size());
    ggml_backend_buffer_t imported = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), source_storage.data(), source_storage.size(), source_storage.size());
    REQUIRE(imported != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, source_storage.data()) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_tensor_alloc(imported, hrx_second_weight, source_storage.data() + weight.size()) ==
            GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<uint8_t> third_weight = make_matmul_weight_bytes(GGML_TYPE_Q4_K, input_size, output_size, 47);
    ggml_backend_buffer_t third_imported = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), third_weight.data(), third_weight.size(), third_weight.size());
    REQUIRE(third_imported != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(third_imported, hrx_third_weight, third_weight.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(third_imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t cpu_tensors = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu);
    ggml_backend_buffer_t hrx_tensors = ggml_backend_alloc_ctx_tensors(hrx_ctx, backend);
    REQUIRE(cpu_tensors != nullptr && hrx_tensors != nullptr);
    ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
    ggml_backend_tensor_set(cpu_second_weight, second_weight.data(), 0, second_weight.size());
    ggml_backend_tensor_set(cpu_third_weight, third_weight.data(), 0, third_weight.size());
    const std::array<int32_t, 3> ids = { 0, 1, 63 };
    set_tensor_pair_bytes(cpu, cpu_ids, backend, hrx_ids, ids.data(), sizeof(ids));
    const std::vector<float> input = make_pattern_f32(input_size * 3, 17, 0.01f);
    set_tensor_pair_bytes(cpu, cpu_input, backend, hrx_input, input.data(), input.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_native) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_packed) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_third_packed) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_second_native) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_no_weight) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_two_weights) == GGML_STATUS_SUCCESS);
    const std::vector<float> expected_native = get_f32_tensor(cpu, cpu_rows);
    const std::vector<float> expected_packed = get_f32_tensor(cpu, cpu_matmul);
    const std::vector<float> expected_third_packed = get_f32_tensor(cpu, cpu_third_matmul);
    const std::vector<float> expected_second = get_f32_tensor(cpu, cpu_second_rows);
    const std::vector<float> expected_third = get_f32_tensor(cpu, cpu_third_rows);
    const std::vector<float> expected_no_weight = get_f32_tensor(cpu, cpu_no_weight_output);
    float source_gap = 0.0f;
    for (size_t index = 0; index < expected_native.size(); ++index) {
        source_gap = std::max(source_gap, std::fabs(expected_native[index] - expected_second[index]));
    }
    REQUIRE(source_gap > 0.1f);
    REQUIRE(std::any_of(expected_packed.begin(), expected_packed.end(),
                        [](float value) { return std::fabs(value) > 0.1f; }));

    auto execute = [&](ggml_cgraph * graph, ggml_tensor * output, const std::vector<float> & expected,
                       size_t live_allocations) {
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, output), expected, 2.0e-2f, 3.0e-2f);
        ggml_backend_hrx_cache_stats stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &stats));
        REQUIRE(stats.weight_live_allocations == live_allocations);
        return stats;
    };
    const auto native_first = execute(hrx_native, hrx_rows, expected_native, 1);
    REQUIRE(native_first.weight_materializations == 1);
    REQUIRE(native_first.weight_duplicate_warnings == 0);
    const auto packed_first = execute(hrx_packed, hrx_matmul, expected_packed, 2);
    REQUIRE(packed_first.weight_materializations == 2);
    REQUIRE(packed_first.weight_live_bytes == 2 * weight.size());
    REQUIRE(packed_first.weight_duplicate_warnings == 1);
    for (int cycle = 0; cycle < 3; ++cycle) {
        const auto native = execute(hrx_native, hrx_rows, expected_native, 2);
        const auto packed = execute(hrx_packed, hrx_matmul, expected_packed, 2);
        for (const auto & warm : { native, packed }) {
            REQUIRE(warm.weight_materializations == packed_first.weight_materializations);
            REQUIRE(warm.weight_uploaded_bytes == packed_first.weight_uploaded_bytes);
            REQUIRE(warm.weight_duplicate_warnings == packed_first.weight_duplicate_warnings);
            REQUIRE(warm.prepared_program_builds == packed_first.prepared_program_builds);
            REQUIRE(warm.prepared_program_hits > packed_first.prepared_program_hits);
        }
    }
    const bool replay_disabled = ggml::hrx::graph_replay_disabled_by_environment();
    const auto recorded_native = ggml::hrx::GraphExecutor(*state).execute(*hrx_native);
    REQUIRE(recorded_native.success());
    REQUIRE(recorded_native.graph_replay_event == (replay_disabled ? ggml::hrx::HrxGraphReplayEvent::Disabled :
                                                     ggml::hrx::HrxGraphReplayEvent::Hit));
    ggml_backend_synchronize(backend);

    const auto structural_before = state->prepared_programs.stats();
    execute(hrx_native_structural, hrx_rows_structural, expected_native, 2);
    execute(hrx_packed_structural, hrx_matmul_structural, expected_packed, 2);
    const auto structural_return = execute(hrx_native_structural, hrx_rows_structural, expected_native, 2);
    REQUIRE(structural_return.weight_materializations == packed_first.weight_materializations);
    REQUIRE(structural_return.weight_uploaded_bytes == packed_first.weight_uploaded_bytes);
    REQUIRE(state->prepared_programs.stats().builds > structural_before.builds);
    const auto distinct_second = execute(hrx_second_native, hrx_second_rows, expected_second, 3);
    REQUIRE(distinct_second.weight_materializations == structural_return.weight_materializations + 1);
    REQUIRE(distinct_second.weight_duplicate_warnings == packed_first.weight_duplicate_warnings);
    REQUIRE(ggml_backend_graph_compute(backend, hrx_empty) == GGML_STATUS_SUCCESS);
    REQUIRE(hrx_no_weight->n_nodes > 0);
    const auto no_weight = execute(hrx_no_weight, hrx_no_weight_output, expected_no_weight, 3);
    REQUIRE(no_weight.weight_materializations == distinct_second.weight_materializations);
    REQUIRE(no_weight.weight_uploaded_bytes == distinct_second.weight_uploaded_bytes);
    REQUIRE(no_weight.weight_live_bytes == distinct_second.weight_live_bytes);
    execute(hrx_native, hrx_rows, expected_native, 3);
    execute(hrx_second_native, hrx_second_rows, expected_second, 3);
    const auto packed_reused = execute(hrx_packed, hrx_matmul, expected_packed, 3);
    REQUIRE(packed_reused.weight_materializations == no_weight.weight_materializations);
    REQUIRE(packed_reused.weight_uploaded_bytes == no_weight.weight_uploaded_bytes);

    auto verify_two_weights = [&](ggml_cgraph * graph, ggml_tensor * first, ggml_tensor * second) {
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, first), expected_native, 2.0e-2f, 3.0e-2f);
        require_close(get_f32_tensor(backend, second), expected_third, 2.0e-2f, 3.0e-2f);
        REQUIRE(state->host_weights.stats().allocation_count == 3);
    };
    auto fail_then_retry = [&](ggml_cgraph * two_weights, ggml_tensor * first, ggml_tensor * second) {
        ggml_backend_synchronize(backend);
        state->graph_programs.clear();
        state->prepared_programs.clear();
        state->host_weights.clear();
        const auto before_failure = execute(hrx_second_native, hrx_second_rows, expected_second, 1);
        const auto owner = state->graph_programs.get_or_build(
            *hrx_two_weights, ggml::hrx::get_qwen_kernel_corpus(), state->device->architecture);
        REQUIRE(owner.valid());
        state->host_weights.fail_cold_acquire_after_for_test(1);
        REQUIRE(ggml_backend_graph_compute(backend, two_weights) == GGML_STATUS_FAILED);
        ggml_backend_synchronize(backend);
        ggml_backend_hrx_cache_stats failed = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &failed));
        REQUIRE(failed.weight_live_allocations == 2);
        REQUIRE(failed.weight_materializations == before_failure.weight_materializations + 1);
        const auto preserved_second = execute(hrx_second_native, hrx_second_rows, expected_second, 2);
        REQUIRE(preserved_second.weight_materializations == failed.weight_materializations);
        verify_two_weights(two_weights, first, second);
        REQUIRE(state->host_weights.stats().misses == failed.weight_materializations + 1);
    };
    fail_then_retry(hrx_two_weights, hrx_rows, hrx_third_rows);
    fail_then_retry(hrx_two_weights_structural, hrx_two_first, hrx_two_second);
    execute(hrx_third_packed, hrx_third_matmul, expected_third_packed, 4);
    const auto all_layouts = execute(hrx_packed, hrx_matmul, expected_packed, 5);
    ggml_backend_synchronize(backend);
    state->graph_programs.clear();
    state->prepared_programs.clear();
    REQUIRE(state->host_weights.stats().allocation_count == 5);
    const auto rebuilt = execute(hrx_packed, hrx_matmul, expected_packed, 5);
    REQUIRE(rebuilt.weight_materializations == all_layouts.weight_materializations);
    REQUIRE(rebuilt.weight_uploaded_bytes == all_layouts.weight_uploaded_bytes);

    ggml_backend_buffer_free(hrx_tensors);
    ggml_backend_buffer_free(cpu_tensors);
    ggml_backend_buffer_free(imported);
    ggml_backend_buffer_free(third_imported);
    ggml_free(hrx_ctx);
    ggml_free(cpu_ctx);
    ggml_backend_free(backend);
    ggml_backend_free(cpu);
}

static void run_failed_submission_weight_lifetime_case(bool uncached = false) {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 64;
    const char * old_flag = std::getenv("GGML_HRX_DISABLE_GRAPH_REPLAY");
    const bool had_flag = old_flag != nullptr;
    const std::string old_flag_value = had_flag ? old_flag : "";
    REQUIRE(setenv("GGML_HRX_DISABLE_GRAPH_REPLAY", "0", 1) == 0);

    ggml_backend_t cpu = init_cpu_backend();
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(cpu != nullptr && backend != nullptr);
    auto * state = static_cast<ggml_backend_hrx_context *>(backend->context);
    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr && hrx_ctx != nullptr);
    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q4_K, input_size, output_size);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q4_K, input_size, output_size);
    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, 3);
    ggml_tensor * hrx_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, 3);
    ggml_tensor * cpu_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_input);
    ggml_tensor * hrx_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    hrx_graph->uid = 951081;

    std::vector<uint8_t> weight = make_matmul_weight_bytes(GGML_TYPE_Q4_K, input_size, output_size, 59);
    ggml_backend_buffer_t imported = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), weight.data(), weight.size(), weight.size());
    REQUIRE(imported != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, weight.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t input_host = ggml_backend_buft_alloc_buffer(
        ggml_backend_cpu_buffer_type(), ggml_nbytes(hrx_input));
    REQUIRE(input_host != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(input_host, hrx_input, ggml_backend_buffer_get_base(input_host)) ==
            GGML_STATUS_SUCCESS);
    ggml_backend_buffer_t cpu_tensors = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu);
    ggml_backend_buffer_t hrx_tensors = ggml_backend_alloc_ctx_tensors(hrx_ctx, backend);
    REQUIRE(cpu_tensors != nullptr && hrx_tensors != nullptr);
    ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
    const std::vector<float> input = make_pattern_f32(input_size * 3, 41, 0.01f);
    set_tensor_pair_bytes(cpu, cpu_input, backend, hrx_input, input.data(), input.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_graph) == GGML_STATUS_SUCCESS);
    const std::vector<float> expected = get_f32_tensor(cpu, cpu_output);
    REQUIRE(std::any_of(expected.begin(), expected.end(), [](float value) { return std::fabs(value) > 0.1f; }));
    const std::vector<float> poisoned(expected.size(), 123.0f);
    ggml_backend_tensor_set(hrx_output, poisoned.data(), 0, poisoned.size() * sizeof(float));
    REQUIRE(std::any_of(expected.begin(), expected.end(),
                        [](float value) { return std::fabs(value - 123.0f) > 0.1f; }));

    auto bind = [&](const ggml::hrx::GraphProgram & program, ggml_cgraph & graph) {
        auto match = program.match_trusted_graph(graph, true);
        REQUIRE(match.valid());
        std::vector<ggml::hrx::CommandProgramBinding> external_bindings;
        for (const auto & external : match.external_bindings) {
            ggml::hrx::ValueBufferBinding buffer;
            REQUIRE(ggml_backend_hrx_resolve_value_buffer(external.tensor, buffer));
            external_bindings.push_back(ggml::hrx::make_command_program_binding(
                external.value, buffer, ggml_nbytes(external.tensor) == 0));
        }
        auto bindings = ggml::hrx::CommandProgramBindings::from_bindings(std::move(external_bindings));
        REQUIRE(bindings.valid());
        return bindings;
    };
    auto packed_lookup = state->graph_programs.get_or_build(
        *hrx_graph, ggml::hrx::get_qwen_kernel_corpus(), state->device->architecture);
    REQUIRE(packed_lookup.valid());
    auto packed_bindings = bind(*packed_lookup.program, *hrx_graph);
    auto packed_demands = ggml::hrx::collect_command_program_weight_demands(
        packed_lookup.program->commands(), packed_bindings);
    REQUIRE(packed_demands.valid());
    REQUIRE(packed_demands.weights.size() == 1 && packed_demands.weights.front().requires_materialization);
    const auto packed_source = packed_demands.weights.front().source;
    REQUIRE(packed_source.layout != ggml::hrx::kNativeWeightLayout);
    REQUIRE(packed_source.materialized_length > 0);
    auto preuploaded = state->host_weights.acquire(state->device->device, state->stream,
                                                   state->host_transfers, packed_source);
    REQUIRE(preuploaded.valid());
    ggml_backend_synchronize(backend);
    preuploaded.lease = {};
    const ggml::hrx::CommandProgramExecutionContext execution_context = {
        state->device->device, state->stream, state->device->architecture.c_str(),
        &ggml::hrx::get_qwen_kernel_corpus(), &state->kernel_executables, &state->transient_arena,
        &state->host_transfers, &state->host_weights, &state->device->host_buffers, &state->graph_replay_state,
    };
    std::shared_ptr<ggml::hrx::PreparedCommandProgramCacheEntry> entry;
    std::unique_ptr<ggml::hrx::PreparedCommandProgram> uncached_prepared;
    ggml::hrx::PreparedCommandProgram * prepared = nullptr;
    if (uncached) {
        uncached_prepared = std::make_unique<ggml::hrx::PreparedCommandProgram>(
            ggml::hrx::prepare_command_program(execution_context, packed_lookup.program->commands(), packed_bindings));
        REQUIRE(uncached_prepared->valid());
        REQUIRE(ggml::hrx::bind_and_execute_prepared_command_program(
            execution_context, packed_lookup.program->commands(), packed_bindings, *uncached_prepared));
        prepared = uncached_prepared.get();
    } else {
        entry = state->prepared_programs.get_or_create(
            execution_context, packed_lookup.program->uid(), packed_lookup.program->command_shape_hash(), packed_bindings);
        const auto execution = state->prepared_programs.execute_with_result(
            execution_context, packed_lookup.program->commands(), packed_bindings, entry);
        REQUIRE(execution.success);
        REQUIRE(entry->recorded.valid());
        prepared = &entry->prepared;
    }
    REQUIRE(!prepared->host_staging.empty());
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_set(hrx_output, poisoned.data(), 0, poisoned.size() * sizeof(float));
    // The invalid final command fails after the real weight reader is queued, before the completion boundary.
    prepared->commands.emplace_back();
    hrx_semaphore_t gate = nullptr;
    REQUIRE(!ggml::hrx::take_status(hrx_semaphore_create(state->device->device, 0, &gate)));
    REQUIRE(!ggml::hrx::take_status(hrx_stream_wait_on(state->stream, { gate, 1 })));
    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    bool finished = false;
    bool timed_out = false;
    std::thread watchdog([&] {
        std::unique_lock<std::mutex> lock(gate_mutex);
        if (!gate_cv.wait_for(lock, std::chrono::seconds(5), [&] { return finished; })) {
            timed_out = true;
            hrx_status_t signal = hrx_semaphore_signal(gate, 1);
            hrx_status_ignore(signal);
        }
    });
    const bool execution_failed = !ggml::hrx::execute_prepared_command_program(
        execution_context, *prepared);
    std::weak_ptr<ggml::hrx::PreparedCommandProgramCacheEntry> sole_resource = entry;
    const bool flush_ok = !ggml::hrx::take_status(hrx_stream_flush(state->stream));
    entry.reset();
    uncached_prepared.reset();
    if (uncached) {
        state->graph_programs.clear();
        state->kernel_executables.clear();
    }
    const auto pending_stats = state->host_weights.stats();
    bool stream_complete = true;
    const bool query_ok = !ggml::hrx::take_status(hrx_stream_query(state->stream, &stream_complete));
    const bool cache_only_owner = sole_resource.use_count() == 1;
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        finished = true;
    }
    gate_cv.notify_one();
    const bool signal_ok = !ggml::hrx::take_status(hrx_semaphore_signal(gate, 1));
    watchdog.join();
    REQUIRE(execution_failed && flush_ok && query_ok && signal_ok && !timed_out);
    REQUIRE(!stream_complete);
    REQUIRE(cache_only_owner == !uncached);
    REQUIRE(sole_resource.expired() == uncached);
    REQUIRE(pending_stats.allocation_count == 1);
    REQUIRE(pending_stats.resident_bytes == packed_source.materialized_length);

    REQUIRE(!ggml::hrx::take_status(hrx_stream_synchronize(state->stream, HRX_WAIT_FLAG_NONE)));
    require_close(get_f32_tensor(backend, hrx_output), expected, 2.0e-2f, 3.0e-2f);
    REQUIRE(sole_resource.expired() == uncached);
    const auto completed = state->host_weights.stats();
    REQUIRE(completed.allocation_count == 1);
    REQUIRE(completed.resident_bytes == packed_source.materialized_length);
    state->graph_programs.clear();
    state->prepared_programs.clear();
    REQUIRE(sole_resource.expired());
    REQUIRE(state->host_weights.stats().allocation_count == 1);
    state->host_weights.clear();
    REQUIRE(state->host_weights.stats().allocation_count == 0);
    hrx_semaphore_release(gate);
    ggml_backend_buffer_free(hrx_tensors);
    ggml_backend_buffer_free(cpu_tensors);
    ggml_backend_buffer_free(imported);
    ggml_backend_buffer_free(input_host);
    ggml_free(hrx_ctx);
    ggml_free(cpu_ctx);
    ggml_backend_free(backend);
    ggml_backend_free(cpu);
    restore_environment_value("GGML_HRX_DISABLE_GRAPH_REPLAY", had_flag, old_flag_value);
}

static void run_imported_packed_weight_case(ggml_type weight_type,
                                            PackedWeightSourceKind source_kind = PackedWeightSourceKind::Imported) {
    static constexpr int64_t kInputSize = 2048;
    static constexpr int64_t kOutputSize = 128;
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(cpu_backend != nullptr);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, kInputSize, kOutputSize);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, kInputSize, kOutputSize);
    ggml_tensor * cpu_decode_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kInputSize, 1);
    ggml_tensor * hrx_decode_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kInputSize, 1);
    ggml_tensor * cpu_other_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kInputSize, 1);
    ggml_tensor * hrx_other_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kInputSize, 1);
    ggml_tensor * cpu_norm_weight = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, kInputSize);
    ggml_tensor * hrx_norm_weight = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, kInputSize);
    ggml_tensor * cpu_prefill_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kInputSize, 32);
    ggml_tensor * hrx_prefill_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kInputSize, 32);
    ggml_tensor * cpu_prefill_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_prefill_input);
    ggml_tensor * hrx_prefill_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_prefill_input);
    ggml_cgraph * cpu_prefill = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_prefill = ggml_new_graph(hrx_ctx);
    ggml_build_forward_expand(cpu_prefill, cpu_prefill_output);
    ggml_build_forward_expand(hrx_prefill, hrx_prefill_output);
    hrx_prefill->uid = 951004;
    ggml_tensor * cpu_native_indices = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, 3);
    ggml_tensor * hrx_native_indices = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, 3);
    ggml_tensor * cpu_decode_rhs = build_rmsnorm_mul_graph(cpu_ctx, cpu_decode_input, cpu_norm_weight);
    ggml_tensor * hrx_decode_rhs = build_rmsnorm_mul_graph(hrx_ctx, hrx_decode_input, hrx_norm_weight);
    ggml_tensor * cpu_decode_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_decode_rhs);
    ggml_tensor * hrx_decode_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_decode_rhs);
    ggml_tensor * cpu_other_rhs = build_rmsnorm_mul_graph(cpu_ctx, cpu_other_input, cpu_norm_weight);
    ggml_tensor * hrx_other_rhs = build_rmsnorm_mul_graph(hrx_ctx, hrx_other_input, hrx_norm_weight);
    ggml_tensor * cpu_other_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_other_rhs);
    ggml_tensor * hrx_other_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_other_rhs);
    ggml_tensor * cpu_native_output = ggml_get_rows(cpu_ctx, cpu_weight, cpu_native_indices);
    ggml_tensor * hrx_native_output = ggml_get_rows(hrx_ctx, hrx_weight, hrx_native_indices);
    const bool cpu_host_source = source_kind == PackedWeightSourceKind::CpuHost;
    const bool hrx_host_source = source_kind == PackedWeightSourceKind::HrxHost;
    const bool coherent_subregion = source_kind == PackedWeightSourceKind::CoherentSubregion;
    ggml_cgraph * cpu_decode = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_decode = ggml_new_graph(hrx_ctx);
    ggml_cgraph * cpu_other = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_other = ggml_new_graph(hrx_ctx);
    ggml_cgraph * cpu_native = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_native = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_decode != nullptr && hrx_decode != nullptr && cpu_other != nullptr && hrx_other != nullptr);
    REQUIRE(cpu_native != nullptr && hrx_native != nullptr);
    ggml_build_forward_expand(cpu_decode, cpu_decode_output);
    ggml_build_forward_expand(hrx_decode, hrx_decode_output);
    ggml_build_forward_expand(cpu_other, cpu_other_output);
    ggml_build_forward_expand(hrx_other, hrx_other_output);
    ggml_build_forward_expand(cpu_native, cpu_native_output);
    ggml_build_forward_expand(hrx_native, hrx_native_output);
    hrx_decode->uid = 951001;
    hrx_native->uid = 951002;
    hrx_other->uid = 951003;

    std::vector<uint8_t> source = make_matmul_weight_bytes(weight_type, kInputSize, kOutputSize, 6);
    ggml_backend_buffer_t imported = nullptr;
    ggml_backend_buffer_t owner = nullptr;
    ggml_tensor * owner_weight = nullptr;
    uint8_t * coherent_owner_base = nullptr;
    auto * backend_state = static_cast<ggml_backend_hrx_context *>(hrx_backend->context);
    if (source_kind == PackedWeightSourceKind::Imported) {
        backend_state->graph_programs.set_row64_weight_policy(false);
    }
    if (cpu_host_source) {
        imported = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), source.size());
        REQUIRE(imported != nullptr);
        REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, ggml_backend_buffer_get_base(imported)) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_set(hrx_weight, source.data(), 0, source.size());
    } else if (hrx_host_source) {
        imported = ggml_backend_buft_alloc_buffer(
            ggml_backend_dev_host_buffer_type(ggml_backend_get_device(hrx_backend)), source.size());
        REQUIRE(imported != nullptr);
        REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, ggml_backend_buffer_get_base(imported)) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_set(hrx_weight, source.data(), 0, source.size());
    } else if (coherent_subregion) {
        const bool original_direct = backend_state->device->use_direct_host_bindings;
        backend_state->device->use_direct_host_bindings = true;
        owner = ggml_backend_buft_alloc_buffer(
            ggml_backend_dev_host_buffer_type(ggml_backend_get_device(hrx_backend)), source.size() + 256);
        backend_state->device->use_direct_host_bindings = original_direct;
        REQUIRE(owner != nullptr);
        auto * owner_base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(owner));
        coherent_owner_base = owner_base;
        owner_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, kInputSize, kOutputSize);
        REQUIRE(ggml_backend_tensor_alloc(owner, owner_weight, owner_base + 256) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_set(owner_weight, source.data(), 0, source.size());
        imported = ggml_backend_dev_buffer_from_host_ptr(
            ggml_backend_get_device(hrx_backend), owner_base + 256, source.size(), source.size());
        REQUIRE(imported != nullptr);
        REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, owner_base + 256) == GGML_STATUS_SUCCESS);
    } else {
        imported = ggml_backend_dev_buffer_from_host_ptr(
            ggml_backend_get_device(hrx_backend), source.data(), source.size(), source.size());
        REQUIRE(imported != nullptr);
        REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, source.data()) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_buffer_set_usage(imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t decode_host = ggml_backend_buft_alloc_buffer(
        ggml_backend_dev_host_buffer_type(ggml_backend_get_device(hrx_backend)), 2 * ggml_nbytes(hrx_decode_input));
    ggml_backend_buffer_t other_host = ggml_backend_buft_alloc_buffer(
        ggml_backend_dev_host_buffer_type(ggml_backend_get_device(hrx_backend)), ggml_nbytes(hrx_other_input));
    REQUIRE(decode_host != nullptr && other_host != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(decode_host, hrx_decode_input, ggml_backend_buffer_get_base(decode_host)) ==
            GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_tensor_alloc(other_host, hrx_other_input, ggml_backend_buffer_get_base(other_host)) ==
            GGML_STATUS_SUCCESS);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    REQUIRE(hrx_buffer != nullptr && cpu_buffer != nullptr);
    ggml_backend_tensor_set(cpu_weight, source.data(), 0, source.size());
    const std::vector<float> prefill_input = make_pattern_f32(kInputSize * 32, 89, 0.01f);
    set_tensor_pair_bytes(cpu_backend, cpu_prefill_input, hrx_backend, hrx_prefill_input, prefill_input.data(),
                          prefill_input.size() * sizeof(float));
    const std::vector<float> decode_input = make_pattern_f32(kInputSize, 7, 0.01f);
    const std::array<int32_t, 3> native_indices = { 1, 17, 63 };
    set_tensor_pair_bytes(cpu_backend, cpu_decode_input, hrx_backend, hrx_decode_input, decode_input.data(),
                          decode_input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_other_input, hrx_backend, hrx_other_input, decode_input.data(),
                          decode_input.size() * sizeof(float));
    const std::vector<float> norm_weight = make_weight(kInputSize);
    set_tensor_pair_bytes(cpu_backend, cpu_norm_weight, hrx_backend, hrx_norm_weight, norm_weight.data(),
                          norm_weight.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_native_indices, hrx_backend, hrx_native_indices, native_indices.data(),
                          native_indices.size() * sizeof(int32_t));

    auto compute_and_compare = [&](ggml_cgraph * cpu_graph, ggml_cgraph * hrx_graph,
                                   ggml_tensor * cpu_output, ggml_tensor * hrx_output) {
        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0f, 3.0e-2f);
    };

    if (source_kind != PackedWeightSourceKind::Imported) {
        REQUIRE(!ggml_backend_hrx_weight_has_repackable_source(hrx_weight));
        ggml::hrx::ValueBufferBinding source_binding;
        REQUIRE(ggml_backend_hrx_resolve_value_buffer(hrx_weight, source_binding));
        REQUIRE(source_binding.source_host_data != nullptr);
        REQUIRE(source_binding.capacity >= source.size());
        REQUIRE((source_binding.buffer != nullptr) == coherent_subregion);
        REQUIRE((source_binding.host_data != nullptr) == !coherent_subregion);
        if (coherent_subregion) {
            REQUIRE(source_binding.source_host_data == coherent_owner_base);
            REQUIRE(source_binding.offset == 256);
            REQUIRE(source_binding.capacity == source.size() + 256);
        }
        ggml_backend_hrx_cache_stats before_stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &before_stats));
        compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
        ggml_backend_hrx_cache_stats first_stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &first_stats));
        const uint64_t expected_materializations = coherent_subregion ? 0 : 1;
        REQUIRE(first_stats.weight_materializations == expected_materializations);
        const size_t first_uploaded_bytes = first_stats.weight_uploaded_bytes;

        // Immutable GGUF weights retain one native copy while mutable inputs change.
        const std::vector<float> shifted_input = make_pattern_f32(kInputSize, 79, 0.06f);
        set_tensor_pair_bytes(cpu_backend, cpu_decode_input, hrx_backend, hrx_decode_input, shifted_input.data(),
                              shifted_input.size() * sizeof(float));
        compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
        ggml_backend_hrx_cache_stats repeated_stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &repeated_stats));
        REQUIRE(repeated_stats.graph_program_builds == first_stats.graph_program_builds);
        REQUIRE(repeated_stats.prepared_program_builds == first_stats.prepared_program_builds);
        REQUIRE(repeated_stats.prepared_program_hits > first_stats.prepared_program_hits);
        REQUIRE(repeated_stats.weight_materializations == expected_materializations);
        REQUIRE(repeated_stats.weight_uploaded_bytes == first_uploaded_bytes);

        auto lookup = backend_state->graph_programs.get_or_build(
            *hrx_decode, ggml::hrx::get_qwen_kernel_corpus(), backend_state->device->architecture);
        REQUIRE(lookup.valid());
        const auto * weight_value = lookup.program->graph().values().find_tensor(hrx_weight);
        REQUIRE(weight_value != nullptr);
        bool native_weight = false;
        for (const auto & command : lookup.program->commands().commands) {
            for (const auto & binding : command.bindings) {
                if (binding.value == weight_value->id) {
                    REQUIRE(binding.layout == ggml::hrx::kNativeWeightLayout);
                    native_weight = true;
                }
            }
        }
        REQUIRE(native_weight);
        auto match = lookup.program->match_trusted_graph(*hrx_decode, true);
        REQUIRE(match.valid());
        std::vector<ggml::hrx::CommandProgramBinding> external;
        for (const auto & slot : match.external_bindings) {
            ggml::hrx::ValueBufferBinding value;
            REQUIRE(ggml_backend_hrx_resolve_value_buffer(slot.tensor, value));
            external.push_back(ggml::hrx::make_command_program_binding(
                slot.value, value, ggml_nbytes(slot.tensor) == 0));
        }
        auto bindings = ggml::hrx::CommandProgramBindings::from_bindings(std::move(external));
        REQUIRE(bindings.valid());
        const auto * weight_binding = bindings.find_by_value(weight_value->id);
        REQUIRE(weight_binding != nullptr);
        REQUIRE(weight_binding->source_host_data == source_binding.source_host_data);
        REQUIRE(weight_binding->offset == source_binding.offset);
        REQUIRE(weight_binding->capacity == source_binding.capacity);
        const auto & corpus = ggml::hrx::get_qwen_kernel_corpus();
        const ggml::hrx::CommandProgramExecutionContext execution_context = {
            backend_state->device->device, backend_state->stream, backend_state->device->architecture.c_str(),
            &corpus, &backend_state->kernel_executables, &backend_state->transient_arena,
            &backend_state->host_transfers, &backend_state->host_weights, &backend_state->device->host_buffers,
            &backend_state->graph_replay_state,
        };
        auto prepared = ggml::hrx::prepare_command_program(
            execution_context, lookup.program->commands(), bindings);
        REQUIRE(prepared.valid());
        REQUIRE(prepared.resident_host_weights.size() == expected_materializations);
        const bool staged_weight = std::any_of(prepared.host_staging.begin(), prepared.host_staging.end(),
                                               [&](const auto & staging) { return staging.value == weight_value->id.value; });
        REQUIRE(!staged_weight);
        compute_and_compare(cpu_other, hrx_other, cpu_other_output, hrx_other_output);
        compute_and_compare(cpu_native, hrx_native, cpu_native_output, hrx_native_output);
        const std::vector<float> first_rows = get_f32_tensor(cpu_backend, cpu_native_output);
        const std::array<int32_t, 3> changed_indices = { 2, 19, 71 };
        set_tensor_pair_bytes(cpu_backend, cpu_native_indices, hrx_backend, hrx_native_indices,
                              changed_indices.data(), sizeof(changed_indices));
        compute_and_compare(cpu_native, hrx_native, cpu_native_output, hrx_native_output);
        const std::vector<float> changed_rows = get_f32_tensor(cpu_backend, cpu_native_output);
        bool token_rows_changed = false;
        for (size_t index = 0; index < changed_rows.size(); ++index) {
            token_rows_changed = token_rows_changed || std::fabs(first_rows[index] - changed_rows[index]) > 1.0e-3f;
        }
        REQUIRE(token_rows_changed);
        compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
        ggml_backend_hrx_cache_stats stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
        REQUIRE(stats.weight_materializations == expected_materializations);
        REQUIRE(stats.weight_uploaded_bytes == first_uploaded_bytes);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_backend_buffer_free(other_host);
        ggml_backend_buffer_free(decode_host);
        ggml_backend_buffer_free(imported);
        if (owner != nullptr) {
            ggml_backend_buffer_free(owner);
        }
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
        ggml_backend_free(cpu_backend);
        ggml_backend_free(hrx_backend);
        return;
    }

    ggml_backend_hrx_cache_stats stats = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE(stats.weight_live_allocations == 0);
    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE(stats.weight_materializations == 1);
    REQUIRE(stats.weight_live_allocations == 1);
    REQUIRE(stats.weight_live_bytes == stats.weight_uploaded_bytes);
    const size_t first_weight_uploaded_bytes = stats.weight_uploaded_bytes;
    const std::vector<float> first_output = get_f32_tensor(cpu_backend, cpu_decode_output);
    const std::vector<float> changed_input = make_pattern_f32(kInputSize, 41, 0.04f);
    set_tensor_pair_bytes(cpu_backend, cpu_decode_input, hrx_backend, hrx_decode_input, changed_input.data(),
                          changed_input.size() * sizeof(float));
    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    const std::vector<float> changed_output = get_f32_tensor(cpu_backend, cpu_decode_output);
    bool output_changed = false;
    for (size_t index = 0; index < changed_output.size(); ++index) {
        const float stale_difference = std::fabs(first_output[index] - changed_output[index]);
        const float allowed_difference = 1.0f + 3.0e-2f * std::fabs(changed_output[index]);
        output_changed = output_changed || stale_difference > allowed_difference;
    }
    REQUIRE(output_changed);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE(stats.prepared_program_builds == 1);
    REQUIRE(stats.prepared_program_hits >= 1);
    REQUIRE(stats.weight_materializations == 1);
    REQUIRE(stats.weight_uploaded_bytes == first_weight_uploaded_bytes);
    auto lookup = backend_state->graph_programs.get_or_build(
        *hrx_decode, ggml::hrx::get_qwen_kernel_corpus(), backend_state->device->architecture);
    REQUIRE(lookup.valid());
    REQUIRE(lookup.program->mutable_sources_current());
    auto bindings_for_match = [](const ggml::hrx::GraphProgramMatch & match) {
        std::vector<ggml::hrx::CommandProgramBinding> external;
        for (const auto & slot : match.external_bindings) {
            ggml::hrx::ValueBufferBinding value = {};
            REQUIRE(ggml_backend_hrx_resolve_value_buffer(slot.tensor, value));
            external.push_back(ggml::hrx::make_command_program_binding(
                slot.value, value, ggml_nbytes(slot.tensor) == 0));
        }
        return ggml::hrx::CommandProgramBindings::from_bindings(std::move(external));
    };
    const auto & replay_corpus = ggml::hrx::get_qwen_kernel_corpus();
    const ggml::hrx::CommandProgramExecutionContext replay_context = {
        backend_state->device->device, backend_state->stream, backend_state->device->architecture.c_str(),
        &replay_corpus, &backend_state->kernel_executables, &backend_state->transient_arena,
        &backend_state->host_transfers, &backend_state->host_weights, &backend_state->device->host_buffers,
        &backend_state->graph_replay_state,
    };
    auto staging_match = lookup.program->match_host_staging_graph(*hrx_decode);
    REQUIRE(staging_match.valid());
    auto staging_bindings = bindings_for_match(staging_match);
    REQUIRE(staging_bindings.valid());
    {
        const auto graph_replay = backend_state->prepared_programs.execute_with_result(
            replay_context, lookup.program->commands(), staging_bindings, lookup.program->prepared_entry());
        REQUIRE(graph_replay.success);
        const char * replay_setting = std::getenv("GGML_HRX_DISABLE_GRAPH_REPLAY");
        const bool replay_disabled = replay_setting != nullptr && replay_setting[0] != '\0' && replay_setting[0] != '0';
        const auto expected_graph_replay_event = replay_disabled ? ggml::hrx::HrxGraphReplayEvent::Disabled :
                                                           ggml::hrx::HrxGraphReplayEvent::Hit;
        REQUIRE(graph_replay.graph_replay_event == expected_graph_replay_event);
        ggml_backend_synchronize(hrx_backend);
    }
    const std::string row64_layout = weight_type == GGML_TYPE_Q4_K ?
        ggml::hrx::kQ4KPackedK256Row64Layout : ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout;
    bool selected_row64 = false;
    for (const ggml::hrx::Command & command : lookup.program->commands().commands) {
        for (const ggml::hrx::CommandBinding & binding : command.bindings) {
            selected_row64 = selected_row64 || binding.layout == row64_layout;
        }
    }
    REQUIRE(selected_row64);
    compute_and_compare(cpu_other, hrx_other, cpu_other_output, hrx_other_output);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE(stats.weight_materializations == 1);
    REQUIRE(stats.weight_live_allocations == 1);
    REQUIRE(stats.weight_reuses >= 1);
    REQUIRE(stats.graph_program_builds == 1);
    REQUIRE(stats.prepared_program_builds == 2);
    const std::vector<float> first_other_output = get_f32_tensor(cpu_backend, cpu_other_output);
    const std::vector<float> changed_other_input = make_pattern_f32(kInputSize, 67, 0.05f);
    set_tensor_pair_bytes(cpu_backend, cpu_other_input, hrx_backend, hrx_other_input, changed_other_input.data(),
                          changed_other_input.size() * sizeof(float));
    const auto prepared_before_other = backend_state->prepared_programs.stats();
    compute_and_compare(cpu_other, hrx_other, cpu_other_output, hrx_other_output);
    const std::vector<float> changed_other_output = get_f32_tensor(cpu_backend, cpu_other_output);
    bool other_output_changed = false;
    for (size_t index = 0; index < changed_other_output.size(); ++index) {
        const float stale_difference = std::fabs(first_other_output[index] - changed_other_output[index]);
        const float allowed_difference = 1.0f + 3.0e-2f * std::fabs(changed_other_output[index]);
        other_output_changed = other_output_changed || stale_difference > allowed_difference;
    }
    REQUIRE(other_output_changed);
    const auto prepared_after_other = backend_state->prepared_programs.stats();
    REQUIRE(prepared_after_other.builds == prepared_before_other.builds);
    REQUIRE(prepared_after_other.hits == prepared_before_other.hits + 1);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE(stats.weight_materializations == 1);
    auto full_match = lookup.program->match_trusted_graph(*hrx_other, true);
    REQUIRE(full_match.valid());
    auto full_bindings = bindings_for_match(full_match);
    REQUIRE(full_bindings.valid());
    {
        const auto cache_replay = backend_state->prepared_programs.execute_with_result(
            replay_context, lookup.program->uid(), lookup.program->command_shape_hash(), lookup.program->commands(),
            full_bindings);
        REQUIRE(cache_replay.success);
        REQUIRE(cache_replay.graph_replay_event ==
                (ggml::hrx::graph_replay_disabled_by_environment() ? ggml::hrx::HrxGraphReplayEvent::Disabled :
                                                                  ggml::hrx::HrxGraphReplayEvent::Hit));
        ggml_backend_synchronize(hrx_backend);
    }
    std::vector<uint8_t> readback(source.size());
    ggml_backend_tensor_get(hrx_weight, readback.data(), 0, readback.size());
    REQUIRE(readback == source);

    compute_and_compare(cpu_native, hrx_native, cpu_native_output, hrx_native_output);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    const uint64_t native_materializations = 2;
    REQUIRE(stats.weight_materializations == native_materializations);
    REQUIRE(stats.weight_live_allocations == native_materializations);
    const uint64_t uploaded_bytes = stats.weight_uploaded_bytes;
    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    compute_and_compare(cpu_native, hrx_native, cpu_native_output, hrx_native_output);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE(stats.weight_materializations == native_materializations);
    REQUIRE(stats.weight_live_allocations == native_materializations);
    REQUIRE(stats.weight_uploaded_bytes == uploaded_bytes);

    const auto warmed_layouts = stats;
    auto prefill_lookup = backend_state->graph_programs.get_or_build(
        *hrx_prefill, ggml::hrx::get_qwen_kernel_corpus(), backend_state->device->architecture);
    REQUIRE(prefill_lookup.valid());
    const auto * prefill_weight = prefill_lookup.program->graph().values().find_tensor(hrx_weight);
    REQUIRE(prefill_weight != nullptr);
    bool native_prefill = false;
    for (const auto & command : prefill_lookup.program->commands().commands) {
        for (const auto & binding : command.bindings) {
            if (binding.value == prefill_weight->id) {
                REQUIRE(binding.layout == ggml::hrx::kNativeWeightLayout);
                native_prefill = true;
            }
        }
    }
    REQUIRE(native_prefill);
    for (int cycle = 0; cycle < 3; ++cycle) {
        compute_and_compare(cpu_prefill, hrx_prefill, cpu_prefill_output, hrx_prefill_output);
        compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
        REQUIRE(stats.weight_materializations == warmed_layouts.weight_materializations);
        REQUIRE(stats.weight_uploaded_bytes == warmed_layouts.weight_uploaded_bytes);
        REQUIRE(stats.weight_live_allocations == warmed_layouts.weight_live_allocations);
        REQUIRE(stats.weight_live_bytes == warmed_layouts.weight_live_bytes);
        REQUIRE(stats.weight_duplicate_warnings == warmed_layouts.weight_duplicate_warnings);
    }
    REQUIRE(stats.weight_duplicate_warnings == 1);

    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    ggml_backend_hrx_cache_stats before_offset_change = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &before_offset_change));
    hrx_decode_input->data = static_cast<uint8_t *>(ggml_backend_buffer_get_base(decode_host)) +
                             ggml_nbytes(hrx_decode_input);
    const std::vector<float> shifted_input = make_pattern_f32(kInputSize, 79, 0.06f);
    set_tensor_pair_bytes(cpu_backend, cpu_decode_input, hrx_backend, hrx_decode_input, shifted_input.data(),
                          shifted_input.size() * sizeof(float));
    REQUIRE(!lookup.program->mutable_sources_current());
    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    ggml_backend_hrx_cache_stats after_offset_change = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &after_offset_change));
    REQUIRE(after_offset_change.prepared_program_builds == before_offset_change.prepared_program_builds + 1);
    REQUIRE(after_offset_change.weight_materializations == before_offset_change.weight_materializations);

    ggml_backend_buffer_t rebound_host = ggml_backend_buft_alloc_buffer(
        ggml_backend_dev_host_buffer_type(ggml_backend_get_device(hrx_backend)), ggml_nbytes(hrx_decode_input));
    REQUIRE(rebound_host != nullptr);
    hrx_decode_input->buffer = rebound_host;
    hrx_decode_input->data = ggml_backend_buffer_get_base(rebound_host);
    const std::vector<float> rebound_input = make_pattern_f32(kInputSize, 83, 0.06f);
    set_tensor_pair_bytes(cpu_backend, cpu_decode_input, hrx_backend, hrx_decode_input, rebound_input.data(),
                          rebound_input.size() * sizeof(float));
    REQUIRE(!lookup.program->mutable_sources_current());
    ggml_backend_hrx_cache_stats before_rebind = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &before_rebind));
    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    ggml_backend_hrx_cache_stats after_rebind = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &after_rebind));
    REQUIRE(after_rebind.graph_program_builds == before_rebind.graph_program_builds);
    REQUIRE(after_rebind.prepared_program_builds == before_rebind.prepared_program_builds + 1);
    REQUIRE(after_rebind.weight_materializations == before_rebind.weight_materializations);

    {
        // A recording retains its buffers even after prepared bindings and cache ownership are gone.
        auto full_match = lookup.program->match_trusted_graph(*hrx_decode, true);
        REQUIRE(full_match.valid());
        const ggml::hrx::CommandProgram & commands = lookup.program->commands();
        std::vector<ggml::hrx::CommandProgramBinding> external_bindings;
        for (const auto & external : full_match.external_bindings) {
            ggml::hrx::ValueBufferBinding value = {};
            REQUIRE(ggml_backend_hrx_resolve_value_buffer(external.tensor, value));
            external_bindings.push_back(ggml::hrx::make_command_program_binding(
                external.value, value, ggml_nbytes(external.tensor) == 0));
        }
        auto bindings = ggml::hrx::CommandProgramBindings::from_bindings(std::move(external_bindings));
        REQUIRE(bindings.valid());
        ggml_backend_synchronize(hrx_backend);
        backend_state->host_weights.clear();
        const auto & corpus = ggml::hrx::get_qwen_kernel_corpus();
        const ggml::hrx::CommandProgramExecutionContext execution_context = {
            backend_state->device->device, backend_state->stream, backend_state->device->architecture.c_str(),
            &corpus, &backend_state->kernel_executables, &backend_state->transient_arena,
            &backend_state->host_transfers, &backend_state->host_weights, &backend_state->device->host_buffers,
            &backend_state->graph_replay_state,
        };
        auto prepared = ggml::hrx::prepare_command_program(execution_context, commands, bindings);
        REQUIRE(prepared.valid());
        REQUIRE(prepared.resident_host_weights.size() == 1);
        ggml::hrx::RecordedCommandGraph recorded;
        const auto launch = ggml::hrx::bind_and_launch_recorded_command_graph(
            execution_context, commands, bindings, prepared, recorded);
        REQUIRE(launch.success);
        REQUIRE(recorded.valid());
        ggml_backend_synchronize(hrx_backend);
        const auto expected = get_f32_tensor(hrx_backend, hrx_decode_output);
        require_close(expected, get_f32_tensor(cpu_backend, cpu_decode_output), 1.0f, 3.0e-2f);
        const std::vector<float> poisoned(expected.size(), 123.0f);
        REQUIRE(expected != poisoned);
        prepared = {};
        backend_state->graph_programs.clear();
        backend_state->prepared_programs.clear();
        lookup = {};
        backend_state->host_weights.clear();
        REQUIRE(backend_state->host_weights.stats().allocation_count == 0);
        ggml_backend_tensor_set(hrx_decode_output, poisoned.data(), 0, poisoned.size() * sizeof(float));
        REQUIRE(!ggml::hrx::take_status(hrx_graph_exec_launch(recorded.exec, backend_state->stream)));
        ggml_backend_synchronize(hrx_backend);
        REQUIRE(get_f32_tensor(hrx_backend, hrx_decode_output) == expected);
        recorded = {};
        REQUIRE(backend_state->host_weights.stats().allocation_count == 0);
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_backend_buffer_free(other_host);
    ggml_backend_buffer_free(decode_host);
    ggml_backend_buffer_free(rebound_host);
    ggml_backend_buffer_free(imported);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_mixed_weight_layout_program_case(ggml_type weight_type) {
    static constexpr int64_t input_size = 256;
    static constexpr int64_t output_size = 64;
    static constexpr float native_abs_tolerance = 2.0e-3f;
    ggml_backend_t cpu = init_cpu_backend();
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(cpu != nullptr && backend != nullptr);
    auto * state = static_cast<ggml_backend_hrx_context *>(backend->context);
    state->graph_programs.set_row64_weight_policy(false);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr && hrx_ctx != nullptr);
    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, input_size, output_size);
    ggml_tensor * cpu_weight_second = ggml_new_tensor_2d(cpu_ctx, weight_type, input_size, output_size);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, output_size);
    ggml_tensor * hrx_weight_alias = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, output_size);
    ggml_tensor * hrx_weight_second = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, output_size);
    ggml_tensor * cpu_ids = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, 3);
    ggml_tensor * hrx_ids = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, 3);
    ggml_tensor * cpu_rows = ggml_get_rows(cpu_ctx, cpu_weight, cpu_ids);
    ggml_tensor * cpu_rows_second = ggml_get_rows(cpu_ctx, cpu_weight_second, cpu_ids);
    ggml_tensor * hrx_rows = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_tensor * cpu_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_rows);
    ggml_tensor * hrx_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_rows);
    ggml_tensor * hrx_rows_equivalent = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_tensor * hrx_output_equivalent = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_rows_equivalent);
    ggml_tensor * hrx_rows_alias = ggml_get_rows(hrx_ctx, hrx_weight_alias, hrx_ids);
    ggml_tensor * hrx_alias_output = ggml_add(hrx_ctx, hrx_rows, hrx_rows_alias);
    ggml_tensor * hrx_rows_second = ggml_get_rows(hrx_ctx, hrx_weight_second, hrx_ids);
    ggml_tensor * hrx_distinct_output = ggml_add(hrx_ctx, hrx_rows, hrx_rows_second);
    ggml_tensor * cpu_double_rows = ggml_add(cpu_ctx, cpu_rows, cpu_rows);
    ggml_tensor * cpu_distinct_rows = ggml_add(cpu_ctx, cpu_rows, cpu_rows_second);
    ggml_tensor * hrx_weight_view = ggml_view_2d(hrx_ctx, hrx_weight, input_size, output_size,
                                                 hrx_weight->nb[1], 0);
    ggml_tensor * hrx_view_rows = ggml_get_rows(hrx_ctx, hrx_weight_view, hrx_ids);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_graph_equivalent = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_graph_alias = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_graph_distinct = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_graph_view = ggml_new_graph(hrx_ctx);
    ggml_cgraph * cpu_double_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * cpu_distinct_graph = ggml_new_graph(cpu_ctx);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    ggml_build_forward_expand(hrx_graph_equivalent, hrx_output_equivalent);
    ggml_build_forward_expand(hrx_graph_alias, hrx_alias_output);
    ggml_build_forward_expand(hrx_graph_distinct, hrx_distinct_output);
    ggml_build_forward_expand(hrx_graph_view, hrx_view_rows);
    ggml_build_forward_expand(cpu_double_graph, cpu_double_rows);
    ggml_build_forward_expand(cpu_distinct_graph, cpu_distinct_rows);
    hrx_graph->uid = 951041;
    hrx_graph_equivalent->uid = 951042;
    hrx_graph_alias->uid = 951043;
    hrx_graph_distinct->uid = 951044;
    hrx_graph_view->uid = 951045;

    std::vector<uint8_t> weight = make_matmul_weight_bytes(weight_type, input_size, output_size, 6);
    std::vector<uint8_t> second_weight = make_matmul_weight_bytes(weight_type, input_size, output_size, 11);
    std::vector<uint8_t> source = weight;
    source.insert(source.end(), second_weight.begin(), second_weight.end());
    ggml_backend_buffer_t imported = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), source.data(), source.size(), source.size());
    REQUIRE(imported != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, source.data()) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight_alias, source.data()) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight_second, source.data() + weight.size()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t hrx_tensors = ggml_backend_alloc_ctx_tensors(hrx_ctx, backend);
    ggml_backend_buffer_t cpu_tensors = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu);
    REQUIRE(hrx_tensors != nullptr && cpu_tensors != nullptr);
    ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
    ggml_backend_tensor_set(cpu_weight_second, second_weight.data(), 0, second_weight.size());
    const std::array<int32_t, 3> ids = { 0, 1, 63 };
    set_tensor_pair_bytes(cpu, cpu_ids, backend, hrx_ids, ids.data(), sizeof(ids));

    auto lookup = state->graph_programs.get_or_build(
        *hrx_graph, ggml::hrx::get_qwen_kernel_corpus(), state->device->architecture);
    REQUIRE(lookup.valid());
    auto imported_graph = ggml::hrx::import_ggml_graph(*hrx_graph);
    REQUIRE(imported_graph.valid());
    const auto * weight_value = imported_graph.graph.values().find_tensor(hrx_weight);
    REQUIRE(weight_value != nullptr);
    const std::string row64 = weight_type == GGML_TYPE_Q4_K ?
        ggml::hrx::kQ4KPackedK256Row64Layout : ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout;
    bool native_selected = false;
    bool row64_selected = false;
    for (const auto & command : lookup.program->commands().commands) {
        for (const auto & binding : command.bindings) {
            if (binding.value == weight_value->id) {
                native_selected |= binding.layout == ggml::hrx::kNativeWeightLayout;
                row64_selected |= binding.layout == row64;
            }
        }
    }
    REQUIRE(native_selected && row64_selected);

    const auto before = state->host_weights.stats();
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    require_close(get_f32_tensor(backend, hrx_output), get_f32_tensor(cpu, cpu_output), 1.0f, 3.0e-2f);
    const auto first = state->host_weights.stats();
    REQUIRE(first.misses == before.misses + 2);
    REQUIRE(first.duplicate_warnings == before.duplicate_warnings + 1);
    REQUIRE(first.allocation_count == 2);
    REQUIRE(first.resident_bytes == 2 * weight.size());
    ggml_backend_hrx_cache_stats public_first = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &public_first));
    REQUIRE(public_first.weight_duplicate_warnings == first.duplicate_warnings);
    REQUIRE(ggml_backend_graph_compute(backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    require_close(get_f32_tensor(backend, hrx_output), get_f32_tensor(cpu, cpu_output), 1.0f, 3.0e-2f);
    const auto repeated = state->host_weights.stats();
    REQUIRE(repeated.misses == first.misses);
    REQUIRE(repeated.duplicate_warnings == first.duplicate_warnings);
    const auto repeated_prepared_stats = state->prepared_programs.stats();
    REQUIRE(repeated_prepared_stats.hits > 0);
    REQUIRE(repeated_prepared_stats.builds >= 1);
    ggml_backend_hrx_cache_stats public_repeated = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &public_repeated));
    REQUIRE(public_repeated.weight_duplicate_warnings == public_first.weight_duplicate_warnings);
    ggml_backend_hrx_cache_stats cache_before_equivalent = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &cache_before_equivalent));
    const auto prepared_cache_before_equivalent = state->prepared_programs.stats();
    const auto graph_cache_before_equivalent = state->graph_programs.stats();
    REQUIRE(ggml_backend_graph_compute(backend, hrx_graph_equivalent) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    require_close(get_f32_tensor(backend, hrx_output_equivalent), get_f32_tensor(cpu, cpu_output), 1.0f, 3.0e-2f);
    REQUIRE(ggml_backend_graph_compute(backend, hrx_graph_equivalent) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    const auto equivalent = state->host_weights.stats();
    REQUIRE(equivalent.misses == first.misses);
    REQUIRE(equivalent.duplicate_warnings == first.duplicate_warnings);
    ggml_backend_hrx_cache_stats cache_after_equivalent = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &cache_after_equivalent));
    REQUIRE(cache_after_equivalent.prepared_program_hits > cache_before_equivalent.prepared_program_hits);
    REQUIRE(state->graph_programs.stats().builds == graph_cache_before_equivalent.builds);
    REQUIRE(state->prepared_programs.stats().builds == prepared_cache_before_equivalent.builds + 1);
    REQUIRE(state->prepared_programs.stats().hits > prepared_cache_before_equivalent.hits);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_double_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(backend, hrx_graph_alias) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    const auto cpu_double_reference = get_f32_tensor(cpu, cpu_double_rows);
    require_close(get_f32_tensor(backend, hrx_alias_output), cpu_double_reference, native_abs_tolerance);
    const auto aliases = state->host_weights.stats();
    REQUIRE(aliases.misses == first.misses);
    REQUIRE(aliases.duplicate_warnings == first.duplicate_warnings);
    REQUIRE(ggml_backend_graph_compute(backend, hrx_graph_view) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    require_close(get_f32_tensor(backend, hrx_view_rows), get_f32_tensor(cpu, cpu_rows), native_abs_tolerance);
    REQUIRE(state->host_weights.stats().misses == aliases.misses);
    REQUIRE(state->host_weights.stats().duplicate_warnings == aliases.duplicate_warnings);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_distinct_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(backend, hrx_graph_distinct) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    const auto cpu_distinct_reference = get_f32_tensor(cpu, cpu_distinct_rows);
    float distinct_reference_difference = 0.0f;
    for (size_t i = 0; i < cpu_distinct_reference.size(); ++i) {
        distinct_reference_difference = std::max(
            distinct_reference_difference, std::fabs(cpu_distinct_reference[i] - cpu_double_reference[i]));
    }
    REQUIRE(distinct_reference_difference > native_abs_tolerance);
    require_close(get_f32_tensor(backend, hrx_distinct_output), cpu_distinct_reference, native_abs_tolerance);
    const auto distinct = state->host_weights.stats();
    REQUIRE(distinct.misses == aliases.misses + 1);
    REQUIRE(distinct.duplicate_warnings == aliases.duplicate_warnings);

    // Existing selected kernels also exercise an initialization-only native weight request.
    auto & values = imported_graph.graph.values();
    for (const auto id : values.external_value_ids()) {
        const auto * value = values.find(id);
        REQUIRE(value != nullptr && value->tensor != nullptr);
        ggml::hrx::ValueBufferBinding buffer;
        REQUIRE(ggml_backend_hrx_resolve_value_buffer(value->tensor, buffer));
        REQUIRE(values.bind_buffer(id, buffer));
    }
    const auto bindings = ggml::hrx::CommandProgramBindings::from_value_map(values);
    REQUIRE(bindings.valid());
    const auto * ids_value = values.find_tensor(hrx_ids);
    REQUIRE(ids_value != nullptr);
    const auto * ids_binding = bindings.find_by_value(ids_value->id);
    REQUIRE(ids_binding != nullptr && !ids_binding->weight);
    const auto & selected = lookup.program->commands();
    bool found_packed_weight_request = false;
    bool found_native_ids_request = false;
    for (const auto & command : selected.commands) {
        for (const auto & request : command.bindings) {
            if (request.value == ids_value->id && request.layout == ggml::hrx::kNativeWeightLayout) {
                found_native_ids_request = true;
                REQUIRE(bindings.find(request) == ids_binding);
            }
            if (request.value != weight_value->id || request.layout != row64) {
                continue;
            }
            found_packed_weight_request = true;
            REQUIRE(bindings.find(request) == nullptr);
            auto nonweight_packed_request = request;
            nonweight_packed_request.value = ids_value->id;
            REQUIRE(bindings.find(nonweight_packed_request) == nullptr);
        }
    }
    REQUIRE(found_packed_weight_request);
    REQUIRE(found_native_ids_request);
    ggml::hrx::CommandProgram constructed;
    constructed.initialization_commands = selected.initialization_commands;
    constructed.commands = selected.commands;
    constructed.transients = selected.transients;
    constructed.completion_counters = selected.completion_counters;
    constructed.constant_initializations = selected.constant_initializations;
    constructed.activation_publication_diagnostics = selected.activation_publication_diagnostics;
    REQUIRE(!constructed.commands.empty());
    bool first_reads_native_weight = false;
    for (const auto & binding : constructed.commands.front().bindings) {
        first_reads_native_weight |= binding.value == weight_value->id &&
                                     binding.layout == ggml::hrx::kNativeWeightLayout;
    }
    REQUIRE(first_reads_native_weight);
    constructed.initialization_commands.push_back(constructed.commands.front());
    constructed.commands.erase(constructed.commands.begin());
    for (auto & command : constructed.commands) {
        --command.ordinal;
        command.dependencies.erase(std::remove(command.dependencies.begin(), command.dependencies.end(), 0),
                                   command.dependencies.end());
        for (auto & dependency : command.dependencies) {
            --dependency;
        }
    }
    const auto demands = ggml::hrx::collect_command_program_weight_demands(constructed, bindings);
    REQUIRE(demands.valid());
    REQUIRE(demands.weights.size() == 2);
    const std::array<int32_t, 3> init_ids = { 2, 7, 61 };
    set_tensor_pair_bytes(cpu, cpu_ids, backend, hrx_ids, init_ids.data(), sizeof(init_ids));
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_graph) == GGML_STATUS_SUCCESS);
    const std::vector<float> poison_rows(static_cast<size_t>(ggml_nelements(hrx_rows)), 1000.0f);
    const std::vector<float> poison_output(static_cast<size_t>(ggml_nelements(hrx_output)), -1000.0f);
    ggml_backend_tensor_set(hrx_rows, poison_rows.data(), 0, poison_rows.size() * sizeof(float));
    ggml_backend_tensor_set(hrx_output, poison_output.data(), 0, poison_output.size() * sizeof(float));
    const auto & corpus = ggml::hrx::get_qwen_kernel_corpus();
    const ggml::hrx::CommandProgramExecutionContext execution_context = {
        state->device->device, state->stream, state->device->architecture.c_str(), &corpus,
        &state->kernel_executables, &state->transient_arena, &state->host_transfers,
        &state->host_weights, &state->device->host_buffers, &state->graph_replay_state,
    };
    auto prepared = ggml::hrx::prepare_command_program(execution_context, constructed, bindings);
    REQUIRE(prepared.valid());
    hrx_buffer_t native_buffer = nullptr;
    hrx_buffer_t row64_buffer = nullptr;
    for (const auto & command : prepared.initialization_commands) {
        for (const auto & binding : command.kernel.bindings) {
            if (binding.binding.value == weight_value->id && binding.binding.layout == ggml::hrx::kNativeWeightLayout) {
                native_buffer = binding.ref.buffer;
                REQUIRE(binding.ref.length == binding.binding.length);
            }
        }
    }
    for (const auto & command : prepared.commands) {
        for (const auto & binding : command.kernel.bindings) {
            if (binding.binding.value == weight_value->id && binding.binding.layout == row64) {
                row64_buffer = binding.ref.buffer;
                REQUIRE(binding.ref.length == binding.binding.length);
            }
        }
    }
    REQUIRE(native_buffer != nullptr && row64_buffer != nullptr && native_buffer != row64_buffer);
    REQUIRE(ggml::hrx::bind_and_execute_prepared_command_program(execution_context, constructed, bindings, prepared));
    ggml_backend_synchronize(backend);
    require_close(get_f32_tensor(backend, hrx_output), get_f32_tensor(cpu, cpu_output), 1.0f, 3.0e-2f);

    const std::array<int32_t, 3> replay_ids = { 3, 9, 59 };
    set_tensor_pair_bytes(cpu, cpu_ids, backend, hrx_ids, replay_ids.data(), sizeof(replay_ids));
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_set(hrx_rows, poison_rows.data(), 0, poison_rows.size() * sizeof(float));
    ggml_backend_tensor_set(hrx_output, poison_output.data(), 0, poison_output.size() * sizeof(float));
    ggml::hrx::RecordedCommandGraph recorded;
    const auto replay = ggml::hrx::bind_and_launch_recorded_command_graph(
        execution_context, constructed, bindings, prepared, recorded);
    REQUIRE(replay.success);
    REQUIRE(recorded.valid());
    ggml_backend_synchronize(backend);
    require_close(get_f32_tensor(backend, hrx_output), get_f32_tensor(cpu, cpu_output), 1.0f, 3.0e-2f);

    std::vector<uint8_t> readback(weight.size());
    ggml_backend_tensor_get(hrx_weight, readback.data(), 0, readback.size());
    REQUIRE(readback == weight);

    ggml_backend_buffer_free(hrx_tensors);
    ggml_backend_buffer_free(cpu_tensors);
    ggml_backend_buffer_free(imported);
    ggml_free(hrx_ctx);
    ggml_free(cpu_ctx);
    ggml_backend_free(backend);
    ggml_backend_free(cpu);
}

static void run_q4_prefill_source_eligibility_case() {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 64;
    constexpr int64_t token_count = 256;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    ggml_backend_t cpu = init_cpu_backend();
    REQUIRE(backend != nullptr);
    auto * backend_state = static_cast<ggml_backend_hrx_context *>(backend->context);
    const std::vector<uint8_t> weight_bytes =
        make_matmul_weight_bytes(GGML_TYPE_Q4_K, input_size, output_size, 17);
    const std::vector<float> input_bytes = make_pattern_f32(input_size * token_count, 23, 0.01f);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q4_K, input_size, output_size);
    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * cpu_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_input);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu);
    REQUIRE(cpu_buffer != nullptr);
    ggml_backend_tensor_set(cpu_weight, weight_bytes.data(), 0, weight_bytes.size());
    ggml_backend_tensor_set(cpu_input, input_bytes.data(), 0, input_bytes.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_graph) == GGML_STATUS_SUCCESS);
    const std::vector<float> expected = get_f32_tensor(cpu, cpu_output);

    struct Fixture {
        ggml_context * ctx = nullptr;
        ggml_tensor * weight = nullptr;
        ggml_tensor * output = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_backend_buffer_t weight_buffer = nullptr;
        ggml_backend_buffer_t other_buffer = nullptr;
        std::vector<uint8_t> source;
    };
    std::vector<Fixture> fixtures;
    fixtures.reserve(5);
    auto make_fixture = [&](bool imported, uint64_t uid) {
        Fixture fixture;
        fixture.ctx = ggml_init(params);
        REQUIRE(fixture.ctx != nullptr);
        fixture.weight = ggml_new_tensor_2d(fixture.ctx, GGML_TYPE_Q4_K, input_size, output_size);
        ggml_tensor * input = ggml_new_tensor_2d(fixture.ctx, GGML_TYPE_F32, input_size, token_count);
        fixture.output = ggml_mul_mat(fixture.ctx, fixture.weight, input);
        fixture.graph = ggml_new_graph(fixture.ctx);
        ggml_build_forward_expand(fixture.graph, fixture.output);
        fixture.graph->uid = uid;
        fixture.source = weight_bytes;
        if (imported) {
            fixture.weight_buffer = ggml_backend_dev_buffer_from_host_ptr(
                ggml_backend_get_device(backend), fixture.source.data(), fixture.source.size(), fixture.source.size());
            REQUIRE(fixture.weight_buffer != nullptr);
            REQUIRE(ggml_backend_tensor_alloc(fixture.weight_buffer, fixture.weight, fixture.source.data()) ==
                    GGML_STATUS_SUCCESS);
        } else {
            const auto buft = ggml_backend_get_default_buffer_type(backend);
            const size_t alignment = ggml_backend_buft_get_alignment(buft);
            const size_t bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, fixture.weight), alignment);
            fixture.weight_buffer = ggml_backend_buft_alloc_buffer(buft, bytes);
            REQUIRE(fixture.weight_buffer != nullptr);
            ggml_tallocr allocator = ggml_tallocr_new(fixture.weight_buffer);
            REQUIRE(ggml_tallocr_alloc(&allocator, fixture.weight) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_buffer_set_usage(fixture.weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        fixture.other_buffer = ggml_backend_alloc_ctx_tensors(fixture.ctx, backend);
        REQUIRE(fixture.other_buffer != nullptr);
        if (!imported) {
            std::vector<uint8_t> upload_staging = weight_bytes;
            ggml_backend_tensor_set(fixture.weight, upload_staging.data(), 0, upload_staging.size());
            std::fill(upload_staging.begin(), upload_staging.end(), 0);
        }
        ggml_backend_tensor_set(input, input_bytes.data(), 0, input_bytes.size() * sizeof(float));
        return fixture;
    };
    fixtures.push_back(make_fixture(true, 960001));
    fixtures.push_back(make_fixture(false, 960001));
    fixtures.push_back(make_fixture(false, 960001));
    fixtures.push_back(make_fixture(true, 960003));
    fixtures.push_back(make_fixture(true, 960004));

    auto verify_and_run = [&](Fixture & fixture, bool imported, const std::vector<uint8_t> & expected_weight,
                              const std::vector<float> & expected_output) {
        REQUIRE(ggml_backend_hrx_weight_has_repackable_source(fixture.weight) == imported);
        ggml::hrx::GraphImportResult graph_import = ggml::hrx::import_ggml_graph(*fixture.graph);
        REQUIRE(graph_import.valid());
        ggml::hrx::DispatchScheduler scheduler;
        REQUIRE(scheduler.schedule_graph(graph_import.graph, { "gfx1151" }));
        const ggml::hrx::Value * value = graph_import.graph.values().find_tensor(fixture.weight);
        REQUIRE(value != nullptr);
        bool found_weight = false;
        bool found_expected_kernel = false;
        for (const auto & dispatch : scheduler.plan().dispatches) {
            const std::string name = kernel_name_for_id(dispatch.kernel.kernel_id);
            const char * expected_kernel = imported ? "loom_libs:ggml_mul_mat_q4_k_f16_wmma_prefill_wave32" :
                                                      "loom_libs:ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256";
            found_expected_kernel |= name == expected_kernel;
            for (const auto & binding : dispatch.bindings) {
                if (binding.value == value->id) {
                    REQUIRE(binding.layout == (imported ? ggml::hrx::kQ4KPackedK256Row64Layout :
                                                          ggml::hrx::kNativeWeightLayout));
                    found_weight = true;
                }
            }
        }
        REQUIRE(found_weight);
        REQUIRE(found_expected_kernel);
        const auto before = backend_state->host_weights.stats();
        REQUIRE(ggml_backend_graph_compute(backend, fixture.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        if (!imported) {
            const auto after = backend_state->host_weights.stats();
            REQUIRE(after.misses == before.misses);
            REQUIRE(after.allocation_count == before.allocation_count);
        }
        std::vector<uint8_t> readback(expected_weight.size());
        ggml_backend_tensor_get(fixture.weight, readback.data(), 0, readback.size());
        REQUIRE(readback == expected_weight);
        require_close(get_f32_tensor(backend, fixture.output), expected_output, 1.0f, 3.0e-2f);
    };
    for (size_t index = 0; index < fixtures.size(); ++index) {
        const bool imported = index == 0 || index >= 3;
        verify_and_run(fixtures[index], imported, weight_bytes, expected);
    }
    ggml_backend_hrx_cache_stats cache = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &cache));
    REQUIRE(cache.graph_program_builds == 3);
    REQUIRE(cache.graph_program_hits >= 2);
    REQUIRE(cache.prepared_program_builds >= 3);
    verify_and_run(fixtures[4], true, weight_bytes, expected);
    ggml_backend_hrx_cache_stats structural_replay = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &structural_replay));
    REQUIRE(structural_replay.graph_program_builds == cache.graph_program_builds);
    REQUIRE(structural_replay.prepared_program_hits > cache.prepared_program_hits);

    // Source rebinding starts a new graph identity; bindings within an allocated graph stay stable.
    Fixture & replay = fixtures[0];
    ggml_backend_buffer_t imported_buffer = replay.weight->buffer;
    void * imported_data = replay.weight->data;
    uint64_t rebound_uid = 960010;
    for (const bool imported : { true, false, true }) {
        replay.graph->uid = rebound_uid++;
        replay.weight->buffer = imported ? imported_buffer : fixtures[1].weight->buffer;
        replay.weight->data = imported ? imported_data : fixtures[1].weight->data;
        ggml_backend_hrx_cache_stats before = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &before));
        verify_and_run(replay, imported, weight_bytes, expected);
        verify_and_run(replay, imported, weight_bytes, expected);
        ggml_backend_hrx_cache_stats after = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &after));
        REQUIRE(after.graph_program_hits > before.graph_program_hits);
        REQUIRE(after.prepared_program_hits > before.prepared_program_hits);
    }

    for (Fixture & fixture : fixtures) {
        ggml_backend_buffer_free(fixture.other_buffer);
        ggml_backend_buffer_free(fixture.weight_buffer);
        ggml_free(fixture.ctx);
    }
    ggml_backend_buffer_free(cpu_buffer);
    ggml_free(cpu_ctx);
    ggml_backend_free(cpu);
    ggml_backend_free(backend);
}

static void run_mul_mat_id_expert_scale_case(ggml_type weight_type, int64_t token_count, int64_t route_stride,
                                             bool include_invalid_ids = false, bool expose_matmul = false) {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 64;
    constexpr int64_t expert_count = 128;
    constexpr int64_t route_count = 8;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = 4 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * weight = ggml_new_tensor_3d(ctx, weight_type, input_size, output_size, expert_count);
    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_size, 1, token_count);
    ggml_tensor * ids_storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, route_stride, token_count);
    ggml_tensor * ids = route_stride == route_count ? ids_storage :
        ggml_view_2d(ctx, ids_storage, route_count, token_count, ids_storage->nb[1], 0);
    ggml_tensor * scales = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, expert_count);
    ggml_tensor * matmul = ggml_mul_mat_id(ctx, weight, input, ids);
    ggml_tensor * scale_rows = ggml_reshape_3d(ctx, scales, 1, expert_count, 1);
    ggml_tensor * repeated = ggml_repeat_4d(ctx, scale_rows, 1, expert_count, token_count, 1);
    ggml_tensor * selected = ggml_get_rows(ctx, repeated, ids);
    ggml_tensor * output = ggml_mul(ctx, matmul, selected);
    if (expose_matmul) {
        ggml_set_output(matmul);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    const std::vector<std::string> kernels = scheduled_kernel_sequence(graph);
    const char * expected_kernel = expose_matmul ?
        "loom_libs:ggml_mul_mat_id_skinny_input_f32_publish_f32" :
        token_count <= 5 ? "loom_libs:ggml_mul_mat_id_skinny_input_f32_scaled_publish_f32" :
                           "loom_libs:ggml_mul_mat_id_tiled_input_f32_scaled_publish_f32";
    require_kernel_subsequence(kernels, { expected_kernel });
    if (!expose_matmul) {
        REQUIRE(std::find(kernels.begin(), kernels.end(), "loom_libs:ggml_get_rows_scalar_3d_f32") == kernels.end());
        REQUIRE(std::find(kernels.begin(), kernels.end(), "loom_libs:ggml_binary_bc_f32") == kernels.end());
    } else {
        require_kernel_subsequence(kernels, {
            "loom_libs:ggml_repeat_scalar_3d_f32", "loom_libs:ggml_get_rows_scalar_3d_f32"
        });
    }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    const std::vector<uint8_t> weight_data =
        make_quantized_rows(weight_type, input_size, output_size * expert_count, 57);
    const std::vector<float> input_data = make_pattern_f32(input_size * token_count, 11, 0.01f);
    std::vector<int32_t> ids_data(route_stride * token_count, -1);
    std::vector<float> scales_data(expert_count);
    for (int64_t expert = 0; expert < expert_count; ++expert) {
        scales_data[expert] = 0.25f + 0.01f * expert;
    }
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t route = 0; route < route_count; ++route) {
            int32_t expert = static_cast<int32_t>((token * 17 + route * 19) % expert_count);
            const bool use_invalid_ids = include_invalid_ids && token == 0;
            if (use_invalid_ids) {
                if (route == 1) expert = -1;
                if (route == 2) expert = expert_count;
                if (route == 3) expert = std::numeric_limits<int32_t>::min();
                if (route == 4) expert = std::numeric_limits<int32_t>::max();
            }
            ids_data[token * route_stride + route] = expert;
        }
    }
    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size());
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(ids_storage, ids_data.data(), 0, ids_data.size() * sizeof(int32_t));
    ggml_backend_tensor_set(scales, scales_data.data(), 0, scales_data.size() * sizeof(float));
    if (include_invalid_ids) {
        const std::vector<float> initial_output(output_size * route_count * token_count, 13.0f);
        ggml_backend_tensor_set(output, initial_output.data(), 0, initial_output.size() * sizeof(float));
    }

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    const ggml_type_traits * traits = ggml_get_type_traits(weight_type);
    REQUIRE(traits != nullptr);
    REQUIRE(traits->to_float != nullptr);
    const size_t row_size = ggml_row_size(weight_type, input_size);
    std::vector<float> dequantized(input_size);
    std::vector<float> expected(output_size * route_count * token_count, 0.0f);
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t route = 0; route < route_count; ++route) {
            const int32_t expert = ids_data[token * route_stride + route];
            const bool valid_expert = expert >= 0 && expert < expert_count;
            if (!valid_expert) {
                continue;
            }
            for (int64_t channel = 0; channel < output_size; ++channel) {
                const size_t row = static_cast<size_t>(expert * output_size + channel);
                traits->to_float(weight_data.data() + row * row_size, dequantized.data(), input_size);
                float dot = 0.0f;
                for (int64_t index = 0; index < input_size; ++index) {
                    dot += dequantized[index] * input_data[token * input_size + index];
                }
                expected[(token * route_count + route) * output_size + channel] = dot * scales_data[expert];
            }
        }
    }
    require_close(get_f32_tensor(backend, output), expected, 3.0e-2f, 3.0e-2f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

enum class ScalarGetRowsScenario {
    Expanded,
    ExpandedInvalidIds,
    Repeated,
    RepeatedInvalidIds,
    RepeatedExposed,
};

static void run_repeat_copy_bits_case(int64_t source_rows) {
    constexpr int64_t width = 32;
    constexpr int64_t repeat_count = 40;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * source = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 1, source_rows);
    ggml_tensor * repeated = ggml_repeat_4d(ctx, source, width, repeat_count, source_rows, 1);
    REQUIRE(source != nullptr);
    REQUIRE(repeated != nullptr);
    ggml_set_output(repeated);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, repeated);
    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_copy_bits" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    const std::vector<float> source_data = make_pattern_f32(width * source_rows, 83, 0.03125f);
    ggml_backend_tensor_set(source, source_data.data(), 0, source_data.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> expected(static_cast<size_t>(width * repeat_count * source_rows));
    for (int64_t row = 0; row < source_rows; ++row) {
        for (int64_t repeat = 0; repeat < repeat_count; ++repeat) {
            for (int64_t column = 0; column < width; ++column) {
                const size_t source_index = static_cast<size_t>(row * width + column);
                const size_t output_index = static_cast<size_t>((row * repeat_count + repeat) * width + column);
                expected[output_index] = source_data[source_index];
            }
        }
    }
    REQUIRE(get_f32_tensor(backend, repeated) == expected);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_scalar_3d_get_rows_case(int64_t token_count, int64_t route_stride,
                                        ScalarGetRowsScenario scenario) {
    const bool include_invalid_ids = scenario == ScalarGetRowsScenario::ExpandedInvalidIds ||
                                     scenario == ScalarGetRowsScenario::RepeatedInvalidIds;
    const bool repeat_scales = scenario == ScalarGetRowsScenario::Repeated ||
                               scenario == ScalarGetRowsScenario::RepeatedInvalidIds ||
                               scenario == ScalarGetRowsScenario::RepeatedExposed;
    const bool expose_repeat = scenario == ScalarGetRowsScenario::RepeatedExposed;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * scales = repeat_scales ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128) :
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 128, token_count);
    ggml_tensor * ids_storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, route_stride, token_count);
    REQUIRE(scales != nullptr);
    REQUIRE(ids_storage != nullptr);
    ggml_tensor * ids = route_stride == 8 ? ids_storage :
        ggml_view_2d(ctx, ids_storage, 8, token_count, ids_storage->nb[1], 0);
    REQUIRE(ids != nullptr);
    ggml_tensor * repeated = nullptr;
    ggml_tensor * gather_scales = scales;
    if (repeat_scales) {
        ggml_tensor * reshaped = ggml_reshape_3d(ctx, scales, 1, 128, 1);
        repeated = ggml_repeat_4d(ctx, reshaped, 1, 128, token_count, 1);
        gather_scales = repeated;
        if (expose_repeat) {
            ggml_set_output(repeated);
        }
    }
    ggml_tensor * output = ggml_get_rows(ctx, gather_scales, ids);
    REQUIRE(output != nullptr);
    ggml_set_output(output);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    if (repeat_scales) {
        ggml_build_forward_expand(graph, ids);
    }
    ggml_build_forward_expand(graph, output);
    if (repeat_scales) {
        require_kernel_subsequence(scheduled_kernel_sequence(graph),
                                   { "loom_libs:ggml_repeat_scalar_3d_f32", "loom_libs:ggml_get_rows_scalar_3d_f32" });
    } else {
        require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_get_rows_scalar_3d_f32" });
    }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    std::vector<float> scales_data(repeat_scales ? 128 : 128 * token_count);
    std::vector<int32_t> ids_data(route_stride * token_count, -1);
    std::vector<float> expected(8 * token_count);
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t expert = 0; expert < 128; ++expert) {
            const bool initialize_scales = !repeat_scales || token == 0;
            if (initialize_scales) {
                const size_t scale_index = static_cast<size_t>(repeat_scales ? expert : token * 128 + expert);
                scales_data[scale_index] = static_cast<float>(repeat_scales ? 0 : token * 1024) + expert * 0.25f;
            }
        }
        for (int64_t route = 0; route < 8; ++route) {
            int32_t expert = route == 0 ? 0 : route == 7 ? 127 :
                             static_cast<int32_t>((token * 17 + route * 19) % 128);
            if (include_invalid_ids) {
                switch (route) {
                    case 1: expert = -1; break;
                    case 2: expert = 128; break;
                    case 3: expert = std::numeric_limits<int32_t>::min(); break;
                    case 4: expert = std::numeric_limits<int32_t>::max(); break;
                }
            }
            ids_data[token * route_stride + route] = expert;
            const bool valid_expert = expert >= 0 && expert < 128;
            const size_t scale_index = static_cast<size_t>((repeat_scales ? 0 : token * 128) + expert);
            expected[token * 8 + route] = valid_expert ? scales_data[scale_index] : 0.0f;
        }
    }

    ggml_backend_tensor_set(scales, scales_data.data(), 0, scales_data.size() * sizeof(float));
    ggml_backend_tensor_set(ids_storage, ids_data.data(), 0, ids_data.size() * sizeof(int32_t));
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    REQUIRE(actual == expected);
    if (expose_repeat) {
        std::vector<float> repeated_data(128 * token_count);
        ggml_backend_tensor_get(repeated, repeated_data.data(), 0, repeated_data.size() * sizeof(float));
        for (int64_t token = 0; token < token_count; ++token) {
            for (int64_t expert = 0; expert < 128; ++expert) {
                REQUIRE(repeated_data[token * 128 + expert] == scales_data[expert]);
            }
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_router_top8_case(int64_t token_count) {
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size    = static_cast<size_t>(kQwenRouterExpertCount * token_count * sizeof(float) * 16 + 1024 * 1024);
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenRouterExpertCount, token_count);
    REQUIRE(logits != nullptr);
    ggml_tensor * route_ids = nullptr;
    ggml_tensor * output = build_qwen_router_top8_graph(ctx, logits, &route_ids);
    ggml_set_output(route_ids);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "qwen3_moe:qwen3_moe_router_top8_f32" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float> logits_data = make_router_logits(token_count);
    const RouterTop8Reference expected = router_top8_reference(logits_data, token_count);

    ggml_backend_tensor_set(logits, logits_data.data(), 0, logits_data.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.weights.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected.weights[i]);
        REQUIRE(diff <= 1.0e-5f);
    }

    const size_t row_stride = route_ids->nb[1] / sizeof(int32_t);
    const size_t span = (static_cast<size_t>(token_count) - 1) * row_stride + kQwenRouterRouteCount;
    std::vector<int32_t> actual_ids(span);
    ggml_backend_tensor_get(route_ids, actual_ids.data(), 0, span * sizeof(int32_t));
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
            const size_t output_index = token * kQwenRouterRouteCount + route;
            const size_t storage_index = token * row_stride + route;
            if (actual_ids[storage_index] != expected.ids[output_index]) {
                std::fprintf(stderr, "router IDs token=%" PRId64 " route=%" PRId64 " stride=%zu actual=%d expected=%d\n",
                             token, route, row_stride, actual_ids[storage_index], expected.ids[output_index]);
            }
            REQUIRE(actual_ids[storage_index] == expected.ids[output_index]);
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

// Repeated high-numbered experts exercise partition packing and complete expert coverage.
static void run_router_common_matmul_case(int64_t expert_count, int64_t token_count) {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 128;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    ggml_init_params params = {};
    params.mem_size = 4 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, expert_count, token_count);
    ggml_tensor * ids = nullptr;
    ggml_tensor * weights = build_qwen_router_top8_graph(ctx, logits, &ids);
    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_size, 1, token_count);
    ggml_tensor * experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, input_size, output_size, expert_count);
    ggml_tensor * routed = ggml_mul_mat_id(ctx, experts, input, ids);
    ggml_tensor * output = ggml_mul(ctx, routed, weights);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    const auto kernels = scheduled_kernel_sequence(graph);
    require_kernel_subsequence(kernels, { "qwen3_moe:qwen3_moe_router_top8_f32",
                                         "loom_libs:ggml_moe_build_expert_partition_table" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    std::vector<float> logits_data(expert_count * token_count, -100.0f);
    // A single nonzero input keeps FP16 accumulation exact; this test checks routing.
    std::vector<float> input_data(input_size * token_count, 0.0f);
    for (int64_t token = 0; token < token_count; ++token) {
        input_data[token * input_size] = 1.0f;
    }
    std::vector<ggml_fp16_t> expert_data(input_size * output_size * expert_count);
    for (int64_t expert = 0; expert < expert_count; ++expert) {
        const float value = static_cast<float>(expert + 1) / expert_count;
        std::fill_n(expert_data.data() + expert * input_size * output_size, input_size * output_size, ggml_fp32_to_fp16(value));
    }
    float total = 0.0f;
    for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
        total += std::exp(-static_cast<float>(route));
        for (int64_t token = 0; token < token_count; ++token) {
            logits_data[token * expert_count + expert_count - 1 - route] = -static_cast<float>(route);
        }
    }
    std::vector<float> expected(output_size * kQwenRouterRouteCount * token_count);
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
            const float expert = static_cast<float>(expert_count - route) / expert_count;
            const float probability = std::exp(-static_cast<float>(route)) / total;
            std::fill_n(expected.data() + (token * kQwenRouterRouteCount + route) * output_size,
                        output_size, expert * probability);
        }
    }
    ggml_backend_tensor_set(logits, logits_data.data(), 0, logits_data.size() * sizeof(float));
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(experts, expert_data.data(), 0, expert_data.size() * sizeof(ggml_fp16_t));
    for (int replay = 0; replay < 2; ++replay) {
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, output), expected, 1.0e-4f);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_qwen_flash_attention_case() {
    static constexpr int64_t kQueryTokenCount    = 2;
    static constexpr int64_t kKeyValueTokenCount = 4;

    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 2 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize, kQueryTokenCount, 1);
    ggml_tensor * key   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kQwenFlashHeadSize, kKeyValueTokenCount, 1);
    ggml_tensor * value = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kQwenFlashHeadSize, kKeyValueTokenCount, 1);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kKeyValueTokenCount, kQueryTokenCount);
    REQUIRE(query != nullptr);
    REQUIRE(key != nullptr);
    REQUIRE(value != nullptr);
    REQUIRE(mask != nullptr);
    ggml_tensor * output = build_qwen_flash_attention_graph(ctx, query, key, value, mask);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph),
                               { "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8" });
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
    const ggml::hrx::Value * output_value = imported.graph.values().find_tensor(output);
    REQUIRE(output_value != nullptr);
    REQUIRE(scheduler.plan().metadata.find_alternate_value(
                output_value->id, GGML_TYPE_Q8_1,
                static_cast<size_t>(kQueryTokenCount) * ggml_row_size(GGML_TYPE_Q8_1, kQwenFlashHeadSize)) == nullptr);
    static constexpr const char * kDisableQwenDispatchEnv = "GGML_HRX_DISABLE_QWEN_DISPATCH";
    const char *                  original_env            = std::getenv(kDisableQwenDispatchEnv);
    const bool                    had_original_env        = original_env != nullptr;
    const std::string             original_env_value      = had_original_env ? original_env : "";
    REQUIRE(setenv(kDisableQwenDispatchEnv, "1", 1) == 0);
    ggml_tensor * common_query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize, 16, 1);
    ggml_tensor * common_key   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kQwenFlashHeadSize, 16, 1);
    ggml_tensor * common_value = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kQwenFlashHeadSize, 16, 1);
    ggml_tensor * common_mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 16, 16);
    REQUIRE(common_query != nullptr);
    REQUIRE(common_key != nullptr);
    REQUIRE(common_value != nullptr);
    REQUIRE(common_mask != nullptr);
    ggml_tensor * common_output =
        build_qwen_flash_attention_graph(ctx, common_query, common_key, common_value, common_mask);
    ggml_cgraph * common_graph = ggml_new_graph(ctx);
    REQUIRE(common_graph != nullptr);
    ggml_build_forward_expand(common_graph, common_output);
    require_kernel_subsequence(scheduled_kernel_sequence(common_graph),
                               { "loom_libs:ggml_flash_attention_f32_f16_wmma" });
    restore_environment_value(kDisableQwenDispatchEnv, had_original_env, original_env_value);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float>       query_data = make_flash_query(kQueryTokenCount);
    const std::vector<ggml_fp16_t> key_data   = make_flash_key_value(kKeyValueTokenCount, 3);
    const std::vector<ggml_fp16_t> value_data = make_flash_key_value(kKeyValueTokenCount, 11);
    const std::vector<ggml_fp16_t> mask_data  = make_flash_mask(kQueryTokenCount, kKeyValueTokenCount);
    const std::vector<float>       expected =
        flash_attention_reference(query_data, key_data, value_data, mask_data, kQueryTokenCount, kKeyValueTokenCount);

    ggml_backend_tensor_set(query, query_data.data(), 0, query_data.size() * sizeof(float));
    ggml_backend_tensor_set(key, key_data.data(), 0, key_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(value, value_data.data(), 0, value_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        REQUIRE(diff <= 5.0e-2f);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_common_flash_attention_cpu_reference_case(
    int64_t                           head_size,
    int64_t                           query_token_count,
    int64_t                           key_value_token_count,
    float                             scale,
    const char *                      expected_kernel,
    int64_t                           value_head_size         = -1,
    ggml::hrx::WorkloadSpecialization expected_specialization = ggml::hrx::WorkloadSpecialization::Dynamic) {
    if (value_head_size < 0) {
        value_head_size = head_size;
    }
    static constexpr const char * kDisableQwenDispatchEnv = "GGML_HRX_DISABLE_QWEN_DISPATCH";
    const char *                  original_env            = std::getenv(kDisableQwenDispatchEnv);
    const bool                    had_original_env        = original_env != nullptr;
    const std::string             original_env_value      = had_original_env ? original_env : "";
    REQUIRE(setenv(kDisableQwenDispatchEnv, "1", 1) == 0);

    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 4 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_size, query_token_count, 1);
    ggml_tensor * key   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_size, key_value_token_count, 1);
    ggml_tensor * value = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, value_head_size, key_value_token_count, 1);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_value_token_count, query_token_count);
    REQUIRE(query != nullptr);
    REQUIRE(key != nullptr);
    REQUIRE(value != nullptr);
    REQUIRE(mask != nullptr);
    ggml_tensor * output = build_qwen_flash_attention_graph(ctx, query, key, value, mask, head_size, scale);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph), { expected_kernel });
    REQUIRE(scheduled_kernel_specialization(graph, expected_kernel).workload_specialization ==
            expected_specialization);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float>       query_data = make_flash_query(query_token_count, head_size);
    const std::vector<ggml_fp16_t> key_data   = make_flash_key_value(key_value_token_count, 3, head_size);
    const std::vector<ggml_fp16_t> value_data = make_flash_key_value(key_value_token_count, 11, value_head_size);
    const std::vector<ggml_fp16_t> mask_data  = make_flash_mask(query_token_count, key_value_token_count);
    const std::vector<float>       expected =
        flash_attention_reference(query_data, key_data, value_data, mask_data, query_token_count, key_value_token_count,
                                  head_size, value_head_size, scale);

    ggml_backend_tensor_set(query, query_data.data(), 0, query_data.size() * sizeof(float));
    ggml_backend_tensor_set(key, key_data.data(), 0, key_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(value, value_data.data(), 0, value_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        REQUIRE(diff <= 5.0e-2f);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    restore_environment_value(kDisableQwenDispatchEnv, had_original_env, original_env_value);
}

enum class LongFlashAttentionPattern {
    Uniform,
    ChannelValues,
    AlternatingBlocksTail,
};

static void run_long_flash_attention_analytic_case(LongFlashAttentionPattern pattern) {
    constexpr int64_t head_size = 128;
    const bool channel_values = pattern == LongFlashAttentionPattern::ChannelValues;
    const bool alternating_blocks_tail = pattern == LongFlashAttentionPattern::AlternatingBlocksTail;
    const int64_t query_token_count = alternating_blocks_tail ? 17 : 1;
    const int64_t key_value_token_count = channel_values ? 262144 : alternating_blocks_tail ? 65537 : 65536;

    static constexpr const char * kDisableQwenDispatchEnv = "GGML_HRX_DISABLE_QWEN_DISPATCH";
    const char * original_env = std::getenv(kDisableQwenDispatchEnv);
    const bool had_original_env = original_env != nullptr;
    const std::string original_env_value = had_original_env ? original_env : "";
    REQUIRE(setenv(kDisableQwenDispatchEnv, "1", 1) == 0);

    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    ggml_init_params params = {};
    params.mem_size = 4 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_size, query_token_count, 1);
    ggml_tensor * key = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_size, key_value_token_count, 1);
    ggml_tensor * value = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_size, key_value_token_count, 1);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_value_token_count, query_token_count);
    REQUIRE(query != nullptr);
    REQUIRE(key != nullptr);
    REQUIRE(value != nullptr);
    REQUIRE(mask != nullptr);
    ggml_tensor * output = build_qwen_flash_attention_graph(ctx, query, key, value, mask);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);
    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_flash_attention_f32_f16_wmma" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    const size_t value_element_count = static_cast<size_t>(key_value_token_count * head_size);
    std::vector<float> query_data(static_cast<size_t>(query_token_count * head_size), 0.0f);
    std::vector<ggml_fp16_t> key_data(value_element_count, ggml_fp32_to_fp16(0.0f));
    std::vector<ggml_fp16_t> value_data(value_element_count, ggml_fp32_to_fp16(1.0f));
    std::vector<ggml_fp16_t> mask_data(static_cast<size_t>(query_token_count * key_value_token_count),
                                      ggml_fp32_to_fp16(0.0f));
    std::vector<float> expected(static_cast<size_t>(query_token_count * head_size), 1.0f);

    if (channel_values) {
        const ggml_fp16_t two = ggml_fp32_to_fp16(2.0f);
        const ggml_fp16_t three = ggml_fp32_to_fp16(3.0f);
        for (size_t i = 0; i < value_data.size(); ++i) {
            value_data[i] = i % 2 == 0 ? two : three;
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = i % 2 == 0 ? 2.0f : 3.0f;
        }
    }

    if (alternating_blocks_tail) {
        // Whole 64-row blocks alternate between visible and -Inf-masked. The
        // last one-row block is visible with a distinct V, so omitting it
        // changes the result across a full and a partial query workgroup.
        const ggml_fp16_t two = ggml_fp32_to_fp16(2.0f);
        const ggml_fp16_t negative_infinity = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        std::fill(value_data.begin(), value_data.end(), two);
        std::fill(value_data.end() - head_size, value_data.end(), ggml_fp32_to_fp16(1024.0f));
        for (int64_t query_row = 0; query_row < query_token_count; ++query_row) {
            for (int64_t key_row = 0; key_row < key_value_token_count; ++key_row) {
                const bool masked_block = (key_row / 64) % 2 == 1;
                if (masked_block) {
                    mask_data[static_cast<size_t>(query_row * key_value_token_count + key_row)] = negative_infinity;
                }
            }
        }
        std::fill(expected.begin(), expected.end(), 2.0f + 1022.0f / 32769.0f);
    }

    ggml_backend_tensor_set(query, query_data.data(), 0, query_data.size() * sizeof(float));
    ggml_backend_tensor_set(key, key_data.data(), 0, key_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(value, value_data.data(), 0, value_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    require_close(get_f32_tensor(backend, output), expected, 1.0e-3f, 1.0e-3f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    restore_environment_value(kDisableQwenDispatchEnv, had_original_env, original_env_value);
}


static void run_partition_flash_attention_case(int64_t heads, int64_t kv_heads, int64_t dim,
                                               int64_t n, bool gated, bool execute,
                                               int64_t query_count = 1, bool transposed_value = false,
                                               uint32_t compute_units = 96, int64_t expected_partitions = 0) {
    ggml_init_params params = {};
    params.mem_size = 4 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    ggml_tensor * query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, heads, query_count);
    ggml_tensor * key = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, kv_heads, n);
    ggml_tensor * value = transposed_value ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n, dim, kv_heads) :
                                           ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, kv_heads, n);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, query_count);
    ggml_tensor * query_view = ggml_permute(ctx, query, 0, 2, 1, 3);
    ggml_tensor * key_view = ggml_permute(ctx, key, 0, 2, 1, 3);
    ggml_tensor * value_view = transposed_value ? ggml_permute(ctx, value, 1, 0, 2, 3) :
                                                ggml_permute(ctx, value, 0, 2, 1, 3);
    ggml_tensor * output = build_qwen_flash_attention_graph(ctx, query_view, key_view, value_view, mask, dim);
    ggml_tensor * gate = nullptr;
    if (gated) {
        gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * dim, heads, query_count);
        ggml_tensor * gate_view = ggml_view_3d(ctx, gate, dim, heads, query_count, gate->nb[1], gate->nb[2], 0);
        ggml_tensor * sigmoid = ggml_sigmoid(ctx, ggml_cont_2d(ctx, gate_view, dim * heads, query_count));
        output = ggml_mul(ctx, ggml_reshape_2d(ctx, output, dim * heads, query_count), sigmoid);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    graph->uid = 951157;
    ggml_build_forward_expand(graph, output);
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    const bool scheduled = scheduler.schedule_graph(imported.graph, { compute_units == 40 ? "gfx1151" : "gfx1100", false, compute_units });
    if (transposed_value) {
        REQUIRE(!scheduled);
        ggml_free(ctx);
        return;
    }
    REQUIRE(scheduled);
    const auto & plan = scheduler.plan();
    REQUIRE(plan.valid());
    const bool split = compute_units != 0 && n > 2048 && query_count == 1 && !transposed_value &&
                       ((heads == 8 && kv_heads == 2 && dim == 256) ||
                        (heads == 32 && kv_heads == 4 && dim == 128));
    if (!split) {
        for (const auto & dispatch : plan.dispatches) {
            REQUIRE(kernel_name_for_id(dispatch.kernel.kernel_id) != "loom_libs:ggml_flash_attention_partition_produce");
        }
        if (query_count == 1 && ((heads == 8 && kv_heads == 2 && dim == 256) ||
                                 (heads == 32 && kv_heads == 4 && dim == 128))) {
            const char * expected = n >= 256 && n <= 2048 ?
                "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8" :
                "loom_libs:ggml_flash_attention_f32_f16_wmma";
            REQUIRE(std::any_of(plan.dispatches.begin(), plan.dispatches.end(), [expected](const auto & dispatch) {
                return kernel_name_for_id(dispatch.kernel.kernel_id) == expected;
            }));
        }
        if (!execute) {
            ggml_free(ctx);
            return;
        }
    } else {
        REQUIRE(plan.dispatches.size() == 2);
        REQUIRE(plan.transients.size() == 3);
        REQUIRE(plan.completion_counter_requests.empty());
        REQUIRE(plan.constant_initializations.empty());
        const auto & producer = plan.dispatches[0];
        const auto & reducer = plan.dispatches[1];
        REQUIRE(kernel_name_for_id(producer.kernel.kernel_id) == "loom_libs:ggml_flash_attention_partition_produce");
        REQUIRE(kernel_name_for_id(reducer.kernel.kernel_id) == "loom_libs:ggml_flash_attention_partition_reduce");
        REQUIRE(producer.kernel.workload_specialization == ggml::hrx::WorkloadSpecialization::Dynamic);
        REQUIRE(producer.kernel.integer_parameters.at("key_value_token_count") == n);
        const int64_t partitions = expected_partitions != 0 ? expected_partitions : heads == 8 ? 64 : 32;
        REQUIRE(producer.kernel.compile_parameters.at("ggml.flash_attention.partition_count") == std::to_string(partitions));
        REQUIRE(reducer.kernel.compile_parameters.at("ggml.flash_attention.partition_count") == std::to_string(partitions));
        int64_t capacity = 4096;
        while (capacity < n) {
            capacity *= 2;
        }
        REQUIRE(producer.kernel.compile_parameters.at("ggml.flash_attention.partition_length") == std::to_string(capacity / partitions));
        REQUIRE(reducer.kernel.compile_parameters.count("ggml.flash_attention.partition_length") == 0);
        REQUIRE(reducer.kernel.integer_parameters.empty());
        const size_t scalar_bytes = static_cast<size_t>(heads * partitions) * sizeof(float);
        for (size_t i = 0; i < 3; ++i) {
            REQUIRE(plan.transients[i].size == scalar_bytes * (i == 2 ? dim : 1));
            REQUIRE(producer.bindings[4 + i].value == plan.transients[i].value);
            REQUIRE(reducer.bindings[i].value == plan.transients[i].value);
        }
        const auto commands = ggml::hrx::build_command_program(imported.graph, plan, ggml::hrx::get_qwen_kernel_corpus(), "gfx1100");
        REQUIRE(commands.valid());
        REQUIRE(commands.commands.size() == 2);
        REQUIRE(commands.commands[1].dependencies.size() == 1);
        REQUIRE(commands.commands[1].dependencies[0] == 0);
        REQUIRE(commands.transients.arena_size == scalar_bytes * (dim + 2));
        for (size_t i = 0; i < 3; ++i) {
            REQUIRE(commands.commands[0].bindings[4 + i].access == ggml::hrx::ResourceAccess::Write);
            REQUIRE(commands.commands[1].bindings[i].access == ggml::hrx::ResourceAccess::Read);
        }
    }
    if (execute) {
        ggml_backend_t backend = ggml_backend_hrx_init(0);
        REQUIRE(backend != nullptr);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        REQUIRE(buffer != nullptr);
        std::vector<float> q(static_cast<size_t>(heads * dim), 0.0f);
        std::vector<float> g(static_cast<size_t>(heads * dim * 2), 0.0f);
        std::vector<ggml_fp16_t> k(static_cast<size_t>(n * kv_heads * dim), ggml_fp32_to_fp16(0.0f));
        std::vector<ggml_fp16_t> v(k.size(), ggml_fp32_to_fp16(0.0f));
        std::vector<ggml_fp16_t> m(static_cast<size_t>(n), ggml_fp32_to_fp16(0.0f));
        std::vector<float> expected(q.size());
        ggml_backend_tensor_set(query, q.data(), 0, q.size() * sizeof(float));
        ggml_backend_tensor_set(key, k.data(), 0, k.size() * sizeof(ggml_fp16_t));
        if (gate != nullptr) {
            ggml_backend_tensor_set(gate, g.data(), 0, g.size() * sizeof(float));
        }
        // A distinct tail exposes duplicate work in empty reserved partitions. Change inputs between replays to catch stale scratch.
        for (int replay = 0; replay < 3; ++replay) {
            const bool all_masked = split && replay == 1;
            std::fill(m.begin(), m.end(), ggml_fp32_to_fp16(all_masked ? -std::numeric_limits<float>::infinity() : 0.0f));
            for (int64_t kv = 0; kv < kv_heads; ++kv) {
                for (int64_t channel = 0; channel < dim; ++channel) {
                    const float tail = static_cast<float>((replay + 1) * (kv + 1) * 100 + channel % 3);
                    v[static_cast<size_t>(((n - 1) * kv_heads + kv) * dim + channel)] = ggml_fp32_to_fp16(tail);
                    for (int64_t group = 0; group < heads / kv_heads; ++group) {
                        expected[static_cast<size_t>((kv * (heads / kv_heads) + group) * dim + channel)] =
                            all_masked ? 0.0f : tail / static_cast<float>(n) * (gated ? 0.5f : 1.0f);
                    }
                }
            }
            ggml_backend_tensor_set(value, v.data(), 0, v.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
            auto * state = static_cast<ggml_backend_hrx_context *>(backend->context);
            const auto execution = ggml::hrx::GraphExecutor(*state).execute(*graph);
            REQUIRE(execution.success());
            const auto expected_replay = ggml::hrx::graph_replay_disabled_by_environment() ?
                ggml::hrx::HrxGraphReplayEvent::Disabled : replay == 0 ?
                ggml::hrx::HrxGraphReplayEvent::MissBuild : ggml::hrx::HrxGraphReplayEvent::Hit;
            REQUIRE(execution.graph_replay_event == expected_replay);
            ggml_backend_synchronize(backend);
            require_close(get_f32_tensor(backend, output), expected, 2.0e-5f, 1.0e-3f);
        }
        if (n == 2049) {
            // Unequal partition maxima and per-head gates exercise the softmax merge and packed GQA mapping.
            for (int64_t head = 0; head < heads; ++head) {
                for (int64_t channel = 0; channel < dim; ++channel) {
                    q[head * dim + channel] = 0.25f + 0.125f * static_cast<float>((head * 3 + channel) % 13 - 6);
                    g[head * 2 * dim + channel] = 0.125f * static_cast<float>((head * 2 + channel) % 11 - 5);
                }
            }
            for (int64_t token = 0; token < n; ++token) {
                m[token] = ggml_fp32_to_fp16(token / 64 % 5 == 1 ? -std::numeric_limits<float>::infinity() : 0.0f);
                for (int64_t kv = 0; kv < kv_heads; ++kv) {
                    for (int64_t channel = 0; channel < dim; ++channel) {
                        const size_t index = static_cast<size_t>((token * kv_heads + kv) * dim + channel);
                        k[index] = ggml_fp32_to_fp16(0.0625f * static_cast<float>((token * 7 + kv * 5 + channel * 3) % 19 - 9) +
                                                   (token < n / 2 ? -2.0f : 2.0f));
                        v[index] = ggml_fp32_to_fp16(0.125f * static_cast<float>((token + kv * 3 + channel) % 17 - 8) +
                                                   0.25f * static_cast<float>(kv) + (token < n / 2 ? -1.0f : 1.0f));
                    }
                }
            }
            for (int64_t head = 0; head < heads; ++head) {
                const int64_t kv = head / (heads / kv_heads);
                const std::vector<float> head_query(q.begin() + head * dim, q.begin() + (head + 1) * dim);
                std::vector<ggml_fp16_t> head_key(static_cast<size_t>(n * dim)), head_value(head_key.size());
                for (int64_t token = 0; token < n; ++token) {
                    std::copy_n(k.begin() + (token * kv_heads + kv) * dim, dim, head_key.begin() + token * dim);
                    std::copy_n(v.begin() + (token * kv_heads + kv) * dim, dim, head_value.begin() + token * dim);
                }
                const auto reference = flash_attention_reference(head_query, head_key, head_value, m, 1, n, dim, dim,
                                                                 1.0f / std::sqrt(static_cast<float>(dim)));
                for (int64_t channel = 0; channel < dim; ++channel) {
                    expected[head * dim + channel] = reference[channel] /
                        (gated ? 1.0f + std::exp(-g[head * 2 * dim + channel]) : 1.0f);
                }
            }
            ggml_backend_tensor_set(query, q.data(), 0, q.size() * sizeof(float));
            ggml_backend_tensor_set(key, k.data(), 0, k.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(value, v.data(), 0, v.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
            if (gate != nullptr) {
                ggml_backend_tensor_set(gate, g.data(), 0, g.size() * sizeof(float));
            }
            REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            require_close(get_f32_tensor(backend, output), expected, 3.0e-3f, 3.0e-3f);
        }
        if (split) {
            auto * state = static_cast<ggml_backend_hrx_context *>(backend->context);
            uint32_t actual_cu = 0;
            REQUIRE(hrx_status_is_ok(hrx_device_get_property(state->device->device,
                HRX_DEVICE_PROPERTY_COMPUTE_UNITS, &actual_cu, sizeof(actual_cu))));
            REQUIRE(actual_cu > 0);
            REQUIRE(state->device->compute_units == actual_cu);
            const auto lookup = state->graph_programs.get_or_build(
                *graph, ggml::hrx::get_qwen_kernel_corpus(), state->device->architecture);
            REQUIRE(lookup.valid());
            const auto & actual_commands = lookup.program->commands().commands;
            REQUIRE(actual_commands.size() == 2);
            REQUIRE(kernel_name_for_id(actual_commands[0].kernel.kernel_id) ==
                    "loom_libs:ggml_flash_attention_partition_produce");
            if (actual_cu == 40 || actual_cu == 96) {
                const int64_t actual_parts = actual_cu == 40 ? (heads == 8 ? 32 : 16) : (heads == 8 ? 64 : 32);
                REQUIRE(actual_commands[0].kernel.compile_parameters.at("ggml.flash_attention.partition_count") ==
                        std::to_string(actual_parts));
            }
        }
        ggml_backend_buffer_free(buffer);
        ggml_backend_free(backend);
    }
    ggml_free(ctx);
}

static void run_flash_attention_masked_storage_case(int64_t query_count,
                                                    int64_t key_count,
                                                    int64_t visible_count,
                                                    int64_t head_count                = 0,
                                                    int64_t protected_query_count     = 0,
                                                    bool    accumulation_cancellation = false,
                                                    bool    full_precision            = false) {
    constexpr int64_t head_size = 512;
    if (head_count == 0) {
        head_count = query_count == 1 ? 64 : 4;
    }
    if (protected_query_count == 0) {
        protected_query_count = query_count;
    }
    REQUIRE(protected_query_count > 0 && protected_query_count <= query_count);
    const size_t   protected_values  = static_cast<size_t>(protected_query_count * head_count * head_size);
    const int64_t  protected_visible = std::max<int64_t>(0, visible_count - query_count + protected_query_count);
    ggml_backend_t backend           = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    ggml_context * ctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
    REQUIRE(ctx != nullptr);
    ggml_tensor * query  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_size, query_count, head_count);
    query->nb[1]         = head_count * head_size * sizeof(float);
    query->nb[2]         = head_size * sizeof(float);
    ggml_tensor * key    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_size, key_count, 1);
    ggml_tensor * value  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_size, key_count, 1);
    ggml_tensor * mask   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_count, query_count);
    ggml_tensor * sink   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_count);
    ggml_tensor * output = build_qwen_flash_attention_graph(ctx, query, key, value, mask, head_size);
    ggml_flash_attn_ext_add_sinks(output, sink);
    if (full_precision) {
        ggml_prec_set_acc(output, GGML_PREC_F32);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    require_kernel_subsequence(scheduled_kernel_sequence(graph),
                               { "loom_libs:ggml_flash_attention_f32_f16_wmma_sink" });
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    uint32_t random_state = 20261028;
    auto     random_value = [&]() {
        random_state ^= random_state << 13;
        random_state ^= random_state >> 17;
        random_state ^= random_state << 5;
        return (static_cast<float>(random_state & 65535) / 65536.0f - 0.5f) * 8.0f;
    };
    std::vector<float>       query_data(query_count * head_count * head_size, 0.0f);
    std::vector<float>       sink_data(head_count, 0.0f);
    std::vector<ggml_fp16_t> key_data(key_count * head_size), value_data(key_count * head_size);
    for (size_t i = 0; i < key_data.size(); ++i) {
        key_data[i]   = ggml_fp32_to_fp16(random_value());
        value_data[i] = ggml_fp32_to_fp16(random_value());
    }
    if (accumulation_cancellation) {
        // Small blocks between opposite large blocks require F32 running totals.
        REQUIRE(key_count >= 192 && visible_count == key_count);
        for (int64_t token = 0; token < key_count; ++token) {
            const float value = token < 64 ? 1.0f : token >= key_count - 64 ? -1.0f : 1.0f / 8192.0f;
            std::fill_n(value_data.begin() + token * head_size, head_size, ggml_fp32_to_fp16(value));
        }
    }
    // Nonzero queries also exercise softmax rounding when only later queries see changed values.
    if (protected_query_count < query_count) {
        for (float & value : query_data) {
            value = random_value() * 0.25f;
        }
    }
    std::vector<ggml_fp16_t> mask_data(query_count * key_count,
                                       ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity()));
    std::vector<float>       expected(protected_values, 0.0f);
    const double             scale = 1.0 / std::sqrt(static_cast<double>(head_size));
    for (int64_t row = 0; row < query_count; ++row) {
        const int64_t visible = std::max<int64_t>(0, visible_count - query_count + 1 + row);
        for (int64_t token = 0; token < visible; ++token) {
            mask_data[row * key_count + token] = ggml_fp32_to_fp16(0.0f);
        }
        if (row >= protected_query_count) {
            continue;
        }
        for (int64_t head = 0; head < head_count; ++head) {
            const size_t        base = static_cast<size_t>((row * head_count + head) * head_size);
            std::vector<double> probabilities(visible, 0.0);
            double              maximum = 0.0;  // The sink logit is zero.
            for (int64_t token = 0; token < visible; ++token) {
                double dot = 0.0;
                for (int64_t channel = 0; channel < head_size; ++channel) {
                    dot += static_cast<double>(query_data[base + channel]) *
                           ggml_fp16_to_fp32(key_data[token * head_size + channel]);
                }
                probabilities[token] = dot * scale;
                maximum              = std::max(maximum, probabilities[token]);
            }
            double denominator = std::exp(-maximum);
            for (double & probability : probabilities) {
                probability = std::exp(probability - maximum);
                denominator += probability;
            }
            for (int64_t channel = 0; channel < head_size; ++channel) {
                double sum = 0.0;
                for (int64_t token = 0; token < visible; ++token) {
                    sum += probabilities[token] * ggml_fp16_to_fp32(value_data[token * head_size + channel]);
                }
                expected[base + channel] = static_cast<float>(sum / denominator);
            }
        }
    }
    ggml_backend_tensor_set(query, query_data.data(), 0, ggml_nbytes(query));
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(sink, sink_data.data(), 0, ggml_nbytes(sink));
    std::vector<float> baseline(query_data.size()), actual(query_data.size());
    for (int variant = 0; variant < 5; ++variant) {
        auto changed_key   = key_data;
        auto changed_value = value_data;
        for (int64_t i = protected_visible * head_size; i < key_count * head_size; ++i) {
            for (auto * data : { &changed_key, &changed_value }) {
                const float magnitude = std::fabs(ggml_fp16_to_fp32((*data)[i]));
                if (variant > 0) {
                    const float replacement = variant == 1 ? magnitude :
                                              variant == 2 ? -magnitude :
                                              variant == 3 ? 0.0f :
                                                             -0.0f;
                    (*data)[i]              = ggml_fp32_to_fp16(replacement);
                }
            }
        }
        ggml_backend_tensor_set(key, changed_key.data(), 0, ggml_nbytes(key));
        ggml_backend_tensor_set(value, changed_value.data(), 0, ggml_nbytes(value));
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
        for (float value : actual) {
            REQUIRE(std::isfinite(value));
        }
        double squared_error = 0.0, squared_reference = 0.0;
        for (size_t i = 0; i < protected_values; ++i) {
            const double error = static_cast<double>(actual[i]) - expected[i];
            squared_error += error * error;
            squared_reference += static_cast<double>(expected[i]) * expected[i];
        }
        REQUIRE(squared_error <= 1e-5 * squared_reference);
        if (variant == 0) {
            baseline = actual;
        } else {
            REQUIRE(std::memcmp(actual.data(), baseline.data(), protected_values * sizeof(float)) == 0);
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_asymmetric_flash_attention_cpu_reference_case() {
    static constexpr const char * kDisableQwenDispatchEnv = "GGML_HRX_DISABLE_QWEN_DISPATCH";
    const char *                  original_env            = std::getenv(kDisableQwenDispatchEnv);
    const bool                    had_original_env        = original_env != nullptr;
    const std::string             original_env_value      = had_original_env ? original_env : "";
    REQUIRE(setenv(kDisableQwenDispatchEnv, "1", 1) == 0);

    constexpr int64_t query_token_count     = 23;
    constexpr int64_t key_value_token_count = 256;
    constexpr int64_t qk_head_size          = 96;
    constexpr int64_t value_head_size       = 64;
    const float       scale                 = 1.0f / std::sqrt(static_cast<float>(qk_head_size));

    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 4 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, qk_head_size, query_token_count, 1);
    ggml_tensor * key   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, qk_head_size, key_value_token_count, 1);
    ggml_tensor * value = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, value_head_size, key_value_token_count, 1);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_value_token_count, query_token_count);
    REQUIRE(query != nullptr);
    REQUIRE(key != nullptr);
    REQUIRE(value != nullptr);
    REQUIRE(mask != nullptr);
    ggml_tensor * output = build_qwen_flash_attention_graph(ctx, query, key, value, mask, qk_head_size, scale);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_flash_attention_f32_f16_wmma" });
    REQUIRE(scheduled_kernel_specialization(graph, "loom_libs:ggml_flash_attention_f32_f16_wmma")
                .workload_specialization == ggml::hrx::WorkloadSpecialization::Dynamic);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float>       query_data = make_flash_query(query_token_count, qk_head_size);
    const std::vector<ggml_fp16_t> key_data   = make_flash_key_value(key_value_token_count, 3, qk_head_size);
    const std::vector<ggml_fp16_t> value_data = make_flash_key_value(key_value_token_count, 11, value_head_size);
    const std::vector<ggml_fp16_t> mask_data  = make_flash_mask(query_token_count, key_value_token_count);
    const std::vector<float>       expected =
        flash_attention_reference(query_data, key_data, value_data, mask_data, query_token_count, key_value_token_count,
                                  qk_head_size, value_head_size, scale);

    ggml_backend_tensor_set(query, query_data.data(), 0, query_data.size() * sizeof(float));
    ggml_backend_tensor_set(key, key_data.data(), 0, key_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(value, value_data.data(), 0, value_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        REQUIRE(diff <= 5.0e-2f);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    restore_environment_value(kDisableQwenDispatchEnv, had_original_env, original_env_value);
}

static void run_qwen_decode_split_flash_attention_scheduling_case(int64_t query_token_count,
                                                                  int64_t key_value_token_count,
                                                                  bool    use_common_dispatch = false,
                                                                  int64_t qk_head_size        = kQwenFlashHeadSize,
                                                                  int64_t value_head_size     = kQwenFlashHeadSize,
                                                                  float   scale               = 0.0f) {
    static constexpr const char * kDisableQwenDispatchEnv = "GGML_HRX_DISABLE_QWEN_DISPATCH";
    const char *                  original_env            = std::getenv(kDisableQwenDispatchEnv);
    const bool                    had_original_env        = original_env != nullptr;
    const std::string             original_env_value      = had_original_env ? original_env : "";
    if (use_common_dispatch) {
        REQUIRE(setenv(kDisableQwenDispatchEnv, "1", 1) == 0);
    } else {
        REQUIRE(unsetenv(kDisableQwenDispatchEnv) == 0);
    }

    constexpr int64_t query_head_count     = 32;
    constexpr int64_t key_value_head_count = 4;
    const int64_t     query_hidden_size    = query_head_count * qk_head_size;
    const int64_t     output_hidden_size   = query_head_count * value_head_size;
    const size_t      q8_row_bytes         = ggml_row_size(GGML_TYPE_Q8_1, output_hidden_size);
    const size_t      q8_output_bytes      = static_cast<size_t>(query_token_count) * q8_row_bytes;
    int64_t key_value_capacity = 64;
    while (key_value_capacity < key_value_token_count) {
        key_value_capacity *= 2;
    }
    const int64_t     key_value_blocks     = key_value_capacity / 64;
    const size_t      partial_scalar_bytes =
        static_cast<size_t>(key_value_head_count * key_value_blocks * 16) * sizeof(float);
    const size_t partial_output_bytes =
        static_cast<size_t>(key_value_head_count * key_value_blocks * 16 * value_head_size) * sizeof(ggml_fp16_t);

    ggml_init_params params = {};
    params.mem_size         = 128 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    QwenFlashAttentionLayoutGraph attention = build_qwen_flash_attention_layout_graph(
        ctx, query_token_count, key_value_token_count, qk_head_size, value_head_size, scale);
    ggml_tensor * attention_output =
        ggml_reshape_2d(ctx, attention.output, output_hidden_size, query_token_count);
    ggml_tensor * consumer_weight =
        ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, output_hidden_size, kQwenHiddenSize);
    ggml_tensor * consumer_output = ggml_mul_mat(ctx, consumer_weight, attention_output);
    REQUIRE(attention_output != nullptr);
    REQUIRE(consumer_weight != nullptr);
    REQUIRE(consumer_output != nullptr);

    ggml_cgraph * cgraph = ggml_new_graph(ctx);
    REQUIRE(cgraph != nullptr);
    ggml_build_forward_expand(cgraph, consumer_output);

    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*cgraph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler           scheduler;
    ggml::hrx::DispatchScheduleDiagnostics diagnostics;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }, &diagnostics));
    const ggml::hrx::CommandPlan & plan = scheduler.plan();
    REQUIRE(plan.valid());
    REQUIRE(plan.dispatches.size() == static_cast<size_t>(query_token_count + 1));
    REQUIRE(plan.transients.size() == 4);
    REQUIRE(plan.completion_counter_requests.size() == 1);

    REQUIRE(plan.transients[0].size == partial_scalar_bytes);
    REQUIRE(plan.transients[1].size == partial_scalar_bytes);
    REQUIRE(plan.transients[2].size == partial_output_bytes);
    REQUIRE(plan.transients[3].size == q8_output_bytes);
    REQUIRE(plan.completion_counter_requests[0].count == key_value_head_count);

    const ggml::hrx::Value * query_value       = imported.graph.values().find_tensor(attention.query);
    const ggml::hrx::Value * mask_value        = imported.graph.values().find_tensor(attention.mask);
    const ggml::hrx::Value * output_value      = imported.graph.values().find_tensor(attention.output);
    const ggml::hrx::Value * publication_value = imported.graph.values().find_tensor(attention_output);
    REQUIRE(query_value != nullptr);
    REQUIRE(mask_value != nullptr);
    REQUIRE(output_value != nullptr);
    REQUIRE(publication_value != nullptr);
    const ggml::hrx::CommandPlanAlternateValue * q8_alternate =
        plan.metadata.find_alternate_value(publication_value->id, GGML_TYPE_Q8_1, q8_output_bytes);
    REQUIRE(q8_alternate != nullptr);
    REQUIRE(q8_alternate->alternate_value == plan.transients[3].value);

    const size_t query_row_bytes  = static_cast<size_t>(query_hidden_size) * sizeof(float);
    const size_t mask_row_bytes   = static_cast<size_t>(key_value_token_count) * sizeof(ggml_fp16_t);
    const size_t output_row_bytes = static_cast<size_t>(output_hidden_size) * sizeof(float);
    for (int64_t row = 0; row < query_token_count; ++row) {
        const ggml::hrx::Dispatch & dispatch = plan.dispatches[static_cast<size_t>(row)];
        const char * expected_kernel         = "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8";
        REQUIRE(kernel_name_for_id(dispatch.kernel.kernel_id) == expected_kernel);
        REQUIRE(dispatch.kernel.workload_specialization == ggml::hrx::WorkloadSpecialization::Dynamic);
        REQUIRE(dispatch.kernel.integer_parameters.at("key_value_token_count") == key_value_token_count);
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.query_head_count") ==
                std::to_string(query_head_count));
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.key_value_head_count") ==
                std::to_string(key_value_head_count));
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.qk_head_size") ==
                std::to_string(qk_head_size));
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.value_head_size") ==
                std::to_string(value_head_size));
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.attention_scale") ==
                expected_config_value(scale == 0.0f ? 1.0f / std::sqrt(static_cast<float>(qk_head_size)) : scale));
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.decode.key_value_token_capacity") ==
                std::to_string(key_value_capacity));
        REQUIRE(dispatch.bindings.size() == 10);
        REQUIRE(dispatch.bindings[0].value == query_value->id);
        REQUIRE(dispatch.bindings[0].offset == static_cast<size_t>(row) * query_value->nb[1]);
        REQUIRE(dispatch.bindings[0].length == query_row_bytes);
        REQUIRE(dispatch.bindings[3].value == mask_value->id);
        REQUIRE(dispatch.bindings[3].offset == static_cast<size_t>(row) * mask_value->nb[1]);
        REQUIRE(dispatch.bindings[3].length == mask_row_bytes);
        REQUIRE(dispatch.bindings[8].value == output_value->id);
        REQUIRE(dispatch.bindings[8].offset == static_cast<size_t>(row) * output_value->nb[2]);
        REQUIRE(dispatch.bindings[8].length == output_row_bytes);
        REQUIRE(dispatch.bindings[9].value == q8_alternate->alternate_value);
        REQUIRE(dispatch.bindings[9].offset == static_cast<size_t>(row) * q8_row_bytes);
        REQUIRE(dispatch.bindings[9].length == q8_row_bytes);
    }

    ggml_free(ctx);
    restore_environment_value(kDisableQwenDispatchEnv, had_original_env, original_env_value);
}

static void run_qwen_decode_attention_output_next_q8_scheduling_case(bool include_get_rows_selectors, bool prefer_row64 = false) {
    constexpr int64_t query_token_count     = 1;
    constexpr int64_t key_value_token_count = 512;
    constexpr int64_t attention_hidden_size = 4096;
    const size_t      attention_q8_bytes    = ggml_row_size(GGML_TYPE_Q8_1, attention_hidden_size);
    const size_t      next_q8_bytes         = ggml_row_size(GGML_TYPE_Q8_1, kQwenHiddenSize);

    ggml_init_params params = {};
    params.mem_size         = 128 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    QwenFlashAttentionLayoutGraph attention =
        build_qwen_flash_attention_layout_graph(ctx, query_token_count, key_value_token_count);
    ggml_tensor * attention_output = ggml_reshape_2d(ctx, attention.output, attention_hidden_size, query_token_count);
    ggml_tensor * output_weight    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, attention_hidden_size, kQwenHiddenSize);
    ggml_tensor * projection       = ggml_mul_mat(ctx, output_weight, attention_output);
    ggml_tensor * residual_input   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, query_token_count);
    ggml_tensor * selected_projection = projection;
    ggml_tensor * selected_residual   = residual_input;
    ggml_tensor * row_indices         = nullptr;
    if (include_get_rows_selectors) {
        row_indices         = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        selected_projection = ggml_get_rows(ctx, projection, row_indices);
        selected_residual   = ggml_get_rows(ctx, residual_input, row_indices);
        REQUIRE(row_indices != nullptr);
        REQUIRE(selected_projection != nullptr);
        REQUIRE(selected_residual != nullptr);
    }
    ggml_tensor * residual    = ggml_add(ctx, selected_projection, selected_residual);
    ggml_tensor * norm_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
    ggml_tensor * rms         = ggml_rms_norm(ctx, residual, kQwenRmsNormEps);
    ggml_tensor * normalized  = ggml_mul(ctx, rms, norm_weight);
    ggml_tensor * next_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, kQwenHiddenSize, kQwenHiddenSize);
    ggml_tensor * next_output = ggml_mul_mat(ctx, next_weight, normalized);
    REQUIRE(attention_output != nullptr);
    REQUIRE(output_weight != nullptr);
    REQUIRE(projection != nullptr);
    REQUIRE(residual_input != nullptr);
    REQUIRE(residual != nullptr);
    REQUIRE(norm_weight != nullptr);
    REQUIRE(rms != nullptr);
    REQUIRE(normalized != nullptr);
    REQUIRE(next_weight != nullptr);
    REQUIRE(next_output != nullptr);

    ggml_cgraph * cgraph = ggml_new_graph(ctx);
    REQUIRE(cgraph != nullptr);
    ggml_build_forward_expand(cgraph, next_output);

    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*cgraph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler           scheduler;
    ggml::hrx::DispatchScheduleDiagnostics diagnostics;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151", prefer_row64 }, &diagnostics));
    const ggml::hrx::CommandPlan & plan = scheduler.plan();
    REQUIRE(plan.valid());
    REQUIRE(plan.dispatches.size() == 3);
    REQUIRE(plan.completion_counter_requests.size() == 2);

    const auto projection_it = std::find_if(plan.dispatches.begin(), plan.dispatches.end(), [](const auto & dispatch) {
        return kernel_name_for_id(dispatch.kernel.kernel_id) ==
               "qwen3_moe:qwen3_moe_dense_linear_q4k_q8_1_x4_next_q8";
    });
    REQUIRE(projection_it != plan.dispatches.end());
    const ggml::hrx::Dispatch & projection_dispatch = *projection_it;
    REQUIRE(kernel_name_for_id(projection_dispatch.kernel.kernel_id) ==
            "qwen3_moe:qwen3_moe_dense_linear_q4k_q8_1_x4_next_q8");
    REQUIRE(projection_dispatch.kernel.integer_parameters.at("token_count") == query_token_count);
    REQUIRE(projection_dispatch.kernel.compile_parameters.at("qwen3_moe.dense_quantized.input_size") ==
            std::to_string(attention_hidden_size));
    REQUIRE(projection_dispatch.kernel.compile_parameters.at("qwen3_moe.dense_quantized.output_size") ==
            std::to_string(kQwenHiddenSize));
    REQUIRE(projection_dispatch.kernel.compile_parameters.at("qwen3_moe.dense_quantized.output_accumulation") == "1");
    REQUIRE(projection_dispatch.bindings.size() == 7);
    REQUIRE(projection_dispatch.kernel.compile_parameters.at("qwen3_moe.dense_quantized.weight_layout") ==
            (prefer_row64 ? "1" : "0"));
    REQUIRE(projection_dispatch.bindings[1].layout ==
            (prefer_row64 ? ggml::hrx::kQ4KPackedK256Row64Layout : ggml::hrx::kNativeWeightLayout));

    const ggml::hrx::Value * flash_output_value   = imported.graph.values().find_tensor(attention_output);
    const ggml::hrx::Value * residual_input_value = imported.graph.values().find_tensor(residual_input);
    const ggml::hrx::Value * residual_value       = imported.graph.values().find_tensor(residual);
    const ggml::hrx::Value * normalized_value     = imported.graph.values().find_tensor(normalized);
    REQUIRE(flash_output_value != nullptr);
    REQUIRE(residual_input_value != nullptr);
    REQUIRE(residual_value != nullptr);
    REQUIRE(normalized_value != nullptr);
    const ggml::hrx::CommandPlanAlternateValue * attention_q8 =
        ggml::hrx::find_alternate_value(imported.graph, plan, flash_output_value->id, GGML_TYPE_Q8_1,
                                        attention_q8_bytes);
    const ggml::hrx::CommandPlanAlternateValue * next_q8 =
        ggml::hrx::find_alternate_value(imported.graph, plan, normalized_value->id, GGML_TYPE_Q8_1, next_q8_bytes);
    REQUIRE(attention_q8 != nullptr);
    REQUIRE(next_q8 != nullptr);
    REQUIRE(projection_dispatch.bindings[0].value == attention_q8->alternate_value);
    REQUIRE(projection_dispatch.bindings[2].value == residual_value->id);
    REQUIRE(projection_dispatch.bindings[4].value == normalized_value->id);
    REQUIRE(projection_dispatch.bindings[6].value == next_q8->alternate_value);

    const ggml::hrx::Value * aliased_residual = imported.graph.values().find(residual_value->id);
    REQUIRE(aliased_residual != nullptr);
    REQUIRE(aliased_residual->alias_source == residual_input_value->id);

    ggml_free(ctx);
}

static void run_add_f32_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params cpu_params = {};
    cpu_params.mem_size         = 256 * 1024;
    cpu_params.no_alloc         = true;
    ggml_init_params hrx_params = cpu_params;
    ggml_context *   cpu_ctx    = ggml_init(cpu_params);
    ggml_context *   hrx_ctx    = ggml_init(hrx_params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t element_count = 257;
    ggml_tensor *     cpu_a         = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor *     cpu_b         = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor *     cpu_output    = ggml_add(cpu_ctx, cpu_a, cpu_b);
    ggml_tensor *     hrx_a         = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor *     hrx_b         = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor *     hrx_output    = ggml_add(hrx_ctx, hrx_a, hrx_b);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> a = make_pattern_f32(element_count, 1, 0.125f);
    const std::vector<float> b = make_pattern_f32(element_count, 2, 0.25f);
    set_tensor_pair_bytes(cpu_backend, cpu_a, hrx_backend, hrx_a, a.data(), a.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_b, hrx_backend, hrx_b, b.data(), b.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gdn_snapshot_cpu_reference_case(int64_t tokens, bool rms_scale_norm = false) {
    ggml_backend_t cpu = init_cpu_backend();
    ggml_backend_t hrx = ggml_backend_hrx_init(0);
    REQUIRE(hrx != nullptr);
    constexpr int64_t width = 128;
    constexpr int64_t heads = 2;
    constexpr int64_t state_size = width * width * heads;
    constexpr size_t state_bytes = state_size * sizeof(float);
    struct fixture {
        ggml_context * ctx;
        ggml_cgraph * graph;
        ggml_tensor * raw;
        ggml_tensor * bias;
        ggml_tensor * decay;
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * v;
        ggml_tensor * g;
        ggml_tensor * beta;
        ggml_tensor * state;
        ggml_tensor * cache;
        ggml_tensor * attention;
        ggml_backend_buffer_t buffer;
    };
    const auto build = [&](ggml_backend_t backend) {
        fixture f{};
        f.ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
        REQUIRE(f.ctx != nullptr);
        constexpr int64_t hidden = 3 * width * heads;
        f.raw = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, hidden, tokens);
        const auto view = [&](size_t offset) {
            return ggml_view_4d(f.ctx, f.raw, width, heads, tokens, 1,
                    width * sizeof(float), hidden * sizeof(float), hidden * tokens * sizeof(float), offset);
        };
        f.q = view(0);
        f.k = view(width * heads * sizeof(float));
        f.v = view(2 * width * heads * sizeof(float));
        f.g = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, heads, tokens);
        f.beta = ggml_dup_tensor(f.ctx, f.g);
        f.bias = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, heads);
        f.decay = ggml_dup_tensor(f.ctx, f.bias);
        auto * gate = ggml_mul(f.ctx, ggml_softplus(f.ctx, ggml_add(f.ctx,
                ggml_reshape_3d(f.ctx, f.g, heads, tokens, 1), f.bias)), f.decay);
        gate = ggml_reshape_4d(f.ctx, gate, 1, heads, tokens, 1);
        auto * beta = ggml_sigmoid(f.ctx, ggml_reshape_4d(f.ctx, f.beta, 1, heads, tokens, 1));
        f.state = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, state_size, 1);
        auto * state = ggml_reshape_4d(f.ctx, f.state, width, width, heads, 1);
        f.cache = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, state_size, tokens);
        const auto normalize = [&](ggml_tensor * input) {
            if (rms_scale_norm) {
                return ggml_scale(f.ctx, ggml_rms_norm(f.ctx, input, 1.e-6f / width), 1.0f / std::sqrt(float(width)));
            }
            return ggml_l2_norm(f.ctx, input, 1.e-6f);
        };
        auto * gdn = ggml_gated_delta_net(f.ctx, normalize(f.q), normalize(f.k), f.v, gate, beta, state, tokens);
        f.attention = ggml_view_4d(f.ctx, gdn, width, heads, tokens, 1,
                width * sizeof(float), width * heads * sizeof(float), width * heads * tokens * sizeof(float), 0);
        auto * snapshots = ggml_view_3d(f.ctx, gdn, state_size, 1, tokens,
                state_bytes, state_bytes, width * heads * tokens * sizeof(float));
        auto * target = ggml_view_3d(f.ctx, f.cache, state_size, 1, tokens, state_bytes, state_bytes, 0);
        f.graph = ggml_new_graph(f.ctx);
        ggml_build_forward_expand(f.graph, ggml_cpy(f.ctx, snapshots, target));
        f.attention = ggml_scale(f.ctx, f.attention, 0.5f);
        ggml_build_forward_expand(f.graph, f.attention);
        f.buffer = ggml_backend_alloc_ctx_tensors(f.ctx, backend);
        REQUIRE(f.buffer != nullptr);
        return f;
    };
    fixture c = build(cpu);
    fixture h = build(hrx);
    require_kernel_subsequence(scheduled_kernel_sequence(h.graph),
            { "loom_libs:llm_gated_delta_net_f32_wmma_head128_snapshot_projection_epilogue" });
    const auto q = make_pattern_f32(width * heads * tokens, 31, 0.03125f);
    const auto k = make_pattern_f32(q.size(), 19, 0.046875f);
    const auto v = make_pattern_f32(q.size(), 17, 0.03125f);
    const auto state = make_pattern_f32(state_size, 23, 0.015625f);
    std::vector<float> gate(heads * tokens, -0.1f);
    const std::vector<float> beta(heads * tokens, 0.5f);
    const auto set = [&](ggml_tensor * ct, ggml_tensor * ht, const std::vector<float> & values) {
        set_tensor_pair_bytes(cpu, ct, hrx, ht, values.data(), values.size() * sizeof(float));
    };
    std::vector<float> raw(3 * q.size());
    const size_t row_width = width * heads;
    for (int64_t t = 0; t < tokens; ++t) {
        std::copy_n(q.data() + t * row_width, row_width, raw.data() + 3 * t * row_width);
        std::copy_n(k.data() + t * row_width, row_width, raw.data() + (3 * t + 1) * row_width);
        std::copy_n(v.data() + t * row_width, row_width, raw.data() + (3 * t + 2) * row_width);
    }
    set(c.raw, h.raw, raw);
    set(c.g, h.g, gate);
    set(c.beta, h.beta, beta);
    set(c.bias, h.bias, std::vector<float>(heads, 0.0f));
    // The second head underflows cumulative decay, while the first retains ordinary decay.
    set(c.decay, h.decay, { -1.0f, -200.0f });
    set(c.state, h.state, state);
    const auto compute_and_compare = [&] {
        REQUIRE(ggml_backend_graph_compute(cpu, c.graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx, h.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu);
        ggml_backend_synchronize(hrx);
        require_close(get_f32_tensor(hrx, h.attention), get_f32_tensor(cpu, c.attention), 5.0e-4f);
        require_close(get_f32_tensor(hrx, h.cache), get_f32_tensor(cpu, c.cache), 5.0e-4f);
    };
    compute_and_compare();

    // Keep later contributions alive after the first cumulative decay underflows.
    for (int64_t t = 1; t < tokens; ++t) {
        gate[t * heads + 1] = -6.0f + 0.1f * t;
    }
    set(c.g, h.g, gate);
    for (float & value : raw) {
        value *= -0.75f;
    }
    set(c.raw, h.raw, raw);
    compute_and_compare();
    const auto cpu_snapshots = get_f32_tensor(cpu, c.cache);
    const auto hrx_snapshots = get_f32_tensor(hrx, h.cache);

    // Snapshots are newest first. Continue independently from every accepted prefix.
    // Mild decay makes the resumed output sensitive to the restored state.
    set(c.decay, h.decay, { -1.0f, -1.0f });
    for (int64_t accepted = 0; accepted <= tokens; ++accepted) {
        const size_t offset = (tokens - accepted) * state_size;
        const float * cpu_state = accepted == 0 ? state.data() : cpu_snapshots.data() + offset;
        const float * hrx_state = accepted == 0 ? state.data() : hrx_snapshots.data() + offset;
        ggml_backend_tensor_set(c.state, cpu_state, 0, state_bytes);
        ggml_backend_tensor_set(h.state, hrx_state, 0, state_bytes);
        compute_and_compare();
    }
    if (rms_scale_norm) {
        // Small Q/K rows distinguish additive epsilon from the old L2 clamp.
        for (int64_t t = 0; t < tokens; ++t) {
            for (size_t i = 0; i < 2 * row_width; ++i) {
                raw[3 * t * row_width + i] *= t == 0 ? 0.0f : 1.e-4f;
            }
        }
        set(c.raw, h.raw, raw);
        set(c.state, h.state, state);
        compute_and_compare();
    }
    for (auto * f : { &c, &h }) {
        ggml_backend_buffer_free(f->buffer);
        ggml_free(f->ctx);
    }
    ggml_backend_free(cpu);
    ggml_backend_free(hrx);
}

static void run_dynamic_generic_ops_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 512 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t element_count = 257;
    ggml_tensor * cpu_input = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor * hrx_input = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor * cpu_unary = ggml_sqr(cpu_ctx, cpu_input);
    ggml_tensor * hrx_unary = ggml_sqr(hrx_ctx, hrx_input);
    ggml_tensor * cpu_copy_target = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor * hrx_copy_target = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor * cpu_copy = ggml_cpy(cpu_ctx, cpu_input, cpu_copy_target);
    ggml_tensor * hrx_copy = ggml_cpy(hrx_ctx, hrx_input, hrx_copy_target);
    ggml_tensor * cpu_dup = ggml_dup(cpu_ctx, cpu_input);
    ggml_tensor * hrx_dup = ggml_dup(hrx_ctx, hrx_input);
    ggml_tensor * cpu_concat_lhs = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, 64, 7);
    ggml_tensor * cpu_concat_rhs = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, 32, 7);
    ggml_tensor * hrx_concat_lhs = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, 64, 7);
    ggml_tensor * hrx_concat_rhs = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, 32, 7);
    ggml_tensor * cpu_concat = ggml_concat(cpu_ctx, cpu_concat_lhs, cpu_concat_rhs, 0);
    ggml_tensor * hrx_concat = ggml_concat(hrx_ctx, hrx_concat_lhs, hrx_concat_rhs, 0);
    REQUIRE(cpu_unary != nullptr && hrx_unary != nullptr);
    REQUIRE(cpu_copy != nullptr && hrx_copy != nullptr);
    REQUIRE(cpu_dup != nullptr);
    REQUIRE(hrx_dup != nullptr);
    REQUIRE(ggml_backend_supports_op(hrx_backend, hrx_dup));
    REQUIRE(cpu_concat != nullptr && hrx_concat != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr && hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_unary);
    ggml_build_forward_expand(cpu_graph, cpu_copy);
    ggml_build_forward_expand(cpu_graph, cpu_dup);
    ggml_build_forward_expand(cpu_graph, cpu_concat);
    ggml_build_forward_expand(hrx_graph, hrx_unary);
    ggml_build_forward_expand(hrx_graph, hrx_copy);
    ggml_build_forward_expand(hrx_graph, hrx_dup);
    ggml_build_forward_expand(hrx_graph, hrx_concat);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { "loom_libs:ggml_unary_f32", "loom_libs:ggml_copy_f32", "loom_libs:ggml_copy_f32",
                                 "loom_libs:ggml_concat_dim0_f32" });
    for (const char * kernel_name :
         { "loom_libs:ggml_unary_f32", "loom_libs:ggml_copy_f32", "loom_libs:ggml_concat_dim0_f32" }) {
        const ggml::hrx::KernelSpecialization specialization =
            scheduled_kernel_specialization(hrx_graph, kernel_name);
        REQUIRE(specialization.workload_specialization == ggml::hrx::WorkloadSpecialization::Dynamic);
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr && hrx_buffer != nullptr);
    const std::vector<float> input = make_pattern_f32(element_count, 73, 0.03125f);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    const std::vector<float> concat_lhs = make_pattern_f32(64 * 7, 79, 0.015625f);
    const std::vector<float> concat_rhs = make_pattern_f32(32 * 7, 83, 0.0234375f);
    set_tensor_pair_bytes(cpu_backend, cpu_concat_lhs, hrx_backend, hrx_concat_lhs, concat_lhs.data(),
                          concat_lhs.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_concat_rhs, hrx_backend, hrx_concat_rhs, concat_rhs.data(),
                          concat_rhs.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_unary), get_f32_tensor(cpu_backend, cpu_unary), 0.0f);
    require_close(get_f32_tensor(hrx_backend, hrx_copy), get_f32_tensor(cpu_backend, cpu_copy), 0.0f);
    require_close(get_f32_tensor(hrx_backend, hrx_dup), get_f32_tensor(cpu_backend, cpu_dup), 0.0f);
    require_close(get_f32_tensor(hrx_backend, hrx_concat), get_f32_tensor(cpu_backend, cpu_concat), 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_view_mul_f32_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 512 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t hidden_size = 2048;
    constexpr int64_t token_count = 2;
    ggml_tensor *     cpu_source  = ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, hidden_size, 3, token_count);
    ggml_tensor *     hrx_source  = ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, hidden_size, 3, token_count);
    REQUIRE(cpu_source != nullptr);
    REQUIRE(hrx_source != nullptr);
    ggml_tensor * cpu_lhs = ggml_view_2d(cpu_ctx, cpu_source, hidden_size, token_count, cpu_source->nb[2], 0);
    ggml_tensor * cpu_rhs =
        ggml_view_2d(cpu_ctx, cpu_source, hidden_size, token_count, cpu_source->nb[2], 2 * cpu_source->nb[1]);
    ggml_tensor * hrx_lhs = ggml_view_2d(hrx_ctx, hrx_source, hidden_size, token_count, hrx_source->nb[2], 0);
    ggml_tensor * hrx_rhs =
        ggml_view_2d(hrx_ctx, hrx_source, hidden_size, token_count, hrx_source->nb[2], 2 * hrx_source->nb[1]);
    REQUIRE(cpu_lhs != nullptr);
    REQUIRE(cpu_rhs != nullptr);
    REQUIRE(hrx_lhs != nullptr);
    REQUIRE(hrx_rhs != nullptr);
    ggml_tensor * cpu_output = ggml_mul(cpu_ctx, cpu_lhs, cpu_rhs);
    ggml_tensor * hrx_output = ggml_mul(hrx_ctx, hrx_lhs, hrx_rhs);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> source = make_pattern_f32(hidden_size * 3 * token_count, 19, 0.015625f);
    set_tensor_pair_bytes(cpu_backend, cpu_source, hrx_backend, hrx_source, source.data(),
                          source.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_glu_split_f32_cpu_reference_case(ggml_glu_op glu_op) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 256 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t hidden_size = 256;
    constexpr int64_t token_count = 3;
    ggml_tensor *     cpu_gate    = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor *     cpu_up      = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor *     cpu_output  = ggml_glu_split(cpu_ctx, cpu_gate, cpu_up, glu_op);
    ggml_tensor *     hrx_gate    = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor *     hrx_up      = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor *     hrx_output  = ggml_glu_split(hrx_ctx, hrx_gate, hrx_up, glu_op);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> gate = make_pattern_f32(hidden_size * token_count, 21, 0.02f);
    const std::vector<float> up   = make_pattern_f32(hidden_size * token_count, 22, 0.03f);
    set_tensor_pair_bytes(cpu_backend, cpu_gate, hrx_backend, hrx_gate, gate.data(), gate.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_up, hrx_backend, hrx_up, up.data(), up.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_glu_packed_f32_cpu_reference_case(ggml_glu_op glu_op,
                                                  bool        swapped,
                                                  int64_t     hidden_size = 256,
                                                  int64_t     token_count = 3) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(16 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, 2 * hidden_size, token_count);
    ggml_tensor * cpu_output = ggml_glu(cpu_ctx, cpu_input, glu_op, swapped);
    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, 2 * hidden_size, token_count);
    ggml_tensor * hrx_output = ggml_glu(hrx_ctx, hrx_input, glu_op, swapped);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input =
        make_pattern_f32(static_cast<size_t>(2 * hidden_size * token_count), swapped ? 24 : 23, 0.02f);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gather_add_f32_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 512 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t hidden_size        = 256;
    constexpr int64_t source_token_count = 11;
    constexpr int64_t output_token_count = 5;
    ggml_tensor *     cpu_a              = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, source_token_count);
    ggml_tensor *     cpu_b              = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, source_token_count);
    ggml_tensor *     cpu_ids            = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, output_token_count);
    ggml_tensor *     cpu_rows_a         = ggml_get_rows(cpu_ctx, cpu_a, cpu_ids);
    ggml_tensor *     cpu_rows_b         = ggml_get_rows(cpu_ctx, cpu_b, cpu_ids);
    ggml_tensor *     cpu_output         = ggml_add(cpu_ctx, cpu_rows_a, cpu_rows_b);

    ggml_tensor * hrx_a      = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, source_token_count);
    ggml_tensor * hrx_b      = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, source_token_count);
    ggml_tensor * hrx_ids    = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, output_token_count);
    ggml_tensor * hrx_rows_a = ggml_get_rows(hrx_ctx, hrx_a, hrx_ids);
    ggml_tensor * hrx_rows_b = ggml_get_rows(hrx_ctx, hrx_b, hrx_ids);
    ggml_tensor * hrx_output = ggml_add(hrx_ctx, hrx_rows_a, hrx_rows_b);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "hrx:ggml_gather_add_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float>   a   = make_pattern_f32(hidden_size * source_token_count, 3, 0.05f);
    const std::vector<float>   b   = make_pattern_f32(hidden_size * source_token_count, 4, 0.075f);
    const std::vector<int32_t> ids = { 9, 3, 7, 1, 5 };
    set_tensor_pair_bytes(cpu_backend, cpu_a, hrx_backend, hrx_a, a.data(), a.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_b, hrx_backend, hrx_b, b.data(), b.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_scale_add_f32_cpu_reference_case(bool strided_residual) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 512 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t width          = 257;
    constexpr int64_t token_count    = 3;
    constexpr int64_t residual_width = 320;
    ggml_tensor *     cpu_input      = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, width, token_count);
    ggml_tensor *     hrx_input      = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, width, token_count);
    ggml_tensor *     cpu_residual_storage =
        ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, strided_residual ? residual_width : width, token_count);
    ggml_tensor * hrx_residual_storage =
        ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, strided_residual ? residual_width : width, token_count);
    ggml_tensor * cpu_residual = strided_residual ? ggml_view_2d(cpu_ctx, cpu_residual_storage, width, token_count,
                                                                 cpu_residual_storage->nb[1], 0) :
                                                    cpu_residual_storage;
    ggml_tensor * hrx_residual = strided_residual ? ggml_view_2d(hrx_ctx, hrx_residual_storage, width, token_count,
                                                                 hrx_residual_storage->nb[1], 0) :
                                                    hrx_residual_storage;
    ggml_tensor * cpu_scaled   = ggml_scale_bias(cpu_ctx, cpu_input, 0.177800179f, -0.125f);
    ggml_tensor * hrx_scaled   = ggml_scale_bias(hrx_ctx, hrx_input, 0.177800179f, -0.125f);
    ggml_tensor * cpu_output   = ggml_add(cpu_ctx, cpu_scaled, cpu_residual);
    ggml_tensor * hrx_output   = ggml_add(hrx_ctx, hrx_scaled, hrx_residual);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_scale_add_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input = make_pattern_f32(width * token_count, 31, 0.03125f);
    const std::vector<float> residual =
        make_pattern_f32((strided_residual ? residual_width : width) * token_count, 37, 0.046875f);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_residual_storage, hrx_backend, hrx_residual_storage, residual.data(),
                          residual.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void set_test_row64_policy(ggml_backend_t backend, bool prefer_row64);

static void run_get_rows_f32_cpu_reference_case(ggml_type weight_type,
                                                int64_t   hidden_size      = kQwenHiddenSize,
                                                int64_t   vocabulary_count = 64,
                                                int64_t   token_count      = 7,
                                                bool      prefer_row64     = false) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);
    set_test_row64_policy(hrx_backend, prefer_row64);

    ggml_init_params params = {};
    params.mem_size         = 4 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, hidden_size, vocabulary_count);
    ggml_tensor * cpu_ids    = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor * cpu_output = ggml_get_rows(cpu_ctx, cpu_weight, cpu_ids);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, hidden_size, vocabulary_count);
    ggml_tensor * hrx_ids    = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor * hrx_output = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    std::vector<uint8_t> weight = weight_type == GGML_TYPE_Q2_K ?
        make_q2_k_pattern_rows(hidden_size, vocabulary_count) :
        make_matmul_weight_bytes(weight_type, hidden_size, vocabulary_count, 5);
    auto imported_weight = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(
        nullptr, ggml_backend_buffer_free);
    if (prefer_row64) {
        imported_weight.reset(ggml_backend_dev_buffer_from_host_ptr(
            ggml_backend_get_device(hrx_backend), weight.data(), weight.size(), weight.size()));
        REQUIRE(imported_weight != nullptr);
        REQUIRE(ggml_backend_tensor_alloc(imported_weight.get(), hrx_weight, weight.data()) == GGML_STATUS_SUCCESS);
        ggml_backend_buffer_set_usage(imported_weight.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const char * layout = weight_type == GGML_TYPE_Q4_K ? ggml::hrx::kQ4KPackedK256Row64Layout :
                             ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout;
        require_weight_layout(hrx_graph, { hrx_weight }, layout, { "gfx1151", true },
                              "loom_libs:ggml_get_rows_f32", 1);
    }

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph, { "gfx1151", prefer_row64 }),
                               { "loom_libs:ggml_get_rows_f32" });
    const ggml::hrx::KernelSpecialization specialization =
        scheduled_kernel_specialization(hrx_graph, "loom_libs:ggml_get_rows_f32");
    REQUIRE(specialization.workload_specialization == ggml::hrx::WorkloadSpecialization::Dynamic);
    int64_t expected_token_capacity = 1;
    while (expected_token_capacity < token_count) {
        expected_token_capacity *= 2;
    }
    REQUIRE(specialization.compile_parameters.at("ggml.get_rows_f32.token_capacity") ==
            std::to_string(expected_token_capacity));

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    std::vector<int32_t>       ids(static_cast<size_t>(token_count));
    for (int64_t i = 0; i < token_count; ++i) {
        ids[static_cast<size_t>(i)] = static_cast<int32_t>((i * 17 + 3) % vocabulary_count);
    }
    ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
    if (!prefer_row64) {
        ggml_backend_tensor_set(hrx_weight, weight.data(), 0, weight.size());
    }
    set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    imported_weight.reset();
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gemma4_get_rows_i32_cpu_reference_case(int64_t hidden_size, int64_t token_count) {
    constexpr int64_t row_count = 5;
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_context * cpu_ctx = ggml_init({ 512 * 1024, nullptr, true });
    ggml_context * hrx_ctx = ggml_init({ 512 * 1024, nullptr, true });
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);
    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_I32, hidden_size, row_count);
    ggml_tensor * cpu_ids = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor * cpu_output = ggml_get_rows(cpu_ctx, cpu_weight, cpu_ids);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_I32, hidden_size, row_count);
    ggml_tensor * hrx_ids = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor * hrx_output = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    std::vector<int32_t> weight(static_cast<size_t>(hidden_size * row_count));
    std::vector<int32_t> ids(static_cast<size_t>(token_count));
    for (int64_t row = 0; row < row_count; ++row) {
        for (int64_t column = 0; column < hidden_size; ++column) {
            weight[static_cast<size_t>(row * hidden_size + column)] = static_cast<int32_t>(row * 211 + column * 7 - 113);
        }
    }
    for (int64_t token = 0; token < token_count; ++token) {
        ids[static_cast<size_t>(token)] = static_cast<int32_t>((token * 3 + 1) % row_count);
    }
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(),
                          weight.size() * sizeof(int32_t));
    set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    std::vector<int32_t> expected(static_cast<size_t>(hidden_size * token_count));
    std::vector<int32_t> actual(expected.size());
    ggml_backend_tensor_get(cpu_output, expected.data(), 0, expected.size() * sizeof(int32_t));
    ggml_backend_tensor_get(hrx_output, actual.data(), 0, actual.size() * sizeof(int32_t));
    ggml_backend_synchronize(hrx_backend);
    REQUIRE(actual == expected);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gemma4_strided_get_rows_cpu_reference_case(int64_t width, int64_t token_count) {
    constexpr int64_t layer_count = 3;
    constexpr int64_t row_count = 8;
    constexpr int64_t layer = 1;
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);
    ggml_context * cpu_ctx = ggml_init({ 512 * 1024, nullptr, true });
    ggml_context * hrx_ctx = ggml_init({ 512 * 1024, nullptr, true });
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    auto build = [&](ggml_context * ctx, ggml_tensor *& root, ggml_tensor *& ids, ggml_tensor *& output) {
        root = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, layer_count, row_count);
        ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, token_count);
        REQUIRE(root != nullptr);
        REQUIRE(ids != nullptr);
        ggml_tensor * permuted = ggml_permute(ctx, root, 0, 2, 1, 3);
        REQUIRE(permuted != nullptr);
        ggml_tensor * slice = ggml_view_2d(ctx, permuted, width, row_count, permuted->nb[1], layer * permuted->nb[2]);
        REQUIRE(slice != nullptr);
        output = ggml_get_rows(ctx, slice, ids);
        REQUIRE(output != nullptr);
    };
    ggml_tensor * cpu_root = nullptr;
    ggml_tensor * cpu_ids = nullptr;
    ggml_tensor * cpu_output = nullptr;
    ggml_tensor * hrx_root = nullptr;
    ggml_tensor * hrx_ids = nullptr;
    ggml_tensor * hrx_output = nullptr;
    build(cpu_ctx, cpu_root, cpu_ids, cpu_output);
    build(hrx_ctx, hrx_root, hrx_ids, hrx_output);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    std::vector<float> root(static_cast<size_t>(width * layer_count * row_count));
    for (int64_t row = 0; row < row_count; ++row) {
        for (int64_t current_layer = 0; current_layer < layer_count; ++current_layer) {
            for (int64_t column = 0; column < width; ++column) {
                root[static_cast<size_t>((row * layer_count + current_layer) * width + column)] =
                    static_cast<float>(row * 1000 + current_layer * 100 + column);
            }
        }
    }
    std::vector<int32_t> ids(static_cast<size_t>(token_count));
    for (int64_t token = 0; token < token_count; ++token) {
        ids[static_cast<size_t>(token)] = static_cast<int32_t>((token * 3 + 2) % row_count);
    }
    set_tensor_pair_bytes(cpu_backend, cpu_root, hrx_backend, hrx_root, root.data(), root.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    REQUIRE(get_f32_tensor(hrx_backend, hrx_output) == get_f32_tensor(cpu_backend, cpu_output));

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_get_rows_row64_alias_schedule_case() {
    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, kQwenHiddenSize, 64);
    ggml_tensor * view = ggml_view_2d(ctx, weight, kQwenHiddenSize, 64, weight->nb[1], 0);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * rows = ggml_get_rows(ctx, view, ids);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, rows);
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    const ggml::hrx::Value * view_value = imported.graph.values().find_tensor(view);
    REQUIRE(view_value != nullptr && view_value->alias_source.value >= 0);
    require_weight_layout(graph, { view }, ggml::hrx::kNativeWeightLayout, { "gfx1151", true },
                          "loom_libs:ggml_get_rows_f32", 1);
    ggml_free(ctx);
}

static void run_get_rows_q8_1_zero_weight_case() {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 4 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t vocabulary_count = 64;
    constexpr int64_t hidden_size      = kQwenHiddenSize;
    constexpr int64_t token_count      = 7;
    ggml_tensor *     weight           = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q8_1, hidden_size, vocabulary_count);
    ggml_tensor *     ids              = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor *     output           = ggml_get_rows(hrx_ctx, weight, ids);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(hrx_ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_get_rows_f32" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(buffer != nullptr);

    const std::vector<uint8_t> weight_bytes(ggml_nbytes(weight), 0);
    const std::vector<int32_t> id_values = { 3, 17, 29, 41, 53, 7, 19 };
    set_tensor_bytes(hrx_backend, weight, weight_bytes.data(), weight_bytes.size());
    set_tensor_bytes(hrx_backend, ids, id_values.data(), id_values.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(hrx_backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, output),
                  std::vector<float>(static_cast<size_t>(hidden_size * token_count), 0.0f), 0.0f, 0.0f);

    ggml_backend_buffer_free(buffer);
    ggml_free(hrx_ctx);
    ggml_backend_free(hrx_backend);
}

static void run_get_rows_scale_f32_cpu_reference_case(ggml_type weight_type = GGML_TYPE_F32,
                                                      int64_t   hidden_size = 256,
                                                      int64_t   row_count   = 8,
                                                      int64_t   token_count = 6) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 4 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    const float scale = weight_type == GGML_TYPE_Q5_1 ? 25.2982216f : 0.177800179f;
    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, hidden_size, row_count);
    ggml_tensor * cpu_ids    = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor * cpu_rows   = ggml_get_rows(cpu_ctx, cpu_weight, cpu_ids);
    ggml_tensor * cpu_output = ggml_scale(cpu_ctx, cpu_rows, scale);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, hidden_size, row_count);
    ggml_tensor * hrx_ids    = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor * hrx_rows   = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_tensor * hrx_output = ggml_scale(hrx_ctx, hrx_rows, scale);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);
    ggml_set_output(cpu_rows);
    ggml_set_output(hrx_rows);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_get_rows_scale_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<uint8_t> weight = make_matmul_weight_bytes(weight_type, hidden_size, row_count, 9);
    const std::vector<int32_t> ids    = { 0, static_cast<int32_t>(row_count - 1), 2,
                                          2, static_cast<int32_t>(row_count - 2), 1 };
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(), weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    const float tolerance = weight_type == GGML_TYPE_F32 ? 0.0f : 5.0e-4f;
    require_close(get_f32_tensor(hrx_backend, hrx_rows), get_f32_tensor(cpu_backend, cpu_rows), tolerance);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), tolerance);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

/// Set an explicit HRX row64 policy before operator tests build or execute graphs.
static void set_test_row64_policy(ggml_backend_t backend, bool prefer_row64) {
    ggml_backend_reg_t registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    using set_policy_fn = bool (*)(ggml_backend_t, bool);
    auto set_policy = reinterpret_cast<set_policy_fn>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_hrx_set_row64_weight_policy"));
    REQUIRE(set_policy != nullptr);
    REQUIRE(set_policy(backend, prefer_row64));
}

static ggml::hrx::DispatchTarget test_dispatch_target(ggml_backend_t backend) {
    const auto * state = static_cast<const ggml_backend_hrx_context *>(backend->context);
    return { state->device->architecture, state->graph_programs.row64_weight_policy() };
}

static void run_backend_row64_initialization_case(ggml_backend_t backend, bool override_policy = false) {
    REQUIRE(backend != nullptr);
    REQUIRE(ggml_backend_is_hrx(backend));
    auto * state = static_cast<ggml_backend_hrx_context *>(backend->context);
    REQUIRE(state->graph_programs.row64_weight_policy());
    if (override_policy) {
        set_test_row64_policy(backend, false);
    }
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    REQUIRE(ctx != nullptr);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 256, 128);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ggml_scale(ctx, ggml_mul_mat(ctx, weight, input), 0.5f));
    const auto & corpus = ggml::hrx::get_qwen_kernel_corpus();
    REQUIRE(state->graph_programs.check_support(*graph, corpus, state->device->architecture).valid());
    auto lookup = state->graph_programs.get_or_build(*graph, corpus, state->device->architecture);
    REQUIRE(lookup.valid());
    const auto * source = lookup.program->graph().values().find_tensor(weight);
    REQUIRE(source != nullptr);
    size_t matched = 0;
    for (const auto & command : lookup.program->commands().commands) {
        for (const auto & binding : command.bindings) {
            if (binding.value == source->id) {
                REQUIRE(binding.layout == (override_policy ? ggml::hrx::kNativeWeightLayout :
                                                            ggml::hrx::kQ4KPackedK256Row64Layout));
                ++matched;
            }
        }
    }
    REQUIRE(matched == 1);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static auto allocate_test_weight(ggml_backend_t backend, ggml_tensor * weight) {
    const auto buft = ggml_backend_get_default_buffer_type(backend);
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, weight), alignment);
    auto buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(
        ggml_backend_buft_alloc_buffer(buft, size), ggml_backend_buffer_free);
    REQUIRE(buffer != nullptr);
    ggml_tallocr allocator = ggml_tallocr_new(buffer.get());
    REQUIRE(ggml_tallocr_alloc(&allocator, weight) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return buffer;
}

static auto import_test_weight(ggml_backend_t backend, ggml_tensor * weight, std::vector<uint8_t> & bytes) {
    auto buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(
        ggml_backend_dev_buffer_from_host_ptr(ggml_backend_get_device(backend), bytes.data(), bytes.size(),
                                              bytes.size()), ggml_backend_buffer_free);
    REQUIRE(buffer != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(buffer.get(), weight, bytes.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return buffer;
}

enum class TestWeightSource { Uploaded, Imported };

/// Keep source ownership separate from the layout preference used to schedule the graph.
static auto prepare_test_weight(ggml_backend_t backend, ggml_tensor * weight, std::vector<uint8_t> & bytes,
                                TestWeightSource source) {
    if (source == TestWeightSource::Imported) {
        return import_test_weight(backend, weight, bytes);
    }
    auto buffer = allocate_test_weight(backend, weight);
    ggml_backend_tensor_set(weight, bytes.data(), 0, bytes.size());
    return buffer;
}

static void require_weight_cache_stats(ggml_backend_t backend, TestWeightSource source, uint64_t weight_count) {
    ggml_backend_hrx_cache_stats stats = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &stats));
    REQUIRE(stats.weight_duplicate_warnings == 0);
    // Imported host weights need materialization; uploaded weights already have device storage.
    const uint64_t materializations = source == TestWeightSource::Imported ? weight_count : 0;
    REQUIRE(stats.weight_materializations == materializations);
    REQUIRE(stats.weight_live_allocations == materializations);
}

static std::vector<float> f32_matmul_reference(ggml_type type, const std::vector<uint8_t> & bytes,
                                               const std::vector<float> & input,
                                               int64_t inputs, int64_t outputs, int64_t tokens);
static void require_reference_close(const std::vector<float> & actual, const std::vector<float> & expected,
                                    float absolute_tolerance);
static void run_get_rows_rmsnorm_row64_cpu_reference_case(ggml_type embedding_type, int64_t row_count,
                                                           int64_t token_count) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);
    set_test_row64_policy(hrx_backend, true);

    ggml_init_params params = {};
    params.mem_size = 8 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr && hrx_ctx != nullptr);

    auto build_graph = [embedding_type, row_count, token_count](ggml_context * ctx) {
        ggml_tensor * embedding  = ggml_new_tensor_2d(ctx, embedding_type, kQwenHiddenSize, row_count);
        ggml_tensor * ids        = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * norm_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
        ggml_tensor * projection = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, kQwenHiddenSize, 64);
        ggml_tensor * rows       = ggml_get_rows(ctx, embedding, ids);
        ggml_tensor * normalized = build_rmsnorm_mul_graph(ctx, rows, norm_weight);
        ggml_tensor * output     = ggml_mul_mat(ctx, projection, normalized);
        return std::array<ggml_tensor *, 5>{ embedding, ids, norm_weight, projection, output };
    };
    const auto cpu = build_graph(cpu_ctx);
    const auto hrx = build_graph(hrx_ctx);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    ggml_build_forward_expand(cpu_graph, cpu[4]);
    ggml_build_forward_expand(hrx_graph, hrx[4]);

    std::vector<uint8_t> embedding = make_matmul_weight_bytes(embedding_type, kQwenHiddenSize, row_count, 5);
    std::vector<uint8_t> projection = make_matmul_weight_bytes(GGML_TYPE_Q6_K, kQwenHiddenSize, 64, 11);
    auto embedding_buffer = import_test_weight(hrx_backend, hrx[0], embedding);
    auto projection_buffer = allocate_test_weight(hrx_backend, hrx[3]);
    const char * layout = embedding_type == GGML_TYPE_Q4_K ? ggml::hrx::kQ4KPackedK256Row64Layout :
                         ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout;
    require_weight_layout(hrx_graph, { hrx[0] }, layout, { "gfx1151", true },
                          "loom_libs:ggml_get_rows_rmsnorm_binary_q8_1_x4_f16", 1);

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr && hrx_buffer != nullptr);
    std::vector<int32_t> ids(static_cast<size_t>(token_count));
    for (int64_t i = 0; i < token_count; ++i) {
        ids[static_cast<size_t>(i)] = static_cast<int32_t>((i * 37 + 3) % row_count);
    }
    const std::vector<float> norm_weight = make_weight(kQwenHiddenSize);
    ggml_backend_tensor_set(cpu[0], embedding.data(), 0, embedding.size());
    ggml_backend_tensor_set(cpu[3], projection.data(), 0, projection.size());
    ggml_backend_tensor_set(hrx[3], projection.data(), 0, projection.size());
    set_tensor_pair_bytes(cpu_backend, cpu[1], hrx_backend, hrx[1], ids.data(), ids.size() * sizeof(int32_t));
    set_tensor_pair_bytes(cpu_backend, cpu[2], hrx_backend, hrx[2], norm_weight.data(),
                          norm_weight.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx[4]), get_f32_tensor(cpu_backend, cpu[4]), 1.0f, 3.0e-2f);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(hrx_backend);
    require_weight_cache_stats(hrx_backend, TestWeightSource::Imported, 1);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    embedding_buffer.reset();
    projection_buffer.reset();
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_batched_q8_matmul_reference_case(int64_t      tokens,
                                                 int64_t      k,
                                                 bool         strided,
                                                 bool         full_precision            = false,
                                                 bool         padded                    = false,
                                                 int64_t      batches                   = 3,
                                                 bool         quantized_input           = false,
                                                 int64_t      m                         = 513,
                                                 const char * expected_quantized_kernel = nullptr) {
    auto backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    ggml_init_params params = { 1024 * 1024, nullptr, true };
    auto *           ctx    = ggml_init(params);
    REQUIRE(ctx != nullptr);
    auto *        weight          = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, k, m, batches);
    const int64_t storage_batches = batches + (padded ? 1 : 0);
    REQUIRE(!padded || strided);
    auto * storage = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, strided ? storage_batches : tokens,
                                        strided ? tokens : storage_batches);
    auto * view  = padded ? ggml_view_3d(ctx, storage, k, batches, tokens, storage->nb[1], storage->nb[2], 0) : storage;
    auto * input = strided ? ggml_permute(ctx, view, 0, 2, 1, 3) : view;
    auto * product = ggml_mul_mat(ctx, weight, input);
    if (!quantized_input) {
        REQUIRE(ggml_prec_set_src(product, GGML_PREC_F32, 1));
    }
    if (full_precision) {
        REQUIRE(ggml_prec_set_acc(product, GGML_PREC_F32));
    }
    auto * output = ggml_cont(ctx, ggml_permute(ctx, product, 0, 2, 1, 3));
    auto * graph  = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, output);
    const auto sequence    = scheduled_kernel_sequence(graph);
    const bool small_batch = tokens >= 1 && tokens <= 8 && k % 128 == 0;
    if (quantized_input) {
        const char * expected_kernel = expected_quantized_kernel ? expected_quantized_kernel :
                                       batches == 1              ? "loom_libs:ggml_mul_mat_vector_q8_q8_1" :
                                       (tokens == 1 || full_precision) ?
                                                      "loom_libs:ggml_mul_mat_small_batch_q8_f32" :
                                                      "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f16acc_f32";
        require_kernel_subsequence(sequence, { expected_kernel });
    } else {
        REQUIRE((std::find(sequence.begin(), sequence.end(), "loom_libs:ggml_mul_mat_small_batch_q8_f32") !=
                 sequence.end()) == small_batch);
    }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    const auto         bytes = make_matmul_weight_bytes(GGML_TYPE_Q8_0, k, m * batches, 19);
    std::vector<float> decoded(k * m * batches);
    dequantize_row_q8_0(reinterpret_cast<const block_q8_0 *>(bytes.data()), decoded.data(), decoded.size());
    set_tensor_bytes(backend, weight, bytes.data(), bytes.size());
    for (int round = 0; round < 2; ++round) {
        const auto values = make_pattern_f32(k * tokens * storage_batches, 7 + round, 0.03125f);
        set_tensor_bytes(backend, storage, values.data(), values.size() * sizeof(float));
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        const auto actual = get_f32_tensor(backend, output);
        double     error  = 0.0;
        double     signal = 0.0;
        for (int64_t token = 0; token < tokens; ++token) {
            for (int64_t batch = 0; batch < batches; ++batch) {
                const int64_t input_row = strided ? token * storage_batches + batch : batch * tokens + token;
                for (int64_t row = 0; row < m; ++row) {
                    double expected = 0.0;
                    for (int64_t channel = 0; channel < k; ++channel) {
                        expected += double(decoded[(batch * m + row) * k + channel]) * values[input_row * k + channel];
                    }
                    const float value = actual[(token * batches + batch) * m + row];
                    REQUIRE(std::isfinite(value));
                    error += (value - expected) * (value - expected);
                    signal += expected * expected;
                }
            }
        }
        REQUIRE(signal > 0.0);
        REQUIRE(error / signal <= (full_precision ? 1e-10 : quantized_input ? 2e-4 : small_batch ? 1e-10 : 1e-5));
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_mxfp4_expert_reference_case(int64_t tokens,
                                            int64_t input_routes,
                                            int64_t k           = 512,
                                            int64_t m           = 127,
                                            bool    invalid_ids = false) {
    constexpr int64_t experts    = 13;
    constexpr int64_t routes     = 6;
    constexpr int64_t ids_stride = routes + 2;
    const int64_t     blocks     = k / 32;
    constexpr double  codebook[] = { 0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6 };
    auto              backend    = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    ggml_init_params params = { 1024 * 1024, nullptr, true };
    auto *           ctx    = ggml_init(params);
    REQUIRE(ctx != nullptr);
    auto * weight      = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, k, m, experts);
    auto * input       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, input_routes, tokens);
    auto * ids_storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ids_stride, tokens);
    auto * ids         = ggml_view_2d(ctx, ids_storage, routes, tokens, ids_storage->nb[1], 0);
    auto * output      = ggml_mul_mat_id(ctx, weight, input, ids);
    REQUIRE(ggml_prec_set_src(output, GGML_PREC_F32, 1));
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, output);
    const auto sequence = scheduled_kernel_sequence(graph);
    if (tokens > 1 && tokens <= 8 && k >= 2048 && m >= 1024) {
        require_kernel_subsequence(
            sequence, { "loom_libs:ggml_mxfp4_prepare_groups", "loom_libs:ggml_mul_mat_id_grouped_mxfp4_f32" });

    } else if (tokens <= 8) {
        require_kernel_subsequence(sequence, { "loom_libs:ggml_mul_mat_id_vector_mxfp4_f32" });
    } else {
        require_kernel_subsequence(
            sequence, { "loom_libs:ggml_mul_mat_id_pack_f32", "loom_libs:ggml_mul_mat_id_batched_mxfp4_f32" });
    }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    REQUIRE(ggml_type_size(GGML_TYPE_MXFP4) == 17);
    std::vector<uint8_t> packed(experts * m * blocks * 17);
    std::vector<double>  decoded(experts * m * k);
    // Build canonical GGUF blocks without sharing the backend's weight decoder.
    for (int64_t row = 0; row < experts * m; ++row) {
        for (int64_t block = 0; block < blocks; ++block) {
            auto * bytes       = packed.data() + (row * blocks + block) * 17;
            bytes[0]           = static_cast<uint8_t>(121 + (row + block * 3) % 9);
            const double scale = std::ldexp(1.0, int(bytes[0]) - 127);
            for (int64_t lane = 0; lane < 16; ++lane) {
                const int lo                              = (row * 7 + block * 3 + lane) % 16;
                const int hi                              = (row * 3 + block * 5 + lane * 7 + 1) % 16;
                bytes[1 + lane]                           = static_cast<uint8_t>(lo | (hi << 4));
                decoded[row * k + block * 32 + lane]      = codebook[lo] * scale;
                decoded[row * k + block * 32 + lane + 16] = codebook[hi] * scale;
            }
        }
    }
    set_tensor_bytes(backend, weight, packed.data(), packed.size());
    for (int round = 0; round < 2; ++round) {
        const auto           values = make_pattern_f32(k * input_routes * tokens, 23 + round, 0.173f);
        std::vector<int32_t> selected(ids_stride * tokens, -1);
        for (int64_t token = 0; token < tokens; ++token) {
            for (int64_t route = 0; route < routes; ++route) {
                selected[token * ids_stride + route] =
                    invalid_ids && round == 0 ? token / 3 : (token * 3 + route + round * 5) % experts;
            }
        }
        if (invalid_ids) {
            selected[0]                                      = -1;
            selected[routes - 1]                             = std::numeric_limits<int32_t>::max();
            selected[(tokens - 1) * ids_stride + routes - 2] = experts;
        }
        set_tensor_bytes(backend, input, values.data(), values.size() * sizeof(float));
        set_tensor_bytes(backend, ids_storage, selected.data(), selected.size() * sizeof(int32_t));
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        const auto actual = get_f32_tensor(backend, output);
        double     error  = 0.0;
        double     signal = 0.0;
        for (int64_t token = 0; token < tokens; ++token) {
            for (int64_t route = 0; route < routes; ++route) {
                const int64_t expert    = selected[token * ids_stride + route];
                const int64_t input_row = token * input_routes + route % input_routes;
                for (int64_t row = 0; row < m; ++row) {
                    double expected = 0.0;
                    if (expert >= 0 && expert < experts) {
                        for (int64_t channel = 0; channel < k; ++channel) {
                            expected += decoded[(expert * m + row) * k + channel] * values[input_row * k + channel];
                        }
                    }
                    const float value = actual[(token * routes + route) * m + row];
                    REQUIRE(std::isfinite(value));
                    if (expert < 0 || expert >= experts) {
                        REQUIRE(value == 0.0f);
                    }
                    error += (value - expected) * (value - expected);
                    signal += expected * expected;
                }
            }
        }
        REQUIRE(signal > 0.0);
        REQUIRE(error / signal <= 1e-10);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_dense_matmul_cpu_reference_case(ggml_type    weight_type,
                                                const char * expected_kernel,
                                                int64_t      token_count,
                                                int64_t      output_size,
                                                int64_t      input_size = kQwenHiddenSize,
                                                bool         normalize_input = false,
                                                bool         square_output = false,
                                                ggml_type    cache_type = GGML_TYPE_COUNT,
                                                bool         verify_uploaded_native = false,
                                                TestWeightSource weight_source = TestWeightSource::Uploaded,
                                                ggml_prec    requested_accumulation = GGML_PREC_UNDEFINED,
                                                ggml_prec    requested_source1 = GGML_PREC_UNDEFINED) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(32 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor *     cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, input_size, output_size);
    ggml_tensor *     cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, output_size);
    ggml_tensor *     hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     cpu_norm_w = normalize_input ? ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, input_size) : nullptr;
    ggml_tensor *     hrx_norm_w = normalize_input ? ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, input_size) : nullptr;
    ggml_tensor *     cpu_rhs    = normalize_input ? build_rmsnorm_mul_graph(cpu_ctx, cpu_input, cpu_norm_w) : cpu_input;
    ggml_tensor *     hrx_rhs    = normalize_input ? build_rmsnorm_mul_graph(hrx_ctx, hrx_input, hrx_norm_w) : hrx_input;
    ggml_tensor *     cpu_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_rhs);
    ggml_tensor *     hrx_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_rhs);
    if (requested_accumulation != GGML_PREC_UNDEFINED) {
        REQUIRE(ggml_prec_set_acc(cpu_output, requested_accumulation));
        REQUIRE(ggml_prec_set_acc(hrx_output, requested_accumulation));
    }
    if (requested_source1 != GGML_PREC_UNDEFINED) {
        REQUIRE(ggml_prec_set_src(cpu_output, requested_source1, 1));
        REQUIRE(ggml_prec_set_src(hrx_output, requested_source1, 1));
    }
    if (square_output) {
        cpu_output = ggml_sqr(cpu_ctx, cpu_output);
        hrx_output = ggml_sqr(hrx_ctx, hrx_output);
    }
    ggml_tensor * cpu_indices = nullptr;
    ggml_tensor * hrx_indices = nullptr;
    constexpr int64_t cache_row = 7;
    ggml_tensor * cpu_cache = nullptr;
    ggml_tensor * hrx_cache = nullptr;
    if (cache_type != GGML_TYPE_COUNT) {
        REQUIRE(token_count == 1);
        cpu_indices = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, token_count);
        hrx_indices = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, token_count);
        cpu_cache = ggml_new_tensor_2d(cpu_ctx, cache_type, output_size, 17);
        hrx_cache = ggml_new_tensor_2d(hrx_ctx, cache_type, output_size, 17);
        cpu_output = ggml_set_rows(cpu_ctx, cpu_cache, cpu_output, cpu_indices);
        hrx_output = ggml_set_rows(hrx_ctx, hrx_cache, hrx_output, hrx_indices);
    }
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    std::vector<uint8_t> weight = make_matmul_weight_bytes(weight_type, input_size, output_size, 6);
    auto hrx_weight_buffer = weight_source == TestWeightSource::Imported ?
                                 import_test_weight(hrx_backend, hrx_weight, weight) :
                                 allocate_test_weight(hrx_backend, hrx_weight);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    const auto sequence = scheduled_kernel_sequence(hrx_graph);
    require_kernel_subsequence(sequence, { expected_kernel });
    const bool packed_q4_input = weight_type == GGML_TYPE_Q4_K;
    const bool iq4_xs_weight = weight_type == GGML_TYPE_IQ4_XS;
    const bool q8_0_prefill_input = weight_type == GGML_TYPE_Q8_0 && token_count >= 256;
    const bool prefill_tokens = token_count >= 256;
    const bool packed_iq4_xs_input = iq4_xs_weight && prefill_tokens;
    const bool packed_input = packed_q4_input || packed_iq4_xs_input || square_output;
    const bool normalized_packed_input = normalize_input && packed_input;
    if (normalized_packed_input) {
        require_kernel_subsequence(sequence, { "loom_libs:ggml_rmsnorm_binary_q8_1_x4_publish", expected_kernel });
        REQUIRE(std::find(sequence.begin(), sequence.end(), "qwen3_moe:ggml_quantize_q8_1_x4_f32") == sequence.end());
    } else if (normalize_input) {
        REQUIRE(std::find(sequence.begin(), sequence.end(), "loom_libs:ggml_rmsnorm_binary_q8_1_x4_publish") == sequence.end());
    }
    const bool q8_0_precision_supported = requested_accumulation == GGML_PREC_UNDEFINED &&
                                           (requested_source1 == GGML_PREC_UNDEFINED ||
                                            requested_source1 == GGML_PREC_Q8 ||
                                            requested_source1 == GGML_PREC_Q4);
    if (q8_0_prefill_input && q8_0_precision_supported) {
        require_kernel_subsequence(sequence, { "qwen3_moe:ggml_quantize_q8_1_x4_f32", expected_kernel });
    }
    if (q8_0_prefill_input && !q8_0_precision_supported) {
        REQUIRE(std::find(sequence.begin(), sequence.end(),
                          "loom_libs:ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256") == sequence.end());
        REQUIRE(std::find(sequence.begin(), sequence.end(), "qwen3_moe:ggml_quantize_q8_1_x4_f32") == sequence.end());
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    if (verify_uploaded_native) {
        require_native_weight_bindings(hrx_graph, { hrx_weight });
    }

    const bool                 weight_is_f16  = weight_type == GGML_TYPE_F16;
    const bool                 weight_is_bf16 = weight_type == GGML_TYPE_BF16;
    const bool                 weight_is_f32  = weight_type == GGML_TYPE_F32;
    const bool                 weight_is_dense_float = weight_is_f16 || weight_is_bf16 || weight_is_f32;
    std::vector<float>         input                 = weight_is_dense_float ?
                                                           std::vector<float>(static_cast<size_t>(input_size * token_count), 0.00390625f) :
                                  make_pattern_f32(input_size * token_count, 7, 0.01f);
    if (cache_type != GGML_TYPE_COUNT) {
        for (size_t i = 0; i < input.size(); ++i) {
            const int value = i % 32 == 0 ? 127 : static_cast<int>((i * 29) % 255) - 127;
            input[i] = static_cast<float>(value) * 0.0078125f;
        }
    }
    if (verify_uploaded_native) {
        ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
        std::vector<uint8_t> upload_staging = weight;
        ggml_backend_tensor_set(hrx_weight, upload_staging.data(), 0, upload_staging.size());
        std::fill(upload_staging.begin(), upload_staging.end(), 0);
        upload_staging.clear();
        upload_staging.shrink_to_fit();
        std::vector<uint8_t> readback(weight.size());
        ggml_backend_tensor_get(hrx_weight, readback.data(), 0, readback.size());
        REQUIRE(readback == weight);
    } else {
        ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
        if (weight_source == TestWeightSource::Uploaded) {
            ggml_backend_tensor_set(hrx_weight, weight.data(), 0, weight.size());
        }
    }
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    if (normalize_input) {
        const std::vector<float> norm_w = make_weight(input_size);
        set_tensor_pair_bytes(cpu_backend, cpu_norm_w, hrx_backend, hrx_norm_w, norm_w.data(),
                              norm_w.size() * sizeof(float));
    }
    if (cache_type != GGML_TYPE_COUNT) {
        set_tensor_pair_bytes(cpu_backend, cpu_indices, hrx_backend, hrx_indices, &cache_row, sizeof(cache_row));
        const std::vector<uint8_t> cache(ggml_nbytes(cpu_cache), 0);
        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(), cache.size());
    }

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    const float abs_tolerance = cache_type != GGML_TYPE_COUNT ? 2.0e-3f : 1.0f;
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), abs_tolerance,
                  cache_type != GGML_TYPE_COUNT ? 1.0e-4f : 3.0e-2f);
    if (verify_uploaded_native) {
        std::vector<uint8_t> readback(weight.size());
        ggml_backend_tensor_get(hrx_weight, readback.data(), 0, readback.size());
        REQUIRE(readback == weight);
    }

    if (weight_type == GGML_TYPE_IQ3_XXS) {
        // CPU matmul quantizes activations; scalar dequantization isolates the GPU error.
        const auto scalar_reference = f32_matmul_reference(weight_type, weight, input, input_size, output_size, token_count);
        auto actual = get_f32_tensor(hrx_backend, hrx_output);
        if (cache_type != GGML_TYPE_COUNT) {
            const auto row = actual.begin() + cache_row * output_size;
            actual = std::vector<float>(row, row + output_size);
        }
        require_reference_close(actual, scalar_reference, 0.0f);
        if (token_count >= 2 && token_count <= 5) {
            require_close(actual, scalar_reference, 2.0e-5f, 2.0e-5f);
        }
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_prefill_value_cache_repeated_indices_case() {
    static constexpr const char * disable_env = "GGML_HRX_DISABLE_PREFILL_V_CACHE_FUSION";
    const char *                  old_env     = std::getenv(disable_env);
    const bool                    had_env     = old_env != nullptr;
    const std::string             old_value   = had_env ? old_env : "";
    REQUIRE(unsetenv(disable_env) == 0);

    constexpr int64_t input_size       = 1536;
    constexpr int64_t output_size      = 256;
    constexpr int64_t token_count      = 64;
    constexpr int64_t vocabulary_count = 128;
    constexpr int64_t cache_row_count  = 512;

    ggml_backend_t fused_backend = ggml_backend_hrx_init(0);
    ggml_backend_t split_backend = ggml_backend_hrx_init(0);
    REQUIRE(fused_backend != nullptr);
    REQUIRE(split_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(32 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * fused_ctx = ggml_init(params);
    ggml_context * split_ctx = ggml_init(params);
    REQUIRE(fused_ctx != nullptr);
    REQUIRE(split_ctx != nullptr);

    auto build_graph = [](ggml_context * ctx) {
        ggml_tensor * embedding = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, input_size, vocabulary_count);
        ggml_tensor * tokens    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * norm      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, input_size);
        ggml_tensor * weight    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, input_size, output_size);
        ggml_tensor * indices   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * cache     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, output_size, cache_row_count);
        ggml_tensor * rows      = ggml_get_rows(ctx, embedding, tokens);
        ggml_tensor * input     = build_rmsnorm_mul_graph(ctx, rows, norm);
        ggml_tensor * projected = ggml_mul_mat(ctx, weight, input);
        ggml_tensor * output    = ggml_set_rows(ctx, cache, projected, indices);
        return std::array<ggml_tensor *, 7>{ embedding, tokens, norm, weight, indices, cache, output };
    };

    const auto fused = build_graph(fused_ctx);
    const auto split = build_graph(split_ctx);
    auto       fused_embedding_buffer  = allocate_test_weight(fused_backend, fused[0]);
    auto       fused_projection_buffer = allocate_test_weight(fused_backend, fused[3]);
    auto       split_embedding_buffer  = allocate_test_weight(split_backend, split[0]);
    auto       split_projection_buffer = allocate_test_weight(split_backend, split[3]);

    ggml_cgraph * fused_graph = ggml_new_graph(fused_ctx);
    ggml_cgraph * split_graph = ggml_new_graph(split_ctx);
    REQUIRE(fused_graph != nullptr);
    REQUIRE(split_graph != nullptr);
    ggml_build_forward_expand(fused_graph, fused[6]);
    ggml_build_forward_expand(split_graph, split[6]);
    require_kernel_subsequence(scheduled_kernel_sequence(fused_graph),
        { "loom_libs:ggml_get_rows_rmsnorm_binary_q8_1_x4_f16",
          "loom_libs:llm_attention_v_matmul_set_rows_tiled_f32_f32" });
    REQUIRE(setenv(disable_env, "1", 1) == 0);
    require_kernel_subsequence(scheduled_kernel_sequence(split_graph),
                               { "loom_libs:ggml_get_rows_rmsnorm_binary_q8_1_x4_f16",
                                 "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32_aligned",
                                 "loom_libs:ggml_set_rows" });

    ggml_backend_buffer_t fused_buffer = ggml_backend_alloc_ctx_tensors(fused_ctx, fused_backend);
    ggml_backend_buffer_t split_buffer = ggml_backend_alloc_ctx_tensors(split_ctx, split_backend);
    REQUIRE(fused_buffer != nullptr);
    REQUIRE(split_buffer != nullptr);

    const std::vector<uint8_t> embedding = make_matmul_weight_bytes(GGML_TYPE_Q4_K, input_size, vocabulary_count, 5);
    const std::vector<uint8_t> projection = make_matmul_weight_bytes(GGML_TYPE_Q6_K, input_size, output_size, 11);
    const std::vector<float>   norm       = make_weight(input_size);
    const std::vector<int32_t> tokens(static_cast<size_t>(token_count), 3);
    std::vector<int64_t>       indices(static_cast<size_t>(token_count));
    for (int64_t token = 0; token < token_count; ++token) {
        indices[static_cast<size_t>(token)] = (token * 37 + 11) % 31;
    }
    const std::vector<ggml_fp16_t> cache(static_cast<size_t>(output_size * cache_row_count), ggml_fp32_to_fp16(-2.5f));

    set_tensor_pair_bytes(fused_backend, fused[0], split_backend, split[0], embedding.data(), embedding.size());
    set_tensor_pair_bytes(fused_backend, fused[1], split_backend, split[1], tokens.data(),
                          tokens.size() * sizeof(int32_t));
    set_tensor_pair_bytes(fused_backend, fused[2], split_backend, split[2], norm.data(), norm.size() * sizeof(float));
    set_tensor_pair_bytes(fused_backend, fused[3], split_backend, split[3], projection.data(), projection.size());
    set_tensor_pair_bytes(fused_backend, fused[4], split_backend, split[4], indices.data(),
                          indices.size() * sizeof(int64_t));
    set_tensor_pair_bytes(fused_backend, fused[5], split_backend, split[5], cache.data(),
                          cache.size() * sizeof(ggml_fp16_t));

    REQUIRE(unsetenv(disable_env) == 0);
    REQUIRE(ggml_backend_graph_compute(fused_backend, fused_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(fused_backend);
    REQUIRE(setenv(disable_env, "1", 1) == 0);
    REQUIRE(ggml_backend_graph_compute(split_backend, split_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(split_backend);
    require_close(get_f32_tensor(fused_backend, fused[6]), get_f32_tensor(split_backend, split[6]), 0.0f);

    ggml_backend_buffer_free(fused_buffer);
    ggml_backend_buffer_free(split_buffer);
    ggml_free(fused_ctx);
    ggml_free(split_ctx);
    ggml_backend_free(fused_backend);
    ggml_backend_free(split_backend);
    restore_environment_value(disable_env, had_env, old_value);
}

static void run_dense_matmul_unary_cpu_reference_case(ggml_type    weight_type,
                                                      const char * expected_kernel,
                                                      int64_t      token_count,
                                                      int64_t      output_size,
                                                      int64_t      input_size = kQwenHiddenSize) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(32 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor *     cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, input_size, output_size);
    ggml_tensor *     cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     cpu_matmul = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_input);
    ggml_tensor *     cpu_output = ggml_sqr(cpu_ctx, cpu_matmul);
    ggml_tensor *     hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, output_size);
    ggml_tensor *     hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     hrx_matmul = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_tensor *     hrx_output = ggml_sqr(hrx_ctx, hrx_matmul);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { expected_kernel });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<uint8_t> weight = weight_type == GGML_TYPE_IQ3_XXS ?
        make_matmul_weight_bytes(weight_type, input_size, output_size, 6) :
        std::vector<uint8_t>(ggml_nbytes(cpu_weight), 0);
    const std::vector<float>   input = make_pattern_f32(input_size * token_count, 7, 0.01f);
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(), weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0e-1f, 3.0e-2f);
    if (weight_type == GGML_TYPE_IQ3_XXS) {
        auto reference = f32_matmul_reference(weight_type, weight, input, input_size, output_size, token_count);
        for (float & value : reference) {
            value *= value;
        }
        const auto actual = get_f32_tensor(hrx_backend, hrx_output);
        require_reference_close(actual, reference, 0.0f);
        require_close(actual, reference, 2.0e-5f, 2.0e-5f);
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

// Dequantize original GGUF weight rows independently of the GPU's weight layout.
// Scalar dot products avoid the CPU backend's activation quantization.
static std::vector<float> f32_matmul_reference(ggml_type type, const std::vector<uint8_t> & bytes,
                                               const std::vector<float> & input,
                                               int64_t inputs, int64_t outputs, int64_t tokens) {
    const auto * traits = ggml_get_type_traits(type);
    REQUIRE(traits != nullptr && traits->to_float != nullptr);
    const size_t row_bytes = ggml_row_size(type, inputs);
    std::vector<float> row(static_cast<size_t>(inputs));
    std::vector<float> result(static_cast<size_t>(outputs * tokens));
    for (int64_t output = 0; output < outputs; ++output) {
        traits->to_float(bytes.data() + output * row_bytes, row.data(), inputs);
        for (int64_t token = 0; token < tokens; ++token) {
            double sum = 0.0;
            for (int64_t k = 0; k < inputs; ++k) {
                sum += static_cast<double>(row[k]) * input[token * inputs + k];
            }
            result[token * outputs + output] = static_cast<float>(sum);
        }
    }
    return result;
}

static void require_reference_close(const std::vector<float> & actual, const std::vector<float> & expected,
                                    float absolute_tolerance = 0.0f) {
    // Cancellation fixtures use an absolute bound because their expected outputs are near zero.
    if (absolute_tolerance > 0.0f) {
        require_close(actual, expected, absolute_tolerance);
        return;
    }
    double error = 0.0;
    double magnitude = 0.0;
    float maximum_error = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double delta = static_cast<double>(actual[i]) - expected[i];
        error += delta * delta;
        magnitude += static_cast<double>(expected[i]) * expected[i];
        maximum_error = std::max(maximum_error, static_cast<float>(std::fabs(delta)));
    }
    REQUIRE(magnitude > 0.0);
    const double relative_l2 = std::sqrt(error / magnitude);
    std::fprintf(stderr, "scalar reference: relative_l2=%g max_abs=%g elements=%zu\n",
                 relative_l2, maximum_error, actual.size());
    REQUIRE(relative_l2 <= 0.01);
    require_close(actual, expected, 0.02f, 0.02f);
}

static void run_dense_matmul_swiglu_cpu_reference_case(ggml_type    gate_weight_type,
                                                       ggml_type    up_weight_type,
                                                       const char * expected_kernel,
                                                       int64_t      token_count,
                                                       int64_t      output_size,
                                                       ggml_glu_op  glu_op     = GGML_GLU_OP_SWIGLU,
                                                       int64_t      input_size = kQwenHiddenSize,
                                                       bool         verify_uploaded_native = false,
                                                       bool         import_weights = false,
                                                       bool         row64_weight_policy = false,
                                                       bool         varying_input = false,
                                                       float        reference_absolute_tolerance = 1.0e-4f,
                                                       bool         repeat_execution = false) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);
    set_test_row64_policy(hrx_backend, row64_weight_policy);
    const auto target = test_dispatch_target(hrx_backend);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(48 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_gate        = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, output_size, token_count);
    ggml_tensor * cpu_up          = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, output_size, token_count);
    ggml_tensor * cpu_output      = ggml_glu_split(cpu_ctx, cpu_gate, cpu_up, glu_op);
    ggml_tensor * hrx_gate_weight = ggml_new_tensor_2d(hrx_ctx, gate_weight_type, input_size, output_size);
    ggml_tensor * hrx_up_weight   = ggml_new_tensor_2d(hrx_ctx, up_weight_type, input_size, output_size);
    ggml_tensor * hrx_input       = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * hrx_gate        = ggml_mul_mat(hrx_ctx, hrx_gate_weight, hrx_input);
    ggml_tensor * hrx_up          = ggml_mul_mat(hrx_ctx, hrx_up_weight, hrx_input);
    ggml_tensor * hrx_output      = ggml_glu_split(hrx_ctx, hrx_gate, hrx_up, glu_op);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    std::vector<uint8_t> gate_weight = make_matmul_weight_bytes(gate_weight_type, input_size, output_size, 6);
    std::vector<uint8_t> up_weight   = make_matmul_weight_bytes(up_weight_type, input_size, output_size, 11);
    auto hrx_gate_buffer = import_weights ? import_test_weight(hrx_backend, hrx_gate_weight, gate_weight) :
                                            allocate_test_weight(hrx_backend, hrx_gate_weight);
    auto hrx_up_buffer = import_weights ? import_test_weight(hrx_backend, hrx_up_weight, up_weight) :
                                        allocate_test_weight(hrx_backend, hrx_up_weight);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    if (row64_weight_policy) {
        for (ggml_tensor * weight : { hrx_gate_weight, hrx_up_weight }) {
            const char * layout = weight->type == GGML_TYPE_Q4_K ? ggml::hrx::kQ4KPackedK256Row64Layout :
                                                                 ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout;
            require_weight_layout(hrx_graph, { weight }, layout, target, expected_kernel, 1);
        }
    } else {
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph, target), { expected_kernel });
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    if (verify_uploaded_native) {
        require_native_weight_bindings(hrx_graph, { hrx_gate_weight, hrx_up_weight });
    }
    const bool validate_default_import = import_weights && !row64_weight_policy;
    if (validate_default_import) {
        if (gate_weight_type == GGML_TYPE_Q2_K && up_weight_type == GGML_TYPE_Q2_K) {
            require_weight_layout(hrx_graph, { hrx_gate_weight, hrx_up_weight },
                                  ggml::hrx::kNativeWeightLayout, target, expected_kernel, 1);
        } else {
            require_packed_weight_bindings(hrx_graph, { hrx_gate_weight, hrx_up_weight });
        }
    }

    const std::vector<float> input = varying_input ? make_pattern_f32(input_size * token_count, 7, 0.01f) :
        std::vector<float>(static_cast<size_t>(input_size * token_count), 0.00390625f);
    if (verify_uploaded_native) {
        std::vector<uint8_t> gate_staging = gate_weight;
        std::vector<uint8_t> up_staging = up_weight;
        ggml_backend_tensor_set(hrx_gate_weight, gate_staging.data(), 0, gate_staging.size());
        ggml_backend_tensor_set(hrx_up_weight, up_staging.data(), 0, up_staging.size());
        std::fill(gate_staging.begin(), gate_staging.end(), 0);
        std::fill(up_staging.begin(), up_staging.end(), 0);
    } else if (!import_weights) {
        ggml_backend_tensor_set(hrx_gate_weight, gate_weight.data(), 0, gate_weight.size());
        ggml_backend_tensor_set(hrx_up_weight, up_weight.data(), 0, up_weight.size());
    }
    ggml_backend_tensor_set(hrx_input, input.data(), 0, input.size() * sizeof(float));

    // Use the same scalar projections for every weight layout. The CPU graph applies
    // only the selected GLU operation, avoiding CPU matmul activation quantization.
    const auto gate_reference = f32_matmul_reference(gate_weight_type, gate_weight, input,
                                                     input_size, output_size, token_count);
    const auto up_reference = f32_matmul_reference(up_weight_type, up_weight, input,
                                                   input_size, output_size, token_count);
    ggml_backend_tensor_set(cpu_gate, gate_reference.data(), 0, gate_reference.size() * sizeof(float));
    ggml_backend_tensor_set(cpu_up, up_reference.data(), 0, up_reference.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    auto * backend_state = static_cast<ggml_backend_hrx_context *>(hrx_backend->context);
    const auto before = backend_state->host_weights.stats();
    ggml_backend_synchronize(cpu_backend);
    for (int execution = 0; execution < (repeat_execution ? 2 : 1); ++execution) {
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(hrx_backend);
        // Keep the legacy absolute bound for constant-input fixtures; varied fixtures select
        // relative checking explicitly so their accuracy does not depend on weight layout.
        require_reference_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output),
                                reference_absolute_tolerance);
    }
    require_weight_cache_stats(hrx_backend,
                               import_weights ? TestWeightSource::Imported : TestWeightSource::Uploaded, 2);
    if (verify_uploaded_native) {
        const auto after = backend_state->host_weights.stats();
        REQUIRE(after.misses == before.misses);
        REQUIRE(after.allocation_count == before.allocation_count);
        std::vector<uint8_t> gate_readback(gate_weight.size());
        std::vector<uint8_t> up_readback(up_weight.size());
        ggml_backend_tensor_get(hrx_gate_weight, gate_readback.data(), 0, gate_readback.size());
        ggml_backend_tensor_get(hrx_up_weight, up_readback.data(), 0, up_readback.size());
        REQUIRE(gate_readback == gate_weight);
        REQUIRE(up_readback == up_weight);
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_qwen_output_row64_reference_case(bool prefer_row64, bool generic_projection = false) {
    constexpr int64_t k = 4096;
    constexpr int64_t n = 2048;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    set_test_row64_policy(backend, prefer_row64);
    ggml_init_params params = {};
    params.mem_size = 32 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * input_norm_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    ggml_tensor * prepared = ggml_mul(ctx, ggml_rms_norm(ctx, input, kQwenRmsNormEps), input_norm_weight);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n);
    ggml_tensor * residual_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
    ggml_tensor * projection = ggml_mul_mat(ctx, weight, prepared);
    ggml_tensor * residual = ggml_add(ctx, projection, residual_input);
    ggml_tensor * norm_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * normalized = ggml_mul(ctx, ggml_rms_norm(ctx, residual, kQwenRmsNormEps), norm_weight);
    ggml_tensor * next_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, n, n);
    ggml_tensor * output = ggml_mul_mat(ctx, next_weight, normalized);
    ggml_set_output(normalized);
    auto weights = make_matmul_weight_bytes(GGML_TYPE_Q4_K, k, n, 6);
    auto next_weights = make_matmul_weight_bytes(GGML_TYPE_Q4_K, n, n, 11);
    auto weight_buffer = import_test_weight(backend, weight, weights);
    auto next_weight_buffer = import_test_weight(backend, next_weight, next_weights);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, generic_projection ? projection : output);
    const auto target = test_dispatch_target(backend);
    require_weight_layout(graph, { weight }, prefer_row64 ? ggml::hrx::kQ4KPackedK256Row64Layout :
                                                           ggml::hrx::kNativeWeightLayout,
                          target, generic_projection ? "loom_libs:ggml_mul_mat_vector_f32_f32" :
                                                       "qwen3_moe:qwen3_moe_dense_linear_q4k_q8_1_x4_next_q8", 1);
    if (generic_projection) {
        auto imported = ggml::hrx::import_ggml_graph(*graph);
        ggml::hrx::DispatchScheduler scheduler;
        REQUIRE(scheduler.schedule_graph(imported.graph, target));
        const auto & dispatch = scheduler.plan().dispatches.back();
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.matmul.vector.activation_format") == "9");
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.matmul.vector.weight_format") == "44");
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    const auto input_values = make_pattern_f32(k, 7, 0.01f);
    const auto residual_values = make_pattern_f32(n, 3, 0.01f);
    const std::vector<float> input_norm(k, 1.0f);
    const std::vector<float> norm(n, 0.75f);
    ggml_backend_tensor_set(input, input_values.data(), 0, k * sizeof(float));
    ggml_backend_tensor_set(input_norm_weight, input_norm.data(), 0, k * sizeof(float));
    if (!generic_projection) {
        ggml_backend_tensor_set(norm_weight, norm.data(), 0, n * sizeof(float));
    }
    auto rms_reference = [](std::vector<float> values, float scale) {
        double squares = 0.0;
        for (float value : values) {
            squares += double(value) * value;
        }
        const float multiplier = scale / std::sqrt(squares / values.size() + kQwenRmsNormEps);
        for (float & value : values) {
            value *= multiplier;
        }
        return values;
    };
    // Include the two Q8 publication boundaries in the independent F32 dot reference.
    auto q8_reference = [](const std::vector<float> & values) {
        std::vector<block_q8_1> blocks(values.size() / QK8_1);
        quantize_row_q8_1_ref(values.data(), blocks.data(), values.size());
        std::vector<float> result(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            result[i] = GGML_FP16_TO_FP32(blocks[i / QK8_1].d) * blocks[i / QK8_1].qs[i % QK8_1];
        }
        return result;
    };
    const auto prepared_reference = q8_reference(rms_reference(input_values, 1.0f));
    const auto projection_reference = f32_matmul_reference(GGML_TYPE_Q4_K, weights, prepared_reference, k, n, 1);
    auto residual_reference = projection_reference;
    for (size_t i = 0; i < residual_reference.size(); ++i) {
        residual_reference[i] += residual_values[i];
    }
    const auto normalized_reference = rms_reference(residual_reference, 0.75f);
    const auto output_reference = f32_matmul_reference(GGML_TYPE_Q4_K, next_weights, q8_reference(normalized_reference), n, n, 1);
    for (int execution = 0; execution < 3; ++execution) {
        if (!generic_projection) {
            ggml_backend_tensor_set(residual_input, residual_values.data(), 0, n * sizeof(float));
        }
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        if (generic_projection) {
            require_reference_close(get_f32_tensor(backend, projection), projection_reference);
        } else {
            require_reference_close(get_f32_tensor(backend, normalized), normalized_reference);
            require_reference_close(get_f32_tensor(backend, output), output_reference);
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_mixed_symmetric_source_eligibility_case() {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 64;
    constexpr int64_t token_count = 2;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    ggml_tensor * gate_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, input_size, output_size);
    ggml_tensor * up_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_XS, input_size, output_size);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * gate = ggml_mul_mat(ctx, gate_weight, input);
    ggml_tensor * up = ggml_mul_mat(ctx, up_weight, input);
    ggml_tensor * output = ggml_glu_split(ctx, gate, up, GGML_GLU_OP_SWIGLU);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    std::vector<uint8_t> gate_bytes = make_matmul_weight_bytes(GGML_TYPE_Q5_K, input_size, output_size, 6);
    std::vector<uint8_t> up_bytes = make_matmul_weight_bytes(GGML_TYPE_IQ4_XS, input_size, output_size, 11);
    ggml_backend_buffer_t gate_buffer = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), gate_bytes.data(), gate_bytes.size(), gate_bytes.size());
    ggml_backend_buffer_t up_buffer = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), up_bytes.data(), up_bytes.size(), up_bytes.size());
    REQUIRE(gate_buffer != nullptr);
    REQUIRE(up_buffer != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(gate_buffer, gate_weight, gate_bytes.data()) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_tensor_alloc(up_buffer, up_weight, up_bytes.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(gate_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(up_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t other_buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(other_buffer != nullptr);
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
    const ggml::hrx::Value * gate_value = imported.graph.values().find_tensor(gate_weight);
    const ggml::hrx::Value * up_value = imported.graph.values().find_tensor(up_weight);
    REQUIRE(gate_value != nullptr);
    REQUIRE(up_value != nullptr);
    bool found_kernel = false;
    size_t converted_bindings = 0;
    for (const auto & dispatch : scheduler.plan().dispatches) {
        found_kernel |= kernel_name_for_id(dispatch.kernel.kernel_id) ==
                        "loom_libs:ggml_mul_mat_symmetric_i4_lowrow_adjacent_dual_wmma";
        for (const auto & binding : dispatch.bindings) {
            const bool is_weight = binding.value == gate_value->id || binding.value == up_value->id;
            if (is_weight) {
                REQUIRE(binding.layout == ggml::hrx::kSymmetricI4K32EightGroupsShared4Layout);
                ++converted_bindings;
            }
        }
    }
    REQUIRE(found_kernel);
    REQUIRE(converted_bindings == 2);
    ggml_backend_buffer_free(other_buffer);
    ggml_backend_buffer_free(up_buffer);
    ggml_backend_buffer_free(gate_buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);

    run_dense_matmul_swiglu_cpu_reference_case(
        GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot",
        token_count, output_size, GGML_GLU_OP_SWIGLU, input_size, true);
}

static void run_dense_matmul_packed_glu_cpu_reference_case(ggml_type    weight_type,
                                                           const char * expected_kernel,
                                                           int64_t      token_count,
                                                           int64_t      output_size,
                                                           ggml_glu_op  glu_op     = GGML_GLU_OP_SWIGLU,
                                                           bool         swapped    = false,
                                                           int64_t      input_size = 256,
                                                           TestWeightSource weight_source = TestWeightSource::Uploaded,
                                                           std::optional<bool> prefer_row64 = false,
                                                           ggml_backend_buffer_usage weight_usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);
    if (prefer_row64.has_value()) {
        set_test_row64_policy(hrx_backend, *prefer_row64);
    }
    const auto target = test_dispatch_target(hrx_backend);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(64 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, input_size, 2 * output_size);
    ggml_tensor * cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * cpu_packed = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_input);
    ggml_tensor * cpu_output = ggml_glu(cpu_ctx, cpu_packed, glu_op, swapped);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, 2 * output_size);
    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * hrx_packed = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_tensor * hrx_output = ggml_glu(hrx_ctx, hrx_packed, glu_op, swapped);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    std::vector<uint8_t> weight = make_matmul_weight_bytes(weight_type, input_size, 2 * output_size, 15);
    auto weight_buffer = prepare_test_weight(hrx_backend, hrx_weight, weight, weight_source);
    ggml_backend_buffer_set_usage(weight_buffer.get(), weight_usage);
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph, target), { expected_kernel });
    REQUIRE(ggml_backend_hrx_weight_has_repackable_source(hrx_weight) ==
            (weight_source == TestWeightSource::Imported));
    const bool immutable_weight = weight_usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    const bool row64 = target.row64_weight_policy && immutable_weight && weight_source == TestWeightSource::Imported && input_size % 256 == 0 &&
                       (2 * output_size) % 64 == 0 && (weight_type == GGML_TYPE_Q4_K || weight_type == GGML_TYPE_Q6_K);
    const char * layout = row64 ? (weight_type == GGML_TYPE_Q4_K ? ggml::hrx::kQ4KPackedK256Row64Layout :
                                                                   ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout) :
                                  ggml::hrx::kNativeWeightLayout;
    require_weight_layout(hrx_graph, { hrx_weight }, layout, target, expected_kernel, row64 ? 1 : 2);

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float>   input(static_cast<size_t>(input_size * token_count), 0.00390625f);
    ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    const std::vector<float> actual = get_f32_tensor(hrx_backend, hrx_output);
    const std::vector<float> expected = get_f32_tensor(cpu_backend, cpu_output);
    require_close(actual, expected, 0.02f, 0.02f);

    double squared_error = 0.0;
    double squared_reference = 0.0;
    for (size_t index = 0; index < actual.size(); ++index) {
        const double error = static_cast<double>(actual[index]) - expected[index];
        squared_error += error * error;
        squared_reference += static_cast<double>(expected[index]) * expected[index];
    }
    REQUIRE(squared_reference > 0.0);
    REQUIRE(std::sqrt(squared_error / squared_reference) <= 0.03);
    require_weight_cache_stats(hrx_backend, weight_source, immutable_weight ? 1 : 0);

    if (row64) {
        const size_t half_bytes = weight.size() / 2;
        REQUIRE(!std::equal(weight.begin(), weight.begin() + half_bytes, weight.begin() + half_bytes));
        auto * state = static_cast<ggml_backend_hrx_context *>(hrx_backend->context);
        const auto & corpus = ggml::hrx::get_qwen_kernel_corpus();
        const ggml::hrx::CommandProgramExecutionContext execution_context = {
            state->device->device, state->stream, state->device->architecture.c_str(), &corpus,
            &state->kernel_executables, &state->transient_arena, &state->host_transfers,
            &state->host_weights, &state->device->host_buffers, &state->graph_replay_state,
        };
        auto prepare = [&](ggml_cgraph * graph) {
            auto lookup = state->graph_programs.get_or_build(*graph, corpus, state->device->architecture);
            REQUIRE(lookup.valid());
            const auto match = lookup.program->match_trusted_graph(*graph, true);
            REQUIRE(match.valid());
            std::vector<ggml::hrx::CommandProgramBinding> external_bindings;
            for (const auto & external : match.external_bindings) {
                ggml::hrx::ValueBufferBinding buffer;
                REQUIRE(ggml_backend_hrx_resolve_value_buffer(external.tensor, buffer));
                external_bindings.push_back(ggml::hrx::make_command_program_binding(
                    external.value, buffer, ggml_nbytes(external.tensor) == 0));
            }
            const auto bindings = ggml::hrx::CommandProgramBindings::from_bindings(std::move(external_bindings));
            REQUIRE(bindings.valid());
            const auto demands = ggml::hrx::collect_command_program_weight_demands(lookup.program->commands(), bindings);
            REQUIRE(demands.valid());
            REQUIRE(demands.weights.size() == 1);
            const auto & source = demands.weights.front().source;
            REQUIRE(source.layout == layout);
            REQUIRE(source.length == weight.size());
            REQUIRE(source.materialized_length == weight.size());
            REQUIRE(source.input_size == input_size);
            REQUIRE(source.output_size == 2 * output_size);
            auto prepared = ggml::hrx::prepare_command_program(execution_context, lookup.program->commands(), bindings);
            REQUIRE(prepared.valid());
            REQUIRE(prepared.resident_host_weights.size() == 1);
            return prepared;
        };
        auto prefill = prepare(hrx_graph);
        size_t whole_bindings = 0;
        for (const auto & command : prefill.commands) {
            for (const auto & binding : command.kernel.bindings) {
                if (binding.ref.buffer == prefill.resident_host_weights.front().buffer()) {
                    REQUIRE(binding.ref.offset == 0);
                    REQUIRE(binding.ref.length == weight.size());
                    ++whole_bindings;
                }
            }
        }
        REQUIRE(whole_bindings == 1);

        ggml_tensor * cpu_decode_input = ggml_view_1d(cpu_ctx, cpu_input, input_size, 0);
        ggml_tensor * hrx_decode_input = ggml_view_1d(hrx_ctx, hrx_input, input_size, 0);
        ggml_tensor * cpu_decode = ggml_glu(cpu_ctx, ggml_mul_mat(cpu_ctx, cpu_weight, cpu_decode_input), glu_op, swapped);
        ggml_tensor * hrx_decode = ggml_glu(hrx_ctx, ggml_mul_mat(hrx_ctx, hrx_weight, hrx_decode_input), glu_op, swapped);
        ggml_cgraph * cpu_decode_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_decode_graph = ggml_new_graph(hrx_ctx);
        ggml_build_forward_expand(cpu_decode_graph, cpu_decode);
        ggml_build_forward_expand(hrx_decode_graph, hrx_decode);
        ggml_backend_buffer_t cpu_decode_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_decode_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_decode_buffer != nullptr && hrx_decode_buffer != nullptr);
        auto decode = prepare(hrx_decode_graph);
        REQUIRE(decode.resident_host_weights.front().buffer() == prefill.resident_host_weights.front().buffer());
        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_decode_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_decode_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_decode), get_f32_tensor(cpu_backend, cpu_decode), 0.02f, 0.02f);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_output), expected, 0.02f, 0.02f);
        require_weight_cache_stats(hrx_backend, weight_source, 1);
        ggml_backend_buffer_free(cpu_decode_buffer);
        ggml_backend_buffer_free(hrx_decode_buffer);
    }

    if (weight_usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
        const auto changed_weight = make_matmul_weight_bytes(weight_type, input_size, 2 * output_size, 71);
        ggml_backend_tensor_set(cpu_weight, changed_weight.data(), 0, changed_weight.size());
        ggml_backend_tensor_set(hrx_weight, changed_weight.data(), 0, changed_weight.size());
        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        const auto changed_expected = get_f32_tensor(cpu_backend, cpu_output);
        REQUIRE(changed_expected != expected);
        require_close(get_f32_tensor(hrx_backend, hrx_output), changed_expected, 0.02f, 0.02f);

        auto * rebound_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, 2 * output_size);
        auto * rebound_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
        auto * rebound_output = ggml_glu(hrx_ctx, ggml_mul_mat(hrx_ctx, rebound_weight, rebound_input), glu_op, swapped);
        auto * rebound_graph = ggml_new_graph(hrx_ctx);
        ggml_build_forward_expand(rebound_graph, rebound_output);
        auto * rebound_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(rebound_buffer != nullptr);
        REQUIRE(ggml_backend_buffer_get_usage(rebound_buffer) == GGML_BACKEND_BUFFER_USAGE_ANY);
        const auto rebound_bytes = make_matmul_weight_bytes(weight_type, input_size, 2 * output_size, 97);
        ggml_backend_tensor_set(cpu_weight, rebound_bytes.data(), 0, rebound_bytes.size());
        ggml_backend_tensor_set(rebound_weight, rebound_bytes.data(), 0, rebound_bytes.size());
        ggml_backend_tensor_set(rebound_input, input.data(), 0, input.size() * sizeof(float));
        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, rebound_graph) == GGML_STATUS_SUCCESS);
        const auto rebound_expected = get_f32_tensor(cpu_backend, cpu_output);
        REQUIRE(rebound_expected != changed_expected);
        require_close(get_f32_tensor(hrx_backend, rebound_output), rebound_expected, 0.02f, 0.02f);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        require_close(get_f32_tensor(hrx_backend, hrx_output), changed_expected, 0.02f, 0.02f);
        require_weight_cache_stats(hrx_backend, weight_source, 0);
        ggml_backend_buffer_free(rebound_buffer);
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    weight_buffer.reset();
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_dense_matmul_binary_cpu_reference_case(ggml_type    lhs_weight_type,
                                                       ggml_type    rhs_weight_type,
                                                       const char * expected_kernel,
                                                       int64_t      token_count,
                                                       int64_t      output_size,
                                                       bool         import_weights = false) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(48 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t input_size     = kQwenHiddenSize;
    ggml_tensor *     cpu_lhs_weight = ggml_new_tensor_2d(cpu_ctx, lhs_weight_type, input_size, output_size);
    ggml_tensor *     cpu_rhs_weight = ggml_new_tensor_2d(cpu_ctx, rhs_weight_type, input_size, output_size);
    ggml_tensor *     cpu_input      = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     cpu_lhs        = ggml_mul_mat(cpu_ctx, cpu_lhs_weight, cpu_input);
    ggml_tensor *     cpu_rhs        = ggml_mul_mat(cpu_ctx, cpu_rhs_weight, cpu_input);
    ggml_tensor *     cpu_output     = ggml_sub(cpu_ctx, cpu_lhs, cpu_rhs);
    ggml_tensor *     hrx_lhs_weight = ggml_new_tensor_2d(hrx_ctx, lhs_weight_type, input_size, output_size);
    ggml_tensor *     hrx_rhs_weight = ggml_new_tensor_2d(hrx_ctx, rhs_weight_type, input_size, output_size);
    ggml_tensor *     hrx_input      = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     hrx_lhs        = ggml_mul_mat(hrx_ctx, hrx_lhs_weight, hrx_input);
    ggml_tensor *     hrx_rhs        = ggml_mul_mat(hrx_ctx, hrx_rhs_weight, hrx_input);
    ggml_tensor *     hrx_output     = ggml_sub(hrx_ctx, hrx_lhs, hrx_rhs);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    std::vector<uint8_t> lhs_weight = make_matmul_weight_bytes(lhs_weight_type, input_size, output_size, 6);
    std::vector<uint8_t> rhs_weight = make_matmul_weight_bytes(rhs_weight_type, input_size, output_size, 11);
    auto hrx_lhs_buffer = import_weights ? import_test_weight(hrx_backend, hrx_lhs_weight, lhs_weight) :
                                           allocate_test_weight(hrx_backend, hrx_lhs_weight);
    auto hrx_rhs_buffer = import_weights ? import_test_weight(hrx_backend, hrx_rhs_weight, rhs_weight) :
                                           allocate_test_weight(hrx_backend, hrx_rhs_weight);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { expected_kernel });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    if (import_weights) {
        require_packed_weight_bindings(hrx_graph, { hrx_lhs_weight, hrx_rhs_weight });
    }

    const std::vector<float>   input(static_cast<size_t>(input_size * token_count), 0.00390625f);
    if (import_weights) {
        ggml_backend_tensor_set(cpu_lhs_weight, lhs_weight.data(), 0, lhs_weight.size());
        ggml_backend_tensor_set(cpu_rhs_weight, rhs_weight.data(), 0, rhs_weight.size());
    } else {
        set_tensor_pair_bytes(cpu_backend, cpu_lhs_weight, hrx_backend, hrx_lhs_weight, lhs_weight.data(),
                              lhs_weight.size());
        set_tensor_pair_bytes(cpu_backend, cpu_rhs_weight, hrx_backend, hrx_rhs_weight, rhs_weight.data(),
                              rhs_weight.size());
    }
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0e-4f, 1.0e-3f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_vector_q8_publish_cpu_reference_case() {
    constexpr int64_t input_size        = 256;
    constexpr int64_t intermediate_size = 256;
    constexpr int64_t output_size       = 128;
    constexpr int64_t token_count       = 1;

    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(32 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_first_weight  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, intermediate_size);
    ggml_tensor * cpu_second_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q4_K, intermediate_size, output_size);
    ggml_tensor * cpu_input         = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * cpu_hidden        = ggml_mul_mat(cpu_ctx, cpu_first_weight, cpu_input);
    ggml_tensor * cpu_output        = ggml_mul_mat(cpu_ctx, cpu_second_weight, cpu_hidden);
    ggml_tensor * hrx_first_weight  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, intermediate_size);
    ggml_tensor * hrx_second_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q4_K, intermediate_size, output_size);
    ggml_tensor * hrx_input         = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * hrx_hidden        = ggml_mul_mat(hrx_ctx, hrx_first_weight, hrx_input);
    ggml_tensor * hrx_output        = ggml_mul_mat(hrx_ctx, hrx_second_weight, hrx_hidden);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    std::vector<uint8_t> second_weight =
        make_matmul_weight_bytes(GGML_TYPE_Q4_K, intermediate_size, output_size, 11);
    auto hrx_first_weight_buffer = allocate_test_weight(hrx_backend, hrx_first_weight);
    auto hrx_second_weight_buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(
        ggml_backend_dev_buffer_from_host_ptr(ggml_backend_get_device(hrx_backend),
                                              second_weight.data(), second_weight.size(),
                                              second_weight.size()), ggml_backend_buffer_free);
    REQUIRE(hrx_second_weight_buffer != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(hrx_second_weight_buffer.get(), hrx_second_weight,
                                      second_weight.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(hrx_second_weight_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
        { "loom_libs:ggml_mul_mat_vector_f32_f32", "qwen3_moe:ggml_quantize_q8_1_x4_f32",
          "loom_libs:ggml_mul_mat_vector_f32_f32" });

    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*hrx_graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler           scheduler;
    ggml::hrx::DispatchScheduleDiagnostics diagnostics;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }, &diagnostics));
    const ggml::hrx::CommandPlan & plan = scheduler.plan();
    REQUIRE(plan.valid());

    const ggml::hrx::Value * hidden_value = imported.graph.values().find_tensor(hrx_hidden);
    REQUIRE(hidden_value != nullptr);
    const size_t q8_byte_count = static_cast<size_t>(token_count) * ggml_row_size(GGML_TYPE_Q8_1, intermediate_size);
    const ggml::hrx::CommandPlanAlternateValue * q8_alternate =
        plan.metadata.find_alternate_value(hidden_value->id, GGML_TYPE_Q8_1, q8_byte_count);
    REQUIRE(q8_alternate != nullptr);

    const ggml::hrx::Dispatch * second_vector = nullptr;
    int                         vector_count  = 0;
    for (const ggml::hrx::Dispatch & dispatch : plan.dispatches) {
        if (kernel_name_for_id(dispatch.kernel.kernel_id) == "loom_libs:ggml_mul_mat_vector_f32_f32") {
            ++vector_count;
            if (vector_count == 2) {
                second_vector = &dispatch;
                break;
            }
        }
    }
    REQUIRE(second_vector != nullptr);
    REQUIRE(second_vector->bindings.size() == 4);
    REQUIRE(second_vector->bindings[0].value == q8_alternate->alternate_value);
    REQUIRE(second_vector->kernel.compile_parameters.at("ggml.matmul.vector.activation_format") ==
            std::to_string(GGML_TYPE_Q8_1));

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<uint8_t> first_weight = make_matmul_weight_bytes(GGML_TYPE_F32, input_size, intermediate_size, 6);
    const std::vector<float> input = make_pattern_f32(input_size * token_count, 7, 0.01f);
    set_tensor_pair_bytes(cpu_backend, cpu_first_weight, hrx_backend, hrx_first_weight, first_weight.data(),
                          first_weight.size());
    ggml_backend_tensor_set(cpu_second_weight, second_weight.data(), 0, second_weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0f, 5.0e-2f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

struct PostOpsTestOptions {
    TestWeightSource weight_source = TestWeightSource::Uploaded;
    bool prefer_row64 = false;
    bool nonzero_weight = false;
    bool varying_input = false;
    bool prefill_before_decode = false;
};

static void run_dense_matmul_postops_cpu_reference_case(ggml_type    weight_type,
                                                        const char * expected_kernel,
                                                        int64_t      token_count,
                                                        int64_t      output_size,
                                                        bool         include_bias,
                                                        bool         include_residual,
                                                        bool         include_next_rmsnorm,
                                                        int64_t      input_size = kQwenHiddenSize,
                                                        const PostOpsTestOptions & options = {}) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);
    set_test_row64_policy(hrx_backend, options.prefer_row64);
    const auto target = test_dispatch_target(hrx_backend);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(96 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor *     cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, input_size, output_size);
    ggml_tensor *     cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     cpu_bias   = include_bias ? ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, output_size) : nullptr;
    ggml_tensor *     cpu_residual =
        include_residual ? ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, output_size, token_count) : nullptr;
    ggml_tensor * cpu_norm_weight =
        include_next_rmsnorm ? ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, output_size) : nullptr;
    ggml_tensor * cpu_projection = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_input);
    ggml_tensor * cpu_postops    = cpu_projection;
    if (include_bias) {
        cpu_postops = ggml_add(cpu_ctx, cpu_postops, cpu_bias);
    }
    if (include_residual) {
        cpu_postops = ggml_add(cpu_ctx, cpu_postops, cpu_residual);
    }
    ggml_tensor * cpu_output = cpu_postops;
    if (include_next_rmsnorm) {
        ggml_tensor * cpu_rms        = ggml_rms_norm(cpu_ctx, cpu_postops, kQwenRmsNormEps);
        ggml_tensor * cpu_normalized = ggml_mul(cpu_ctx, cpu_rms, cpu_norm_weight);
        cpu_output                   = ggml_add(cpu_ctx, cpu_normalized, cpu_postops);
    }

    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, output_size);
    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * hrx_bias   = include_bias ? ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, output_size) : nullptr;
    ggml_tensor * hrx_residual =
        include_residual ? ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, output_size, token_count) : nullptr;
    ggml_tensor * hrx_norm_weight =
        include_next_rmsnorm ? ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, output_size) : nullptr;
    ggml_tensor * hrx_projection = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_tensor * hrx_postops    = hrx_projection;
    if (include_bias) {
        hrx_postops = ggml_add(hrx_ctx, hrx_postops, hrx_bias);
    }
    if (include_residual) {
        hrx_postops = ggml_add(hrx_ctx, hrx_postops, hrx_residual);
    }
    ggml_tensor * hrx_output = hrx_postops;
    if (include_next_rmsnorm) {
        ggml_tensor * hrx_rms        = ggml_rms_norm(hrx_ctx, hrx_postops, kQwenRmsNormEps);
        ggml_tensor * hrx_normalized = ggml_mul(hrx_ctx, hrx_rms, hrx_norm_weight);
        hrx_output                   = ggml_add(hrx_ctx, hrx_normalized, hrx_postops);
    }
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    ggml_tensor * hrx_prefill_input = nullptr;
    ggml_cgraph * hrx_prefill_graph = nullptr;
    if (options.prefill_before_decode) {
        hrx_prefill_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, 29);
        ggml_tensor * prefill_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_prefill_input);
        hrx_prefill_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(hrx_prefill_graph != nullptr);
        ggml_build_forward_expand(hrx_prefill_graph, prefill_output);
    }

    std::vector<uint8_t> weight = options.nonzero_weight ?
        make_matmul_weight_bytes(weight_type, input_size, output_size, 31) :
        std::vector<uint8_t>(ggml_nbytes(cpu_weight), 0);
    auto weight_buffer = prepare_test_weight(hrx_backend, hrx_weight, weight, options.weight_source);
    if (include_next_rmsnorm) {
        require_kernel_subsequence(
            scheduled_kernel_sequence(hrx_graph, target),
            { expected_kernel, expected_plain_rmsnorm_binary_kernel(output_size, token_count),
              "loom_libs:ggml_binary_f32" });
    } else {
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph, target), { expected_kernel });
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input = options.varying_input ?
        make_pattern_f32(static_cast<size_t>(input_size * token_count), 37, 0.02f) :
        std::vector<float>(static_cast<size_t>(input_size * token_count), 0.00390625f);
    const std::vector<float>   bias     = make_pattern_f32(static_cast<size_t>(output_size), 13, 0.02f);
    const std::vector<float>   residual = make_pattern_f32(static_cast<size_t>(output_size * token_count), 23, 0.02f);
    const std::vector<float>   norm_weight = make_weight(output_size);
    ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    if (options.prefill_before_decode) {
        const std::vector<float> prefill_input = make_pattern_f32(static_cast<size_t>(input_size * 29), 41, 0.01f);
        ggml_backend_tensor_set(hrx_prefill_input, prefill_input.data(), 0, prefill_input.size() * sizeof(float));
    }
    if (include_bias) {
        set_tensor_pair_bytes(cpu_backend, cpu_bias, hrx_backend, hrx_bias, bias.data(), bias.size() * sizeof(float));
    }
    if (include_residual) {
        set_tensor_pair_bytes(cpu_backend, cpu_residual, hrx_backend, hrx_residual, residual.data(),
                              residual.size() * sizeof(float));
    }
    if (include_next_rmsnorm) {
        set_tensor_pair_bytes(cpu_backend, cpu_norm_weight, hrx_backend, hrx_norm_weight, norm_weight.data(),
                              norm_weight.size() * sizeof(float));
    }

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    if (options.prefill_before_decode) {
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_prefill_graph) == GGML_STATUS_SUCCESS);
    }
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    if (!include_next_rmsnorm) {
        require_close(get_f32_tensor(hrx_backend, hrx_postops), get_f32_tensor(cpu_backend, cpu_postops), 1.0f,
                      3.0e-2f);
    }
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0f, 5.0e-2f);
    if (!include_next_rmsnorm) {
        // Zero-weight fixtures have an exact zero projection. Both data patterns use
        // the same post-op reference; source ownership and row64 policy do not select it.
        std::vector<float> expected = options.nonzero_weight ?
            f32_matmul_reference(weight_type, weight, input, input_size, output_size, token_count) :
            std::vector<float>(static_cast<size_t>(output_size * token_count), 0.0f);
        for (size_t i = 0; i < expected.size(); ++i) {
            if (include_bias) {
                expected[i] += bias[i % output_size];
            }
            if (include_residual) {
                expected[i] += residual[i];
            }
        }
        require_reference_close(get_f32_tensor(hrx_backend, hrx_postops), expected);
    }
    require_weight_cache_stats(hrx_backend, options.weight_source, 1);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    weight_buffer.reset();
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_dense_matmul_zero_weight_case(ggml_type    weight_type,
                                              const char * expected_kernel,
                                              int64_t      token_count = 2) {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(32 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    constexpr int64_t input_size  = kQwenHiddenSize;
    constexpr int64_t output_size = 128;
    ggml_tensor *     weight      = ggml_new_tensor_2d(ctx, weight_type, input_size, output_size);
    ggml_tensor *     input       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     output      = ggml_mul_mat(ctx, weight, input);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);
    require_kernel_subsequence(scheduled_kernel_sequence(graph), { expected_kernel });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, hrx_backend);
    REQUIRE(buffer != nullptr);

    const std::vector<uint8_t> weight_bytes(ggml_nbytes(weight), 0);
    const std::vector<float>   input_data = make_pattern_f32(input_size * token_count, 7, 0.01f);
    const std::vector<float>   expected(static_cast<size_t>(output_size * token_count), 0.0f);
    set_tensor_bytes(hrx_backend, weight, weight_bytes.data(), weight_bytes.size());
    set_tensor_bytes(hrx_backend, input, input_data.data(), input_data.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(hrx_backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, output), expected, 0.0f, 0.0f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(hrx_backend);
}

static void run_endpoint_rmsnorm_q6k_q8_cpu_reference_case(bool prefer_row64 = false,
                                                           bool tied_embedding = false, int64_t token_count = 1) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);
    set_test_row64_policy(hrx_backend, prefer_row64);

    ggml_init_params params = {};
    params.mem_size         = 32 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor *     cpu_input   = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kQwenHiddenSize, token_count);
    ggml_tensor *     cpu_norm_w  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, kQwenHiddenSize);
    ggml_tensor *     cpu_weight  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q6_K, kQwenHiddenSize, kQwenVocabularyCount);
    ggml_tensor *     cpu_norm    = build_rmsnorm_mul_graph(cpu_ctx, cpu_input, cpu_norm_w);
    ggml_tensor *     cpu_output  = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_norm);
    ggml_tensor *     cpu_ids     = tied_embedding ? ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, 2) : nullptr;
    ggml_tensor *     cpu_rows    = tied_embedding ? ggml_get_rows(cpu_ctx, cpu_weight, cpu_ids) : nullptr;

    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kQwenHiddenSize, token_count);
    ggml_tensor * hrx_norm_w = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, kQwenHiddenSize);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q6_K, kQwenHiddenSize, kQwenVocabularyCount);
    ggml_tensor * hrx_norm   = build_rmsnorm_mul_graph(hrx_ctx, hrx_input, hrx_norm_w);
    ggml_tensor * hrx_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_norm);
    ggml_tensor * hrx_ids    = tied_embedding ? ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, 2) : nullptr;
    ggml_tensor * hrx_rows   = tied_embedding ? ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids) : nullptr;
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    if (tied_embedding) {
        ggml_build_forward_expand(cpu_graph, cpu_rows);
        ggml_build_forward_expand(hrx_graph, hrx_rows);
    }
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    std::vector<uint8_t> weight = make_quantized_rows(GGML_TYPE_Q6_K, kQwenHiddenSize, kQwenVocabularyCount, 9);
    auto weight_buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(
        nullptr, ggml_backend_buffer_free);
    if (prefer_row64) {
        weight_buffer = import_test_weight(hrx_backend, hrx_weight, weight);
        require_weight_layout(hrx_graph, { hrx_weight }, ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout,
                              { "gfx1151", true }, nullptr, tied_embedding ? 2 : 1);
    }

    if (token_count == 1) {
        require_kernel_subsequence(
            scheduled_kernel_sequence(hrx_graph, { "gfx1151", prefer_row64 }),
            { "qwen3_moe:qwen3_moe_rmsnorm_f32_quantize_q8_1_x4",
              prefer_row64 ? "loom_libs:ggml_mul_mat_vector_f32_f32" : "qwen3_moe:ggml_linear_q6k_q8_1_x4" });
    } else {
        require_kernel_subsequence(
            scheduled_kernel_sequence(hrx_graph, { "gfx1151", prefer_row64 }),
            { "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32" });
    }
    if (tied_embedding) {
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph, { "gfx1151", prefer_row64 }),
                                   { "loom_libs:ggml_get_rows_f32" });
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float>   input  = make_pattern_f32(kQwenHiddenSize * token_count, 8, 0.01f);
    const std::vector<float>   norm_w = make_weight(kQwenHiddenSize);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_norm_w, hrx_backend, hrx_norm_w, norm_w.data(),
                          norm_w.size() * sizeof(float));
    ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
    if (!prefer_row64) {
        ggml_backend_tensor_set(hrx_weight, weight.data(), 0, weight.size());
    }
    if (tied_embedding) {
        const std::array<int32_t, 2> ids = { 3, static_cast<int32_t>(kQwenVocabularyCount - 1) };
        set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), sizeof(ids));
    }

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 6.0e-1f, 3.0e-2f);
    if (tied_embedding) {
        require_close(get_f32_tensor(hrx_backend, hrx_rows), get_f32_tensor(cpu_backend, cpu_rows), 5.0e-4f);
    }
    if (prefer_row64) {
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 6.0e-1f,
                      3.0e-2f);
        require_weight_cache_stats(hrx_backend, TestWeightSource::Imported, 1);
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    weight_buffer.reset();
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_lfm_head_rope_cpu_reference_case(int64_t head_count, int64_t token_count, bool cache_output) {
    constexpr int64_t head_size = 64;
    constexpr float   epsilon   = 1.0e-5f;
    const int64_t     row_size  = head_size * head_count;
    const int64_t     cache_rows = token_count + 64;

    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    struct HeadGraph {
        ggml_tensor * input;
        ggml_tensor * weight;
        ggml_tensor * positions;
        ggml_tensor * cache;
        ggml_tensor * row_ids;
        ggml_tensor * output;
    };

    auto build = [&](ggml_context * ctx) {
        HeadGraph g = {};
        g.input     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        g.weight    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_size);
        g.positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * normalized = ggml_rms_norm(ctx, g.input, epsilon);
        ggml_tensor * scaled     = ggml_mul(ctx, normalized, g.weight);
        ggml_tensor * rope = ggml_rope_ext(ctx, scaled, g.positions, nullptr, head_size, GGML_ROPE_TYPE_NEOX, 0,
                                          10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        g.output = rope;
        if (cache_output) {
            g.cache   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, row_size, cache_rows);
            g.row_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, token_count);
            ggml_tensor * rows = ggml_reshape_2d(ctx, rope, row_size, token_count);
            ggml_tensor * view = ggml_view_2d(ctx, rows, row_size, token_count, rows->nb[1], 0);
            g.output = ggml_set_rows(ctx, g.cache, view, g.row_ids);
        }
        REQUIRE(g.output != nullptr);
        return g;
    };

    HeadGraph cpu = build(cpu_ctx);
    HeadGraph hrx = build(hrx_ctx);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu.output);
    ggml_build_forward_expand(hrx_graph, hrx.output);
    const std::vector<std::string> kernels = scheduled_kernel_sequence(hrx_graph);
    if (cache_output) {
        REQUIRE(std::find(kernels.begin(), kernels.end(), "loom_libs:ggml_rmsnorm_mul_rope_f32") == kernels.end());
        require_kernel_subsequence(kernels, { "loom_libs:ggml_rope_f32", "loom_libs:ggml_set_rows" });
    } else {
        require_kernel_subsequence(kernels, { "loom_libs:ggml_rmsnorm_mul_rope_f32" });
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input  = make_pattern_f32(static_cast<size_t>(row_size * token_count), 47, 0.03f);
    const std::vector<float> weight = make_weight(head_size);
    std::vector<int32_t> positions(static_cast<size_t>(token_count));
    std::vector<int64_t> row_ids(static_cast<size_t>(token_count));
    for (int64_t i = 0; i < token_count; ++i) {
        positions[static_cast<size_t>(i)] = static_cast<int32_t>(3 + 2 * i);
        row_ids[static_cast<size_t>(i)]   = (17 * i + 5) % cache_rows;
    }
    set_tensor_pair_bytes(cpu_backend, cpu.input, hrx_backend, hrx.input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.weight, hrx_backend, hrx.weight, weight.data(),
                          weight.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.positions, hrx_backend, hrx.positions, positions.data(),
                          positions.size() * sizeof(int32_t));
    if (cache_output) {
        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(row_size * cache_rows), ggml_fp32_to_fp16(-3.0f));
        set_tensor_pair_bytes(cpu_backend, cpu.cache, hrx_backend, hrx.cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu.row_ids, hrx_backend, hrx.row_ids, row_ids.data(),
                              row_ids.size() * sizeof(int64_t));
    }

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    const float tolerance = cache_output ? 1.0e-3f : 1.0e-4f;
    require_close(get_f32_tensor(hrx_backend, hrx.output), get_f32_tensor(cpu_backend, cpu.output), tolerance,
                  tolerance);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_lfm_head_rope_availability_checks() {
    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * input    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 8, 1);
    ggml_tensor * weight   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_tensor * pos_f32  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * positions = ggml_cast(ctx, pos_f32, GGML_TYPE_I32);
    ggml_tensor * rms      = ggml_rms_norm(ctx, input, 1.0e-5f);
    ggml_tensor * scaled   = ggml_mul(ctx, rms, weight);
    ggml_tensor * output    = ggml_rope_ext(ctx, scaled, positions, nullptr, 64, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f,
                                            0.0f, 1.0f, 0.0f, 0.0f);
    REQUIRE(output != nullptr);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    const ggml::hrx::DispatchRegistry * registry = ggml::hrx::find_dispatch_registry({ "gfx1151" });
    REQUIRE(registry != nullptr);
    const size_t rms_index = producer_index_for_tensor(imported.graph, rms);
    const size_t pos_index = producer_index_for_tensor(imported.graph, positions);
    ggml::hrx::CommandPlan plan;
    std::vector<bool> covered(imported.graph.nodes().size(), false);
    auto matched_kernel = [&]() {
        ggml::hrx::DispatchMatch match;
        const ggml::hrx::DispatchMatchContext context = {
            imported.graph, &imported.graph.nodes()[rms_index],    rms_index, covered,
            plan,           next_plan_value(imported.graph, plan),
        };
        REQUIRE(registry->match(context, match));
        REQUIRE(match.dispatches.size() == 1);
        return kernel_name_for_id(match.dispatches[0].kernel.kernel_id);
    };
    REQUIRE(matched_kernel() == "loom_libs:ggml_rmsnorm_f32");
    covered[pos_index] = true;
    REQUIRE(matched_kernel() == "loom_libs:ggml_rmsnorm_mul_rope_f32");

    ggml_free(ctx);
}

static void run_strided_set_rows_case(ggml_type index_type) {
    constexpr int64_t width     = 7;
    constexpr int64_t row_count = 4;
    constexpr int64_t pitch     = 3 * width;
    constexpr size_t  start     = 2;

    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    ggml_context * ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
    REQUIRE(ctx != nullptr);
    ggml_tensor * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, pitch, row_count);
    ggml_tensor * cache   = ggml_view_2d(ctx, storage, width, row_count, pitch * sizeof(float), start * sizeof(float));
    ggml_tensor * rows    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 2);
    ggml_tensor * indices = ggml_new_tensor_1d(ctx, index_type, 2);
    ggml_tensor * output  = ggml_set_rows(ctx, cache, rows, indices);
    ggml_cgraph * graph   = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_set_rows_strided" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    std::vector<float>       expected(pitch * row_count, -17.0f);
    const std::vector<float> input   = make_pattern_f32(width * 2, 13, 0.125f);
    const int64_t            ids64[] = { 3, 1 };
    const int32_t            ids32[] = { 3, 1 };
    ggml_backend_tensor_set(storage, expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_tensor_set(rows, input.data(), 0, input.size() * sizeof(float));
    if (index_type == GGML_TYPE_I64) {
        ggml_backend_tensor_set(indices, ids64, 0, sizeof(ids64));
    } else {
        ggml_backend_tensor_set(indices, ids32, 0, sizeof(ids32));
    }
    for (size_t i = 0; i < 2; ++i) {
        std::copy_n(input.begin() + i * width, width, expected.begin() + ids64[i] * pitch + start);
    }
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    require_close(get_f32_tensor(backend, storage), expected, 0.0f);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_rope_set_rows_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    constexpr int64_t head_size       = 8;
    constexpr int64_t head_count      = 2;
    constexpr int64_t token_count     = 3;
    constexpr int64_t cache_row_count = 8;
    constexpr int64_t hidden_size     = head_size * head_count;

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_input = ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * cpu_pos   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * cpu_freq  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * cpu_out = ggml_rope_ext(cpu_ctx, cpu_input, cpu_pos, cpu_freq, head_size, GGML_ROPE_TYPE_NEOX, 0,
                                              10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * hrx_input = ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * hrx_pos   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * hrx_freq  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * hrx_out = ggml_rope_ext(hrx_ctx, hrx_input, hrx_pos, hrx_freq, head_size, GGML_ROPE_TYPE_NEOX, 0,
                                              10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rope_f32" });
        const ggml::hrx::KernelSpecialization specialization =
            scheduled_kernel_specialization(hrx_graph, "loom_libs:ggml_rope_f32");
        REQUIRE(specialization.workload_specialization == ggml::hrx::WorkloadSpecialization::Dynamic);
        REQUIRE(specialization.compile_parameters.at("ggml.rope_f32.token_capacity") == "4");
        REQUIRE(specialization.compile_parameters.count("ggml.rope_f32.input_span") == 0);
        REQUIRE(specialization.integer_parameters.at("input_span") == hidden_size * token_count);

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<float>   input = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 41, 0.03f);
        const std::vector<int32_t> pos   = { 0, 1, 7 };
        const std::vector<float>   freq  = { 1.0f, 0.5f, 0.25f, 0.125f };
        set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(),
                              input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_pos, hrx_backend, hrx_pos, pos.data(), pos.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu_freq, hrx_backend, hrx_freq, freq.data(), freq.size() * sizeof(float));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-4f, 1.0e-4f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    auto run_partial_rope_case = [&](int offset, int mode, int64_t partial_tokens,
                                     int64_t partial_head_size = 128, int64_t partial_n_dims = 96,
                                     int64_t partial_head_count = 3) {
        ggml_init_params params = {};
        params.mem_size         = 8 * 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor *     cpu_input =
            ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, partial_head_size, partial_head_count, partial_tokens);
        ggml_tensor * cpu_pos  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, partial_tokens);
        ggml_tensor * cpu_freq = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, partial_n_dims / 2);
        ggml_tensor * cpu_out  = ggml_rope_ext(cpu_ctx, cpu_input, cpu_pos, cpu_freq, partial_n_dims,
                                               mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * hrx_input =
            ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, partial_head_size, partial_head_count, partial_tokens);
        ggml_tensor * hrx_pos  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, partial_tokens);
        ggml_tensor * hrx_freq = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, partial_n_dims / 2);
        ggml_tensor * hrx_out  = ggml_rope_ext(hrx_ctx, hrx_input, hrx_pos, hrx_freq, partial_n_dims,
                                               mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_rope_set_offset(cpu_out, offset);
        ggml_rope_set_offset(hrx_out, offset);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rope_f32" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<float> input =
            make_pattern_f32(static_cast<size_t>(partial_head_size * partial_head_count * partial_tokens), 47, 0.01f);
        const std::vector<int32_t> pos(static_cast<size_t>(partial_tokens), 29);
        std::vector<float>         freq(static_cast<size_t>(partial_n_dims / 2));
        for (size_t i = 0; i < freq.size(); ++i) {
            freq[i] = 1.0f + 0.01f * static_cast<float>(i);
        }
        set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(),
                              input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_pos, hrx_backend, hrx_pos, pos.data(), pos.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu_freq, hrx_backend, hrx_freq, freq.data(), freq.size() * sizeof(float));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-4f, 1.0e-4f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    };
    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX }) {
        for (int offset : { 0, 16, 32 }) {
            run_partial_rope_case(offset, mode, 1);
            run_partial_rope_case(offset, mode, 4);
        }
    }

    // MiniCPM3 rotates only the trailing 32 channels of each 96-channel query head.
    run_partial_rope_case(64, GGML_ROPE_TYPE_NEOX, 1, 96, 32, 40);
    run_partial_rope_case(64, GGML_ROPE_TYPE_NEOX, 512, 96, 32, 40);

    auto run_view_set_rows_case = [&](int64_t view_token_count) {
        ggml_init_params params = {};
        params.mem_size         = 16 * 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        constexpr int64_t phi_hidden_size     = 1024;
        constexpr int64_t phi_cache_row_count = 256;
        constexpr int64_t phi_row_stride      = 5120;
        constexpr size_t  row_offset          = 8 * sizeof(float);
        const size_t      storage_elements =
            row_offset / sizeof(float) + static_cast<size_t>((view_token_count - 1) * phi_row_stride + phi_hidden_size);

        ggml_tensor * cpu_cache = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, phi_hidden_size, phi_cache_row_count);
        ggml_tensor * cpu_store = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, storage_elements);
        ggml_tensor * cpu_rows  = ggml_view_2d(cpu_ctx, cpu_store, phi_hidden_size, view_token_count,
                                               phi_row_stride * sizeof(float), row_offset);
        ggml_tensor * cpu_ids   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, view_token_count);
        ggml_tensor * cpu_out   = ggml_set_rows(cpu_ctx, cpu_cache, cpu_rows, cpu_ids);
        ggml_tensor * hrx_cache = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, phi_hidden_size, phi_cache_row_count);
        ggml_tensor * hrx_store = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, storage_elements);
        ggml_tensor * hrx_rows  = ggml_view_2d(hrx_ctx, hrx_store, phi_hidden_size, view_token_count,
                                               phi_row_stride * sizeof(float), row_offset);
        ggml_tensor * hrx_ids   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, view_token_count);
        ggml_tensor * hrx_out   = ggml_set_rows(hrx_ctx, hrx_cache, hrx_rows, hrx_ids);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_set_rows" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(phi_hidden_size * phi_cache_row_count),
                                             ggml_fp32_to_fp16(-2.5f));
        std::vector<float>             storage(storage_elements, -17.0f);
        const std::vector<float>       rows =
            make_pattern_f32(static_cast<size_t>(phi_hidden_size * view_token_count), 52, 0.004f);
        for (int64_t token = 0; token < view_token_count; ++token) {
            std::memcpy(storage.data() + row_offset / sizeof(float) + static_cast<size_t>(token * phi_row_stride),
                        rows.data() + static_cast<size_t>(token * phi_hidden_size),
                        static_cast<size_t>(phi_hidden_size) * sizeof(float));
        }
        std::vector<int64_t> ids(static_cast<size_t>(view_token_count));
        for (int64_t i = 0; i < view_token_count; ++i) {
            ids[static_cast<size_t>(i)] = (i * 17 + 3) % phi_cache_row_count;
        }

        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_store, hrx_backend, hrx_store, storage.data(),
                              storage.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int64_t));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-3f, 1.0e-3f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    };

    run_view_set_rows_case(2);
    run_view_set_rows_case(14);

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_input = ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * cpu_pos   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * cpu_freq  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * cpu_out   = ggml_rope_ext(cpu_ctx, cpu_input, cpu_pos, cpu_freq, head_size, GGML_ROPE_TYPE_NORMAL,
                                                0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * hrx_input = ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * hrx_pos   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * hrx_freq  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * hrx_out   = ggml_rope_ext(hrx_ctx, hrx_input, hrx_pos, hrx_freq, head_size, GGML_ROPE_TYPE_NORMAL,
                                                0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rope_f32" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<float>   input = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 45, 0.03f);
        const std::vector<int32_t> pos   = { 0, 1, 7 };
        const std::vector<float>   freq  = { 1.0f, 0.5f, 0.25f, 0.125f };
        set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(),
                              input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_pos, hrx_backend, hrx_pos, pos.data(), pos.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu_freq, hrx_backend, hrx_freq, freq.data(), freq.size() * sizeof(float));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-4f, 1.0e-4f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_cache = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * cpu_rows  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, hidden_size, token_count);
        ggml_tensor * cpu_ids   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * cpu_out   = ggml_set_rows(cpu_ctx, cpu_cache, cpu_rows, cpu_ids);
        ggml_tensor * hrx_cache = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * hrx_rows  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, hidden_size, token_count);
        ggml_tensor * hrx_ids   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * hrx_out   = ggml_set_rows(hrx_ctx, hrx_cache, hrx_rows, hrx_ids);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_set_rows" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(hidden_size * cache_row_count),
                                             ggml_fp32_to_fp16(-4.0f));
        const std::vector<ggml_fp16_t> rows =
            make_pattern_f16(static_cast<size_t>(hidden_size * token_count), 44, 0.04f);
        const std::vector<int64_t> ids = { 7, 0, 5 };
        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_rows, hrx_backend, hrx_rows, rows.data(),
                              rows.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int64_t));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-3f, 1.0e-3f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_cache = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * cpu_rows  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
        ggml_tensor * cpu_ids   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * cpu_out   = ggml_set_rows(cpu_ctx, cpu_cache, cpu_rows, cpu_ids);
        ggml_tensor * hrx_cache = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * hrx_rows  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
        ggml_tensor * hrx_ids   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * hrx_out   = ggml_set_rows(hrx_ctx, hrx_cache, hrx_rows, hrx_ids);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_set_rows" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(hidden_size * cache_row_count),
                                             ggml_fp32_to_fp16(-2.0f));
        const std::vector<float>   rows = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 42, 0.04f);
        const std::vector<int64_t> ids  = { 6, 2, 4 };
        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_rows, hrx_backend, hrx_rows, rows.data(), rows.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int64_t));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-3f, 1.0e-3f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_input = ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * cpu_pos   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * cpu_freq  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * cpu_rope = ggml_rope_ext(cpu_ctx, cpu_input, cpu_pos, cpu_freq, head_size, GGML_ROPE_TYPE_NEOX, 0,
                                               10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * cpu_rows = ggml_reshape_2d(cpu_ctx, cpu_rope, hidden_size, token_count);
        ggml_tensor * cpu_cache = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * cpu_ids   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * cpu_out   = ggml_set_rows(cpu_ctx, cpu_cache, cpu_rows, cpu_ids);
        ggml_tensor * hrx_input = ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * hrx_pos   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * hrx_freq  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * hrx_rope = ggml_rope_ext(hrx_ctx, hrx_input, hrx_pos, hrx_freq, head_size, GGML_ROPE_TYPE_NEOX, 0,
                                               10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * hrx_rows = ggml_reshape_2d(hrx_ctx, hrx_rope, hidden_size, token_count);
        ggml_tensor * hrx_cache = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * hrx_ids   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * hrx_out   = ggml_set_rows(hrx_ctx, hrx_cache, hrx_rows, hrx_ids);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rope_set_rows_f32" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<float>   input = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 43, 0.03f);
        const std::vector<int32_t> pos   = { 0, 1, 7 };
        const std::vector<float>   freq  = { 1.0f, 0.5f, 0.25f, 0.125f };
        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(hidden_size * cache_row_count),
                                             ggml_fp32_to_fp16(-3.0f));
        const std::vector<int64_t>     ids = { 5, 1, 3 };
        set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(),
                              input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_pos, hrx_backend, hrx_pos, pos.data(), pos.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu_freq, hrx_backend, hrx_freq, freq.data(), freq.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int64_t));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-3f, 1.0e-3f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_input = ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * cpu_pos   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * cpu_freq  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * cpu_rope  = ggml_rope_ext(cpu_ctx, cpu_input, cpu_pos, cpu_freq, head_size, GGML_ROPE_TYPE_NORMAL,
                                                0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * cpu_rows  = ggml_reshape_2d(cpu_ctx, cpu_rope, hidden_size, token_count);
        ggml_tensor * cpu_cache = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * cpu_ids   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * cpu_out   = ggml_set_rows(cpu_ctx, cpu_cache, cpu_rows, cpu_ids);
        ggml_tensor * hrx_input = ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * hrx_pos   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * hrx_freq  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * hrx_rope  = ggml_rope_ext(hrx_ctx, hrx_input, hrx_pos, hrx_freq, head_size, GGML_ROPE_TYPE_NORMAL,
                                                0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * hrx_rows  = ggml_reshape_2d(hrx_ctx, hrx_rope, hidden_size, token_count);
        ggml_tensor * hrx_cache = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * hrx_ids   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * hrx_out   = ggml_set_rows(hrx_ctx, hrx_cache, hrx_rows, hrx_ids);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rope_set_rows_f32" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<float>   input = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 46, 0.03f);
        const std::vector<int32_t> pos   = { 0, 1, 7 };
        const std::vector<float>   freq  = { 1.0f, 0.5f, 0.25f, 0.125f };
        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(hidden_size * cache_row_count),
                                             ggml_fp32_to_fp16(-5.0f));
        const std::vector<int64_t>     ids = { 4, 2, 6 };
        set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(),
                              input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_pos, hrx_backend, hrx_pos, pos.data(), pos.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu_freq, hrx_backend, hrx_freq, freq.data(), freq.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int64_t));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-3f, 1.0e-3f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_rope_unit_factors_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * implicit_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize, 1, 2);
    ggml_tensor * explicit_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize, 1, 2);
    ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    ggml_tensor * factors = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize / 2);
    ggml_tensor * implicit_output = ggml_rope_ext(ctx, implicit_input, positions, nullptr, kQwenFlashHeadSize,
                                                  GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * explicit_output = ggml_rope_ext(ctx, explicit_input, positions, factors, kQwenFlashHeadSize,
                                                  GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    REQUIRE(implicit_output != nullptr);
    REQUIRE(explicit_output != nullptr);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, implicit_output);
    ggml_build_forward_expand(graph, explicit_output);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu_backend);
    REQUIRE(buffer != nullptr);

    const auto input = make_pattern_f32(2 * kQwenFlashHeadSize, 21, 0.5f);
    const std::array<int32_t, 2> position_data = { 8, 9 };
    const std::vector<float> unit_factors(kQwenFlashHeadSize / 2, 1.0f);
    ggml_backend_tensor_set(implicit_input, input.data(), 0, input.size() * sizeof(float));
    ggml_backend_tensor_set(explicit_input, input.data(), 0, input.size() * sizeof(float));
    ggml_backend_tensor_set(positions, position_data.data(), 0, sizeof(position_data));
    ggml_backend_tensor_set(factors, unit_factors.data(), 0, unit_factors.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu_backend, graph) == GGML_STATUS_SUCCESS);
    require_close(get_f32_tensor(cpu_backend, explicit_output), get_f32_tensor(cpu_backend, implicit_output),
                  0.0f, 0.0f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(cpu_backend);
}

static void initialize_attention_postprocess_data(ggml_backend_t cpu_backend,
                                                  const AttentionPostprocessGraph & cpu,
                                                  ggml_backend_t hrx_backend,
                                                  const AttentionPostprocessGraph & hrx) {
    const int64_t token_count     = cpu.positions->ne[0];
    const int64_t query_size      = cpu.query_weight->ne[1];
    const int64_t key_value_size  = cpu.key_weight->ne[1];
    const int64_t cache_row_count = cpu.key_cache->ne[1];
    const std::vector<float>   input     = make_pattern_f32(kQwenHiddenSize * token_count, 10, 0.01f);
    const std::vector<uint8_t> query_w   = make_quantized_rows(GGML_TYPE_Q4_K, kQwenHiddenSize, query_size, 11);
    const std::vector<uint8_t> key_w     = make_quantized_rows(GGML_TYPE_Q4_K, kQwenHiddenSize, key_value_size, 12);
    const std::vector<uint8_t> value_w   = make_quantized_rows(cpu.value_weight->type, kQwenHiddenSize, key_value_size, 13);
    const std::vector<float>   query_nw  = make_weight(kQwenFlashHeadSize);
    const std::vector<float>   key_nw    = make_pattern_f32(kQwenFlashHeadSize, 14, 0.02f);
    const std::vector<ggml_fp16_t> key_cache(static_cast<size_t>(key_value_size * cache_row_count),
                                             ggml_fp32_to_fp16(0.0f));
    const std::vector<ggml_fp16_t> value_cache(static_cast<size_t>(key_value_size * cache_row_count),
                                               ggml_fp32_to_fp16(0.0f));

    if (cpu.hidden_state != nullptr) {
        const auto attention_weight = make_weight(kQwenHiddenSize);
        set_tensor_pair_bytes(cpu_backend, cpu.hidden_state, hrx_backend, hrx.hidden_state,
                              input.data(), input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu.attention_weight, hrx_backend, hrx.attention_weight,
                              attention_weight.data(), attention_weight.size() * sizeof(float));
    } else {
        set_tensor_pair_bytes(cpu_backend, cpu.input, hrx_backend, hrx.input,
                              input.data(), input.size() * sizeof(float));
    }
    set_tensor_pair_bytes(cpu_backend, cpu.query_weight, hrx_backend, hrx.query_weight, query_w.data(), query_w.size());
    set_tensor_pair_bytes(cpu_backend, cpu.key_weight, hrx_backend, hrx.key_weight, key_w.data(), key_w.size());
    set_tensor_pair_bytes(cpu_backend, cpu.value_weight, hrx_backend, hrx.value_weight, value_w.data(), value_w.size());
    set_tensor_pair_bytes(cpu_backend, cpu.query_norm_weight, hrx_backend, hrx.query_norm_weight, query_nw.data(),
                          query_nw.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.key_norm_weight, hrx_backend, hrx.key_norm_weight, key_nw.data(),
                          key_nw.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.key_cache, hrx_backend, hrx.key_cache, key_cache.data(),
                          key_cache.size() * sizeof(ggml_fp16_t));
    set_tensor_pair_bytes(cpu_backend, cpu.value_cache, hrx_backend, hrx.value_cache, value_cache.data(),
                          value_cache.size() * sizeof(ggml_fp16_t));
}

static std::pair<std::vector<float>, std::vector<float>> run_attention_postprocess_cpu_reference_case(
    bool check_decode = false, bool implicit_rope = false, bool prefer_row64 = false,
    ggml_type value_type = GGML_TYPE_Q6_K, bool uploaded_key = false) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);
    set_test_row64_policy(hrx_backend, prefer_row64);

    ggml_init_params params = {};
    params.mem_size         = 32 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    const int64_t token_count          = check_decode ? 1 : 2;
    const int64_t query_head_count     = check_decode ? 32 : 4;
    const int64_t key_value_head_count = check_decode ? 4 : 2;
    const int64_t cache_row_count      = check_decode ? 1024 : 8;
    const int64_t query_size           = query_head_count * kQwenFlashHeadSize;
    const int64_t key_value_size       = key_value_head_count * kQwenFlashHeadSize;
    const bool    explicit_factors        = !implicit_rope;
    AttentionPostprocessGraph cpu = check_decode ?
        build_decode_attention_qkv_graph(cpu_ctx, value_type) :
        build_attention_postprocess_graph(cpu_ctx, token_count, query_head_count,
                                          key_value_head_count, cache_row_count, explicit_factors);
    AttentionPostprocessGraph hrx = check_decode ?
        build_decode_attention_qkv_graph(hrx_ctx, value_type) :
        build_attention_postprocess_graph(hrx_ctx, token_count, query_head_count,
                                          key_value_head_count, cache_row_count, explicit_factors);

    auto query_bytes = make_quantized_rows(GGML_TYPE_Q4_K, kQwenHiddenSize, query_size, 11);
    auto key_bytes = make_quantized_rows(GGML_TYPE_Q4_K, kQwenHiddenSize, key_value_size, 12);
    auto value_bytes = make_quantized_rows(value_type, kQwenHiddenSize, key_value_size, 13);
    const auto source = prefer_row64 ? TestWeightSource::Imported : TestWeightSource::Uploaded;
    auto hrx_query_buffer = prepare_test_weight(hrx_backend, hrx.query_weight, query_bytes, source);
    auto hrx_key_buffer = prepare_test_weight(hrx_backend, hrx.key_weight, key_bytes,
                                               uploaded_key ? TestWeightSource::Uploaded : source);
    auto hrx_value_buffer = prepare_test_weight(hrx_backend, hrx.value_weight, value_bytes, source);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    // A stable graph UID exercises the cached execution contract across changing inputs.
    hrx_graph->uid = check_decode ? 4003 : 4002;
    ggml_build_forward_expand(cpu_graph, cpu.query_output);
    ggml_build_forward_expand(cpu_graph, cpu.key_output);
    ggml_build_forward_expand(cpu_graph, cpu.value_output);
    ggml_build_forward_expand(hrx_graph, hrx.query_output);
    ggml_build_forward_expand(hrx_graph, hrx.key_output);
    ggml_build_forward_expand(hrx_graph, hrx.value_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { check_decode ? "qwen3_moe:qwen3_moe_attention_qkv_postprocess_fused_decode" :
                                                "qwen3_moe:qwen3_moe_attention_postprocess_f32_f16" });
    if (check_decode) {
        const auto target = test_dispatch_target(hrx_backend);
        const bool row64 = prefer_row64 && !uploaded_key;
        constexpr const char * kernel = "qwen3_moe:qwen3_moe_attention_qkv_postprocess_fused_decode";
        require_weight_layout(hrx_graph, { hrx.query_weight, hrx.key_weight },
                              row64 ? ggml::hrx::kQ4KPackedK256Row64Layout : ggml::hrx::kNativeWeightLayout,
                              target, kernel, 1);
        const char * value_layout = value_type == GGML_TYPE_Q6_K ? ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout :
                                                                 ggml::hrx::kQ4KPackedK256Row64Layout;
        require_weight_layout(hrx_graph, { hrx.value_weight },
                              row64 ? value_layout : ggml::hrx::kNativeWeightLayout, target, kernel, 1);
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    std::vector<int32_t> positions = check_decode ? std::vector<int32_t>{ 8 } : std::vector<int32_t>{ 8, 9 };
    std::vector<float> factors(static_cast<size_t>(kQwenFlashHeadSize / 2), 1.0f);
    std::vector<int64_t>           cache_indices = make_i64_mod_data(token_count, cache_row_count);

    initialize_attention_postprocess_data(cpu_backend, cpu, hrx_backend, hrx);
    set_tensor_pair_bytes(cpu_backend, cpu.positions, hrx_backend, hrx.positions, positions.data(),
                          positions.size() * sizeof(int32_t));
    set_tensor_pair_bytes(cpu_backend, cpu.freq_factors, hrx_backend, hrx.freq_factors, factors.data(),
                          factors.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.key_cache_indices, hrx_backend, hrx.key_cache_indices, cache_indices.data(),
                          cache_indices.size() * sizeof(int64_t));
    set_tensor_pair_bytes(cpu_backend, cpu.value_cache_indices, hrx_backend, hrx.value_cache_indices,
                          cache_indices.data(), cache_indices.size() * sizeof(int64_t));

    ggml_backend_hrx_cache_stats first_stats = {};
    const int rounds = implicit_rope ? 1 : 3;
    std::vector<float> unit_query;
    std::vector<float> unit_key_cache;
    for (int round = 0; round < rounds; ++round) {
        const bool factor_change_round = round == 1;
        const bool update_factors = factor_change_round && explicit_factors;
        if (update_factors) {
            for (size_t channel = 0; channel < factors.size(); ++channel) {
                factors[channel] = channel % 3 == 0 ? 0.5f : channel % 3 == 1 ? 2.0f : 4.0f;
            }
            set_tensor_pair_bytes(cpu_backend, cpu.freq_factors, hrx_backend, hrx.freq_factors,
                                  factors.data(), factors.size() * sizeof(float));
        }
        if (round == 2) {
            for (int64_t token = 0; token < token_count; ++token) {
                positions[token] += static_cast<int32_t>(cache_row_count);
                cache_indices[token] = positions[token] % cache_row_count;
            }
            set_tensor_pair_bytes(cpu_backend, cpu.positions, hrx_backend, hrx.positions,
                                  positions.data(), positions.size() * sizeof(int32_t));
            set_tensor_pair_bytes(cpu_backend, cpu.key_cache_indices, hrx_backend, hrx.key_cache_indices,
                                  cache_indices.data(), cache_indices.size() * sizeof(int64_t));
            set_tensor_pair_bytes(cpu_backend, cpu.value_cache_indices, hrx_backend, hrx.value_cache_indices,
                                  cache_indices.data(), cache_indices.size() * sizeof(int64_t));
        }
        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx.query_output), get_f32_tensor(cpu_backend, cpu.query_output), 2.0f,
                      5.0e-2f);
        require_close(get_f32_tensor(hrx_backend, hrx.key_output), get_f32_tensor(cpu_backend, cpu.key_output), 2.0f,
                      5.0e-2f);
        require_close(get_f32_tensor(hrx_backend, hrx.value_output), get_f32_tensor(cpu_backend, cpu.value_output), 2.0f,
                      5.0e-2f);

        const auto actual_query = get_f32_tensor(hrx_backend, hrx.query_output);
        const auto actual_key_cache = get_f32_tensor(hrx_backend, hrx.key_cache);
        if (round == 0) {
            unit_query = actual_query;
            unit_key_cache = actual_key_cache;
        } else if (round == 1) {
            auto rotated = [](const std::vector<float> & base, int64_t row, int64_t head_count,
                              int64_t position, const std::vector<float> & divisors) {
                std::vector<float> expected = base;
                const float theta_step = std::pow(10000.0f, -2.0f / static_cast<float>(kQwenFlashHeadSize));
                for (int64_t head = 0; head < head_count; ++head) {
                    float theta = 1.0f;
                    for (int64_t channel = 0; channel < kQwenFlashHeadSize / 2; ++channel) {
                        const size_t low = static_cast<size_t>(row * head_count * kQwenFlashHeadSize +
                                                                head * kQwenFlashHeadSize + channel);
                        const size_t high = low + kQwenFlashHeadSize / 2;
                        const float angle = static_cast<float>(position) * theta *
                                            (1.0f / divisors[channel] - 1.0f);
                        expected[low] = base[low] * std::cos(angle) - base[high] * std::sin(angle);
                        expected[high] = base[low] * std::sin(angle) + base[high] * std::cos(angle);
                        theta *= theta_step;
                    }
                }
                return expected;
            };
            std::vector<float> expected_query = unit_query;
            std::vector<float> expected_key_cache = unit_key_cache;
            for (int64_t token = 0; token < token_count; ++token) {
                const auto query_row = rotated(unit_query, token, query_head_count, positions[token], factors);
                const auto key_row = rotated(unit_key_cache, cache_indices[token], key_value_head_count,
                                             positions[token], factors);
                const size_t query_offset = static_cast<size_t>(token * query_size);
                const size_t key_offset = static_cast<size_t>(cache_indices[token] * key_value_size);
                std::copy_n(query_row.begin() + query_offset, query_size, expected_query.begin() + query_offset);
                std::copy_n(key_row.begin() + key_offset, key_value_size,
                            expected_key_cache.begin() + key_offset);
            }
            float maximum_rotation_change = 0.0f;
            for (size_t i = 0; i < expected_query.size(); ++i) {
                maximum_rotation_change = std::max(maximum_rotation_change,
                                                   std::abs(expected_query[i] - unit_query[i]));
            }
            REQUIRE(maximum_rotation_change > 0.1f);
            require_close(actual_query, expected_query, 5.0e-3f, 5.0e-3f);
            require_close(actual_key_cache, expected_key_cache, 1.0e-2f, 1.0e-2f);
        }

        if (explicit_factors) {
            std::vector<float> actual_factors(factors.size());
            ggml_backend_tensor_get(hrx.freq_factors, actual_factors.data(), 0,
                                    actual_factors.size() * sizeof(float));
            REQUIRE(actual_factors == factors);
        }
        if (round == 2) {
            std::vector<int32_t> actual_positions(positions.size());
            std::vector<int64_t> actual_key_indices(cache_indices.size());
            std::vector<int64_t> actual_value_indices(cache_indices.size());
            ggml_backend_tensor_get(hrx.positions, actual_positions.data(), 0,
                                    actual_positions.size() * sizeof(int32_t));
            ggml_backend_tensor_get(hrx.key_cache_indices, actual_key_indices.data(), 0,
                                    actual_key_indices.size() * sizeof(int64_t));
            ggml_backend_tensor_get(hrx.value_cache_indices, actual_value_indices.data(), 0,
                                    actual_value_indices.size() * sizeof(int64_t));
            REQUIRE(actual_positions == positions);
            REQUIRE(actual_key_indices == cache_indices);
            REQUIRE(actual_value_indices == cache_indices);
        }
        ggml_backend_hrx_cache_stats stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
        if (round == 0) {
            first_stats = stats;
        } else {
            REQUIRE(stats.prepared_program_builds == first_stats.prepared_program_builds);
            REQUIRE(stats.graph_program_builds == first_stats.graph_program_builds);
            REQUIRE(stats.graph_program_hits > first_stats.graph_program_hits);
            REQUIRE(stats.weight_materializations == first_stats.weight_materializations);
            REQUIRE(stats.weight_live_bytes == first_stats.weight_live_bytes);
        }
        REQUIRE(stats.weight_duplicate_warnings == 0);
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
    return { unit_query, unit_key_cache };
}

static void run_attention_postprocess_metadata_reuse_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 32 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t token_count          = 2;
    constexpr int64_t query_head_count     = 4;
    constexpr int64_t key_value_head_count = 2;
    constexpr int64_t cache_row_count      = 8;
    constexpr int64_t query_size           = query_head_count * kQwenFlashHeadSize;
    constexpr int64_t key_value_size       = key_value_head_count * kQwenFlashHeadSize;
    AttentionPostprocessGraph cpu = build_attention_postprocess_graph(
        cpu_ctx, token_count, query_head_count, key_value_head_count, cache_row_count);
    AttentionPostprocessGraph hrx = build_attention_postprocess_graph(
        hrx_ctx, token_count, query_head_count, key_value_head_count, cache_row_count);
    ggml_tensor * cpu_flash = append_qwen_full_cache_flash_attention_consumer(
        cpu_ctx, cpu, token_count, query_head_count, key_value_head_count, cache_row_count);
    ggml_tensor * hrx_flash = append_qwen_full_cache_flash_attention_consumer(
        hrx_ctx, hrx, token_count, query_head_count, key_value_head_count, cache_row_count);
    ggml_set_output(cpu.query_output);
    ggml_set_output(hrx.query_output);

    auto hrx_query_buffer = allocate_test_weight(hrx_backend, hrx.query_weight);
    auto hrx_key_buffer   = allocate_test_weight(hrx_backend, hrx.key_weight);
    auto hrx_value_buffer = allocate_test_weight(hrx_backend, hrx.value_weight);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    // A stable graph UID exercises the cached execution contract across changing inputs.
    hrx_graph->uid = 4001;
    ggml_build_forward_expand(cpu_graph, cpu.query_output);
    ggml_build_forward_expand(cpu_graph, cpu.key_output);
    ggml_build_forward_expand(cpu_graph, cpu.value_output);
    ggml_build_forward_expand(hrx_graph, hrx.query_output);
    ggml_build_forward_expand(hrx_graph, hrx.key_output);
    ggml_build_forward_expand(hrx_graph, hrx.value_output);
    ggml_build_forward_expand(cpu_graph, cpu_flash);
    ggml_build_forward_expand(hrx_graph, hrx_flash);
    REQUIRE(ggml_backend_supports_op(hrx_backend, hrx_flash));
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { "qwen3_moe:qwen3_moe_attention_postprocess_f32_f16" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    initialize_attention_postprocess_data(cpu_backend, cpu, hrx_backend, hrx);
    // Keep factors fixed so each execution changes only caller attention metadata.
    const std::vector<float> factors(static_cast<size_t>(kQwenFlashHeadSize / 2), 1.0f);
    set_tensor_pair_bytes(cpu_backend, cpu.freq_factors, hrx_backend, hrx.freq_factors,
                          factors.data(), factors.size() * sizeof(float));
    std::vector<int32_t> positions(token_count);
    std::vector<int64_t> cache_indices(token_count);
    ggml_backend_hrx_cache_stats first_stats = {};
    for (int round = 0; round < 3; ++round) {
        std::vector<ggml_fp16_t> supplied_mask(token_count * cache_row_count, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t token = 0; token < token_count; ++token) {
            positions[token] = static_cast<int32_t>(6 + round * token_count + token);
            cache_indices[token] = positions[token] % cache_row_count;
            // A window of one retains exactly the current physical row, including after wrap.
            supplied_mask[token * cache_row_count + cache_indices[token]] = ggml_fp32_to_fp16(0.0f);
        }
        set_tensor_pair_bytes(cpu_backend, cpu.attention_mask, hrx_backend, hrx.attention_mask,
                              supplied_mask.data(), supplied_mask.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu.positions, hrx_backend, hrx.positions,
                              positions.data(), positions.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu.key_cache_indices, hrx_backend, hrx.key_cache_indices,
                              cache_indices.data(), cache_indices.size() * sizeof(int64_t));
        set_tensor_pair_bytes(cpu_backend, cpu.value_cache_indices, hrx_backend, hrx.value_cache_indices,
                              cache_indices.data(), cache_indices.size() * sizeof(int64_t));
        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx.query_output), get_f32_tensor(cpu_backend, cpu.query_output), 2.0f,
                      5.0e-2f);
        require_close(get_f32_tensor(hrx_backend, hrx.key_output), get_f32_tensor(cpu_backend, cpu.key_output), 2.0f,
                      5.0e-2f);
        require_close(get_f32_tensor(hrx_backend, hrx.value_output), get_f32_tensor(cpu_backend, cpu.value_output), 2.0f,
                      5.0e-2f);

        std::vector<float> actual_factors(factors.size());
        ggml_backend_tensor_get(hrx.freq_factors, actual_factors.data(), 0,
                                actual_factors.size() * sizeof(float));
        REQUIRE(actual_factors == factors);

        std::vector<int32_t> actual_positions(positions.size());
        std::vector<int64_t> actual_key_indices(cache_indices.size());
        std::vector<int64_t> actual_value_indices(cache_indices.size());
        ggml_backend_tensor_get(hrx.positions, actual_positions.data(), 0,
                                actual_positions.size() * sizeof(int32_t));
        ggml_backend_tensor_get(hrx.key_cache_indices, actual_key_indices.data(), 0,
                                actual_key_indices.size() * sizeof(int64_t));
        ggml_backend_tensor_get(hrx.value_cache_indices, actual_value_indices.data(), 0,
                                actual_value_indices.size() * sizeof(int64_t));
        REQUIRE(actual_positions == positions);
        REQUIRE(actual_key_indices == cache_indices);
        REQUIRE(actual_value_indices == cache_indices);

        std::vector<ggml_fp16_t> actual_mask(supplied_mask.size());
        ggml_backend_tensor_get(hrx.attention_mask, actual_mask.data(), 0,
                                actual_mask.size() * sizeof(ggml_fp16_t));
        REQUIRE(actual_mask == supplied_mask);

        const auto cached_values = get_f32_tensor(hrx_backend, hrx.value_cache);
        std::vector<float> expected(token_count * query_size);
        for (int64_t token = 0; token < token_count; ++token) {
            for (int64_t head = 0; head < query_head_count; ++head) {
                const int64_t value_head = head / (query_head_count / key_value_head_count);
                for (int64_t channel = 0; channel < kQwenFlashHeadSize; ++channel) {
                    expected[token * query_size + head * kQwenFlashHeadSize + channel] =
                        cached_values[cache_indices[token] * key_value_size +
                                      value_head * kQwenFlashHeadSize + channel];
                }
            }
        }
        require_close(get_f32_tensor(hrx_backend, hrx_flash), expected, 2.0e-3f, 1.0e-3f);
        ggml_backend_hrx_cache_stats stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
        if (round == 0) {
            first_stats = stats;
        } else {
            REQUIRE(stats.prepared_program_builds == first_stats.prepared_program_builds);
            REQUIRE(stats.graph_program_builds == first_stats.graph_program_builds);
            REQUIRE(stats.graph_program_hits > first_stats.graph_program_hits);
        }
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_routed_moe_cpu_reference_case(ggml_type down_weight_type, bool include_next_rmsnorm) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 64 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    RoutedMoeGraph cpu = build_routed_moe_graph(cpu_ctx, down_weight_type, include_next_rmsnorm);
    RoutedMoeGraph hrx = build_routed_moe_graph(hrx_ctx, down_weight_type, include_next_rmsnorm);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu.output);
    ggml_build_forward_expand(hrx_graph, hrx.output);

    std::vector<std::string> expected = {
        "qwen3_moe:qwen3_moe_router_top8_f32",
        "loom_libs:ggml_moe_build_expert_table",
        "loom_libs:ggml_moe_build_expert_partition_table",
        "loom_libs:ggml_mul_mat_id_swiglu_f16_f16_wmma",
        "loom_libs:ggml_mul_mat_id_f16_f16_wmma",
        include_next_rmsnorm ? "qwen3_moe:qwen3_moe_routed_down_weighted_reduce_next_rmsnorm_f32" :
                               "qwen3_moe:qwen3_moe_routed_down_weighted_reduce_f16_f32",
    };
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), expected);

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> logits = make_router_logits(1);
    const std::vector<float> input  = make_pattern_f32(kQwenHiddenSize, 15, 0.01f);
    const std::vector<float> hidden = make_pattern_f32(kQwenHiddenSize, 16, 0.02f);
    set_tensor_pair_bytes(cpu_backend, cpu.logits, hrx_backend, hrx.logits, logits.data(),
                          logits.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.input, hrx_backend, hrx.input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.hidden_state, hrx_backend, hrx.hidden_state, hidden.data(),
                          hidden.size() * sizeof(float));
    if (include_next_rmsnorm) {
        const std::vector<float> norm = make_weight(kQwenHiddenSize);
        set_tensor_pair_bytes(cpu_backend, cpu.norm_weight, hrx_backend, hrx.norm_weight, norm.data(),
                              norm.size() * sizeof(float));
    }

    {
        const std::vector<uint8_t> gate =
            make_quantized_rows(GGML_TYPE_Q4_K, kQwenHiddenSize, kQwenMoeIntermediate * kQwenRouterExpertCount, 17);
        set_tensor_pair_bytes(cpu_backend, cpu.gate_weight, hrx_backend, hrx.gate_weight, gate.data(), gate.size());
    }
    {
        const std::vector<uint8_t> up =
            make_quantized_rows(GGML_TYPE_Q4_K, kQwenHiddenSize, kQwenMoeIntermediate * kQwenRouterExpertCount, 18);
        set_tensor_pair_bytes(cpu_backend, cpu.up_weight, hrx_backend, hrx.up_weight, up.data(), up.size());
    }
    {
        const std::vector<uint8_t> down =
            make_quantized_rows(down_weight_type, kQwenMoeIntermediate, kQwenHiddenSize * kQwenRouterExpertCount, 19);
        set_tensor_pair_bytes(cpu_backend, cpu.down_weight, hrx_backend, hrx.down_weight, down.data(), down.size());
    }

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx.output), get_f32_tensor(cpu_backend, cpu.output), 2.5f, 1.0e-1f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_routed_pair_cpu_reference_case(ggml_type gate_type, ggml_type up_type, int64_t token_count,
                                               bool standalone = false) {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 128;
    constexpr int64_t expert_count = 4;
    constexpr int64_t route_count = 2;

    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = 8 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    struct RoutedPairGraph {
        ggml_tensor * gate_weight;
        ggml_tensor * up_weight;
        ggml_tensor * input;
        ggml_tensor * route_ids;
        ggml_tensor * output;
    };
    auto build = [=](ggml_context * ctx) {
        RoutedPairGraph graph = {};
        graph.gate_weight = ggml_new_tensor_3d(ctx, gate_type, input_size, output_size, expert_count);
        graph.up_weight = ggml_new_tensor_3d(ctx, up_type, input_size, output_size, expert_count);
        graph.input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_size, 1, token_count);
        graph.route_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, route_count, token_count);
        REQUIRE(graph.gate_weight != nullptr);
        REQUIRE(graph.up_weight != nullptr);
        REQUIRE(graph.input != nullptr);
        REQUIRE(graph.route_ids != nullptr);
        ggml_tensor * gate = ggml_mul_mat_id(ctx, graph.gate_weight, graph.input, graph.route_ids);
        if (standalone) {
            graph.output = gate;
            REQUIRE(graph.output != nullptr);
            return graph;
        }
        ggml_tensor * up = ggml_mul_mat_id(ctx, graph.up_weight, graph.input, graph.route_ids);
        REQUIRE(gate != nullptr);
        REQUIRE(up != nullptr);
        graph.output = ggml_glu_split(ctx, gate, up, GGML_GLU_OP_SWIGLU);
        REQUIRE(graph.output != nullptr);
        return graph;
    };
    const RoutedPairGraph cpu = build(cpu_ctx);
    const RoutedPairGraph hrx = build(hrx_ctx);
    auto hrx_gate_buffer = allocate_test_weight(hrx_backend, hrx.gate_weight);
    auto hrx_up_buffer = allocate_test_weight(hrx_backend, hrx.up_weight);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu.output);
    ggml_build_forward_expand(hrx_graph, hrx.output);
    const char * expected_kernel = token_count <= 5 ?
                                       "loom_libs:ggml_mul_mat_id_skinny_pair_input_f32_swiglu_publish_f32" :
                                       "loom_libs:ggml_mul_mat_id_tiled_pair_input_f32_swiglu_publish_f32";
    if (standalone) {
        expected_kernel = token_count <= 5 ? "loom_libs:ggml_mul_mat_id_skinny_input_f32_publish_f32" :
                                             "loom_libs:ggml_mul_mat_id_tiled_input_f32_publish_f32";
    }
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { expected_kernel });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const int64_t row_count = output_size * expert_count;
    const std::vector<uint8_t> gate_weight = make_matmul_weight_bytes(gate_type, input_size, row_count, 6);
    const std::vector<uint8_t> up_weight = make_matmul_weight_bytes(up_type, input_size, row_count, 11);
    const std::vector<float> input = make_pattern_f32(input_size * token_count, 7, 0.1f);
    std::vector<int32_t> route_ids(static_cast<size_t>(route_count * token_count));
    for (int64_t token = 0; token < token_count; ++token) {
        route_ids[static_cast<size_t>(route_count * token)] = static_cast<int32_t>(token % expert_count);
        route_ids[static_cast<size_t>(route_count * token + 1)] = static_cast<int32_t>((token + 1) % expert_count);
    }
    set_tensor_pair_bytes(cpu_backend, cpu.gate_weight, hrx_backend, hrx.gate_weight, gate_weight.data(),
                          gate_weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu.up_weight, hrx_backend, hrx.up_weight, up_weight.data(), up_weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu.input, hrx_backend, hrx.input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.route_ids, hrx_backend, hrx.route_ids, route_ids.data(),
                          route_ids.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    const std::vector<float> expected = get_f32_tensor(cpu_backend, cpu.output);
    const std::vector<float> actual = get_f32_tensor(hrx_backend, hrx.output);
    REQUIRE(actual.size() == expected.size());
    double squared_error_sum = 0.0;
    double reference_energy = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        REQUIRE(std::isfinite(actual[i]));
        REQUIRE(std::isfinite(expected[i]));
        const double difference = static_cast<double>(actual[i]) - expected[i];
        squared_error_sum += difference * difference;
        reference_energy += static_cast<double>(expected[i]) * expected[i];
    }
    REQUIRE(reference_energy > 1.0e-6);
    const double normalized_mean_squared_error = squared_error_sum / reference_energy;
    std::fprintf(stderr, "routed pair gate=%s up=%s tokens=%" PRId64 " NMSE=%g\n", ggml_type_name(gate_type),
                 ggml_type_name(up_type), token_count, normalized_mean_squared_error);
    REQUIRE(normalized_mean_squared_error <= 5.0e-4);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

struct DecodeRoutedWeightTypes {
    ggml_type down;
    ggml_type gate = GGML_TYPE_Q4_K;
    ggml_type up   = GGML_TYPE_Q4_K;
};

static void run_decode_routed_moe_scheduling_case(DecodeRoutedWeightTypes weights, bool alias_gate_input = false,
                                                bool final_projection = false, bool observable_down = false,
                                                bool observable_residual_input = false, bool duplicate_route = false,
                                                bool alias_residual_input = false) {
    ggml_init_params params = {};
    params.mem_size         = 128 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * hidden_state     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, 1);
    ggml_tensor * attention_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
    REQUIRE(hidden_state != nullptr);
    REQUIRE(attention_weight != nullptr);
    ggml_tensor * attention_rms = ggml_rms_norm(ctx, hidden_state, kQwenRmsNormEps);
    REQUIRE(attention_rms != nullptr);
    ggml_tensor * attention_prepared = ggml_mul(ctx, attention_rms, attention_weight);
    REQUIRE(attention_prepared != nullptr);
    ggml_tensor * moe_input = attention_prepared;
    if (alias_gate_input) {
        moe_input = ggml_reshape_2d(ctx, attention_prepared, kQwenHiddenSize, 1);
        REQUIRE(moe_input != nullptr);
    }

    ggml_tensor * router_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, kQwenRouterExpertCount);
    REQUIRE(router_weight != nullptr);
    ggml_tensor * logits = ggml_mul_mat(ctx, router_weight, attention_prepared);
    REQUIRE(logits != nullptr);
    ggml_tensor * route_ids     = nullptr;
    ggml_tensor * route_weights = build_qwen_router_top8_graph(ctx, logits, &route_ids);
    REQUIRE(route_ids != nullptr);
    REQUIRE(route_weights != nullptr);

    ggml_tensor * gate_weight =
        ggml_new_tensor_3d(ctx, weights.gate, kQwenHiddenSize, kQwenMoeIntermediate, kQwenRouterExpertCount);
    ggml_tensor * up_weight =
        ggml_new_tensor_3d(ctx, weights.up, kQwenHiddenSize, kQwenMoeIntermediate, kQwenRouterExpertCount);
    ggml_tensor * down_weight =
        ggml_new_tensor_3d(ctx, weights.down, kQwenMoeIntermediate, kQwenHiddenSize, kQwenRouterExpertCount);
    REQUIRE(gate_weight != nullptr);
    REQUIRE(up_weight != nullptr);
    REQUIRE(down_weight != nullptr);

    ggml_tensor * gate = ggml_mul_mat_id(ctx, gate_weight, moe_input, route_ids);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, up_weight, moe_input, route_ids);
    REQUIRE(gate != nullptr);
    REQUIRE(up != nullptr);
    ggml_tensor * glu = ggml_glu_split(ctx, gate, up, GGML_GLU_OP_SWIGLU);
    REQUIRE(glu != nullptr);
    ggml_tensor * down = ggml_mul_mat_id(ctx, down_weight, glu, route_ids);
    REQUIRE(down != nullptr);
    ggml_tensor * weighted = ggml_mul(ctx, down, route_weights);
    REQUIRE(weighted != nullptr);

    std::vector<ggml_tensor *> route_views;
    route_views.reserve(kQwenRouterRouteCount);
    for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
        ggml_tensor * view = ggml_view_2d(ctx, weighted, kQwenHiddenSize, 1, weighted->nb[2],
                                          static_cast<size_t>(duplicate_route && route == kQwenRouterRouteCount - 1 ? 0 : route) * weighted->nb[1]);
        REQUIRE(view != nullptr);
        route_views.push_back(view);
    }

    ggml_tensor * reduced = route_views.front();
    for (size_t i = 1; i < route_views.size(); ++i) {
        reduced = ggml_add(ctx, reduced, route_views[i]);
        REQUIRE(reduced != nullptr);
    }
    ggml_tensor * residual_input = hidden_state;
    if (alias_residual_input) {
        residual_input = ggml_view_2d(ctx, hidden_state, kQwenHiddenSize, 1, hidden_state->nb[1], 0);
    }
    ggml_tensor * residual = ggml_add(ctx, residual_input, reduced);
    REQUIRE(residual != nullptr);
    ggml_tensor * next_norm_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
    REQUIRE(next_norm_weight != nullptr);
    ggml_tensor * next_rms = ggml_rms_norm(ctx, residual, kQwenRmsNormEps);
    REQUIRE(next_rms != nullptr);
    ggml_tensor * output = ggml_mul(ctx, next_rms, next_norm_weight);
    REQUIRE(output != nullptr);
    if (observable_down) {
        ggml_set_output(down);
    }
    if (observable_residual_input) {
        ggml_set_output(hidden_state);
    }
    if (final_projection) {
        ggml_set_output(output);
    }
    ggml_tensor * next_weight = ggml_new_tensor_2d(ctx, final_projection ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_K,
                                                 kQwenHiddenSize, final_projection ? 151936 : kQwenHiddenSize);
    ggml_tensor * next_output = ggml_mul_mat(ctx, next_weight, output);
    REQUIRE(next_weight != nullptr);
    REQUIRE(next_output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, next_output);

    std::vector<std::string> expected = {
        "qwen3_moe:qwen3_moe_rmsnorm_f32_quantize_q8_1_x4",
        "qwen3_moe:qwen3_moe_router_projection_top8_fused_decode_f32",
        weights.down == GGML_TYPE_Q4_K ? "loom_libs:ggml_mul_mat_id_vector_pair_binary_publish_q8" :
                                             "loom_libs:ggml_mul_mat_id_vector_pair_binary_publish_f32",
        weights.down == GGML_TYPE_Q4_K ? "loom_libs:ggml_mul_mat_id_vector_weighted_wave32_publish_q8" :
                                             "loom_libs:ggml_mul_mat_id_vector_weighted_wave64_publish_q8",
    };
    if (final_projection) {
        const std::vector<std::string> kernels = scheduled_kernel_sequence(graph);
        const bool should_fuse = !observable_down && !observable_residual_input && !duplicate_route;
        const std::string fused = "loom_libs:ggml_mul_mat_id_vector_weighted_wave64_publish_f32";
        REQUIRE((std::find(kernels.begin(), kernels.end(), fused) != kernels.end()) == should_fuse);
        if (should_fuse) {
            require_kernel_subsequence(kernels, { fused, "qwen3_moe:qwen3_moe_rmsnorm_f32_quantize_q8_1_x4" });
        }
    } else if (weights.gate == GGML_TYPE_Q4_K && weights.up == GGML_TYPE_Q4_K) {
        require_kernel_subsequence(scheduled_kernel_sequence(graph), expected);
    } else {
        require_kernel_subsequence(scheduled_kernel_sequence(graph),
                                   { "loom_libs:ggml_mul_mat_id_skinny_pair_input_f32_swiglu_publish_f32" });
    }
    ggml_free(ctx);
}

static void run_decode_attention_qkv_scheduling_case(bool key_alias = false) {
    ggml_init_params params = {};
    params.mem_size         = 128 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    AttentionPostprocessGraph graph = build_decode_attention_qkv_graph(ctx, GGML_TYPE_Q6_K, key_alias);
    ggml_tensor * flash = append_qwen_full_cache_flash_attention_consumer(ctx, graph, 1, 32, 4, 1024);
    ggml_cgraph *             cgraph = ggml_new_graph(ctx);
    REQUIRE(cgraph != nullptr);
    ggml_build_forward_expand(cgraph, graph.query_output);
    ggml_build_forward_expand(cgraph, graph.key_output);
    ggml_build_forward_expand(cgraph, graph.value_output);
    ggml_build_forward_expand(cgraph, flash);

    require_kernel_subsequence(scheduled_kernel_sequence(cgraph),
                               { "qwen3_moe:qwen3_moe_rmsnorm_f32_quantize_q8_1_x4",
                                 "qwen3_moe:qwen3_moe_attention_qkv_postprocess_fused_decode" });
    auto imported = ggml::hrx::import_ggml_graph(*cgraph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
    REQUIRE(scheduler.plan().initialization_dispatches.empty());
    if (key_alias) {
        for (const char * architecture : { "gfx1100", "gfx1151" }) {
            require_weight_layout(cgraph, { graph.query_weight, graph.key_weight, graph.value_weight },
                                  ggml::hrx::kNativeWeightLayout, { architecture, true },
                                  "qwen3_moe:qwen3_moe_attention_qkv_postprocess_fused_decode", 1);
        }
    }
    ggml_free(ctx);
}

struct SsmConvPrefillGraph {
    ggml_context * ctx = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * weight = nullptr;
    ggml_tensor * pool = nullptr;
    ggml_tensor * initial = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * filter = nullptr;
    ggml_tensor * output = nullptr;
    ggml_tensor * projection = nullptr;
    ggml_tensor * cache = nullptr;
    ggml_cgraph * graph = nullptr;
};

static SsmConvPrefillGraph make_ssm_conv_prefill_graph(ggml_type type,
                                                       int64_t   k,
                                                       int64_t   n,
                                                       bool      expose,
                                                       bool      gathered,
                                                       bool      clear_state) {
    ggml_init_params params = {};
    params.mem_size = 32 * 1024 * 1024;
    params.no_alloc = true;
    SsmConvPrefillGraph c;
    c.ctx = ggml_init(params);
    REQUIRE(c.ctx != nullptr);
    c.input = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, k, 512);
    c.weight = ggml_new_tensor_2d(c.ctx, type, k, n);
    c.pool = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 3 * n, 2);
    c.initial = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 3, n, 1);
    c.ids = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, 1);
    c.filter = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 4, n);
    c.graph = ggml_new_graph(c.ctx);
    auto state = c.initial;
    if (gathered) {
        if (clear_state) {
            auto row = ggml_view_2d(c.ctx, c.pool, 3 * n, 1, c.pool->nb[1], 0);
            ggml_build_forward_expand(c.graph, ggml_scale_inplace(c.ctx, row, 0.0f));
        }
        state = ggml_get_rows(c.ctx, c.pool, c.ids);
        ggml_build_forward_expand(c.graph, state);
        state = ggml_reshape_3d(c.ctx, state, 3, n, 1);
    }
    auto raw = ggml_mul_mat(c.ctx, c.weight, c.input);
    c.projection = raw;
    auto x = ggml_reshape_3d(c.ctx, raw, n, 512, 1);
    auto window = ggml_concat(c.ctx, state, ggml_transpose(c.ctx, x), 0);
    auto tail = ggml_view_3d(c.ctx, window, 3, n, 1, window->nb[1], window->nb[2], 512 * sizeof(float));
    c.cache = ggml_view_2d(c.ctx, c.pool, 3 * n, 1, c.pool->nb[1], 0);
    ggml_build_forward_expand(c.graph, ggml_cpy(c.ctx, tail, c.cache));
    c.output = ggml_silu(c.ctx, ggml_ssm_conv(c.ctx, window, c.filter));
    ggml_set_output(c.output);
    ggml_build_forward_expand(c.graph, c.output);
    if (expose) {
        ggml_set_output(raw);
        ggml_build_forward_expand(c.graph, ggml_scale(c.ctx, raw, 0.5f));
    }
    return c;
}

static void require_ssm_conv_prefill_route(ggml_cgraph * graph, bool gathered, bool expect_fused,
                                          const ggml::hrx::DispatchTarget & target) {
    const auto sequence = scheduled_kernel_sequence(graph, target);
    const char * fused = gathered ? "loom_libs:ggml_mul_mat_quantized_f16_wmma_prefill_conv4_interior" :
                                    "loom_libs:ggml_mul_mat_quantized_f16_wmma_prefill_conv4";
    REQUIRE((std::find(sequence.begin(), sequence.end(), fused) != sequence.end()) == expect_fused);
    const bool needs_finish = gathered && expect_fused;
    if (needs_finish) {
        REQUIRE(std::find(sequence.begin(), sequence.end(), "loom_libs:llm_ssm_conv_dconv4_silu_prefill_finish_f32") !=
                sequence.end());
    }
}

static void run_qwen27_ssm_policy_route_case(ggml_type type, bool gathered) {
    auto graph = make_ssm_conv_prefill_graph(type, 256, 8192, false, gathered, false);
    for (const bool prefer_row64 : { false, true }) {
        require_ssm_conv_prefill_route(graph.graph, gathered, true, { "gfx1151", prefer_row64 });
        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph.graph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchScheduler scheduler;
        REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151", prefer_row64 }));
        const ggml::hrx::Value * weight = imported.graph.values().find_tensor(graph.weight);
        REQUIRE(weight != nullptr);
        size_t matched = 0;
        for (const auto & dispatch : scheduler.plan().dispatches) {
            for (const auto & binding : dispatch.bindings) {
                if (binding.value != weight->id) {
                    continue;
                }
                const bool q4_weight = type == GGML_TYPE_Q4_K;
                const bool q6_row64 = !q4_weight && prefer_row64;
                const char * expected_layout = q4_weight ? ggml::hrx::kQ4KPackedK256Row64Layout :
                    q6_row64 ? ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout : ggml::hrx::kNativeWeightLayout;
                REQUIRE(binding.layout == expected_layout);
                const auto format = dispatch.kernel.compile_parameters.find("ggml.mul_mat.weight_format");
                REQUIRE(format != dispatch.kernel.compile_parameters.end());
                REQUIRE(format->second == (q4_weight ? "44" : (q6_row64 ? "46" : "6")));
                ++matched;
            }
        }
        REQUIRE(matched == 1);
    }
    ggml_free(graph.ctx);
}

static void run_qwen27_matmul_policy_route_case(ggml_type type, int64_t tokens,
                                                int64_t k = 5120, int64_t n = 10240,
                                                const char * target = "gfx1151") {
    ggml_context * ctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
    REQUIRE(ctx != nullptr);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, type, k, n);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
    ggml_tensor * output = ggml_silu(ctx, ggml_mul_mat(ctx, weight, input));
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    for (const bool prefer_row64 : { false, true }) {
        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchScheduler scheduler;
        REQUIRE(scheduler.schedule_graph(imported.graph, { target, prefer_row64 }));
        const ggml::hrx::Value * source = imported.graph.values().find_tensor(weight);
        REQUIRE(source != nullptr);
        const char * row64 = type == GGML_TYPE_Q4_K ? ggml::hrx::kQ4KPackedK256Row64Layout :
                                                   ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout;
        // The existing Q4 prefill route already uses row64 with the policy off.
        const bool legacy_row64 = type == GGML_TYPE_Q4_K && tokens == 512;
        const char * expected = prefer_row64 || legacy_row64 ? row64 : ggml::hrx::kNativeWeightLayout;
        size_t matched = 0;
        for (const auto & dispatch : scheduler.plan().dispatches) {
            for (const auto & binding : dispatch.bindings) {
                if (binding.value == source->id) {
                    REQUIRE(binding.layout == expected);
                    const bool q6_weight = type == GGML_TYPE_Q6_K;
                    const bool short_prompt = tokens >= 64 && tokens < 128;
                    const bool short_q6 = q6_weight && short_prompt;
                    if (short_q6 && (prefer_row64 || tokens == 66)) {
                        const bool use_m64 = n == 1024 && (k == 1024 || k == 3072);
                        const char * expected_kernel = prefer_row64 ?
                            (use_m64 ? "loom_libs:ggml_mul_mat_q6_k_f32_wmma_prefill_m64_wave32" :
                                       "loom_libs:ggml_mul_mat_q6_k_f32_wmma_prefill_wave32") :
                            "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32";
                        REQUIRE(kernel_name_for_id(dispatch.kernel.kernel_id, target) == expected_kernel);
                    }
                    ++matched;
                }
            }
        }
        REQUIRE(matched == 1);
    }
    ggml_free(ctx);
}

static void run_decode_f32_route_case(ggml_type type, int64_t k, int64_t n,
                                           const char * expected_layout, const char * expected_format,
                                           const char * expected_kernel = "loom_libs:ggml_mul_mat_vector_f32_f32") {
    ggml_context * ctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
    REQUIRE(ctx != nullptr);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, type, k, n);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * projection = ggml_mul_mat(ctx, weight, input);
    ggml_tensor * output = ggml_scale(ctx, projection, 0.5f);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    for (const char * target : { "gfx1100", "gfx1151" }) {
        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        REQUIRE(imported.graph.has_index());
        const ggml::hrx::Value * projection_value = imported.graph.values().find_tensor(projection);
        const ggml::hrx::Value * source = imported.graph.values().find_tensor(weight);
        REQUIRE(projection_value != nullptr);
        REQUIRE(source != nullptr);
        REQUIRE(!imported.graph.index().consumers(projection_value->id).empty());
        ggml::hrx::DispatchScheduler scheduler;
        REQUIRE(scheduler.schedule_graph(imported.graph, { target, true }));
        size_t matched = 0;
        for (const auto & dispatch : scheduler.plan().dispatches) {
            for (const auto & binding : dispatch.bindings) {
                if (binding.value != source->id) {
                    continue;
                }
                REQUIRE(binding.layout == expected_layout);
                REQUIRE(kernel_name_for_id(dispatch.kernel.kernel_id, target) == expected_kernel);
                const auto format = dispatch.kernel.compile_parameters.find("ggml.matmul.vector.weight_format");
                if (expected_format != nullptr) {
                    REQUIRE(format != dispatch.kernel.compile_parameters.end());
                    REQUIRE(format->second == expected_format);
                } else {
                    REQUIRE(format == dispatch.kernel.compile_parameters.end());
                }
                REQUIRE(dispatch.kernel.compile_parameters.find("ggml.matmul.vector.activation_format") ==
                        dispatch.kernel.compile_parameters.end());
                ++matched;
            }
        }
        REQUIRE(matched == 1);
    }
    ggml_free(ctx);
}

// This terminal projection retains its specialized Q6 row64 reader with the row64 policy enabled.
static void run_gemma4_decode_terminal_q6_route_case() {
    ggml_context * ctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
    REQUIRE(ctx != nullptr);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 15360, 3840);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 15360, 1);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ggml_mul_mat(ctx, weight, input));
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151", true }));
    const ggml::hrx::Value * source = imported.graph.values().find_tensor(weight);
    REQUIRE(source != nullptr);
    size_t matched = 0;
    for (const auto & dispatch : scheduler.plan().dispatches) {
        for (const auto & binding : dispatch.bindings) {
            if (binding.value != source->id) {
                continue;
            }
            REQUIRE(binding.layout == ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout);
            REQUIRE(kernel_name_for_id(dispatch.kernel.kernel_id) ==
                    "loom_libs:ggml_mul_mat_vector_q6_f32_f32");
            const auto storage = dispatch.kernel.compile_parameters.find("ggml.matmul.vector.q6_storage");
            REQUIRE(storage != dispatch.kernel.compile_parameters.end());
            REQUIRE(storage->second == "0");
            ++matched;
        }
    }
    REQUIRE(matched == 1);
    ggml_free(ctx);
}

// Dequantize original GGUF weight rows and check sampled scalar dot products
// without activation quantization, independently of the GPU's weight layout.
static void require_f32_dot_reference(ggml_type type, const std::vector<uint8_t> & weights,
                                      const std::vector<float> & input, const std::vector<float> & observed,
                                      int64_t k, int64_t n, const std::vector<int64_t> & rows,
                                      const std::vector<int64_t> & tokens, const char * label,
                                      bool silu_output = false, float absolute_tolerance = 0.02f) {
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    REQUIRE(traits != nullptr && traits->to_float != nullptr);
    const size_t row_bytes = ggml_row_size(type, k);
    std::vector<float> dequantized(static_cast<size_t>(k));
    std::vector<float> observed_samples;
    std::vector<float> reference_samples;
    for (int64_t row : rows) {
        traits->to_float(weights.data() + static_cast<size_t>(row) * row_bytes, dequantized.data(), k);
        for (int64_t token : tokens) {
            double reference = 0.0;
            for (int64_t column = 0; column < k; ++column) {
                reference += static_cast<double>(dequantized[static_cast<size_t>(column)]) *
                             static_cast<double>(input[static_cast<size_t>(token * k + column)]);
            }
            if (silu_output) {
                reference = reference / (1.0 + std::exp(-reference));
            }
            observed_samples.push_back(observed[static_cast<size_t>(token * n + row)]);
            reference_samples.push_back(static_cast<float>(reference));
        }
    }
    double squared_error = 0.0;
    double squared_reference = 0.0;
    double maximum_error = 0.0;
    for (size_t i = 0; i < observed_samples.size(); ++i) {
        const double difference = static_cast<double>(observed_samples[i]) - reference_samples[i];
        squared_error += difference * difference;
        squared_reference += static_cast<double>(reference_samples[i]) * reference_samples[i];
        maximum_error = std::max(maximum_error, std::fabs(difference));
    }
    REQUIRE(squared_reference > 0.0);
    const double relative_l2 = std::sqrt(squared_error / squared_reference);
    std::fprintf(stderr, "%s %s F32 dot reference: relative_l2=%g max_abs=%g samples=%zu\n",
                 label, ggml_type_name(type), relative_l2, maximum_error, observed_samples.size());
    REQUIRE(relative_l2 <= 0.01);
    require_close(observed_samples, reference_samples, absolute_tolerance, 0.02f);
}

static std::vector<float> run_dense_matmul_f32_reference_case(ggml_type type, int64_t tokens, int64_t k = 512,
                                                               int64_t n = 128, bool prefer_row64 = true,
                                                               bool check_reference = true) {
    auto backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    set_test_row64_policy(backend, prefer_row64);
    auto * backend_state = static_cast<ggml_backend_hrx_context *>(backend->context);
    REQUIRE(backend_state != nullptr && backend_state->device != nullptr);
    const std::string architecture = backend_state->device->architecture;

    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    REQUIRE(ctx != nullptr);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, type, k, n);
    ggml_tensor * activation = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
    ggml_tensor * projection = ggml_mul_mat(ctx, weight, activation);
    ggml_tensor * output = ggml_silu(ctx, projection);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { architecture, prefer_row64 }));
    const ggml::hrx::Value * source = imported.graph.values().find_tensor(weight);
    REQUIRE(source != nullptr);
    const char * expected_layout = !prefer_row64 ? ggml::hrx::kNativeWeightLayout :
        type == GGML_TYPE_Q4_K ? ggml::hrx::kQ4KPackedK256Row64Layout :
                                                              ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout;
    const bool q6_weight = type == GGML_TYPE_Q6_K;
    const bool short_minimum = tokens >= 64;
    const bool short_maximum = tokens < 128;
    const bool short_q6 = prefer_row64 && q6_weight && short_minimum && short_maximum;
    const bool prefill_minimum = tokens >= 128;
    const bool prefill_aligned = tokens % 128 == 0;
    const bool aligned_prefill = prefill_minimum && prefill_aligned;
    const bool aligned_q6_prefill = q6_weight && aligned_prefill;
    const bool short_m64 = short_q6 && n == 1024 && (k == 1024 || k == 3072);
    const char * expected_kernel = tokens == 1 ? "loom_libs:ggml_mul_mat_vector_f32_f32" :
        short_m64 ? "loom_libs:ggml_mul_mat_q6_k_f32_wmma_prefill_m64_wave32" :
        short_q6 ? "loom_libs:ggml_mul_mat_q6_k_f32_wmma_prefill_wave32" :
        aligned_q6_prefill ? "loom_libs:ggml_mul_mat_q6_k_f16_wmma_prefill_wave32" :
        tokens % 32 == 0 ? "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32_aligned" :
        "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32";
    size_t matched = 0;
    for (const auto & dispatch : scheduler.plan().dispatches) {
        for (const auto & binding : dispatch.bindings) {
            if (binding.value != source->id) {
                continue;
            }
            REQUIRE(binding.layout == expected_layout);
            REQUIRE(kernel_name_for_id(dispatch.kernel.kernel_id, architecture) == expected_kernel);
            ++matched;
        }
    }
    REQUIRE(matched == 1);

    std::vector<uint8_t> weights = make_matmul_weight_bytes(type, k, n, 6);
    auto weight_buffer = import_test_weight(backend, weight, weights);
    ggml_backend_buffer_t graph_buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(graph_buffer != nullptr);
    const std::vector<float> input = make_pattern_f32(k * tokens, 7, 0.0625f);
    set_tensor_bytes(backend, activation, input.data(), input.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    const auto observed = get_f32_tensor(backend, output);
    if (check_reference) {
        std::vector<int64_t> rows;
        for (int64_t row = 0; row < n; ++row) {
            rows.push_back(row);
        }
        const std::vector<int64_t> sample_tokens = tokens == 1 ? std::vector<int64_t>{ 0 } :
                                                                   std::vector<int64_t>{ 0, 21, 43, tokens - 1 };
        require_f32_dot_reference(type, weights, input, observed, k, n, rows, sample_tokens,
                                  tokens == 1 ? "vector" : short_q6 ? "short-prefill" : "tiled", true);
    }
    ggml_backend_hrx_cache_stats stats = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &stats));
    REQUIRE(stats.weight_duplicate_warnings == 0);
    REQUIRE(stats.weight_materializations == 1);
    ggml_backend_buffer_free(graph_buffer);
    weight_buffer.reset();
    ggml_free(ctx);
    ggml_backend_free(backend);
    return observed;
}

static void run_ssm_conv_prefill_recurrent_case(ggml_type type, bool gathered, bool clear_state,
                                                int64_t k = 256,
                                                TestWeightSource weight_source = TestWeightSource::Uploaded,
                                                bool prefer_row64 = false) {
    const int64_t n = 8192;
    auto backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    set_test_row64_policy(backend, prefer_row64);
    const auto target = test_dispatch_target(backend);
    auto a = make_ssm_conv_prefill_graph(type, k, n, false, gathered, clear_state);
    auto b = make_ssm_conv_prefill_graph(type, k, n, true, gathered, clear_state);
    auto weights = make_matmul_weight_bytes(type, k, n, 6);
    auto weights_copy = weights;
    auto aw = prepare_test_weight(backend, a.weight, weights, weight_source);
    auto bw = prepare_test_weight(backend, b.weight, weights_copy, weight_source);
    // Q4's fused SSM kernel requires row64 weights even with the preference off.
    // Uploaded weights cannot be repacked, so they exercise the unfused fallback.
    const bool native_fused_reader = type == GGML_TYPE_Q6_K;
    const bool repackable_source = weight_source == TestWeightSource::Imported;
    const bool expect_fused = native_fused_reader || repackable_source;
    require_ssm_conv_prefill_route(a.graph, gathered, expect_fused, target);
    require_ssm_conv_prefill_route(b.graph, gathered, false, target);
    auto ab = ggml_backend_alloc_ctx_tensors(a.ctx, backend);
    auto bb = ggml_backend_alloc_ctx_tensors(b.ctx, backend);
    REQUIRE(ab != nullptr && bb != nullptr);
    const auto filters = make_pattern_f32(4 * n, 11, 0.0625f);
    const auto states = make_pattern_f32(6 * n, 17, 0.03125f);
    set_tensor_pair_bytes(backend, a.filter, backend, b.filter, filters.data(), filters.size() * sizeof(float));
    set_tensor_pair_bytes(backend, a.pool, backend, b.pool, states.data(), states.size() * sizeof(float));
    set_tensor_pair_bytes(backend, a.initial, backend, b.initial, states.data(), 3 * n * sizeof(float));
    for (int round = 0; round < 5; ++round) {
        const int32_t id = round % 2;
        set_tensor_pair_bytes(backend, a.ids, backend, b.ids, &id, sizeof(id));
        const auto input = make_pattern_f32(k * 512, 7 + round, 0.0625f);
        set_tensor_pair_bytes(backend, a.input, backend, b.input, input.data(), input.size() * sizeof(float));
        REQUIRE(ggml_backend_graph_compute(backend, a.graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(backend, b.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        const auto actual = get_f32_tensor(backend, a.output);
        const auto expected = get_f32_tensor(backend, b.output);
        require_close(get_f32_tensor(backend, a.cache), get_f32_tensor(backend, b.cache), 0.0f, 0.0f);
        require_close(actual, expected, 0.0f, 0.0f);
        if (round == 0) {
            const auto projection = get_f32_tensor(backend, b.projection);
            std::vector<int64_t> rows;
            for (int64_t row = 0; row < 64; ++row) {
                rows.push_back(row);
            }
            rows.push_back(4095);
            rows.push_back(8191);
            // The native Q4 fallback quantizes activations to Q8. Allow absolute
            // error near cancellation for every source, retaining the 1% L2 bound.
            require_f32_dot_reference(type, weights, input, projection, k, n, rows,
                                      { 0, 127, 255, 511 }, "SSM", false, 0.03f);
        }
    }
    require_weight_cache_stats(backend, weight_source, 2);
    ggml_backend_buffer_free(ab);
    ggml_backend_buffer_free(bb);
    aw.reset();
    bw.reset();
    ggml_free(a.ctx);
    ggml_free(b.ctx);
    ggml_backend_free(backend);
}

static void run_vector_output_capacity_experiment() {
    constexpr int64_t kSmallVectorInputSize = 256;
    constexpr int64_t kAboveOldOutputSize   = 262208;
    constexpr int64_t kLiftedOutputSize     = 524288;

    run_dense_matmul_cpu_reference_case(GGML_TYPE_F32, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, kAboveOldOutputSize,
                                        kSmallVectorInputSize);
    run_dense_matmul_unary_cpu_reference_case(GGML_TYPE_F32, "loom_libs:ggml_mul_mat_vector_f32_f32", 1,
                                              kAboveOldOutputSize, kSmallVectorInputSize);
    run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16, "loom_libs:ggml_mul_mat_vector_bias_residual_f32_f32", 1,
                                                kAboveOldOutputSize, true, false, false, kSmallVectorInputSize);
    run_dense_matmul_cpu_reference_case(GGML_TYPE_F16, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, kLiftedOutputSize,
                                        kSmallVectorInputSize);
}

static void run_vector_postops_cpu_reference_case() {
    constexpr int64_t kVectorInputSize  = 256;
    constexpr int64_t kVectorOutputSize = 256;

    run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16, "loom_libs:ggml_mul_mat_vector_bias_residual_f32_f32", 1,
                                                kVectorOutputSize, true, false, false, kVectorInputSize);
    run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16, "loom_libs:ggml_mul_mat_vector_bias_residual_f32_f32", 1,
                                                kVectorOutputSize, true, true, false, kVectorInputSize);
}

static const char * glu_op_name(ggml_glu_op op) {
    switch (op) {
        case GGML_GLU_OP_REGLU:
            return "reglu";
        case GGML_GLU_OP_GEGLU:
            return "geglu";
        case GGML_GLU_OP_SWIGLU:
            return "swiglu";
        case GGML_GLU_OP_SWIGLU_OAI:
            return "swiglu_oai";
        case GGML_GLU_OP_SWIGLU_CLAMP:
            return "swiglu_clamp";
        case GGML_GLU_OP_GEGLU_ERF:
            return "geglu_erf";
        case GGML_GLU_OP_GEGLU_QUICK:
            return "geglu_quick";
        case GGML_GLU_OP_COUNT:
            break;
    }
    return "unknown_glu";
}

static std::string type_name(ggml_type type) {
    return ggml_type_name(type);
}

using test_runner::Suite;

static void register_basic_ops_cases(Suite & suite) {
    suite.device_case("row64_default.init", [] {
        run_backend_row64_initialization_case(ggml_backend_hrx_init(0));
    });
    suite.device_case("row64_default.device_init", [] {
        auto * device = ggml_backend_reg_dev_get(ggml_backend_hrx_reg(), 0);
        run_backend_row64_initialization_case(ggml_backend_dev_init(device, nullptr));
    });
    suite.device_case("row64_default.init_by_name", [] {
        auto * device = ggml_backend_reg_dev_get(ggml_backend_hrx_reg(), 0);
        run_backend_row64_initialization_case(ggml_backend_init_by_name(ggml_backend_dev_name(device), nullptr));
    });
    suite.device_case("row64_default.init_by_type", [] {
        auto * backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        REQUIRE(backend != nullptr);
        if (ggml_backend_is_hrx(backend)) {
            run_backend_row64_initialization_case(backend);
        } else {
            ggml_backend_free(backend);
        }
    });
    suite.device_case("row64_default.init_best", [] {
        auto * backend = ggml_backend_init_best();
        REQUIRE(backend != nullptr);
        if (ggml_backend_is_hrx(backend)) {
            run_backend_row64_initialization_case(backend);
        } else {
            ggml_backend_free(backend);
        }
    });
    suite.device_case("row64_default.explicit_native_override", [] {
        run_backend_row64_initialization_case(ggml_backend_hrx_init(0), true);
    });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        for (const auto source : { TestWeightSource::Imported, TestWeightSource::Uploaded }) {
            suite.device_case("row64_default.packed_glu." + type_name(type) +
                                  (source == TestWeightSource::Imported ? ".imported" : ".uploaded"), [type, source] {
                run_dense_matmul_packed_glu_cpu_reference_case(type,
                    source == TestWeightSource::Imported ? "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32" :
                                                           "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32",
                    35, 128, GGML_GLU_OP_SWIGLU, false, 512, source, std::nullopt);
            });
            suite.device_case("row64_default.mutable_packed_glu." + type_name(type) +
                                  (source == TestWeightSource::Imported ? ".imported" : ".uploaded"), [type, source] {
                run_dense_matmul_packed_glu_cpu_reference_case(type,
                    "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32",
                    35, 128, GGML_GLU_OP_SWIGLU, false, 512, source, std::nullopt, GGML_BACKEND_BUFFER_USAGE_ANY);
            });
        }
    }
    for (const int64_t count : { 1, 4, 257 }) {
        for (const bool scale : { false, true }) {
            suite.device_case("copy_f32_i32.count" + std::to_string(count) + (scale ? ".scale" : ".view"),
                              [count, scale] { run_copy_f32_i32_cpu_reference_case(count, scale); });
        }
    }

    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.host_case("gemma4_decode.row64_f32_route." + type_name(type),
                        [type] {
            run_decode_f32_route_case(type, 15360, 3840,
                type == GGML_TYPE_Q4_K ? ggml::hrx::kQ4KPackedK256Row64Layout : ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout,
                type == GGML_TYPE_Q4_K ? "44" : "46");
        });
        suite.host_case("gemma4_decode.unaligned_native_f32_route." + type_name(type), [type] {
            run_decode_f32_route_case(type, 15360, 3841,
                ggml::hrx::kNativeWeightLayout, type == GGML_TYPE_Q4_K ? "4" : "6");
        });
        suite.host_case("phi_decode.row64_f32_route." + type_name(type),
                        [type] {
            run_decode_f32_route_case(type, 8192, 3072,
                type == GGML_TYPE_Q4_K ? ggml::hrx::kQ4KPackedK256Row64Layout : ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout,
                type == GGML_TYPE_Q4_K ? "44" : "46");
        });
        suite.host_case("phi_decode.unaligned_native_f32_route." + type_name(type), [type] {
            run_decode_f32_route_case(type, 8192, 3073,
                ggml::hrx::kNativeWeightLayout, type == GGML_TYPE_Q4_K ? "4" : "6");
        });
    }
    suite.host_case("phi_decode.native_f32_route.q5_k", [] {
        run_decode_f32_route_case(GGML_TYPE_Q5_K, 3072, 5120,
            ggml::hrx::kNativeWeightLayout, "5");
    });
    suite.host_case("gemma4_decode.native_small_batch_q8_route.q8_0", [] {
        run_decode_f32_route_case(GGML_TYPE_Q8_0, 15360, 3840,
            ggml::hrx::kNativeWeightLayout, nullptr, "loom_libs:ggml_mul_mat_small_batch_q8_f32");
    });
    for (const auto & item : { std::make_pair(GGML_TYPE_Q5_K, "5"),
                               std::make_pair(GGML_TYPE_Q5_1, "51"), std::make_pair(GGML_TYPE_BF16, "30"),
                               std::make_pair(GGML_TYPE_F32, "32") }) {
        suite.host_case("gemma4_decode.native_f32_route." + type_name(item.first), [item] {
            run_decode_f32_route_case(item.first, 15360, 3840,
                ggml::hrx::kNativeWeightLayout, item.second);
        });
    }
    suite.host_case("gemma4_decode.terminal_q6_route.gfx1151", [] {
        run_gemma4_decode_terminal_q6_route_case();
    });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.host_case("qwen27.ssm_policy_route." + type_name(type) + ".plain",
                        [type] { run_qwen27_ssm_policy_route_case(type, false); });
        suite.host_case("qwen27.ssm_policy_route." + type_name(type) + ".interior",
                        [type] { run_qwen27_ssm_policy_route_case(type, true); });
    }
    for (const char * target : { "gfx1100", "gfx1151" }) {
        for (const int64_t hidden_size : { 1024, 2048, 2560 }) {
            for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
                for (const int64_t tokens : { 1, 29, 63, 64, 66, 127, 128, 129, 512 }) {
                    suite.host_case("qwen3.matmul_policy_route." + std::string(target) + "." + type_name(type) +
                                        ".k" + std::to_string(hidden_size) + ".tokens" + std::to_string(tokens),
                                    [target, hidden_size, type, tokens] {
                        run_qwen27_matmul_policy_route_case(type, tokens, hidden_size, 1024, target);
                    });
                }
            }
        }
        for (const int64_t tokens : { 64, 66, 127 }) {
            suite.host_case("qwen3.matmul_policy_route." + std::string(target) + ".q6_K.k3072.tokens" +
                                std::to_string(tokens), [target, tokens] {
                run_qwen27_matmul_policy_route_case(GGML_TYPE_Q6_K, tokens, 3072, 1024, target);
            });
        }
    }
    suite.host_case("qwen27.q4_decode_policy_route", [] {
        run_qwen27_matmul_policy_route_case(GGML_TYPE_Q4_K, 1);
    });
    suite.host_case("qwen27.q6_decode_policy_route", [] {
        run_qwen27_matmul_policy_route_case(GGML_TYPE_Q6_K, 1);
    });
    suite.host_case("qwen27.q6_prefill512_policy_route", [] {
        run_qwen27_matmul_policy_route_case(GGML_TYPE_Q6_K, 512);
    });
    suite.host_case("qwen27.q6_short66_policy_route", [] {
        run_qwen27_matmul_policy_route_case(GGML_TYPE_Q6_K, 66);
    });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.host_case("qwen27.prefill128_policy_route." + type_name(type), [type] {
            run_qwen27_matmul_policy_route_case(type, 128);
        });
    }
    suite.host_case("support.rmsnorm", [] { run_rmsnorm_support_checks(); });
    suite.host_case("support.alternate_value_alias_lookup", [] { run_alternate_value_alias_lookup_checks(); });
    suite.host_case("support.activation_publication_contract", [] { run_activation_publication_contract_checks(); });
    suite.device_case("add_f32.cpu_reference", [] { run_add_f32_cpu_reference_case(); });
    suite.device_case("dynamic_generic_ops.cpu_reference", [] { run_dynamic_generic_ops_cpu_reference_case(); });
    for (int64_t tokens = 2; tokens <= 5; ++tokens) {
        suite.device_case("gdn_snapshot.cpu_reference." + std::to_string(tokens),
                          [tokens] { run_gdn_snapshot_cpu_reference_case(tokens); });
        suite.device_case("gdn_snapshot.rms_scale.cpu_reference." + std::to_string(tokens),
                          [tokens] { run_gdn_snapshot_cpu_reference_case(tokens, true); });
    }
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.device_case("ssm_conv_prefill_recurrent." + type_name(type) + ".plain",
                          [type] { run_ssm_conv_prefill_recurrent_case(type, false, false); });
        suite.device_case("ssm_conv_prefill_recurrent." + type_name(type) + ".gathered",
                          [type] { run_ssm_conv_prefill_recurrent_case(type, true, false); });
        suite.device_case("ssm_conv_prefill_recurrent." + type_name(type) + ".gathered_clear_state",
                          [type] { run_ssm_conv_prefill_recurrent_case(type, true, true); });
    }
    suite.device_case("qwen27.ssm_conv_q6_imported_numerics", [] {
        run_ssm_conv_prefill_recurrent_case(GGML_TYPE_Q6_K, false, false, 512, TestWeightSource::Imported, true);
    });
    suite.device_case("qwen27.ssm_conv_q4_interior_imported_numerics", [] {
        run_ssm_conv_prefill_recurrent_case(GGML_TYPE_Q4_K, true, false, 512, TestWeightSource::Imported, true);
    });
    suite.device_case("ssm_conv_prefill_recurrent.q6_K.imported_default_policy", [] {
        run_ssm_conv_prefill_recurrent_case(GGML_TYPE_Q6_K, false, false, 512, TestWeightSource::Imported, false);
    });
    suite.device_case("ssm_conv_prefill_recurrent.q6_K.uploaded_row64_preference", [] {
        run_ssm_conv_prefill_recurrent_case(GGML_TYPE_Q6_K, false, false, 512, TestWeightSource::Uploaded, true);
    });
    suite.device_case("ssm_conv_prefill_recurrent.q4_K.imported_default_policy.plain", [] {
        run_ssm_conv_prefill_recurrent_case(GGML_TYPE_Q4_K, false, false, 256, TestWeightSource::Imported, false);
    });
    suite.device_case("ssm_conv_prefill_recurrent.q4_K.imported_default_policy.gathered_clear_state", [] {
        run_ssm_conv_prefill_recurrent_case(GGML_TYPE_Q4_K, true, true, 256, TestWeightSource::Imported, false);
    });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.device_case("qwen27.f32_reference." + type_name(type) + ".vector", [type] {
            run_dense_matmul_f32_reference_case(type, 1);
        });
        suite.device_case("qwen27.f32_reference." + type_name(type) + ".tiled", [type] {
            run_dense_matmul_f32_reference_case(type, 66);
        });
    }
    for (const int64_t hidden_size : { 1024, 2048, 2560 }) {
        for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
            for (const int64_t tokens : { 1, 66, 128 }) {
                // F16 accumulation at this width exceeds the F32 oracle in both layouts; compare them below.
                if (type == GGML_TYPE_Q4_K && hidden_size == 2560 && tokens != 1) {
                    continue;
                }
                suite.device_case("qwen3.f32_reference." + type_name(type) + ".k" +
                                      std::to_string(hidden_size) + ".tokens" + std::to_string(tokens),
                                  [hidden_size, type, tokens] {
                    run_dense_matmul_f32_reference_case(type, tokens, hidden_size, 1024);
                });
            }
        }
    }
    suite.device_case("qwen3.q6_K.row64.vocabulary151936.f32_reference", [] {
        run_dense_matmul_f32_reference_case(GGML_TYPE_Q6_K, 1, 1024, 151936);
    });
    for (const int64_t tokens : { 64, 127 }) {
        suite.device_case("qwen3.q6_K.k1024.m64_boundary.tokens" + std::to_string(tokens), [tokens] {
            run_dense_matmul_f32_reference_case(GGML_TYPE_Q6_K, tokens, 1024, 1024);
        });
    }
    for (const int64_t tokens : { 66, 128 }) {
        suite.device_case("qwen3.q4_K.k2560.native_row64_equivalence.tokens" + std::to_string(tokens), [tokens] {
            const auto native = run_dense_matmul_f32_reference_case(GGML_TYPE_Q4_K, tokens, 2560, 1024, false, false);
            const auto row64 = run_dense_matmul_f32_reference_case(GGML_TYPE_Q4_K, tokens, 2560, 1024, true, false);
            REQUIRE(native.size() == row64.size());
            REQUIRE(std::memcmp(native.data(), row64.data(), native.size() * sizeof(float)) == 0);
        });
    }
    for (const int64_t tokens : { 63, 64, 127, 128, 129 }) {
        suite.device_case("qwen27.q6_short_boundary.tokens" + std::to_string(tokens), [tokens] {
            run_dense_matmul_f32_reference_case(GGML_TYPE_Q6_K, tokens);
        });
    }
    for (const bool varying_input : { false, true }) {
        suite.device_case("qwen27.q4_metadata_paired.tokens66." +
                              std::string(varying_input ? "varied" : "constant"), [varying_input] {
            // Constant inputs cancel the signed projections, leaving outputs around 1e-6.
            // Allow 1e-7 absolute error for F16 arithmetic; varied inputs keep the 1% relative bound.
            run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32",
                66, 192, GGML_GLU_OP_SWIGLU, 768, false, true, true, varying_input,
                varying_input ? 0.0f : 1.0e-7f);
        });
    }
    suite.device_case("qwen27.q4_metadata_single.tokens66.input768.outputs192", [] {
        run_dense_matmul_f32_reference_case(GGML_TYPE_Q4_K, 66, 768, 192);
    });
    suite.device_case("view_mul_f32.cpu_reference", [] { run_view_mul_f32_cpu_reference_case(); });
    for (const int64_t token_count : { 2, 23 }) {
        suite.device_case("strided_cont.tokens" + std::to_string(token_count),
                          [token_count] { run_strided_cont_cpu_reference_case(token_count); });
    }
    for (const ggml_glu_op op :
         { GGML_GLU_OP_REGLU, GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_GEGLU_ERF, GGML_GLU_OP_GEGLU_QUICK }) {
        suite.device_case(std::string("glu_split_f32.") + glu_op_name(op),
                          [op] { run_glu_split_f32_cpu_reference_case(op); });
        suite.device_case(std::string("glu_packed_f32.") + glu_op_name(op) + ".normal",
                          [op] { run_glu_packed_f32_cpu_reference_case(op, false); });
    }
    suite.device_case("glu_packed_f32.swiglu.gated",
                      [] { run_glu_packed_f32_cpu_reference_case(GGML_GLU_OP_SWIGLU, true); });
    suite.device_case("glu_packed_f32.swiglu.outputs8192.tokens2",
                      [] { run_glu_packed_f32_cpu_reference_case(GGML_GLU_OP_SWIGLU, false, 8192, 2); });
    suite.device_case("glu_packed_f32.swiglu.outputs8192.tokens14",
                      [] { run_glu_packed_f32_cpu_reference_case(GGML_GLU_OP_SWIGLU, false, 8192, 14); });
    suite.device_case("gather_add_f32.cpu_reference", [] { run_gather_add_f32_cpu_reference_case(); });
    suite.device_case("scale_add_f32.cpu_reference.packed", [] { run_scale_add_f32_cpu_reference_case(false); });
    suite.device_case("scale_add_f32.cpu_reference.strided", [] { run_scale_add_f32_cpu_reference_case(true); });
    for (const ggml_type type : { GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_F16,
                                  GGML_TYPE_BF16, GGML_TYPE_F32 }) {
        suite.device_case("get_rows_f32." + type_name(type), [type] { run_get_rows_f32_cpu_reference_case(type); });
    }
    suite.device_case("gemma4_get_rows_i32.scalar.tokens256", [] {
        run_gemma4_get_rows_i32_cpu_reference_case(1, 256);
    });
    suite.device_case("gemma4_get_rows_i32.width5.tokens7", [] {
        run_gemma4_get_rows_i32_cpu_reference_case(5, 7);
    });
    suite.device_case("gemma4_get_rows_strided_f32.width256.tokens4", [] {
        run_gemma4_strided_get_rows_cpu_reference_case(256, 4);
    });
    suite.device_case("gemma4_get_rows_strided_f32.width257.tokens7", [] {
        run_gemma4_strided_get_rows_cpu_reference_case(257, 7);
    });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.device_case("get_rows_f32." + type_name(type) + ".row64.tokens1", [type] {
            run_get_rows_f32_cpu_reference_case(type, kQwenHiddenSize, 64, 1, true);
        });
        suite.device_case("get_rows_f32." + type_name(type) + ".row64.tokens17", [type] {
            run_get_rows_f32_cpu_reference_case(type, kQwenHiddenSize, 64, 17, true);
        });
    }
    suite.device_case("get_rows_f32.q6_k.row64.vocabulary151936.tokens1", [] {
        run_get_rows_f32_cpu_reference_case(GGML_TYPE_Q6_K, kQwenHiddenSize, kQwenVocabularyCount, 1, true);
    });
    suite.host_case("get_rows_f32.q6_k.row64.alias_uses_native", [] { run_get_rows_row64_alias_schedule_case(); });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.device_case("get_rows_rmsnorm." + type_name(type) + ".row64.tokens1", [type] {
            run_get_rows_rmsnorm_row64_cpu_reference_case(type, 64, 1);
        });
        suite.device_case("get_rows_rmsnorm." + type_name(type) + ".row64.tokens17", [type] {
            run_get_rows_rmsnorm_row64_cpu_reference_case(type, 64, 17);
        });
    }
    suite.device_case("get_rows_rmsnorm.q6_k.row64.vocabulary151936.tokens1", [] {
        run_get_rows_rmsnorm_row64_cpu_reference_case(GGML_TYPE_Q6_K, kQwenVocabularyCount, 1);
    });
    suite.device_case("get_rows_f32.q2_k.llama_width4096", [] { run_get_rows_f32_cpu_reference_case(GGML_TYPE_Q2_K, 4096); });
    suite.device_case("get_rows_f32.q1_0.rows2048", [] { run_get_rows_f32_cpu_reference_case(GGML_TYPE_Q1_0, 2048); });
    suite.device_case("get_rows_f32.q5_1.rows640", [] { run_get_rows_f32_cpu_reference_case(GGML_TYPE_Q5_1, 640); });
    suite.device_case("get_rows_q8_1.zero_weight", [] { run_get_rows_q8_1_zero_weight_case(); });
    suite.device_case("get_rows_scale_f32.cpu_reference", [] { run_get_rows_scale_f32_cpu_reference_case(); });
    suite.device_case("get_rows_scale_f32.q5_1.cpu_reference",
                      [] { run_get_rows_scale_f32_cpu_reference_case(GGML_TYPE_Q5_1, 640); });
}

static void register_dense_matmul_cases(Suite & suite) {
    suite.device_case("dense_matmul.q2_k.vector.llama_key", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q2_K, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, 1024, 4096);
    });
    suite.device_case("dense_matmul.q2_k.vector.tail", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q2_K, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, 65, 768);
    });
    suite.device_case("dense_matmul.q2_k.skinny.llama_query", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q2_K, "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32", 3, 4096, 4096);
    });
    suite.device_case("dense_matmul.q2_k.tiled.tokens512", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q2_K, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32_aligned", 512, 128, 512);
    });
    suite.device_case("dense_matmul_swiglu.q2_k.llama_gate_up", [] {
        run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q2_K, GGML_TYPE_Q2_K,
            "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot", 1, 14336, GGML_GLU_OP_SWIGLU, 4096);
    });
    suite.device_case("dense_matmul_swiglu.q2_k.imported_repeat", [] {
        run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q2_K, GGML_TYPE_Q2_K,
            "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32", 33, 65,
            GGML_GLU_OP_SWIGLU, 768, false, true, false, true, 0.0f, true);
    });
    suite.device_case("dense_matmul.q3_k.llama_down_control", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q3_K, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, 4096, 14336);
    });

    struct PrefillCase {
        int64_t      k;
        int64_t      m;
        int64_t      tokens;
        const char * kernel;
    };

    const PrefillCase prefill_cases[] = {
        { 2048, 512,  256, "loom_libs:ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256"   },
        { 4096, 576,  256, "loom_libs:ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256"   },
        { 512,  512,  256, "loom_libs:ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256"   },
        { 4096, 1024, 512, "loom_libs:ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256"   },
        { 2048, 513,  256, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32_aligned" },
        { 2048, 512,  257, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32"         },
    };
    for (const auto & test : prefill_cases) {
        suite.device_case("unbatched_q8_matmul.prefill.k" + std::to_string(test.k) + ".m" + std::to_string(test.m) +
                              ".tokens" + std::to_string(test.tokens),
                          [test] {
                              run_batched_q8_matmul_reference_case(test.tokens, test.k, false, false, false, 1, true,
                                                                   test.m, test.kernel);
                          });
    }

    struct BatchedCase {
        int64_t      tokens;
        int64_t      batches;
        const char * kernel;
    };

    const BatchedCase batched_cases[] = {
        { 9,  3, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f16acc_f32" },
        { 32, 8, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f16acc_f32" },
        { 32, 9, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32"        },
        { 33, 3, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32"        },
    };
    for (const auto & test : batched_cases) {
        suite.device_case("batched_q8_matmul.dispatch_boundary.tokens" + std::to_string(test.tokens) + ".batches" +
                              std::to_string(test.batches),
                          [test] {
                              run_batched_q8_matmul_reference_case(test.tokens, 2048, false, false, false, test.batches,
                                                                   true, 513, test.kernel);
                          });
    }
    for (const int64_t tokens : { 1, 2, 3, 4, 5, 6, 8 }) {
        for (const int64_t k : { 2048, 4096 }) {
            for (const bool strided : { false, true }) {
                for (const int mode : { 0, 1, 2 }) {
                    suite.device_case(
                        "batched_q8_matmul.default_q8.mode" + std::to_string(mode) + ".tokens" +
                            std::to_string(tokens) + ".k" + std::to_string(k) + (strided ? ".strided" : ".contiguous"),
                        [=] {
                            run_batched_q8_matmul_reference_case(tokens, k, strided, mode == 2, false, 3, mode != 1);
                        });
                }
            }
        }
    }

    for (const int64_t tokens : { 2, 5, 8 }) {
        for (const int64_t k : { 256, 512 }) {
            suite.device_case(
                "unbatched_q8_matmul.default_q8.tokens" + std::to_string(tokens) + ".k" + std::to_string(k),
                [=] { run_batched_q8_matmul_reference_case(tokens, k, false, false, false, 1, true); });
        }
    }
    for (const int64_t tokens : { 1, 2, 3, 4, 5, 6, 7, 8 }) {
        for (const int64_t k : { 384, 512 }) {
            suite.device_case("unbatched_q8_matmul.tokens" + std::to_string(tokens) + ".k" + std::to_string(k),
                              [=] { run_batched_q8_matmul_reference_case(tokens, k, false, false, false, 1); });
        }
    }
    for (int64_t tokens : { 1, 2, 3, 4, 5, 6, 7, 8, 32, 33, 65, 512 }) {
        for (int64_t input_routes : { 1, 2, 6 }) {
            const std::string name = "common_mul_mat_id.mxfp4_f32.tokens" + std::to_string(tokens) + ".input_routes" +
                                     std::to_string(input_routes);
            suite.device_case(name, [=] { run_mxfp4_expert_reference_case(tokens, input_routes); });
        }
    }
    for (int64_t tokens : { 1, 2, 3, 4, 5, 6, 7, 8 }) {
        for (int64_t input_routes : { 1, 2, 6 }) {
            const std::string name = "common_mul_mat_id.mxfp4_grouped_f32.tokens" + std::to_string(tokens) +
                                     ".input_routes" + std::to_string(input_routes);
            suite.device_case(name, [=] { run_mxfp4_expert_reference_case(tokens, input_routes, 2048, 1025, true); });
        }
    }
    suite.device_case("common_mul_mat_id.mxfp4_grouped_f32.single_row_invalid",
                      [] { run_mxfp4_expert_reference_case(3, 2, 256, 1, true); });
    suite.device_case("common_mul_mat_id.mxfp4_grouped_f32.three_rows_invalid",
                      [] { run_mxfp4_expert_reference_case(5, 6, 2048, 3, true); });
    suite.device_case("batched_q8_matmul.precision_f32",
                      [] { run_batched_q8_matmul_reference_case(6, 512, true, true); });
    suite.device_case("batched_q8_matmul.padded",
                      [] { run_batched_q8_matmul_reference_case(6, 512, true, false, true); });
    for (const int64_t tokens : { 1, 2, 5, 6, 8, 9 }) {
        for (const int64_t k : { 384, 512 }) {
            for (const bool strided : { false, true }) {
                suite.device_case("batched_q8_matmul.tokens" + std::to_string(tokens) + ".k" + std::to_string(k) +
                                      (strided ? ".strided" : ".contiguous"),
                                  [=] { run_batched_q8_matmul_reference_case(tokens, k, strided); });
            }
        }
    }
    // Distinct gate/up weights cover cached metadata, multiple K blocks, and tile tails.
    for (const ggml_type gate : { GGML_TYPE_Q2_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS }) {
        for (const ggml_type up : { GGML_TYPE_Q2_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS }) {
            for (const int64_t input_size : { 256, 768 }) {
                suite.device_case("dense_matmul.metadata_pair." + type_name(gate) + "." + type_name(up) + ".k" + std::to_string(input_size), [gate, up, input_size] {
                    run_dense_matmul_swiglu_cpu_reference_case(gate, up, "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32", 33, 65, GGML_GLU_OP_SWIGLU, input_size);
                });
            }
        }
    }

    // Multiple blocks and output tails check the prepared state lifetime and row guards.
    for (const ggml_type type : { GGML_TYPE_Q2_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS }) {
        for (const int64_t input_size : { 256, 768 }) {
            suite.device_case("dense_metadata_reuse." + type_name(type) + ".input" + std::to_string(input_size), [type, input_size] {
                run_dense_matmul_postops_cpu_reference_case(
                    type, "loom_libs:ggml_mul_mat_tiled_input_f32_bias_residual_publish_f32",
                    33, 65, true, true, false, input_size);
            });
        }
    }

    // K=384 exercises a partial 256-weight tile; N=65 exercises an unpaired output row.
    for (const int64_t input_size : { 256, 384, 768 }) {
        suite.device_case("dense_matmul.q1_0.vector_tail.k" + std::to_string(input_size), [input_size] {
            run_dense_matmul_cpu_reference_case(
                GGML_TYPE_Q1_0, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, 65, input_size);
        });
    }

    for (const ggml_type type : { GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M }) {
        const char * type_suffix   = type == GGML_TYPE_IQ1_S ? "iq1_s" : "iq1_m";
        const char * vector_kernel = type == GGML_TYPE_IQ1_S ?
                                         "loom_libs:ggml_mul_mat_vector_iq1_s_f32_f32" :
                                         "loom_libs:ggml_mul_mat_vector_iq1_m_f32_f32";
        const char * tiled_kernel  = type == GGML_TYPE_IQ1_S ?
                                         "loom_libs:ggml_mul_mat_tiled_input_f32_iq1_s_publish_f32" :
                                         "loom_libs:ggml_mul_mat_tiled_input_f32_iq1_m_publish_f32";
        suite.device_case(std::string("dense_matmul.") + type_suffix + ".vector.tokens1.outputs128", [=] {
            run_dense_matmul_cpu_reference_case(type, vector_kernel, 1, 128, 2048);
        });
        suite.device_case(std::string("dense_matmul.") + type_suffix + ".tiled.tokens64.outputs128", [=] {
            run_dense_matmul_cpu_reference_case(type, tiled_kernel, 64, 128, 2048);
        });
    }
    for (const int64_t tokens : { 1, 3, 5 }) {
        for (const int64_t outputs : { 1, 4, 47, 48, 63 }) {
            suite.device_case(
                "dense_matmul.q4_k.tokens" + std::to_string(tokens) + ".outputs" + std::to_string(outputs),
                [tokens, outputs] {
                    run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K,
                                                        tokens == 1 ?
                                                            "loom_libs:ggml_mul_mat_vector_f32_f32" :
                                      "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32",
                        tokens, outputs);
                });
        }
    }
    for (const ggml_type type :
         { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32 }) {
        suite.device_case("dense_matmul." + type_name(type) + ".tokens3.outputs47", [type] {
            run_dense_matmul_cpu_reference_case(type,
                                                type == GGML_TYPE_Q8_0 ?
                                                    "loom_libs:ggml_mul_mat_small_batch_q8_f32" :
                                                    "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32",
                                                3, 47);
        });
    }
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.device_case("dense_matmul." + type_name(type) + ".tiled.tokens33.outputs65.input512", [type] {
            run_dense_matmul_cpu_reference_case(type, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32", 33, 65,
                                                512);
        });
    }
    suite.device_case("dense_matmul_unary.f32.tokens3.outputs47", [] {
        run_dense_matmul_unary_cpu_reference_case(GGML_TYPE_F32, "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32",
                                                  3, 47);
    });
    suite.device_case("get_rows_f32.f32.rows262144.tokens4.outputs1",
                      [] { run_get_rows_f32_cpu_reference_case(GGML_TYPE_F32, 262144, 4, 1); });
    suite.device_case("dense_matmul.q4_k.skinny.tokens2.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32", 2,
                                            128);
    });
    suite.device_case("dense_matmul.q4_k.vector.tokens1.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, 128);
    });
    for (const ggml_type type : { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS }) {
        suite.device_case("dense_matmul." + type_name(type) + ".codebook.vector.tokens1.outputs128", [type] {
            run_dense_matmul_cpu_reference_case(type, "loom_libs:ggml_mul_mat_vector_iq2_s_f32_f32", 1, 128,
                                                2048);
        });
        suite.device_case("dense_matmul." + type_name(type) + ".codebook.tiled.tokens64.outputs128", [type] {
            run_dense_matmul_cpu_reference_case(
                type, "loom_libs:ggml_mul_mat_tiled_input_f32_iq2_s_publish_f32", 64, 128, 2048);
        });
    }
    suite.device_case("dense_matmul.iq3_xxs.codebook.vector.tokens1.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ3_XXS,
                                            "loom_libs:ggml_mul_mat_vector_iq3_xxs_f32_f32", 1, 128, 2048);
    });
    suite.device_case("dense_matmul.iq3_xxs.codebook.tiled.tokens64.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ3_XXS,
                                            "loom_libs:ggml_mul_mat_tiled_input_f32_iq3_xxs_publish_f32", 64,
                                            128, 2048);
    });
    for (const int64_t tokens : { 1, 2, 3, 4, 5, 6, 32, 33, 64 }) {
        for (const auto source : { TestWeightSource::Uploaded, TestWeightSource::Imported }) {
            suite.device_case("dense_matmul.iq3_xxs.warmup.tokens" + std::to_string(tokens) +
                                  (source == TestWeightSource::Imported ? ".imported" : ".uploaded"), [tokens, source] {
                run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ3_XXS,
                    tokens == 1 ? "loom_libs:ggml_mul_mat_vector_iq3_xxs_f32_f32" :
                    tokens <= 5 ? "loom_libs:ggml_mul_mat_skinny_input_f32_iq3_xxs_publish_f32" :
                                  "loom_libs:ggml_mul_mat_tiled_input_f32_iq3_xxs_publish_f32",
                    tokens, 4096, 2048, false, false, GGML_TYPE_COUNT, false, source);
            });
        }
    }
    for (const int64_t tokens : { 2, 3, 4, 5 }) {
        for (const int64_t inputs : { 256, 4096 }) {
            for (const int64_t outputs : { 1, 47, 65 }) {
                suite.device_case("dense_matmul.iq3_xxs.skinny.tokens" + std::to_string(tokens) +
                                      ".inputs" + std::to_string(inputs) + ".outputs" + std::to_string(outputs),
                                  [tokens, inputs, outputs] {
                    run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ3_XXS,
                        "loom_libs:ggml_mul_mat_skinny_input_f32_iq3_xxs_publish_f32", tokens, outputs, inputs);
                });
            }
        }
    }
    for (const int64_t tokens : { 2, 5 }) {
        suite.device_case("dense_matmul.iq3_xxs.skinny_unary.tokens" + std::to_string(tokens), [tokens] {
            run_dense_matmul_unary_cpu_reference_case(GGML_TYPE_IQ3_XXS,
                "loom_libs:ggml_mul_mat_skinny_input_f32_iq3_xxs_publish_f32", tokens, 65, 2048);
        });
    }
    for (const ggml_type type : { GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S }) {
        const char * vector_kernel = type == GGML_TYPE_IQ2_S ?
                                         "loom_libs:ggml_mul_mat_vector_iq2_s_f32_f32" :
                                         "loom_libs:ggml_mul_mat_vector_iq3_s_f32_f32";
        const char * tiled_kernel = type == GGML_TYPE_IQ2_S ?
                                        "loom_libs:ggml_mul_mat_tiled_input_f32_iq2_s_publish_f32" :
                                        "loom_libs:ggml_mul_mat_tiled_input_f32_iq3_s_publish_f32";
        suite.device_case("dense_matmul." + type_name(type) + ".codebook_control.vector.tokens1.outputs128",
                          [type, vector_kernel] {
                              run_dense_matmul_cpu_reference_case(type, vector_kernel, 1, 128, 2048);
                          });
        suite.device_case("dense_matmul." + type_name(type) + ".codebook_control.tiled.tokens64.outputs128",
                          [type, tiled_kernel] {
                              run_dense_matmul_cpu_reference_case(type, tiled_kernel, 64, 128, 2048);
                          });
    }
    suite.device_case("dense_matmul.iq4_xs.vector.tokens1.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ4_XS, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, 128);
    });
    suite.device_case("dense_matmul.iq4_xs.tiled.tokens64.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ4_XS,
                                            "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32_aligned", 64, 128);
    });
    suite.device_case("dense_matmul.iq4_xs.prefill.tokens256.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ4_XS,
                                            "loom_libs:ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256", 256, 128,
                                            kQwenHiddenSize, true);
    });
    // Exercise the production K dimension and a partial output tile.
    suite.device_case("dense_matmul.iq4_xs.prefill.tokens512.outputs64", [] {
        run_dense_matmul_cpu_reference_case(
            GGML_TYPE_IQ4_XS, "loom_libs:ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256", 512, 64, 3072, true);
    });
    suite.device_case("dense_matmul.q8_0.prefill.tokens512.outputs2048", [] {
        run_dense_matmul_cpu_reference_case(
            GGML_TYPE_Q8_0, "loom_libs:ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256", 512, 2048, 4096);
    });
    suite.device_case("dense_matmul.q8_0.prefill.explicit_f32_accumulation", [] {
        run_dense_matmul_cpu_reference_case(
            GGML_TYPE_Q8_0, "loom_libs:ggml_mul_mat_f32_f32_wmma", 512, 2048, 4096,
            false, false, GGML_TYPE_COUNT, false, TestWeightSource::Uploaded, GGML_PREC_F32);
    });
    suite.device_case("dense_matmul.q8_0.prefill.explicit_f32_source1", [] {
        run_dense_matmul_cpu_reference_case(
            GGML_TYPE_Q8_0, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32_aligned", 512, 2048, 4096,
            false, false, GGML_TYPE_COUNT, false, TestWeightSource::Uploaded, GGML_PREC_UNDEFINED, GGML_PREC_F32);
    });
    suite.device_case("dense_matmul.q8_0.prefill.explicit_f16_source1", [] {
        run_dense_matmul_cpu_reference_case(
            GGML_TYPE_Q8_0, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32_aligned", 512, 2048, 4096,
            false, false, GGML_TYPE_COUNT, false, TestWeightSource::Uploaded, GGML_PREC_UNDEFINED, GGML_PREC_F16);
    });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        for (const ggml_type cache_type : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
            suite.device_case(
                "attention_v_matmul." + type_name(type) + ".cache_" + type_name(cache_type), [type, cache_type] {
                    run_dense_matmul_cpu_reference_case(type,
                                                        "loom_libs:llm_attention_v_matmul_set_rows_vector_f32_f32", 1,
                                                        1024, 2048, false, false, cache_type);
                });
        }
    }
    suite.device_case("attention_v_matmul.iq3_xxs.cache_f16.cpu_reference", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ3_XXS,
                                            "loom_libs:ggml_mul_mat_vector_iq3_xxs_f32_f32", 1,
                                            512, 2048, false, false, GGML_TYPE_F16);
    });
    suite.device_case("attention_v_matmul.q6_k.prefill_f16.repeated_indices",
                      [] { run_prefill_value_cache_repeated_indices_case(); });
    for (const ggml_type type :
         { GGML_TYPE_Q1_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ2_S,
           GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        const char *  vector_kernel = type == GGML_TYPE_Q8_0  ? "loom_libs:ggml_mul_mat_small_batch_q8_f32" :
                                      type == GGML_TYPE_IQ2_S ? "loom_libs:ggml_mul_mat_vector_iq2_s_f32_f32" :
                                                                "loom_libs:ggml_mul_mat_vector_f32_f32";
        const int64_t outputs       = type == GGML_TYPE_IQ2_S ? 640 : (type == GGML_TYPE_IQ4_NL ? 1024 : 128);
        const int64_t input         = type == GGML_TYPE_IQ4_NL ? 640 : kQwenHiddenSize;
        const bool    tiled_route   = type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ4_NL;
        const char *  route         = tiled_route ? "tiled" : "skinny";
        const char *  kernel = type == GGML_TYPE_Q8_0   ? "loom_libs:ggml_mul_mat_small_batch_q8_f32" :
                               type == GGML_TYPE_IQ2_S  ? "loom_libs:ggml_mul_mat_tiled_input_f32_iq2_s_publish_f32" :
                               type == GGML_TYPE_IQ4_NL ? "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32" :
                                                          "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32";
        suite.device_case(
            "dense_matmul." + type_name(type) + "." + route + ".tokens2.outputs" + std::to_string(outputs),
            [type, outputs, input, kernel] { run_dense_matmul_cpu_reference_case(type, kernel, 2, outputs, input); });
        suite.device_case("dense_matmul." + type_name(type) + ".vector.tokens1.outputs" + std::to_string(outputs),
                          [type, vector_kernel, outputs, input] {
                              run_dense_matmul_cpu_reference_case(type, vector_kernel, 1, outputs, input);
                          });
    }
    suite.device_case("dense_matmul.iq4_nl.tiled.tokens64.outputs1024", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ4_NL,
                                            "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32_aligned", 64, 1024,
                                            640);
    });
    suite.device_case("dense_matmul.q5_0.tiled.tokens2.outputs256.input640", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q5_0, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32", 2,
                                            256, 640);
    });
    suite.device_case("dense_matmul.q5_0.tiled.tokens2.outputs128.input544", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q5_0, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32", 2,
                                            128, 544);
    });
    suite.device_case("dense_matmul.q5_0.vector.tokens1.outputs256.input640", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q5_0, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, 256, 640);
    });
    suite.device_case("dense_matmul.q8_1.zero_weight.skinny", [] {
        run_dense_matmul_zero_weight_case(GGML_TYPE_Q8_1, "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32");
    });
    suite.device_case("dense_matmul.q8_1.zero_weight.vector", [] {
        run_dense_matmul_zero_weight_case(GGML_TYPE_Q8_1, "loom_libs:ggml_mul_mat_vector_f32_f32", 1);
    });
    suite.device_case("dense_matmul.f32.skinny.tokens2.outputs256", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_F32, "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32", 2,
                                            256);
    });
    suite.device_case("dense_matmul.f32.vector.tokens1.outputs256", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_F32, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, 256);
    });
    suite.device_case("dense_matmul_unary.f32.tokens2.outputs128", [] {
        run_dense_matmul_unary_cpu_reference_case(GGML_TYPE_F32, "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32",
                                                  2, 128);
    });
    suite.device_case("dense_matmul_swiglu.q4_k.f16.swiglu.tokens2.outputs128", [] {
        run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_F16,
                                                   "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot", 2, 128);
    });
    suite.device_case("dense_matmul_swiglu.q4_k.f16.geglu.tokens2.outputs128", [] {
        run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_F16,
                                                   "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot", 2, 128,
                                                   GGML_GLU_OP_GEGLU);
    });
    suite.device_case("dense_matmul_swiglu.iq4_nl.iq4_nl.geglu.tokens2.outputs2048.input640", [] {
        run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL,
                                                   "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32", 2,
                                                   2048, GGML_GLU_OP_GEGLU, 640);
    });
    suite.device_case("dense_matmul_swiglu.iq4_nl.iq4_nl.geglu.tokens64.outputs128.input640", [] {
        run_dense_matmul_swiglu_cpu_reference_case(
            GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL,
            "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32_aligned",
            64, 128, GGML_GLU_OP_GEGLU, 640);
    });
    suite.device_case("dense_matmul_swiglu.q6_K.row64.geglu.tokens1", [] {
        run_dense_matmul_swiglu_cpu_reference_case(
            GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot",
            1, 192, GGML_GLU_OP_GEGLU, 768, false, true, true, true, 0.0f, true);
    });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.device_case("dense_matmul_swiglu." + type_name(type) + ".row64.geglu.tokens66", [type] {
            const char * kernel = type == GGML_TYPE_Q4_K ? "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32" :
                                                          "loom_libs:ggml_mul_mat_q6_k_f32_wmma_prefill_wave32";
            run_dense_matmul_swiglu_cpu_reference_case(
                type, type, kernel, 66, 192, GGML_GLU_OP_GEGLU, 768, false, true, true, true, 0.0f, true);
        });
    }
    for (const ggml_glu_op op : { GGML_GLU_OP_REGLU, GGML_GLU_OP_GEGLU_ERF, GGML_GLU_OP_GEGLU_QUICK }) {
        suite.device_case(std::string("dense_matmul_swiglu.q4_k.f16.") + glu_op_name(op) + ".tokens2.outputs128", [op] {
            run_dense_matmul_swiglu_cpu_reference_case(
                GGML_TYPE_Q4_K, GGML_TYPE_F16, "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot", 2, 128, op);
        });
    }
    suite.device_case("dense_matmul_packed_glu.q4_k.tokens2.outputs128", [] {
        run_dense_matmul_packed_glu_cpu_reference_case(
            GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32", 2, 128);
    });
    suite.device_case("dense_matmul_packed_glu.q4_k.imported_default_policy.tokens35", [] {
        run_dense_matmul_packed_glu_cpu_reference_case(
            GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32",
            35, 128, GGML_GLU_OP_SWIGLU, false, 512, TestWeightSource::Imported, false);
    });
    suite.device_case("dense_matmul_packed_glu.q4_k.uploaded_row64_preference.tokens35", [] {
        run_dense_matmul_packed_glu_cpu_reference_case(
            GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32",
            35, 128, GGML_GLU_OP_SWIGLU, false, 512, TestWeightSource::Uploaded, true);
    });
    suite.device_case("dense_matmul_packed_glu.q4_k.swiglu.tokens2.outputs128.gated", [] {
        run_dense_matmul_packed_glu_cpu_reference_case(GGML_TYPE_Q4_K,
                                                       "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32",
                                                       2, 128, GGML_GLU_OP_SWIGLU, true);
    });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        for (const bool swapped : { false, true }) {
            for (const int64_t tokens : { 35, 32 }) {
                suite.device_case(std::string("dense_matmul_packed_glu.") + ggml_type_name(type) +
                                      ".ordinary_row64.tokens" + std::to_string(tokens) + (swapped ? ".swapped" : ".normal"),
                                  [type, swapped, tokens] {
                    run_dense_matmul_packed_glu_cpu_reference_case(
                        type, tokens == 32 ? "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32_aligned" :
                                             "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32",
                        tokens, 128, GGML_GLU_OP_SWIGLU, swapped, 512, TestWeightSource::Imported, true);
                });
            }
        }
        suite.device_case(std::string("dense_matmul_packed_glu.") + ggml_type_name(type) + ".ordinary_row64.half32", [type] {
            run_dense_matmul_packed_glu_cpu_reference_case(
                type, "loom_libs:ggml_mul_mat_tiled_input_f32_publish_f32",
                35, 32, GGML_GLU_OP_SWIGLU, true, 512, TestWeightSource::Imported, true);
        });
        suite.device_case(std::string("dense_matmul_packed_glu.") + ggml_type_name(type) + ".unaligned_native", [type] {
            run_dense_matmul_packed_glu_cpu_reference_case(
                type, "loom_libs:ggml_mul_mat_tiled_pair_input_f32_binary_publish_f32",
                35, 65, GGML_GLU_OP_SWIGLU, false, 512, TestWeightSource::Imported, true);
        });
    }
    suite.device_case("dense_matmul_binary.q4_k.f16.tokens2.outputs128", [] {
        run_dense_matmul_binary_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_F16,
                                                   "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot", 2, 128);
    });
    suite.device_case("vector_q8_publish.cpu_reference", [] { run_vector_q8_publish_cpu_reference_case(); });
    for (const ggml_glu_op op :
         { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_REGLU, GGML_GLU_OP_GEGLU_ERF, GGML_GLU_OP_GEGLU_QUICK }) {
        for (const int64_t outputs : { 128, 4096 }) {
            suite.device_case(std::string("dense_matmul_swiglu.q4_k.q4_k.lowtoken.") + glu_op_name(op) +
                                  ".tokens4.outputs" + std::to_string(outputs),
                              [op, outputs] {
                                  run_dense_matmul_swiglu_cpu_reference_case(
                                      GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                      "loom_libs:ggml_mul_mat_swiglu_q4_q8_1_x4_lowtoken_dot", 4, outputs, op,
                                      kQwenHiddenSize, false, true);
                              });
        }
        for (const int64_t tokens : { 256, 512 }) {
            if (tokens == 512) {
                suite.device_case(
                    std::string("dense_matmul_swiglu.q4_k.q4_k.prefill.") + glu_op_name(op) + ".tokens512.outputs4096",
                    [op] {
                        run_dense_matmul_swiglu_cpu_reference_case(
                            GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                            "loom_libs:ggml_mul_mat_swiglu_q4_k_f16_wmma_prefill_wave32", 512, 4096, op,
                            kQwenHiddenSize, false, true);
                    });
            } else {
                for (const int64_t outputs : { 128, 4096 }) {
                    suite.device_case(std::string("dense_matmul_swiglu.q4_k.q4_k.prefill.") + glu_op_name(op) +
                                          ".tokens256.outputs" + std::to_string(outputs),
                                      [op, outputs] {
                                          run_dense_matmul_swiglu_cpu_reference_case(
                                              GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                              "loom_libs:ggml_mul_mat_swiglu_q4_k_f16_wmma_prefill_wave32", 256,
                                              outputs, op, kQwenHiddenSize, false, true);
                                      });
                }
            }
        }
    }
    for (const int64_t tokens : { 1, 2, 3, 5 }) {
        suite.device_case(
            "dense_matmul_swiglu.q4_k.q4_k.lowtoken.tokens" + std::to_string(tokens) + ".outputs4160", [tokens] {
                run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                                           "loom_libs:ggml_mul_mat_swiglu_q4_q8_1_x4_lowtoken_dot",
                                                           tokens, 4160, GGML_GLU_OP_SWIGLU, kQwenHiddenSize, false,
                                                           true);
            });
    }
    for (const int64_t tokens : { 1, 2, 5 }) {
        suite.device_case(
            "dense_matmul_swiglu.q4_k.q4_k.swiglu.tokens" + std::to_string(tokens) + ".outputs16384.input4096",
            [tokens] {
                run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                                           "loom_libs:ggml_mul_mat_swiglu_q4_q8_1_x4_lowtoken_dot",
                                                           tokens, 16384, GGML_GLU_OP_SWIGLU, 4096, false, true);
            });
    }
    suite.device_case("dense_matmul_swiglu.q4_k.q4_k.reglu.tokens3.outputs16384.input4352", [] {
        run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                                   "loom_libs:ggml_mul_mat_swiglu_q4_q8_1_x4_lowtoken_dot", 3,
                                                   16384, GGML_GLU_OP_REGLU, 4352, false, true);
    });
    suite.device_case("dense_matmul_binary.q4_k.q4_k.lowtoken.tokens4.outputs128", [] {
        run_dense_matmul_binary_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                                   "loom_libs:ggml_mul_mat_swiglu_q4_q8_1_x4_lowtoken_dot", 4, 128,
                                                   true);
    });
    suite.device_case("dense_matmul_binary.q4_k.q4_k.prefill.tokens256.outputs128", [] {
        run_dense_matmul_binary_cpu_reference_case(
            GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_swiglu_q4_k_f16_wmma_prefill_wave32", 256,
            128, true);
    });
    suite.device_case("dense_matmul_binary.q4_k.q4_k.prefill.tokens256.outputs4096", [] {
        run_dense_matmul_binary_cpu_reference_case(
            GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_swiglu_q4_k_f16_wmma_prefill_wave32", 256,
            4096, true);
    });
    suite.device_case("dense_matmul_binary.q4_k.q4_k.prefill.tokens1024.outputs2048", [] {
        run_dense_matmul_binary_cpu_reference_case(
            GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_swiglu_q4_k_f16_wmma_prefill_wave32", 1024,
            2048, true);
    });
    suite.device_case("dense_matmul_postops.f16.bias.tokens33.outputs256", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16,
                                                    "loom_libs:ggml_mul_mat_tiled_input_f32_bias_residual_publish_f32",
                                                    33, 256, true, false, false);
    });
    suite.device_case("dense_matmul_postops.f16.residual.tokens33.outputs256", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16,
                                                    "loom_libs:ggml_mul_mat_tiled_input_f32_bias_residual_publish_f32",
                                                    33, 256, false, true, false);
    });
    suite.device_case("dense_matmul_postops.f16.bias_residual.tokens33.outputs256", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16,
                                                    "loom_libs:ggml_mul_mat_tiled_input_f32_bias_residual_publish_f32",
                                                    33, 256, true, true, false);
    });
    suite.device_case("dense_matmul_postops.f16.residual.alias.tokens33.outputs256", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16,
                                                    "loom_libs:ggml_mul_mat_tiled_input_f32_bias_residual_publish_f32",
                                                    33, 256, false, true, true);
    });
    suite.device_case("dense_matmul_postops.f16.bias_residual.alias.tokens33.outputs256", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16,
                                                    "loom_libs:ggml_mul_mat_tiled_input_f32_bias_residual_publish_f32",
                                                    33, 256, true, true, true);
    });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        const int64_t input_size = type == GGML_TYPE_Q4_K ? 20480 : 8192;
        suite.device_case(
            "dense_matmul." + type_name(type) + ".skinny.tokens5.outputs4096.input" + std::to_string(input_size),
            [type, input_size] {
                run_dense_matmul_cpu_reference_case(type, "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32", 5,
                                                    4096, input_size);
            });
        suite.device_case("dense_matmul_postops." + type_name(type) + ".add.tokens5.outputs4160", [type, input_size] {
            run_dense_matmul_postops_cpu_reference_case(
                type, "loom_libs:ggml_mul_mat_skinny_input_f32_bias_residual_publish_f32", 5, 4160, false, true, false,
                input_size + 256);
        });
        suite.device_case("dense_matmul_postops." + type_name(type) + ".add.alias.tokens5.outputs4224",
                          [type, input_size] {
                run_dense_matmul_postops_cpu_reference_case(
                                  type, "loom_libs:ggml_mul_mat_skinny_input_f32_bias_residual_publish_f32", 5, 4224,
                                  false, true, true, input_size + 256);
            });
    }
    suite.device_case("dense_matmul.q4_k.skinny.tokens5.outputs4096.input8192", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32", 5,
                                            4096, 8192);
    });
    for (const int64_t input_size : { 6144, 6400, 6656 }) {
        suite.device_case(
            "dense_matmul.q4_k.skinny.tokens5.outputs5120.input" + std::to_string(input_size), [input_size] {
                              run_dense_matmul_cpu_reference_case(
                    GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32", 5, 5120, input_size);
                          });
        suite.device_case("dense_matmul_postops.q4_k.add.alias.tokens5.outputs5120.input" + std::to_string(input_size),
                          [input_size] {
                run_dense_matmul_postops_cpu_reference_case(
                                  GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_skinny_input_f32_bias_residual_publish_f32",
                                  5, 5120, false, true, true, input_size);
            });
    }
    suite.device_case("dense_matmul.q4_k.skinny.tokens4.outputs4096.input4096", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32", 4,
                                            4096, 4096);
    });
    suite.device_case("dense_matmul_postops.q4_k.add.tokens4.outputs4160.input6400", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_Q4_K,
                                                    "loom_libs:ggml_mul_mat_skinny_input_f32_bias_residual_publish_f32",
                                                    4, 4160, false, true, false, 6400);
    });
    suite.device_case("dense_matmul_postops.q4_k.add.alias.tokens4.outputs4224.input6656", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_Q4_K,
                                                    "loom_libs:ggml_mul_mat_skinny_input_f32_bias_residual_publish_f32",
                                                    4, 4224, false, true, true, 6656);
    });
    suite.device_case("endpoint_rmsnorm_q6k_q8.cpu_reference",
                      [] { run_endpoint_rmsnorm_q6k_q8_cpu_reference_case(); });
    suite.device_case("endpoint_rmsnorm_q6k_q8.row64.cpu_reference",
                      [] { run_endpoint_rmsnorm_q6k_q8_cpu_reference_case(true); });
    suite.device_case("endpoint_rmsnorm_q6k_q8.row64.tied_embedding",
                      [] { run_endpoint_rmsnorm_q6k_q8_cpu_reference_case(true, true); });
    suite.device_case("endpoint_rmsnorm_q6k_q8.cpu_reference.tokens17",
                      [] { run_endpoint_rmsnorm_q6k_q8_cpu_reference_case(false, false, 17); });
    suite.device_case("endpoint_rmsnorm_q6k_q8.row64.cpu_reference.tokens17",
                      [] { run_endpoint_rmsnorm_q6k_q8_cpu_reference_case(true, false, 17); });
    suite.device_case("dense_matmul.q6_k.skinny.tokens5.outputs4096.input16384", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q6_K, "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32", 5,
                                            4096, 16384);
    });
    suite.device_case("dense_matmul_postops.q6_k.add.tokens5.outputs4160.input16640", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_Q6_K,
                                                    "loom_libs:ggml_mul_mat_skinny_input_f32_bias_residual_publish_f32",
                                                    5, 4160, false, true, false, 16640);
    });
    suite.device_case("dense_matmul_postops.q6_k.add.alias.tokens5.outputs4224.input16640", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_Q6_K,
                                                    "loom_libs:ggml_mul_mat_skinny_input_f32_bias_residual_publish_f32",
                                                    5, 4224, false, true, true, 16640);
    });
    for (const TestWeightSource source : { TestWeightSource::Uploaded, TestWeightSource::Imported }) {
        for (const bool prefer_row64 : { false, true }) {
            PostOpsTestOptions options;
            options.weight_source = source;
            options.prefer_row64 = prefer_row64;
            options.nonzero_weight = true;
            options.varying_input = true;
            const std::string name = std::string("dense_matmul_postops.q4_k.nonzero_bias_residual.") +
                (source == TestWeightSource::Imported ? "imported." : "uploaded.") +
                (prefer_row64 ? "prefer_row64" : "default_policy");
            suite.device_case(name, [options] {
                run_dense_matmul_postops_cpu_reference_case(
                    GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_tiled_input_f32_bias_residual_publish_f32",
                    29, 128, true, true, false, 512, options);
            });
        }
    }
    PostOpsTestOptions row64_postops;
    row64_postops.weight_source = TestWeightSource::Imported;
    row64_postops.prefer_row64 = true;
    row64_postops.nonzero_weight = true;
    row64_postops.varying_input = true;
    for (const auto & shape : { std::pair<int64_t, int64_t>{ 12288, 4096 }, { 12544, 4160 } }) {
        const int64_t input_size = shape.first;
        const int64_t output_size = shape.second;
        suite.device_case("qwen9.q6_row64_f32_residual.k" + std::to_string(input_size),
                          [input_size, output_size, row64_postops] {
            auto options = row64_postops;
            options.prefill_before_decode = input_size == 12288;
            run_dense_matmul_postops_cpu_reference_case(
                GGML_TYPE_Q6_K, "loom_libs:ggml_mul_mat_vector_bias_residual_f32_f32",
                1, output_size, false, true, false, input_size, options);
        });
    }
    suite.device_case("qwen35.q6_row64_tiled_residual.tokens29", [row64_postops] {
        run_dense_matmul_postops_cpu_reference_case(
            GGML_TYPE_Q6_K, "loom_libs:ggml_mul_mat_tiled_input_f32_bias_residual_publish_f32",
            29, 1024, false, true, false, 3584, row64_postops);
    });
    for (const int64_t tokens : { 64, 66, 127 }) {
        suite.device_case("qwen3.q6_row64_short_residual.k3072.tokens" + std::to_string(tokens),
                          [tokens, row64_postops] {
            run_dense_matmul_postops_cpu_reference_case(
                GGML_TYPE_Q6_K, "loom_libs:ggml_mul_mat_q6_k_f32_wmma_prefill_m64_wave32",
                tokens, 1024, false, true, false, 3072, row64_postops);
        });
    }
    suite.device_case("minicpmv46.q4_row64_tiled_residual.tokens46", [row64_postops] {
        run_dense_matmul_postops_cpu_reference_case(
            GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_tiled_input_f32_bias_residual_publish_f32",
            46, 1024, false, true, false, 2048, row64_postops);
    });
    suite.device_case("qwen9.q4_row64_f32_residual.k4096", [row64_postops] {
        run_dense_matmul_postops_cpu_reference_case(
            GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_vector_bias_residual_f32_f32",
            1, 4096, false, true, false, 4096, row64_postops);
    });
    for (const int64_t tokens : { 1, 3, 5 }) {
        suite.device_case(
            "dense_matmul.q4_k.contiguous.tokens" + std::to_string(tokens) + ".outputs256.input5120", [tokens] {
                run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K,
                    tokens == 1 ? "loom_libs:ggml_mul_mat_vector_f32_f32" :
                                  "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32",
                    tokens, 256, 5120, true);
            });
        suite.device_case(
            "dense_matmul.q6_k.contiguous.tokens" + std::to_string(tokens) + ".outputs256.input5120", [tokens] {
                run_dense_matmul_cpu_reference_case(GGML_TYPE_Q6_K,
                    tokens == 1 ? "loom_libs:ggml_mul_mat_vector_f32_f32" :
                                  "loom_libs:ggml_mul_mat_skinny_input_f32_publish_f32",
                    tokens, 256, 5120, true, true);
            });
    }
    suite.device_case("dense_matmul.q6_k.vector_q6.tokens1.outputs256.input5120", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q6_K, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, 256, 5120,
                                            true);
    });
    suite.device_case("dense_matmul.q6_k.vector_q6.tokens1.outputs320.input512", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q6_K, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, 320, 512,
                                            true);
    });
}

static void register_rmsnorm_and_scheduling_cases(Suite & suite) {
    suite.host_case("support.lfm_head_rope.availability", [] { run_lfm_head_rope_availability_checks(); });
    suite.host_case("gemma_post_proj.matcher_negatives", [] { run_gemma_post_proj_matcher_negatives(); });
    for (const int64_t token_count : { 1, 3, 64 }) {
        suite.device_case("gemma_post_proj.tokens" + std::to_string(token_count),
                          [token_count] { run_gemma_post_proj_cpu_reference_case(token_count); });
    }
    suite.device_case("gemma_post_proj.normalized_add.tokens3",
                      [] { run_gemma_post_proj_cpu_reference_case(3, true); });
    suite.device_case("rmsnorm.default", [] { run_rmsnorm_cpu_reference_case(); });
    for (const int64_t hidden_size : { 64, 192, 448, 512, 576, 1024 }) {
        suite.device_case("rmsnorm.reduction_boundary.hidden" + std::to_string(hidden_size),
                          [hidden_size] { run_rmsnorm_cpu_reference_case(hidden_size, 3); });
    }
    suite.device_case("rmsnorm.hidden3840.tokens18", [] { run_rmsnorm_cpu_reference_case(3840, 18, 1.0e-6f); });
    for (const int64_t token_count : { 2, 23 }) {
        suite.device_case("strided_rmsnorm.tokens" + std::to_string(token_count),
                          [token_count] { run_strided_rmsnorm_cpu_reference_case(token_count); });
    }
    suite.device_case("strided_rmsnorm_binary.minicpm_pp512_witness",
                      [] { run_strided_rmsnorm_binary_cpu_reference_case(); });
    suite.device_case("rmsnorm_binary_add.cpu_reference", [] { run_rmsnorm_binary_add_cpu_reference_case(); });
    suite.device_case("rmsnorm_gate.silu.hidden128.tokens1.stride7",
                      [] { run_rmsnorm_gate_cpu_reference_case(128, 1, 7, GGML_UNARY_OP_SILU); });
    suite.device_case("rmsnorm_gate.gelu.hidden256.tokens3.stride3",
                      [] { run_rmsnorm_gate_cpu_reference_case(256, 3, 3, GGML_UNARY_OP_GELU); });
    suite.device_case("rmsnorm_gate.relu.hidden512.tokens3.stride5",
                      [] { run_rmsnorm_gate_cpu_reference_case(512, 3, 5, GGML_UNARY_OP_RELU); });
    suite.device_case("rmsnorm_gate.gelu_erf.hidden1024.tokens1.stride4",
                      [] { run_rmsnorm_gate_cpu_reference_case(1024, 1, 4, GGML_UNARY_OP_GELU_ERF); });
    suite.device_case("rmsnorm_gate.silu.hidden128.tokens48.stride512",
                      [] { run_rmsnorm_gate_cpu_reference_case(128, 48, 512, GGML_UNARY_OP_SILU); });
    suite.device_case("rmsnorm_mul.hidden3840.tokens18", [] { run_rmsnorm_mul_cpu_reference_case(3840, 18, 1.0e-6f); });
    for (const int64_t hidden_size : { 1024, 2048, 2560, 3072, 4096, 5120 }) {
        suite.device_case("rmsnorm_mul.lowtoken.random.hidden" + std::to_string(hidden_size) + ".tokens1",
                          [hidden_size] { run_rmsnorm_mul_cpu_reference_case(hidden_size, 1, 1.0e-6f); });
        suite.device_case("rmsnorm_mul.lowtoken.adversarial.hidden" + std::to_string(hidden_size) + ".tokens1",
                          [hidden_size] { run_rmsnorm_mul_cpu_reference_case(hidden_size, 1, 1.0e-5f, true); });
    }
    for (const int64_t hidden_size : { 2048, 5120 }) {
        for (const int64_t token_count : { 2, 4 }) {
            suite.device_case("rmsnorm_mul.lowtoken.random.hidden" + std::to_string(hidden_size) + ".tokens" +
                                  std::to_string(token_count),
                              [hidden_size, token_count] {
                                  run_rmsnorm_mul_cpu_reference_case(hidden_size, token_count, 1.0e-6f);
                              });
        }
    }
    suite.device_case("gemma_scaled_rmsnorm.cpu_reference", [] { run_gemma_scaled_rmsnorm_cpu_reference_case(); });
    suite.device_case("gemma_scaled_rmsnorm_mul.cpu_reference",
                      [] { run_gemma_scaled_rmsnorm_mul_cpu_reference_case(); });
    suite.device_case("scheduled.scale_rmsnorm", [] { run_scheduled_hrx_scale_rmsnorm_case(); });
    suite.device_case("scheduled.rmsnorm_scale", [] { run_scheduled_hrx_rmsnorm_scale_case(); });
    suite.device_case("scheduled.rmsnorm_view_scale", [] { run_scheduled_hrx_rmsnorm_view_scale_case(); });
    suite.device_case("external_view_input_rmsnorm", [] { run_external_view_input_rmsnorm_case(); });
    suite.device_case("split_local_view_alias_import", [] { run_split_local_view_alias_import_case(); });
    suite.device_case("set_rows.strided_cache.i32", [] { run_strided_set_rows_case(GGML_TYPE_I32); });
    suite.device_case("set_rows.strided_cache.i64", [] { run_strided_set_rows_case(GGML_TYPE_I64); });
    suite.device_case("rope_set_rows.cpu_reference", [] { run_rope_set_rows_cpu_reference_case(); });

    for (const int64_t head_count : { 8, 32 }) {
        for (const int64_t token_count : { 1, 64 }) {
            suite.device_case(
                "lfm_head_rope.query.heads" + std::to_string(head_count) + ".tokens" + std::to_string(token_count),
                [head_count, token_count] { run_lfm_head_rope_cpu_reference_case(head_count, token_count, false); });
        }
    }
    suite.device_case("lfm_head_rope.query.heads7.tokens3", [] { run_lfm_head_rope_cpu_reference_case(7, 3, false); });
    for (const int64_t token_count : { 1, 64 }) {
        suite.device_case("lfm_head_rope.cache.heads8.tokens" + std::to_string(token_count),
                          [token_count] { run_lfm_head_rope_cpu_reference_case(8, token_count, true); });
    }
    suite.host_case("attention_postprocess.cpu_unit_factors", [] { run_rope_unit_factors_cpu_reference_case(); });
    suite.device_case("attention_postprocess.cpu_reference", [] {
        const auto explicit_unit = run_attention_postprocess_cpu_reference_case();
        const auto implicit = run_attention_postprocess_cpu_reference_case(false, true);
        require_close(explicit_unit.first, implicit.first, 1.0e-4f, 1.0e-4f);
        require_close(explicit_unit.second, implicit.second, 1.0e-3f, 1.0e-3f);
    });
    suite.device_case("attention_postprocess.decode_factors", [] { run_attention_postprocess_cpu_reference_case(true); });
    suite.device_case("attention_postprocess.decode_q4_native", [] {
        run_attention_postprocess_cpu_reference_case(true, false, false, GGML_TYPE_Q4_K);
    });
    suite.device_case("attention_postprocess.decode_uploaded_key", [] {
        run_attention_postprocess_cpu_reference_case(true, false, true, GGML_TYPE_Q6_K, true);
    });
    for (ggml_type value_type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.device_case("attention_postprocess.decode_row64." + type_name(value_type), [value_type] {
            run_attention_postprocess_cpu_reference_case(true, false, true, value_type);
        });
    }
    suite.device_case("attention_postprocess.metadata_reuse",
                      [] { run_attention_postprocess_metadata_reuse_case(); });
    suite.device_case("routed_moe.q4_k.next_rmsnorm", [] { run_routed_moe_cpu_reference_case(GGML_TYPE_Q4_K, true); });
    suite.host_case("routed_moe.codebook_admission", [] { run_routed_codebook_admission_checks(); });
    for (auto type : { GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS }) {
        for (int64_t tokens : { 1, 6 }) {
            suite.device_case("routed_standalone." + type_name(type) + ".tokens" + std::to_string(tokens), [=] {
                run_routed_pair_cpu_reference_case(type, GGML_TYPE_Q4_K, tokens, true);
            });
        }
    }
    suite.device_case("routed_pair.iq2_xs.iq2_xxs.tiled.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, 6);
    });
    suite.device_case("routed_pair.iq1_s.iq2_xs.skinny.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XS, 1);
    });
    suite.device_case("routed_pair.iq2_xxs.iq1_s.tiled.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_S, 6);
    });
    suite.device_case("routed_pair.iq1_s.iq3_xxs.skinny.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_IQ1_S, GGML_TYPE_IQ3_XXS, 1);
    });
    suite.device_case("routed_pair.iq3_xxs.iq1_s.tiled.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, 6);
    });
    suite.device_case("routed_pair.iq3_xxs.iq3_xxs.skinny.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, 1);
    });
    suite.device_case("routed_pair.iq3_xxs.iq3_xxs.tiled.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, 6);
    });
    suite.device_case("routed_pair.iq3_xxs.q4_k.skinny.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_IQ3_XXS, GGML_TYPE_Q4_K, 1);
    });
    suite.device_case("routed_pair.q4_k.iq3_xxs.tiled.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_IQ3_XXS, 6);
    });
    suite.device_case("flash_attention.asymmetric", [] { run_asymmetric_flash_attention_cpu_reference_case(); });
    suite.device_case("routed_moe.q6_k", [] { run_routed_moe_cpu_reference_case(GGML_TYPE_Q6_K, false); });
    suite.device_case("decode_attention_qkv.scheduling", [] { run_decode_attention_qkv_scheduling_case(); });
    suite.host_case("decode_attention_qkv.alias_scheduling", [] { run_decode_attention_qkv_scheduling_case(true); });
    suite.device_case("decode_routed_moe.q6_k_gate_up", [] {
        run_decode_routed_moe_scheduling_case({ GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K });
    });
    suite.device_case("decode_routed_moe.q6_k_gate", [] {
        run_decode_routed_moe_scheduling_case({ GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K });
    });
    suite.device_case("decode_routed_moe.q6_k_up", [] {
        run_decode_routed_moe_scheduling_case({ GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K });
    });
    suite.device_case("decode_routed_moe.q4_k", [] { run_decode_routed_moe_scheduling_case({ GGML_TYPE_Q4_K }); });
    suite.device_case("decode_routed_moe.q6_k", [] { run_decode_routed_moe_scheduling_case({ GGML_TYPE_Q6_K }); });
    suite.device_case("decode_routed_moe.final_q6_duplicate_route", [] {
        run_decode_routed_moe_scheduling_case({ GGML_TYPE_Q6_K }, false, true, false, false, true);
    });
    suite.device_case("decode_routed_moe.final_q6_observable_residual_alias", [] {
        run_decode_routed_moe_scheduling_case({ GGML_TYPE_Q6_K }, false, true, false, true, false, true);
    });
    suite.device_case("decode_routed_moe.final_q6", [] {
        run_decode_routed_moe_scheduling_case({ GGML_TYPE_Q6_K }, false, true);
    });
    suite.device_case("decode_routed_moe.final_q6_observable_down", [] {
        run_decode_routed_moe_scheduling_case({ GGML_TYPE_Q6_K }, false, true, true);
    });
    suite.device_case("decode_routed_moe.final_q6_observable_residual_input", [] {
        run_decode_routed_moe_scheduling_case({ GGML_TYPE_Q6_K }, false, true, false, true);
    });
    suite.device_case("decode_routed_moe.q6_k.alias_gate_input",
                      [] { run_decode_routed_moe_scheduling_case({ GGML_TYPE_Q6_K }, true); });
    suite.device_case("rmsnorm_mul.hidden256.tokens1", [] { run_rmsnorm_mul_case(256, 1); });
    suite.device_case("rmsnorm_mul.hidden256.tokens4", [] { run_rmsnorm_mul_case(256, 4); });
    suite.device_case("rmsnorm_mul.hidden2048.tokens1", [] { run_rmsnorm_mul_case(2048, 1); });
    suite.device_case("router_projection.tokens4", [] { run_router_projection_case(4); });
    suite.device_case("imported_native_weight", [] { run_imported_native_weight_case(); });
    suite.device_case("mutable_host_input_after_writeback.cpu", [] { run_mutable_host_input_after_writeback_case(false); });
    suite.device_case("mutable_host_input_after_writeback.hrx", [] { run_mutable_host_input_after_writeback_case(true); });
    suite.device_case("weight_persistence_sequence", [] { run_weight_persistence_sequence_case(); });
    suite.device_case("failed_submission_weight_lifetime", [] { run_failed_submission_weight_lifetime_case(); });
    suite.device_case("failed_submission_weight_lifetime.uncached", [] { run_failed_submission_weight_lifetime_case(true); });
    suite.device_case("imported_packed_weight.q4_k", [] { run_imported_packed_weight_case(GGML_TYPE_Q4_K); });
    suite.device_case("imported_packed_weight.q6_k", [] { run_imported_packed_weight_case(GGML_TYPE_Q6_K); });
    suite.device_case("mixed_weight_layout_program.q4_k", [] { run_mixed_weight_layout_program_case(GGML_TYPE_Q4_K); });
    suite.device_case("mixed_weight_layout_program.q6_k", [] { run_mixed_weight_layout_program_case(GGML_TYPE_Q6_K); });
    // Standard GGUF weights are immutable: native host copies can be retained across token inputs.
    suite.device_case("cpu_host_native_weight.q4_k", [] {
        run_imported_packed_weight_case(GGML_TYPE_Q4_K, PackedWeightSourceKind::CpuHost);
    });
    suite.device_case("cpu_host_native_weight.q6_k", [] {
        run_imported_packed_weight_case(GGML_TYPE_Q6_K, PackedWeightSourceKind::CpuHost);
    });
    suite.device_case("hrx_host_native_weight.q4_k", [] {
        run_imported_packed_weight_case(GGML_TYPE_Q4_K, PackedWeightSourceKind::HrxHost);
    });
    suite.device_case("coherent_subregion_native_weight.q4_k", [] {
        run_imported_packed_weight_case(GGML_TYPE_Q4_K, PackedWeightSourceKind::CoherentSubregion);
    });
    suite.device_case("q4_prefill_source_eligibility", [] { run_q4_prefill_source_eligibility_case(); });
    suite.device_case("uploaded_native_q6_vector", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q6_K, "loom_libs:ggml_mul_mat_vector_f32_f32", 1, 128,
                                            2048, false, false, GGML_TYPE_COUNT, true);
    });
    suite.device_case("uploaded_native_gated_q4", [] {
        run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                                   "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot", 2, 128,
                                                   GGML_GLU_OP_SWIGLU, 2048, true);
    });
    suite.device_case("mixed_symmetric_source_eligibility", [] { run_mixed_symmetric_source_eligibility_case(); });
    for (int64_t tokens : { 1, 2, 8 }) {
        for (int64_t stride : { 8, 128 }) {
            suite.device_case("scalar_3d_get_rows.tokens" + std::to_string(tokens) + ".stride" +
                                  std::to_string(stride),
                              [=] { run_scalar_3d_get_rows_case(tokens, stride, ScalarGetRowsScenario::Expanded); });
        }
    }
    for (int64_t stride : { 8, 128 }) {
        suite.device_case("scalar_3d_get_rows.invalid_ids.stride" + std::to_string(stride),
                          [=] { run_scalar_3d_get_rows_case(2, stride, ScalarGetRowsScenario::ExpandedInvalidIds); });
    }
    for (int64_t tokens : { 1, 2, 8, 128 }) {
        for (int64_t stride : { 8, 128 }) {
            suite.device_case("standalone_repeat_get_rows_scalar_3d.tokens" + std::to_string(tokens) + ".stride" +
                                  std::to_string(stride),
                              [=] { run_scalar_3d_get_rows_case(tokens, stride, ScalarGetRowsScenario::Repeated); });
        }
    }
    suite.device_case("standalone_repeat_get_rows_scalar_3d.invalid_ids", [] {
        run_scalar_3d_get_rows_case(2, 128, ScalarGetRowsScenario::RepeatedInvalidIds);
    });
    suite.device_case("standalone_repeat_get_rows_scalar_3d.exposed_repeat", [] {
        run_scalar_3d_get_rows_case(2, 128, ScalarGetRowsScenario::RepeatedExposed);
    });
    suite.device_case("standalone_repeat_copy_bits.rows1", [] { run_repeat_copy_bits_case(1); });
    suite.device_case("standalone_repeat_copy_bits.rows512", [] { run_repeat_copy_bits_case(512); });
    for (ggml_type weight_type : { GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        for (int64_t token_count : { 2, 8 }) {
            suite.device_case("mul_mat_id_expert_scale." + std::string(ggml_type_name(weight_type)) + ".tokens" +
                                  std::to_string(token_count),
                              [=] { run_mul_mat_id_expert_scale_case(weight_type, token_count, 8); });
        }
    }
    suite.device_case("mul_mat_id_expert_scale.invalid_ids.compact", [] {
        run_mul_mat_id_expert_scale_case(GGML_TYPE_Q5_1, 2, 8, true);
    });
    suite.device_case("mul_mat_id_expert_scale.single_row_large_stride",
                      [] { run_mul_mat_id_expert_scale_case(GGML_TYPE_Q5_1, 1, 1024); });
    suite.device_case("mul_mat_id_expert_scale.exposed_matmul", [] {
        run_mul_mat_id_expert_scale_case(GGML_TYPE_Q5_1, 2, 8, false, true);
    });
    for (int64_t tokens : { 1, 2, 4, 8 }) {
        suite.device_case("router_top8.tokens" + std::to_string(tokens), [=] { run_router_top8_case(tokens); });
    }
    for (int64_t experts : { 128, 256, 512 }) {
        for (int64_t tokens : { 1, 2, 512 }) {
            suite.device_case("router_common_matmul.experts" + std::to_string(experts) + ".tokens" + std::to_string(tokens),
                              [=] { run_router_common_matmul_case(experts, tokens); });
        }
    }
    suite.device_case("qwen_flash_attention", [] { run_qwen_flash_attention_case(); });
}

static void register_flash_attention_cases(Suite & suite) {
    suite.host_case("partition_flash_attention.schedule", [] {
        for (uint32_t cu : { 40u, 96u }) {
            for (int64_t n : { 64, 255, 256, 257, 2048, 2049, 4096, 4097, 65536, 65537, 262144 }) {
                run_partition_flash_attention_case(8, 2, 256, n, true, false, 1, false, cu, cu == 40 ? 32 : 64);
                run_partition_flash_attention_case(8, 2, 256, n, false, false, 1, false, cu, cu == 40 ? 32 : 64);
                run_partition_flash_attention_case(32, 4, 128, n, false, false, 1, false, cu, cu == 40 ? 16 : 32);
            }
        }
        // Unknown topology falls back; extreme counts respect tile and scratch bounds.
        run_partition_flash_attention_case(8, 2, 256, 4096, false, false, 1, false, 0);
        run_partition_flash_attention_case(8, 2, 256, 262144, false, false, 1, false, 1, 16);
        run_partition_flash_attention_case(8, 2, 256, 2049, false, false, 1, false, 4096, 64);
        run_partition_flash_attention_case(8, 2, 256, 262144, false, false, 1, false, 4096, 256);
        run_partition_flash_attention_case(8, 2, 256, 4096, false, false, 2);
        run_partition_flash_attention_case(16, 1, 64, 4096, false, false);
        run_partition_flash_attention_case(8, 2, 256, 4096, false, false, 1, true);
    });
    for (int64_t n : { 255, 256, 2048, 2049 }) {
        suite.device_case("partition_flash_attention.crossover.gated." + std::to_string(n), [n] {
            run_partition_flash_attention_case(8, 2, 256, n, true, true);
        });
        suite.device_case("partition_flash_attention.crossover.ungated." + std::to_string(n), [n] {
            run_partition_flash_attention_case(32, 4, 128, n, false, true);
        });
    }
    suite.device_case("partition_flash_attention.max_context", [] {
        run_partition_flash_attention_case(32, 4, 128, 262144, false, true);
    });
    suite.device_case("partition_flash_attention.gated.empty_tail_replay", [] {
        run_partition_flash_attention_case(8, 2, 256, 32769, true, true);
    });
    suite.device_case("partition_flash_attention.ungated.empty_tail_replay", [] {
        run_partition_flash_attention_case(32, 4, 128, 65537, false, true);
    });
    for (const auto & shape : std::vector<std::array<int64_t, 3>>{
             { 1,  31,  23  },
             { 1,  64,  7   },
             { 1,  65,  63  },
             { 1,  256, 7   },
             { 17, 200, 197 },
             { 4,  257, 253 },
             { 1,  31,  0   }
    }) {
        const std::string name = "common_flash_attention.masked_storage.query" + std::to_string(shape[0]) + ".kv" +
                                 std::to_string(shape[1]) + ".visible" + std::to_string(shape[2]);
        suite.device_case(name, [shape] { run_flash_attention_masked_storage_case(shape[0], shape[1], shape[2]); });
    }
    for (const auto & shape : std::vector<std::array<int64_t, 5>>{
             { 3,    1024, 257,  64, 1 },
             { 6,    1055, 264,  32, 3 },
             { 8,    512,  260,  16, 4 },
             { 16,   1055, 264,  16, 3 },
             { 17,   257,  253,  64, 4 },
             { 128,  257,  253,  16, 1 },
             { 129,  257,  253,  16, 1 },
             { 512,  1024, 768,  16, 1 },
             { 2048, 2111, 2111, 16, 1 }
    }) {
        const std::string name =
            "common_flash_attention.query_mask.query" + std::to_string(shape[0]) + ".heads" + std::to_string(shape[3]);
        suite.device_case(name, [shape] {
            run_flash_attention_masked_storage_case(shape[0], shape[1], shape[2], shape[3], shape[4]);
        });
    }
    suite.device_case("common_flash_attention.precision.running_total",
                      [] { run_flash_attention_masked_storage_case(1, 4096, 4096, 4, 1, true); });
    suite.device_case("common_flash_attention.precision.f32.query3",
                      [] { run_flash_attention_masked_storage_case(3, 1024, 257, 64, 1, false, true); });
    suite.device_case("common_flash_attention.precision.f32.query6",
                      [] { run_flash_attention_masked_storage_case(6, 1055, 264, 32, 3, false, true); });
    suite.device_case("common_flash_attention.precision.f32.query512",
                      [] { run_flash_attention_masked_storage_case(512, 1024, 768, 16, 1, false, true); });
    suite.device_case("common_flash_attention.prefill.head128.query256.kv256.exact", [] {
        run_common_flash_attention_cpu_reference_case(128, 256, 256, 1.0f / std::sqrt(128.0f),
                                                      "loom_libs:ggml_flash_attention_f32_f16_wmma", -1,
                                                      ggml::hrx::WorkloadSpecialization::Exact);
    });
    suite.device_case("common_flash_attention.long_uniform.kv65536", [] {
        run_long_flash_attention_analytic_case(LongFlashAttentionPattern::Uniform);
    });
    suite.device_case("common_flash_attention.long_values.kv262144", [] {
        run_long_flash_attention_analytic_case(LongFlashAttentionPattern::ChannelValues);
    });
    suite.device_case("common_flash_attention.long_mask_tail.query17.kv65537", [] {
        run_long_flash_attention_analytic_case(LongFlashAttentionPattern::AlternatingBlocksTail);
    });
    for (int64_t head_size = 64; head_size <= 512; head_size += 64) {
        suite.device_case("common_flash_attention.decode.head" + std::to_string(head_size) + ".query2.kv65",
                          [head_size] {
                              run_common_flash_attention_cpu_reference_case(
                                  head_size, 2, 65, 1.0f / std::sqrt(static_cast<float>(head_size)),
                                  "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8");
                          });
        suite.device_case(
            "common_flash_attention.prefill.head" + std::to_string(head_size) + ".query16.kv64", [head_size] {
                run_common_flash_attention_cpu_reference_case(
                    head_size, 16, 64, 1.0f / std::sqrt(static_cast<float>(head_size)),
                    "loom_libs:ggml_flash_attention_f32_f16_wmma", -1, ggml::hrx::WorkloadSpecialization::Dynamic);
            });
        suite.device_case(
            "common_flash_attention.prefill.head" + std::to_string(head_size) + ".query17.kv65", [head_size] {
                run_common_flash_attention_cpu_reference_case(head_size, 17, 65,
                                                              1.0f / std::sqrt(static_cast<float>(head_size)),
                                                              "loom_libs:ggml_flash_attention_f32_f16_wmma");
            });
    }
    suite.device_case("common_flash_attention.decode.head96.query2.kv4.capacity320", [] {
        run_common_flash_attention_cpu_reference_case(
            96, 2, 4, 1.0f / std::sqrt(96.0f), "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8", 320);
    });
    suite.device_case("common_flash_attention.decode.head320.query2.kv64.capacity64", [] {
        run_common_flash_attention_cpu_reference_case(
            320, 2, 64, 1.0f / std::sqrt(320.0f), "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8",
            64);
    });
    suite.device_case("qwen_decode_split_flash_attention.query1.kv2048.common", [] {
        run_qwen_decode_split_flash_attention_scheduling_case(1, 2048, true);
    });
    suite.device_case("qwen_decode_split_flash_attention.query1.kv512",
                      [] { run_qwen_decode_split_flash_attention_scheduling_case(1, 512); });
    suite.device_case("qwen_decode_split_flash_attention.query4.kv513",
                      [] { run_qwen_decode_split_flash_attention_scheduling_case(4, 513); });
    suite.device_case("qwen_decode_split_flash_attention.query1.kv512.masked",
                      [] { run_qwen_decode_split_flash_attention_scheduling_case(1, 512, true); });
    suite.device_case("qwen_decode_split_flash_attention.query1.kv512.masked.head96.value64", [] {
        run_qwen_decode_split_flash_attention_scheduling_case(1, 512, true, 96, 64, 1.0f / std::sqrt(96.0f));
    });
    suite.device_case("qwen_decode_split_flash_attention.query4.kv513.masked.head96.value64", [] {
        run_qwen_decode_split_flash_attention_scheduling_case(4, 513, true, 96, 64, 1.0f / std::sqrt(96.0f));
    });
    suite.device_case("qwen_decode_attention_output_next_q8.row64_no_selectors",
                      [] { run_qwen_decode_attention_output_next_q8_scheduling_case(false, true); });
    suite.device_case("qwen_decode_attention_output_next_q8.row64_selectors",
                      [] { run_qwen_decode_attention_output_next_q8_scheduling_case(true, true); });
    suite.device_case("qwen_output_reference.shared_wave64", [] { run_qwen_output_row64_reference_case(true, true); });
    suite.device_case("qwen_output_reference.native", [] { run_qwen_output_row64_reference_case(false); });
    suite.device_case("qwen_output_reference.row64", [] { run_qwen_output_row64_reference_case(true); });
    suite.device_case("qwen_decode_attention_output_next_q8.no_selectors",
                      [] { run_qwen_decode_attention_output_next_q8_scheduling_case(false); });
    suite.device_case("qwen_decode_attention_output_next_q8.selectors",
                      [] { run_qwen_decode_attention_output_next_q8_scheduling_case(true); });
}

static void register_hrx_ops_cases(Suite & suite) {
    register_basic_ops_cases(suite);
    register_dense_matmul_cases(suite);
    register_rmsnorm_and_scheduling_cases(suite);
    register_flash_attention_cases(suite);
}

int main(int argc, char ** argv) {
    Suite suite(test_runner::Config::with_prefix("HRX test", "hrx", "GGML_HRX_TEST"));
    register_hrx_ops_cases(suite);

    test_runner::Options options;
    if (!suite.parse_options(argc, argv, options)) {
        suite.print_usage(argc > 0 ? argv[0] : "hrx-ops-test");
        return 2;
    }
    if (options.help) {
        return suite.run(options, false);
    }

    const bool run_vector_cap_experiment = std::getenv("GGML_HRX_RUN_VECTOR_CAP_EXPERIMENT") != nullptr;
    const bool run_vector_publish_test   = std::getenv("GGML_HRX_RUN_VECTOR_PUBLISH_TEST") != nullptr;
    const bool run_vector_postops_test   = std::getenv("GGML_HRX_RUN_VECTOR_POSTOPS_TEST") != nullptr;

    const bool has_device = ggml_backend_hrx_get_device_count() != 0;
    if (!options.runner_control && run_vector_cap_experiment) {
        run_vector_output_capacity_experiment();
        return 0;
    }
    if (!options.runner_control && run_vector_publish_test) {
        run_vector_q8_publish_cpu_reference_case();
        return 0;
    }
    if (!options.runner_control && run_vector_postops_test) {
        run_vector_postops_cpu_reference_case();
        return 0;
    }

    return suite.run(options, has_device);
}
