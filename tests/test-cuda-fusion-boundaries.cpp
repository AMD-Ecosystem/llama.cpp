#include "graph.cuh"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

struct execution_case {
    const char * name;
    bool reshape;
    int offset;
    int external;
    int mode;
    int stream;
    bool fusion;
};

static const execution_case execution_cases[] = {
    { "view-main",          false, 0, 0, GGML_ROPE_TYPE_NORMAL, 0, true  },
    { "view-aux",           false, 0, 0, GGML_ROPE_TYPE_NORMAL, 1, true  },
    { "reshape-main",       true,  0, 0, GGML_ROPE_TYPE_NORMAL, 0, true  },
    { "reshape-aux",        true,  0, 0, GGML_ROPE_TYPE_NORMAL, 1, true  },
    { "neox-view",          false, 0, 0, GGML_ROPE_TYPE_NEOX,   0, true  },
    { "neox-reshape",       true,  0, 0, GGML_ROPE_TYPE_NEOX,   1, true  },
    { "aligned-normal",    false, 2, 0, GGML_ROPE_TYPE_NORMAL, 1, true  },
    { "aligned-neox",       true,  2, 0, GGML_ROPE_TYPE_NEOX,   0, true  },
    { "misaligned-view",    false, 1, 0, GGML_ROPE_TYPE_NORMAL, 0, false },
    { "misaligned-reshape", true,  1, 0, GGML_ROPE_TYPE_NORMAL, 1, false },
    { "rope-consumer",      false, 0, 1, GGML_ROPE_TYPE_NORMAL, 0, false },
    { "flatten-consumer",   true,  0, 2, GGML_ROPE_TYPE_NORMAL, 1, false },
};

struct node_spec {
    ggml_op op;
    int stream = -1;
    bool empty = false;
};

static bool check(const char * name, std::initializer_list<node_spec> specs, int join, int first, int stream, int expected) {
    std::vector<ggml_tensor> tensors(specs.size());
    std::vector<ggml_tensor *> nodes;
    ggml_cuda_concurrent_event event;
    event.join_node = nullptr;
    size_t index = 0;
    for (const node_spec & spec : specs) {
        ggml_tensor & tensor = tensors[index];
        tensor.type = GGML_TYPE_F32;
        tensor.op = spec.op;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            tensor.ne[d] = 1;
        }
        if (spec.empty) {
            tensor.ne[0] = 0;
        }
        nodes.push_back(&tensor);
        if (spec.stream >= 0) {
            event.stream_mapping.emplace(&tensor, spec.stream);
        }
        if ((int) index == join) {
            event.join_node = &tensor;
        }
        ++index;
    }
    ggml_cgraph graph = {};
    graph.n_nodes = (int) nodes.size();
    graph.nodes = nodes.data();
    const auto before = event.stream_mapping;
    const int actual = event.fusion_end(&graph, first, stream);
    const bool ok = actual == expected && before == event.stream_mapping;
    std::printf("%s: %s (end %d, expected %d, map unchanged %d)\n", name, ok ? "OK" : "FAIL", actual, expected, before == event.stream_mapping);
    return ok;
}

struct execution_graph {
    ggml_context * ctx;
    ggml_backend_buffer_t buffer;
    ggml_cgraph * graph;
    ggml_tensor * input;
    ggml_tensor * pos;
    ggml_tensor * rows;
    ggml_tensor * owner;
    ggml_tensor * fork;
    ggml_tensor * rope;
    ggml_tensor * flatten;
    ggml_tensor * set_rows;
    ggml_tensor * other;
    ggml_tensor * join;
    ggml_tensor * consumer = nullptr;
    static constexpr int64_t row_indices[] = {7, 0, 4, 2};
    static constexpr float cache_canary = -7.0f;
    static constexpr float rope_canary = -12345.0f;

    execution_graph(ggml_backend_t backend, const execution_case & test) {
        ctx = ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        GGML_ASSERT(ctx);
        graph = ggml_new_graph(ctx);
        input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 2, 4);
        pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 4);
        owner = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 256*8 + 4);
        fork = ggml_dup(ctx, input);
        rope = ggml_rope(ctx, fork, pos, 128, test.mode);
        flatten = test.reshape ? ggml_reshape_2d(ctx, rope, 256, 4) :
                                 ggml_view_2d(ctx, rope, 256, 4, rope->nb[2], 0);
        ggml_tensor * storage = ggml_view_2d(ctx, owner, 256, 8, 256*sizeof(ggml_fp16_t), test.offset*sizeof(ggml_fp16_t));
        if (test.reshape) {
            storage = ggml_reshape_2d(ctx, storage, 256, 8);
        }
        set_rows = ggml_set_rows(ctx, storage, flatten, rows);
        other = ggml_cast(ctx, ggml_reshape_2d(ctx, fork, 256, 4), GGML_TYPE_F16);
        join = ggml_concat(ctx, set_rows, other, 1);
        ggml_build_forward_expand(graph, join);
        if (test.external) {
            consumer = ggml_scale(ctx, test.external == 1 ? rope : flatten, 0.5f);
            ggml_build_forward_expand(graph, consumer);
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buffer);
    }

    ~execution_graph() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    void initialize(int iteration) {
        for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
            if (!tensor->view_src && tensor != input && tensor != pos && tensor != rows && tensor != owner && tensor != rope) {
                ggml_backend_tensor_memset(tensor, 0xa5, 0, ggml_nbytes(tensor));
            }
        }
        std::vector<float> data(ggml_nelements(input));
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = float(int((i*17 + iteration*13) % 101) - 50)/64.0f;
        }
        ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
        const int32_t positions[] = {11 + iteration, 23 + iteration, 47 + iteration, 89 + iteration};
        ggml_backend_tensor_set(pos, positions, 0, sizeof(positions));
        ggml_backend_tensor_set(rows, row_indices, 0, sizeof(row_indices));
        std::vector<ggml_fp16_t> cache(ggml_nelements(owner), ggml_fp32_to_fp16(cache_canary));
        ggml_backend_tensor_set(owner, cache.data(), 0, ggml_nbytes(owner));
        std::vector<float> sentinel(ggml_nelements(rope), rope_canary);
        ggml_backend_tensor_set(rope, sentinel.data(), 0, ggml_nbytes(rope));
    }
};

static bool compare_tensor(ggml_tensor * actual, ggml_tensor * expected, const void * downloaded = nullptr, const std::vector<bool> * written = nullptr) {
    std::vector<unsigned char> storage;
    if (!downloaded) {
        storage.resize(ggml_nbytes(actual));
        ggml_backend_tensor_get(actual, storage.data(), 0, storage.size());
        downloaded = storage.data();
    }
    const auto * a = static_cast<const unsigned char *>(downloaded);
    std::vector<unsigned char> b(ggml_nbytes(expected));
    ggml_backend_tensor_get(expected, b.data(), 0, b.size());
    const ggml_fp16_t canary = ggml_fp32_to_fp16(execution_graph::cache_canary);
    for (int64_t i = 0; i < ggml_nelements(actual); ++i) {
        float x, y;
        if (actual->type == GGML_TYPE_F16) {
            ggml_fp16_t ax, by;
            std::memcpy(&ax, a + i*sizeof(ax), sizeof(ax));
            std::memcpy(&by, b.data() + i*sizeof(by), sizeof(by));
            if (written && !(*written)[i]) {
                if (std::memcmp(&ax, &canary, sizeof(ax)) || std::memcmp(&by, &canary, sizeof(by))) {
                    std::fprintf(stderr, "Exact canary mismatch at %lld\n", (long long) i);
                    return false;
                }
                continue;
            }
            x = ggml_fp16_to_fp32(ax);
            y = ggml_fp16_to_fp32(by);
        } else {
            std::memcpy(&x, a + i*sizeof(x), sizeof(x));
            std::memcpy(&y, b.data() + i*sizeof(y), sizeof(y));
        }
        if (!std::isfinite(x) || !std::isfinite(y) || std::fabs(x - y) > 2e-3f + 2e-3f*std::fabs(y)) {
            std::fprintf(stderr, "Tensor mismatch at %lld: GPU %g, CPU %g\n", (long long) i, x, y);
            return false;
        }
    }
    return true;
}

static bool check_execution(ggml_backend_dev_t device, ggml_backend_t cpu, const execution_case & test, bool fusion) {
    const bool expect_fusion = fusion && test.fusion;
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    GGML_ASSERT(backend);
    bool all_ok = true;
    {
        execution_graph gpu(backend, test);
        execution_graph ref(cpu, test);
        std::vector<bool> written(ggml_nelements(gpu.owner), false);
        for (int64_t row : execution_graph::row_indices) {
            std::fill_n(written.begin() + test.offset + row*256, 256, true);
        }
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
        auto & events = cuda_ctx->stream_context().concurrent_events;
        ggml_cuda_concurrent_event event(1);
        event.join_node = gpu.join;
        if (test.stream) {
            event.stream_mapping.emplace(gpu.rope, test.stream);
            event.stream_mapping.emplace(gpu.set_rows, test.stream);
        } else {
            event.stream_mapping.emplace(gpu.other, 1);
        }
        const auto first = std::find(gpu.graph->nodes, gpu.graph->nodes + gpu.graph->n_nodes, gpu.rope);
        const auto last = std::find(first, gpu.graph->nodes + gpu.graph->n_nodes, gpu.join);
        event.original_order.assign(first, last);
        const auto mapping = event.stream_mapping;
        GGML_ASSERT(event.is_valid());
        events.emplace(gpu.fork, std::move(event));

        // Distinct allocations expose direct cache writes: fusion must not materialize RoPE.
        GGML_ASSERT(gpu.rope->data != gpu.input->data && gpu.rope->data != gpu.set_rows->data);
        for (int iteration = 0; iteration < 4; ++iteration) {
            bool ok = true;
            gpu.initialize(iteration);
            ref.initialize(iteration);
            ok &= ggml_backend_graph_compute(cpu, ref.graph) == GGML_STATUS_SUCCESS;
            ok &= ggml_backend_graph_compute(backend, gpu.graph) == GGML_STATUS_SUCCESS;
            const auto found = events.find(gpu.fork);
            ok &= found != events.end() && found->second.is_valid() && found->second.stream_mapping == mapping;
            ok &= cuda_ctx->curr_stream_no == 0;
            const bool canaries = compare_tensor(gpu.owner, ref.owner, nullptr, &written);
            ok &= canaries;
            ok &= compare_tensor(gpu.other, ref.other);
            ok &= compare_tensor(gpu.join, ref.join);
            if (gpu.consumer) {
                ok &= compare_tensor(gpu.consumer, ref.consumer);
            }
            std::vector<float> materialized(ggml_nelements(gpu.rope));
            ggml_backend_tensor_get(gpu.rope, materialized.data(), 0, ggml_nbytes(gpu.rope));
            const bool untouched = std::all_of(materialized.begin(), materialized.end(), [](float x) { return x == execution_graph::rope_canary; });
            ok &= untouched == expect_fusion;
            if (!expect_fusion) {
                ok &= compare_tensor(gpu.rope, ref.rope, materialized.data());
            }
            all_ok &= ok;
            std::printf("Execution: case=%s iteration=%d fusion=%d expected=%d canaries=%d: %s\n",
                        test.name, iteration, untouched, expect_fusion, canaries, ok ? "OK" : "FAIL");
        }
    }
    ggml_backend_free(backend);
    return all_ok;
}

static int check_execution_cases() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) {
        std::fprintf(stderr, "SKIP: CPU reference unavailable\n");
        return 77;
    }
    const char * disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
    const bool fusion = !disabled || std::atoi(disabled) == 0;
    int tested = 0;
    int failures = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        const char * name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(device));
        if (std::strcmp(name, GGML_CUDA_NAME) != 0) {
            continue;
        }
        for (const execution_case & test : execution_cases) {
            failures += !check_execution(device, cpu, test, fusion);
            ++tested;
        }
    }
    ggml_backend_free(cpu);
    std::printf("Execution cases: %d, failures: %d\n", tested, failures);
    return !tested ? 77 : failures ? 1 : 0;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--execution") == 0) {
        return check_execution_cases();
    }
    if (argc != 1) {
        std::fprintf(stderr, "Usage: %s [--execution]\n", argv[0]);
        return 1;
    }
    const node_spec main = { GGML_OP_ADD };
    const node_spec aux1 = { GGML_OP_ADD, 1 };
    const node_spec aux2 = { GGML_OP_ADD, 2 };
    const node_spec view = { GGML_OP_VIEW, 2 };
    const node_spec empty = { GGML_OP_ADD, 2, true };
    int failures = 0;
    failures += !check("unmapped main continuation", {main, main, main}, -1, 0, 0, 3);
    failures += !check("same auxiliary stream", {aux1, aux1, aux1}, -1, 0, 1, 3);
    failures += !check("main to auxiliary", {main, main, aux1}, -1, 0, 0, 2);
    failures += !check("auxiliary to main", {aux1, aux1, main}, -1, 0, 1, 2);
    failures += !check("different auxiliary streams", {aux1, aux1, aux2}, -1, 0, 1, 2);
    failures += !check("main join", {main, main, main, main}, 2, 0, 0, 2);
    failures += !check("auxiliary join", {aux1, aux1, aux1, aux1}, 2, 0, 1, 2);
    failures += !check("metadata join", {main, view, main}, 1, 0, 0, 1);
    failures += !check("empty join", {main, empty, main}, 1, 0, 0, 1);
    failures += !check("main through mapped metadata", {main, view, main, aux1}, -1, 0, 0, 3);
    failures += !check("auxiliary through metadata", {aux1, view, aux1, main}, -1, 0, 1, 3);
    failures += !check("metadata before transition", {main, view, aux1, main}, -1, 0, 0, 2);
    failures += !check("empty compute ignored", {main, empty, main, aux1}, -1, 0, 0, 3);
    failures += !check("last node", {main, aux1}, -1, 1, 1, 2);
    failures += !check("join before start", {main, main, aux1, aux1}, 0, 2, 1, 4);
    failures += !check("nonzero start", {aux2, aux2, main, main, aux1}, -1, 2, 0, 4);
    failures += !check("metadata tail", {main, view, empty}, -1, 0, 0, 3);
    const node_spec unmapped_view = { GGML_OP_VIEW };
    const node_spec unmapped_reshape = { GGML_OP_RESHAPE };
    failures += !check("main through unmapped metadata", {main, unmapped_view, unmapped_reshape, main, aux1}, -1, 0, 0, 4);
    failures += !check("auxiliary through unmapped metadata", {aux1, unmapped_view, unmapped_reshape, aux1, main}, -1, 0, 1, 4);
    failures += !check("unmapped metadata before transition", {aux1, unmapped_view, main, aux1}, -1, 0, 1, 2);
    failures += !check("unmapped metadata join", {aux1, unmapped_view, aux1}, 1, 0, 1, 1);
    for (ggml_op op : {GGML_OP_NONE, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_TRANSPOSE, GGML_OP_PERMUTE}) {
        failures += !check(ggml_op_name(op), {main, {op, 2}, main, aux1}, -1, 0, 0, 3);
    }
    std::printf("Boundary cases: 26, failures: %d\n", failures);
    return failures ? 1 : 0;
}
