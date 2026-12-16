// checks that hip-ep's split collector keeps a ggml_view_tensor alias (a view whose op is NONE) a view of the
// storage it aliases, so a read of it after a write into that storage reads the written value
#include "ggml.h"
#include "ggml-impl.h"
#include "split-desc.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

static int failures = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

static int32_t index_of(const hipep_split_tensors & r, const ggml_tensor * t) {
    auto it = std::find(r.originals.begin(), r.originals.end(), t);
    return it == r.originals.end() ? -1 : static_cast<int32_t>(it - r.originals.begin());
}

static void check_alias(const hipep_split_tensors & r, const ggml_tensor * alias, const ggml_tensor * cache,
                        const char * what) {
    const int32_t a = index_of(r, alias);
    const int32_t c = index_of(r, cache);
    check(a >= 0 && c >= 0 && c < a, what);
    if (a < 0 || c < 0) {
        return;
    }
    const hipep_backend_tensor_desc & d = r.tensors[a];
    check(std::strcmp(d.op, "NONE") == 0 && !d.in_split, what);
    check(d.view_src == c, what);
}

int main() {
    ggml_init_params params = { 1024 * 1024, nullptr, /*no_alloc =*/true };
    ggml_context *   ctx    = ggml_init(params);

    ggml_tensor * cache   = ggml_set_name(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3), "cache");
    ggml_tensor * updates = ggml_set_name(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4), "updates");
    ggml_tensor * idx     = ggml_set_name(ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1), "idx");
    ggml_tensor * bias    = ggml_set_name(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3), "bias");
    ggml_tensor * alias   = ggml_set_name(ggml_view_tensor(ctx, cache), "alias");
    check(alias->op == GGML_OP_NONE && alias->view_src == cache, "ggml_view_tensor is an op-NONE view of its source");

    // a write into the cache, then a read of it through the alias: the read must see the write
    ggml_tensor *       write = ggml_set_rows(ctx, cache, updates, idx);
    ggml_tensor *       read  = ggml_add(ctx, alias, bias);
    hipep_split_tensors r;
    check(hipep_collect_split({ { write, read }, { true, true } }, r), "write then alias read collects");
    check_alias(r, alias, cache, "alias read after a write views the cache");

    // the alias is the first reader of the cache: the cache comes first, then the alias of it
    ggml_tensor * read_only = ggml_add(ctx, alias, bias);
    check(hipep_collect_split({ { read_only }, { true } }, r), "alias-only read collects");
    check_alias(r, alias, cache, "alias as the cache's first reader views the cache");

    // a write through the alias is the last write into the cache under a scheduler, so it is exported
    ggml_tensor * alias_write = ggml_set_rows(ctx, alias, updates, idx);
    ggml_tensor * after       = ggml_add(ctx, alias_write, bias);
    ggml_cgraph * graph       = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, after);
    graph->from_sched             = true;
    const hipep_split_nodes split = hipep_split_nodes_of(*graph);
    const auto              found = std::find(split.nodes.begin(), split.nodes.end(), alias_write);
    check(found != split.nodes.end() && split.exported[found - split.nodes.begin()],
          "a write through the alias is the cache's last write");
    check(hipep_collect_split(split, r), "write through the alias collects");
    check_alias(r, alias, cache, "alias written through views the cache");
    const int32_t w = index_of(r, alias_write);
    check(w >= 0 && r.tensors[w].view_src == index_of(r, cache), "the write through the alias writes the cache");

    ggml_free(ctx);
    if (failures == 0) {
        std::printf("OK\n");
    }
    return failures == 0 ? 0 : 1;
}
