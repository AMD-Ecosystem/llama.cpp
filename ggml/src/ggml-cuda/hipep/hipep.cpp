// Each split ggml-hip computes is cut into runs: what libhipep_backend compiles runs by its code, the rest - and a
// run whose code is not ready or fails - by ggml-hip.
//
// environment: GGML_HIP_HIPEP=0 turns it off; HIPEP_BACKEND_WAIT=1 compiles on the calling thread;
// HIPEP_BACKEND_LOG=1 says what each run ran by; HIPEP_BACKEND_PROFILE=1 says where the time went;
// HIPEP_BACKEND_PRECOMPILE=0 compiles each split when it first runs, not the reserved graphs' at the first step;
// GGML_HIP_HIPEP_MIN_COVERAGE (0.9) and GGML_HIP_HIPEP_MAX_RUNS (8; 0: any) leave a split ggml-hip runs whole when
// the library takes less of its nodes, or would cut it into more runs.
// GGML_HIP_HIPEP_RESERVE_LESS=0 has ggml-alloc place the values that stay inside a compiled run too (ggml_cuda_hipep_plan).
// the library's own: HIPEP_BACKEND_CACHE, HIPEP_BACKEND_OPS, HIPEP_BACKEND_COMPILE=0.

#include "hipep.h"

#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "split-desc.h"

#include <hip/hip_runtime_api.h>
#include <hipep_backend.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static bool hipep_env(const char * name, bool otherwise) {
    const char * value = std::getenv(name);
    if (value == nullptr || *value == 0) {
        return otherwise;
    }
    return std::strcmp(value, "0") != 0;
}

static float hipep_env_float(const char * name, float otherwise) {
    const char * value = std::getenv(name);
    return value == nullptr || *value == 0 ? otherwise : std::strtof(value, nullptr);
}

// the environment, read once
struct hipep_options {
    bool  enabled      = hipep_env("GGML_HIP_HIPEP", true);
    bool  wait         = hipep_env("HIPEP_BACKEND_WAIT", false);
    bool  log          = hipep_env("HIPEP_BACKEND_LOG", false);
    bool  profile      = hipep_env("HIPEP_BACKEND_PROFILE", false);
    bool  precompile   = hipep_env("HIPEP_BACKEND_PRECOMPILE", true);
    // the share of a split's computed nodes the library must take for it to be cut into runs
    float min_coverage = hipep_env_float("GGML_HIP_HIPEP_MIN_COVERAGE", 0.9f);
    // the most runs a split is cut into (0: any number)
    int   max_runs     = static_cast<int>(hipep_env_float("GGML_HIP_HIPEP_MAX_RUNS", 8.0f));
    // ggml-alloc leaves out the values that stay inside a compiled run
    bool  reserve_less = hipep_env("GGML_HIP_HIPEP_RESERVE_LESS", true);
};

static const hipep_options & hipep_opts() {
    static const hipep_options options;
    return options;
}

// the library's context of a device, opened when first needed and closed with its last backend: nothing of it
// runs when the process tears HIP down
struct hipep_device {
    std::mutex          mutex;
    hipep_backend_ctx * sdk      = nullptr;
    bool                opened   = false;
    int                 backends = 0;
};

static hipep_device & hipep_device_of(int device) {
    static hipep_device devices[GGML_CUDA_MAX_DEVICES];
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    return devices[device];
}

static hipep_backend_ctx * hipep_open(int device) {
    hipep_device &              d = hipep_device_of(device);
    std::lock_guard<std::mutex> lock(d.mutex);
    if (!d.opened) {
        d.opened = true;
        // ABI 7 is 6 with runs ordered on a stream: either serves
        if (hipep_backend_abi_version() != HIPEP_BACKEND_ABI_VERSION && hipep_backend_abi_version() != 6) {
            GGML_LOG_ERROR("%s: libhipep_backend is of ABI %d, not %d: ggml-hip runs every split\n", __func__,
                           hipep_backend_abi_version(), HIPEP_BACKEND_ABI_VERSION);
        } else {
            d.sdk = hipep_backend_open(device, nullptr);
            if (d.sdk == nullptr) {
                GGML_LOG_ERROR("%s: %s: ggml-hip runs every split\n", __func__, hipep_backend_last_error(nullptr));
            }
        }
    }
    return d.sdk;
}

// a run of a split's nodes, the graph's nodes [begin, end): what the library compiles, or what it does not
struct hipep_segment {
    int                  begin    = 0;
    int                  end      = 0;
    bool                 compiled = false;
    // compiled: its nodes and what it hands on, the tensors it reads, its code
    hipep_split_nodes    split;
    hipep_split_tensors  tensors;
    std::vector<void *>  data;
    hipep_backend_code * code   = nullptr;
    // compiling asked for, or the code cannot be had or failed: the library is not asked again
    bool                 asked  = false;
    bool                 failed = false;
    std::string          ops;
};

// a split as cut before, and what told it apart
struct hipep_memo {
    // the scheduler's id of the split it was made for: the same id is the same graph (ggml_cgraph::uid)
    uint64_t                   uid = 0;
    std::vector<uintptr_t>     fingerprint;
    std::vector<hipep_segment> segments;
    // the clears run before it (hipep_clears_of)
    std::vector<ggml_tensor *> clears;
};

struct hipep_profile {
    int64_t runs    = 0;
    double  seconds = 0;
};

// a split of a graph reserved before the backend computed anything, to be compiled when it first does: its
// description, its tensors' names copied (the next reserve builds its graph anew)
struct hipep_reserved {
    hipep_split_tensors      tensors;
    std::vector<std::string> names;
};

// a split graph as ggml_cuda_hipep_plan planned it last: what it left out of the scheduler's allocation and their
// views, and ggml-cuda's alloc deps of it
struct hipep_planned {
    std::vector<ggml_tensor *>                           unbacked;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> kept;
};

// a ggml-hip backend's
struct hipep_state {
    int                 device = 0;
    hipep_backend_ctx * sdk    = nullptr;

    // the reserved splits not compiled yet, and the reservation they belong to
    std::vector<hipep_reserved> reserved;
    uint64_t                    reservation = 0;

    std::unordered_map<const ggml_cgraph *, hipep_memo> memos;

    // per split graph, as last planned: its nodes ggml-alloc left out. ggml-hip computes them, when it computes a
    // run hip-ep compiles, in memory `backing` places - taken when it first does, given back when every split graph
    // has run without it since (`idle` graphs)
    std::unordered_map<const ggml_cgraph *, hipep_planned> plans;
    ggml_gallocr_t                                          backing = nullptr;
    size_t                                                  idle    = 0;
    // what has memory of `backing` while the scheduler computes a split in pieces (ggml_cuda_hipep_graph_pieces)
    std::vector<ggml_tensor *>                              held;

    int64_t splits = 0, compiled = 0, fallback = 0;
    double  wait_seconds = 0, run_seconds = 0, fallback_seconds = 0, collect_seconds = 0;
    std::map<std::string, hipep_profile> profile;
};

static hipep_state * hipep_state_of(int device, void ** state) {
    if (*state == nullptr) {
        auto * s   = new hipep_state;
        s->device  = device;
        s->sdk     = hipep_open(device);
        hipep_device &              d = hipep_device_of(device);
        std::lock_guard<std::mutex> lock(d.mutex);
        ++d.backends;
        *state = s;
    }
    return static_cast<hipep_state *>(*state);
}

void ggml_cuda_hipep_prepare() {
    if (!hipep_opts().enabled) {
        return;
    }
    // a library of another ABI is not called at all (hipep_open says so)
    if (hipep_backend_abi_version() != HIPEP_BACKEND_ABI_VERSION && hipep_backend_abi_version() != 6) {
        return;
    }
#ifdef HIPEP_BACKEND_HAS_PREPARE
    hipep_backend_prepare();
#endif
}

bool ggml_cuda_hipep_enabled() {
    return hipep_opts().enabled;
}

bool ggml_cuda_hipep_reads_split_outputs() {
    return true;
}

void ggml_cuda_hipep_free(void * state) {
    auto * s = static_cast<hipep_state *>(state);
    if (s == nullptr) {
        return;
    }
    if (hipep_opts().log || hipep_opts().profile) {
        fprintf(stderr, "ggml-hip/hip-ep: %lld splits, %lld runs by compiled code, %lld by ggml-hip; collecting %.3f s, waiting %.3f s, compiled %.3f s, ggml-hip %.3f s\n",
                (long long) s->splits, (long long) s->compiled, (long long) s->fallback, s->collect_seconds,
                s->wait_seconds, s->run_seconds, s->fallback_seconds);
    }
    if (hipep_opts().profile) {
        std::vector<std::pair<std::string, hipep_profile>> rows(s->profile.begin(), s->profile.end());
        std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) { return a.second.seconds > b.second.seconds; });
        for (const auto & [what, p] : rows) {
            fprintf(stderr, "ggml-hip/hip-ep profile: %7lld runs %8.3f s %8.1f us/run  %s\n", (long long) p.runs,
                    p.seconds, 1e6 * p.seconds / std::max<int64_t>(p.runs, 1), what.c_str());
        }
    }
    if (s->backing != nullptr) {
        ggml_gallocr_free(s->backing);
    }
    {
        hipep_device &              d = hipep_device_of(s->device);
        std::lock_guard<std::mutex> lock(d.mutex);
        if (--d.backends == 0 && d.sdk != nullptr) {
            hipep_backend_close(d.sdk);
            d.sdk    = nullptr;
            d.opened = false;
        }
    }
    delete s;
}

// the split as it is now: what tells it from another
static std::vector<uintptr_t> hipep_fingerprint(const ggml_cgraph & split) {
    std::vector<uintptr_t> fingerprint;
    fingerprint.reserve(static_cast<size_t>(split.n_nodes) * 32);
    for (int i = 0; i < split.n_nodes; ++i) {
        const ggml_tensor * node = split.nodes[i];
        for (uintptr_t word : { reinterpret_cast<uintptr_t>(node), reinterpret_cast<uintptr_t>(node->data),
                                static_cast<uintptr_t>(node->op), static_cast<uintptr_t>(node->flags) }) {
            fingerprint.push_back(word);
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            fingerprint.push_back(static_cast<uintptr_t>(node->ne[d]));
            fingerprint.push_back(static_cast<uintptr_t>(node->nb[d]));
        }
        // a source the split does not compute (an input, a weight) may change its extents where it is
        for (const ggml_tensor * src : node->src) {
            if (src != nullptr) {
                fingerprint.push_back(reinterpret_cast<uintptr_t>(src));
                fingerprint.push_back(reinterpret_cast<uintptr_t>(src->data));
                for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                    fingerprint.push_back(static_cast<uintptr_t>(src->ne[d]));
                    fingerprint.push_back(static_cast<uintptr_t>(src->nb[d]));
                }
            }
        }
    }
    return fingerprint;
}

static bool hipep_is_view(const ggml_tensor * node) {
    return node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
           node->op == GGML_OP_TRANSPOSE;
}

static std::string hipep_ops_of(const hipep_split_nodes & split) {
    std::map<std::string, int> ops;
    for (const ggml_tensor * node : split.nodes) {
        if (!hipep_is_view(node)) {
            ++ops[ggml_op_desc(node)];
        }
    }
    std::string text;
    for (const auto & [op, n] : ops) {
        text += (text.empty() ? "" : " ") + op + (n > 1 ? "x" + std::to_string(n) : "");
    }
    return text;
}

static hipep_segment hipep_make_segment(int begin, int end, bool compiled) {
    hipep_segment segment;
    segment.begin    = begin;
    segment.end      = end;
    segment.compiled = compiled;
    return segment;
}

// nodes [begin, end) of `graph` as a graph of their own (ggml_graph_view, which ggml-base does not export)
static ggml_cgraph hipep_subgraph(ggml_cgraph * graph, int begin, int end) {
    ggml_cgraph view = *graph;
    view.size        = 0;
    view.n_nodes     = end - begin;
    view.n_leafs     = 0;
    view.nodes       = graph->nodes + begin;
    view.grads       = nullptr;
    view.grad_accs   = nullptr;
    view.leafs       = nullptr;
    view.uid         = 0;
    view.from_sched  = false;
    view.run_owned   = nullptr;
    return view;
}

// the clears of memory the split keeps (a recurrent state's row zeroed for a sequence that starts: FILL in place of a
// leaf) that come before anything else of the split reads or writes that memory. ggml-hip runs them before the split
// and the compiled runs leave them out, so that their code is the same whether a step clears a state or not (a step
// that clears none fills nothing)
static std::vector<ggml_tensor *> hipep_clears_of(const ggml_cgraph & graph) {
    std::vector<ggml_tensor *>              clears;
    std::unordered_set<const ggml_tensor *> touched;
    const auto root_of = [](const ggml_tensor * t) { return t->view_src != nullptr ? t->view_src : t; };
    for (int i = 0; i < graph.n_nodes; ++i) {
        ggml_tensor * node = graph.nodes[i];
        if (node->op == GGML_OP_FILL && node->view_src != nullptr && node->view_src->op == GGML_OP_NONE &&
            (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && touched.count(node->view_src) == 0) {
            clears.push_back(node);
        }
        // a view reads and writes nothing
        if (hipep_is_view(node)) {
            continue;
        }
        touched.insert(root_of(node));
        for (const ggml_tensor * src : node->src) {
            if (src != nullptr) {
                touched.insert(root_of(src));
            }
        }
    }
    return clears;
}

// the split cut into runs of what the library compiles and what it does not. a view, and a clear run before the split,
// goes with the run it is in. a compiled run hands on what the split does and what a later run reads
static std::vector<hipep_segment> hipep_segments_of(hipep_backend_ctx * sdk, const ggml_cgraph & graph,
                                                    const std::vector<ggml_tensor *> & clears) {
    std::vector<hipep_segment> segments;
    // the clears, and the views only they read (what they clear)
    std::unordered_set<const ggml_tensor *> cleared(clears.begin(), clears.end());
    {
        std::unordered_map<const ggml_tensor *, int> readers;
        for (int i = 0; i < graph.n_nodes; ++i) {
            for (const ggml_tensor * src : graph.nodes[i]->src) {
                if (src != nullptr) {
                    ++readers[src];
                }
            }
        }
        for (const ggml_tensor * clear : clears) {
            const ggml_tensor * what = clear->src[0];
            if (what != nullptr && hipep_is_view(what) && readers[what] == 1) {
                cleared.insert(what);
            }
        }
    }
    const hipep_split_nodes    whole = hipep_split_nodes_of(graph);
    if (sdk == nullptr || !whole.computable || whole.nodes.empty()) {
        segments.push_back(hipep_make_segment(0, graph.n_nodes, false));
        return segments;
    }
    std::unordered_map<const ggml_tensor *, bool> exported;
    for (size_t i = 0; i < whole.nodes.size(); ++i) {
        exported.emplace(whole.nodes[i], whole.exported[i]);
    }
    // per node: compiled (1) or not (0); a view, or a node nothing computes (-1), goes with the run it is in
    std::vector<int> kinds(graph.n_nodes, -1);
    for (int i = 0; i < graph.n_nodes; ++i) {
        const ggml_tensor * node = graph.nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && !hipep_is_view(node) && cleared.count(node) == 0) {
            hipep_split_tensors op;
            hipep_collect_op(node, op);
            const hipep_backend_split_desc desc = op.desc();
            kinds[i]                            = hipep_backend_supports(sdk, &desc) != 0 ? 1 : 0;
        }
    }
    // a split the library takes little of runs as ggml-hip runs it, with HIP graphs and fusions
    const auto computed  = std::count_if(kinds.begin(), kinds.end(), [](int kind) { return kind != -1; });
    const auto supported = std::count(kinds.begin(), kinds.end(), 1);
    if (static_cast<float>(supported) < hipep_opts().min_coverage * static_cast<float>(computed)) {
        if (hipep_opts().log) {
            std::map<std::string, int> missing;
            for (int i = 0; i < graph.n_nodes; ++i) {
                if (kinds[i] == 0) {
                    ++missing[std::string(ggml_op_desc(graph.nodes[i])) + "(" +
                              ggml_type_name(graph.nodes[i]->src[0] ? graph.nodes[i]->src[0]->type :
                                                                      graph.nodes[i]->type) +
                              ")"];
                }
            }
            std::string list;
            for (const auto & [op, count] : missing) {
                list += " " + op + " x" + std::to_string(count);
            }
            fprintf(stderr, "ggml-hip/hip-ep: split of %d nodes left to ggml-hip, %d of %d compilable; not:%s\n",
                    graph.n_nodes, static_cast<int>(supported), static_cast<int>(computed), list.c_str());
        }
        segments.push_back(hipep_make_segment(0, graph.n_nodes, false));
        return segments;
    }
    auto first = std::find_if(kinds.begin(), kinds.end(), [](int kind) { return kind != -1; });
    int  kind  = first == kinds.end() ? 0 : *first;
    for (int i = 0; i < graph.n_nodes; ++i) {
        kind = kinds[i] == -1 ? kind : kinds[i];
        if (segments.empty() || segments.back().compiled != (kind == 1)) {
            segments.push_back(hipep_make_segment(i, i + 1, kind == 1));
        }
        segments.back().end = i + 1;
    }
    // each run is ordered on the stream by events (ABI 6: waits for it on the host), and the ggml-hip work between
    // runs has no HIP graph: a split cut into many costs more than its compiled runs save, however much of it they
    // take
    if (hipep_opts().max_runs > 0 && segments.size() > static_cast<size_t>(hipep_opts().max_runs)) {
        segments.assign(1, hipep_make_segment(0, graph.n_nodes, false));
        return segments;
    }
    // what the runs after each one read
    std::unordered_set<const ggml_tensor *> read_after;
    for (size_t s = segments.size(); s-- > 0;) {
        hipep_segment & segment = segments[s];
        if (segment.compiled) {
            for (int i = segment.begin; i < segment.end; ++i) {
                const ggml_tensor * node  = graph.nodes[i];
                auto                found = exported.find(node);
                if (found == exported.end() || cleared.count(node) != 0) {
                    continue;
                }
                segment.split.nodes.push_back(node);
                segment.split.exported.push_back(found->second || (!hipep_is_view(node) && read_after.count(node) != 0));
            }
            segment.failed = segment.split.nodes.empty() || !hipep_collect_split(segment.split, segment.tensors);
            segment.data.resize(segment.tensors.tensors.size());
            if (hipep_opts().profile || hipep_opts().log) {
                segment.ops = hipep_ops_of(segment.split);
            }
        }
        for (int i = segment.begin; i < segment.end; ++i) {
            for (const ggml_tensor * src : graph.nodes[i]->src) {
                if (src != nullptr) {
                    read_after.insert(src);
                    if (src->view_src != nullptr) {
                        read_after.insert(src->view_src);
                    }
                }
            }
        }
    }
    return segments;
}

// the splits of the graphs reserved last are compiled when the reservation is complete
// (ggml_backend_sched_end_reservation), or else when the backend first computes: a context whose graphs change after
// it was made (an output asked for) reserves them again, and what it reserved before never runs. a graph only split -
// a probe of where a fused op goes - never runs either: its splits are not kept
static void hipep_compile_reserved(hipep_state * s);

void ggml_cuda_hipep_precompile(int device, void ** state, const ggml_backend_graph_optimize_params * params) {
    if (!hipep_opts().enabled || !hipep_opts().precompile || params == nullptr || !params->prepare) {
        return;
    }
    hipep_state * s = hipep_state_of(device, state);
    if (s->sdk == nullptr) {
        return;
    }
    if (params->reservation != s->reservation) {
        s->reserved.clear();
        s->reservation = params->reservation;
    }
    hipep_compile_reserved(s);
}

// the compiled runs of a split the scheduler reserves, kept for ggml_cuda_hipep_precompile
static void hipep_keep_reserved(hipep_state * s, uint64_t reservation, const std::vector<hipep_segment> & segments) {
    if (reservation != s->reservation) {
        s->reserved.clear();
        s->reservation = reservation;
    }
    for (const hipep_segment & segment : segments) {
        if (!segment.compiled || segment.failed) {
            continue;
        }
        hipep_reserved reserved;
        reserved.tensors.tensors = segment.tensors.tensors;
        reserved.names.reserve(reserved.tensors.tensors.size());
        for (const hipep_backend_tensor_desc & tensor : reserved.tensors.tensors) {
            reserved.names.emplace_back(tensor.name != nullptr ? tensor.name : "");
        }
        for (size_t i = 0; i < reserved.names.size(); ++i) {
            reserved.tensors.tensors[i].name = reserved.names[i].c_str();
        }
        s->reserved.push_back(std::move(reserved));
    }
}

ggml_cuda_hipep_deps::ggml_cuda_hipep_deps(ggml_backend_graph_optimize_params * scheduler) : scheduler(scheduler) {
    if (scheduler == nullptr) {
        return;
    }
    params               = *scheduler;
    params.user_data     = this;
    params.add_alloc_dep = [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
        auto * deps = static_cast<ggml_cuda_hipep_deps *>(user_data);
        deps->kept.emplace_back(tensor, until);
        if (deps->scheduler->add_alloc_dep != nullptr) {
            deps->scheduler->add_alloc_dep(deps->scheduler->user_data, tensor, until);
        }
    };
    params.add_alloc_run = nullptr; // ggml_cuda_hipep_plan adds the runs through `scheduler`
}

// a node of a compiled run whose value nothing outside the run reads - not a later run or split, not the graph's
// outputs, not through a view - is the library's to keep: it computes the run in its own memory, reads the run's inputs
// and writes what the run hands on (hipep_backend_run). each such run is added to the scheduler (add_alloc_run): ggml-alloc
// places only what it hands on. whether the run's code is ready does not matter: ggml-hip computing the run gives the
// other nodes memory then (hipep_back)
void ggml_cuda_hipep_plan(int device, void ** state, ggml_cgraph * cgraph, const ggml_cuda_hipep_deps & deps,
                          bool fusion) {
    const ggml_backend_graph_optimize_params * params = deps.scheduler;
    if (!hipep_opts().enabled || params == nullptr || params->prepare) {
        return;
    }
    const bool keep = hipep_opts().precompile && params->reserve && !params->split_only;
    const bool plan = hipep_opts().reserve_less && params->add_alloc_run != nullptr;
    if (!keep && !plan) {
        return;
    }
    hipep_state *              s = hipep_state_of(device, state);
    std::vector<hipep_segment> segments;
    if (keep && s->sdk != nullptr) {
        segments = hipep_segments_of(s->sdk, *cgraph, hipep_clears_of(*cgraph));
        hipep_keep_reserved(s, params->reservation, segments);
    }
    if (!plan) {
        return;
    }
    // a graph only split is not computed, and what was planned for this split before is not anymore
    hipep_planned &              planned  = s->plans[cgraph];
    std::vector<ggml_tensor *> & unbacked = planned.unbacked;
    unbacked.clear();
    planned.kept = deps.kept;
    // what later splits read is marked only under a scheduler that marks it
    if (params->split_only || s->sdk == nullptr || cgraph->n_nodes == 0 || !cgraph->from_sched) {
        return;
    }
    if (!keep) {
        segments = hipep_segments_of(s->sdk, *cgraph, hipep_clears_of(*cgraph));
    }
    const auto root_of = [](const ggml_tensor * t) { return t->view_src != nullptr ? t->view_src : t; };

    // the memory read outside the run that computes it: an output or what it views, and what a compiled run hands on
    // (hipep_segments_of: a compiled run hands on all that a later run or split reads)
    std::unordered_set<const ggml_tensor *> escapes;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_SPLIT_OUTPUT)) != 0) {
            escapes.insert(root_of(node));
        }
    }
    for (const hipep_segment & segment : segments) {
        for (size_t k = 0; segment.compiled && k < segment.split.nodes.size(); ++k) {
            if (segment.split.exported[k]) {
                escapes.insert(root_of(segment.split.nodes[k]));
            }
        }
    }

    // what the graph is handed or hands on, whoever computes it
    const int32_t handed = GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_PARAM |
                           GGML_TENSOR_FLAG_LOSS | GGML_TENSOR_FLAG_SPLIT_OUTPUT;
    size_t        bytes  = 0;
    std::unordered_set<const ggml_tensor *> left;
    std::vector<ggml_tensor *>              outputs;
    for (const hipep_segment & segment : segments) {
        if (!segment.compiled || segment.failed) {
            continue;
        }
        const std::unordered_set<const ggml_tensor *> computed(segment.split.nodes.begin(), segment.split.nodes.end());
        const size_t                                  n_left = left.size();
        outputs.clear();
        for (int i = segment.begin; i < segment.end; ++i) {
            ggml_tensor * node = cgraph->nodes[i];
            if (node->view_src != nullptr) {
                continue;
            }
            if (node->data != nullptr || node->buffer != nullptr || (node->flags & handed) != 0 ||
                computed.count(node) == 0 || escapes.count(node) != 0) {
                outputs.push_back(node);
                continue;
            }
            unbacked.push_back(node);
            left.insert(node);
            bytes += ggml_nbytes(node);
        }
        if (left.size() == n_left) {
            continue;
        }
        const ggml_backend_alloc_run run = {
            /* .first     = */ cgraph->nodes[segment.begin],
            /* .last      = */ cgraph->nodes[segment.end - 1],
            /* .outputs   = */ outputs.data(),
            /* .n_outputs = */ static_cast<int>(outputs.size()),
        };
        params->add_alloc_run(params->user_data, &run);
    }
    if (params->reserve && hipep_opts().log) {
        fprintf(stderr, "ggml-hip/hip-ep: device %d: %zu values of compiled runs left out of the compute buffer (%.1f MiB of tensors)\n",
                s->device, left.size(), bytes / (1024.0 * 1024.0));
    }
    if (left.empty()) {
        return;
    }
    // their views: no memory either, as what they view has none (ggml-alloc does not place a view)
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->view_src != nullptr && left.count(node->view_src) != 0) {
            unbacked.push_back(node);
        }
    }
    if (!fusion) {
        return;
    }
    // ggml-cuda fuses a chain of nodes, each read only by the next (ggml_can_fuse), as each node is in place of the one
    // before. a left out node breaks this when ggml-hip computes its run: what the chain reads, a view as the view, is kept
    // to the chain's last node in the compute buffer. other fusions check their memory (ggml_cuda_check_fusion_memory_ranges)
    // a chain is found from the ops (ggml_op_can_inplace after its first node), not the shapes: a graph of the same topology must keep the same, as ggml-alloc reuses its reservation
    const auto in_buffer = [&](const ggml_tensor * t) {
        const ggml_tensor * root = root_of(t);
        return root->data == nullptr && root->buffer == nullptr && left.count(root) == 0;
    };
    const auto chained = [&](int i) {
        const ggml_tensor * node = cgraph->nodes[i];
        const ggml_tensor * prev = cgraph->nodes[i - 1];
        return (node->src[0] == prev || node->src[1] == prev) && ggml_op_can_inplace(node->op) && ggml_node_has_n_uses(cgraph, i - 1, 1);
    };
    for (int begin = 0, end = 0; begin < cgraph->n_nodes; begin = end) {
        end = begin + 1;
        while (end < cgraph->n_nodes && chained(end)) {
            ++end;
        }
        if (end - begin < 2) {
            continue;
        }
        int first = -1;
        int last  = -1;
        for (int i = begin; i < end; ++i) {
            if (left.count(root_of(cgraph->nodes[i])) != 0) {
                first = first < 0 ? i : first;
            } else if (first >= 0 && in_buffer(cgraph->nodes[i])) {
                last = i;
            }
        }
        if (last < 0) {
            continue;
        }
        std::unordered_set<const ggml_tensor *> seen;
        for (int i = begin; i < last; ++i) {
            for (ggml_tensor * src : cgraph->nodes[i]->src) {
                if (src != nullptr && in_buffer(src) && seen.insert(src).second) {
                    params->add_alloc_dep(params->user_data, src, cgraph->nodes[last]);
                }
            }
        }
    }
}

// the nodes hipep_back gave memory to, left out again: their memory is the next run's that ggml-hip computes
static void hipep_unback(std::vector<ggml_tensor *> & backed) {
    for (ggml_tensor * t : backed) {
        t->data   = nullptr;
        t->buffer = nullptr;
    }
    backed.clear();
}

// the nodes [begin, end) of `cgraph` ggml_cuda_hipep_plan left out, given memory for ggml-hip to compute them in -
// memory a compiled run takes only when ggml-hip computes it (its code is not ready, could not be had, or failed).
// false when there is no memory: nothing can compute them
static bool hipep_back(hipep_state * s, ggml_cgraph * cgraph, int begin, int end, std::vector<ggml_tensor *> & backed) {
    backed.clear();
    auto found = cgraph->from_sched ? s->plans.find(cgraph) : s->plans.end();
    if (found == s->plans.end() || found->second.unbacked.empty()) {
        return true;
    }
    const std::unordered_set<const ggml_tensor *> range(cgraph->nodes + begin, cgraph->nodes + end);
    for (ggml_tensor * t : found->second.unbacked) {
        if (range.count(t) != 0) {
            backed.push_back(t);
        }
    }
    if (backed.empty()) {
        return true;
    }
    // the graph ggml-alloc places them by: the nodes, each followed by what ggml-cuda keeps alive until it (an
    // uncomputed node that reads the kept tensors, as ggml_backend_sched adds), and as leafs what they read from
    // outside - ggml-alloc sizes its tables by the graph's nodes and leafs
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> kept;
    size_t                                                              n_deps = 0;
    // only what gets memory here is kept alive: ggml-cuda can keep a value another run left out until a node here
    const std::unordered_set<const ggml_tensor *> given(backed.begin(), backed.end());
    for (const auto & [tensor, until] : found->second.kept) {
        if (range.count(until) != 0 && given.count(tensor) != 0) {
            kept[until].push_back(tensor);
        }
    }
    for (const auto & [until, tensors] : kept) {
        n_deps += (tensors.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }
    std::vector<ggml_tensor>   deps(n_deps);
    std::vector<ggml_tensor *> nodes;
    nodes.reserve(end - begin + n_deps);
    size_t made = 0;
    for (int i = begin; i < end; ++i) {
        nodes.push_back(cgraph->nodes[i]);
        auto until = kept.find(cgraph->nodes[i]);
        for (size_t k = 0; until != kept.end() && k < until->second.size(); k += GGML_MAX_SRC) {
            ggml_tensor & dep = deps[made++];
            dep.op            = GGML_OP_NONE;
            dep.view_src      = until->second[k];
            for (size_t j = 0; j < GGML_MAX_SRC && k + j < until->second.size(); ++j) {
                dep.src[j] = until->second[k + j];
            }
            nodes.push_back(&dep);
        }
    }
    const std::unordered_set<const ggml_tensor *> inside(nodes.begin(), nodes.end());
    std::unordered_set<const ggml_tensor *>       outside;
    std::vector<ggml_tensor *>                    leafs;
    const auto read = [&](ggml_tensor * t) {
        if (t != nullptr && inside.count(t) == 0 && outside.insert(t).second) {
            leafs.push_back(t);
        }
    };
    for (ggml_tensor * node : nodes) {
        read(node->view_src);
        for (ggml_tensor * src : node->src) {
            read(src);
            read(src != nullptr ? src->view_src : nullptr);
        }
    }
    // nothing here reads a value another run keeps: a run hands on all that is read outside it (ggml_cuda_hipep_plan)
    for (const ggml_tensor * t : leafs) {
        GGML_ASSERT((t->data != nullptr || t->buffer != nullptr) && "a run ggml-hip computes reads a value another run keeps");
    }
    if (s->backing == nullptr) {
        s->backing = ggml_gallocr_new(ggml_backend_cuda_buffer_type(s->device));
    }
    const size_t before = ggml_gallocr_get_buffer_size(s->backing, 0);
    ggml_cgraph  graph  = hipep_subgraph(cgraph, 0, 0);
    graph.n_nodes       = static_cast<int>(nodes.size());
    graph.nodes         = nodes.data();
    graph.n_leafs       = static_cast<int>(leafs.size());
    graph.leafs         = leafs.data();
    // placed anew each time: ggml-alloc would take the last placement for any graph of as many nodes and leafs
    if (!ggml_gallocr_reserve(s->backing, &graph) || !ggml_gallocr_alloc_graph(s->backing, &graph)) {
        hipep_unback(backed);
        return false;
    }
    const size_t after = ggml_gallocr_get_buffer_size(s->backing, 0);
    if (after > before) {
        fprintf(stderr, "ggml-hip/hip-ep: device %d: %.1f MiB for the values of compiled runs ggml-hip computes\n",
                s->device, after / (1024.0 * 1024.0));
    }
    return true;
}

// after a split graph ran, `used` saying whether ggml-hip computed what the plan left out: the memory it did in is
// given back once every split graph planned has run without it since (code compiled in the background got ready)
static void hipep_release(hipep_state * s, bool used) {
    if (s->backing == nullptr) {
        return;
    }
    s->idle = used ? 0 : s->idle + 1;
    if (s->idle > s->plans.size()) {
        const size_t size = ggml_gallocr_get_buffer_size(s->backing, 0);
        ggml_gallocr_free(s->backing);
        s->backing = nullptr;
        s->idle    = 0;
        if (hipep_opts().log) {
            fprintf(stderr, "ggml-hip/hip-ep: device %d: %.1f MiB for the values of compiled runs given back\n", s->device,
                    size / (1024.0 * 1024.0));
        }
    }
}

// says what takes the time: a split's code is compiled - seconds -, or loaded from the cache of an earlier run
static void hipep_compile_reserved(hipep_state * s) {
    if (s->reserved.empty()) {
        return;
    }
    using clock       = std::chrono::steady_clock;
    const auto since  = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
    const auto start  = clock::now();
    int        made   = 0;
    int        loaded = 0;
    fprintf(stderr, "ggml-hip/hip-ep: device %d: preparing the code of the reserved graphs (compiled once, loaded from "
                    "the cache after) ...\n", s->device);
    for (const hipep_reserved & reserved : s->reserved) {
        const hipep_backend_split_desc desc   = reserved.tensors.desc();
        int                            status = HIPEP_BACKEND_STATUS_NOT_COMPILED;
        const auto                     one    = clock::now();
        if (hipep_backend_find(s->sdk, &desc, &status) != nullptr) {
            // in memory already, or loaded now
            if (since(one) > 0.05) {
                fprintf(stderr, "ggml-hip/hip-ep: device %d:   a split of %zu tensors loaded in %.1f s\n", s->device,
                        desc.n_tensors, since(one));
                ++loaded;
            }
            continue;
        }
        if (status != HIPEP_BACKEND_STATUS_NOT_COMPILED) {
            continue;
        }
        fprintf(stderr, "ggml-hip/hip-ep: device %d:   compiling a split of %zu tensors ...\n", s->device,
                desc.n_tensors);
        const bool ready = hipep_backend_compile(s->sdk, &desc, /*wait=*/true, &status) != nullptr;
        fprintf(stderr, "ggml-hip/hip-ep: device %d:   %s in %.1f s\n", s->device, ready ? "compiled" : "not compiled",
                since(one));
        ++made;
    }
    fprintf(stderr, "ggml-hip/hip-ep: device %d: ready in %.1f s (%d compiled, %d loaded)\n", s->device, since(start),
            made, loaded);
    s->reserved.clear();
}

// one compiled run, by its code: false when there is none (yet) or it failed
static bool hipep_run_compiled(hipep_state * s, hipep_segment & segment, void * stream, std::string & why) {
    if (segment.code == nullptr && !segment.failed) {
        const hipep_backend_split_desc desc   = segment.tensors.desc();
        int                            status = HIPEP_BACKEND_STATUS_NOT_COMPILED;
        segment.code                          = hipep_backend_find(s->sdk, &desc, &status);
        if (segment.code == nullptr && status == HIPEP_BACKEND_STATUS_NOT_COMPILED && !segment.asked) {
            // a split of a shape no reserved graph had: say so, as compiling it takes seconds
            fprintf(stderr, "ggml-hip/hip-ep: device %d: compiling a split of %zu tensors%s ...\n", s->device,
                    desc.n_tensors, hipep_opts().wait ? "" : " in the background (ggml-hip runs it meanwhile)");
            using clock                   = std::chrono::steady_clock;
            const clock::time_point start = clock::now();
            segment.code                  = hipep_backend_compile(s->sdk, &desc, hipep_opts().wait, &status);
            segment.asked                 = true;
            if (hipep_opts().wait) {
                fprintf(stderr, "ggml-hip/hip-ep: device %d: %s in %.1f s\n", s->device,
                        segment.code != nullptr ? "ready" : "not compiled",
                        std::chrono::duration<double>(clock::now() - start).count());
            }
        }
        if (segment.code == nullptr) {
            segment.failed = status == HIPEP_BACKEND_STATUS_REFUSED || status == HIPEP_BACKEND_STATUS_INVALID;
            // COMPILING is no error (last_error is empty): ggml-hip runs it until the code is ready
            why = status == HIPEP_BACKEND_STATUS_COMPILING ?
                      std::string("compiling in the background") :
                      std::string(segment.failed ? "no code: " : "") + hipep_backend_last_error(s->sdk);
        }
    }
    if (segment.code == nullptr) {
        return false;
    }
    for (size_t i = 0; i < segment.data.size(); ++i) {
        segment.data[i] = segment.tensors.originals[i]->data;
    }
    // ABI 7: the run is ordered on the stream by events, nothing waited for on the host. ABI 6: the code runs on
    // the library's own stream, so the caller's work on the tensors is waited for before it; it returns when it is
    // done (outputs and caches written, nothing left on the device), so nothing is waited for after it
    const bool ordered = hipep_backend_abi_version() >= 7;
    if (!ordered) {
        using clock                   = std::chrono::steady_clock;
        const clock::time_point start = clock::now();
        (void) hipStreamSynchronize(static_cast<hipStream_t>(stream));
        s->wait_seconds += std::chrono::duration<double>(clock::now() - start).count();
    }
    if (hipep_backend_run(segment.code, segment.data.data(), ordered ? stream : nullptr) != 0) {
        // the code ran and failed: never again
        why            = hipep_backend_last_error(s->sdk);
        segment.code   = nullptr;
        segment.failed = true;
        GGML_LOG_ERROR("%s: split of %s: %s\n", __func__, segment.ops.c_str(), why.c_str());
        return false;
    }
    return true;
}

bool ggml_cuda_hipep_graph_compute(int device, void * stream, void ** state, ggml_cgraph * cgraph,
                                   const std::function<void(ggml_cgraph *)> & run_rest, ggml_status & status) {
    status = GGML_STATUS_SUCCESS;
    if (!hipep_opts().enabled || cgraph->n_nodes == 0) {
        return false;
    }
    using clock      = std::chrono::steady_clock;
    const auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };

    hipep_state * s = hipep_state_of(device, state);
    // a piece of a split the scheduler computes in pieces (ggml_cuda_hipep_graph_pieces)
    if (s->sdk == nullptr || !s->held.empty()) {
        return false;
    }
    if (s->splits == 0 && !s->reserved.empty()) {
        hipep_compile_reserved(s);
    }
    clock::time_point start = clock::now();
    hipep_memo &      memo  = s->memos[cgraph];
    // a graph the scheduler made once and llama.cpp reuses keeps its id: nothing of it changed
    if (cgraph->uid == 0 || cgraph->uid != memo.uid) {
        std::vector<uintptr_t> fingerprint = hipep_fingerprint(*cgraph);
        if (memo.fingerprint != fingerprint) {
            memo.fingerprint = std::move(fingerprint);
            memo.clears      = hipep_clears_of(*cgraph);
            memo.segments    = hipep_segments_of(s->sdk, *cgraph, memo.clears);
        }
        memo.uid = cgraph->uid;
    }
    s->collect_seconds += since(start);
    if (std::none_of(memo.segments.begin(), memo.segments.end(),
                     [](const hipep_segment & segment) { return segment.compiled && !segment.failed; })) {
        auto planned = cgraph->from_sched ? s->plans.find(cgraph) : s->plans.end();
        if (planned == s->plans.end() || planned->second.unbacked.empty()) {
            hipep_release(s, false);
            return false;
        }
        // runs planned as compiled that cannot be (anymore): ggml-hip computes the split whole, what the plan left
        // out in memory of its own
        std::vector<ggml_tensor *> backed;
        if (!hipep_back(s, cgraph, 0, cgraph->n_nodes, backed)) {
            GGML_LOG_ERROR("%s: no memory for the values of a split ggml-hip computes in place of hip-ep\n", __func__);
            status = GGML_STATUS_ALLOC_FAILED;
            return true;
        }
        run_rest(cgraph);
        hipep_unback(backed);
        hipep_release(s, true);
        return true;
    }
    ++s->splits;

    // the clears, before the runs (hipep_clears_of). a run ggml-hip computes clears again where the split does,
    // before anything reads the memory: harmless
    std::vector<ggml_tensor *> filled;
    for (ggml_tensor * clear : memo.clears) {
        if (ggml_nelements(clear) > 0) {
            filled.push_back(clear);
        }
    }
    if (!filled.empty()) {
        ggml_cgraph clears = hipep_subgraph(cgraph, 0, 0);
        clears.n_nodes     = static_cast<int>(filled.size());
        clears.nodes       = filled.data();
        run_rest(&clears);
    }

    const bool timed  = hipep_opts().log || hipep_opts().profile;
    bool       backed = false;
    for (hipep_segment & segment : memo.segments) {
        start = clock::now();
        std::string why;
        const bool  ran = segment.compiled && hipep_run_compiled(s, segment, stream, why);
        if (!ran) {
            std::vector<ggml_tensor *> values;
            if (!hipep_back(s, cgraph, segment.begin, segment.end, values)) {
                GGML_LOG_ERROR("%s: no memory for the values of a run ggml-hip computes in place of hip-ep\n", __func__);
                status = GGML_STATUS_ALLOC_FAILED;
                return true;
            }
            backed = backed || !values.empty();
            ggml_cgraph rest = hipep_subgraph(cgraph, segment.begin, segment.end);
            run_rest(&rest);
            hipep_unback(values);
            if (timed) {
                (void) hipStreamSynchronize(static_cast<hipStream_t>(stream));
            }
        }
        const double seconds = since(start);
        ++(ran ? s->compiled : s->fallback);
        (ran ? s->run_seconds : s->fallback_seconds) += seconds;
        if (hipep_opts().profile) {
            hipep_profile & p = s->profile[std::string(ran ? "compiled " : "ggml-hip ") +
                                           (segment.compiled ? segment.ops : std::string("(not compiled)"))];
            ++p.runs;
            p.seconds += seconds;
        }
        if (hipep_opts().log) {
            fprintf(stderr, "ggml-hip/hip-ep: run (%d nodes): %s%s%s\n", segment.end - segment.begin,
                    ran ? "compiled" : "ggml-hip", why.empty() ? "" : ": ", why.c_str());
        }
    }
    hipep_release(s, backed);
    return true;
}

bool ggml_cuda_hipep_graph_pieces(int device, void ** state, ggml_cgraph * cgraph, bool begin) {
    if (*state == nullptr) {
        return true;
    }
    hipep_state * s = hipep_state_of(device, state);
    if (begin) {
        GGML_ASSERT(s->held.empty());
        return hipep_back(s, cgraph, 0, cgraph->n_nodes, s->held);
    }
    if (!s->held.empty()) {
        hipep_unback(s->held);
        hipep_release(s, true);
    }
    return true;
}
