// Each split ggml-hip computes is cut into runs: what libhipep_backend compiles runs by its code, the rest - and a
// run whose code is not ready or fails - by ggml-hip.
//
// environment: GGML_HIP_HIPEP=0 turns it off; HIPEP_BACKEND_WAIT=1 compiles on the calling thread;
// HIPEP_BACKEND_LOG=1 says what each run ran by; HIPEP_BACKEND_PROFILE=1 says where the time went;
// HIPEP_BACKEND_PRECOMPILE=0 compiles each split when it first runs, not the reserved graphs' at the first step;
// GGML_HIP_HIPEP_MIN_COVERAGE (0.9) and GGML_HIP_HIPEP_MAX_RUNS (8; 0: any) leave a split ggml-hip runs whole when
// the library takes less of its nodes, or would cut it into more runs.
// the library's own: HIPEP_BACKEND_CACHE, HIPEP_BACKEND_OPS, HIPEP_BACKEND_COMPILE=0.

#include "hipep.h"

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
#include <list>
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

// how many shapes of the splits one graph object held are kept (hipep_state::memos)
static constexpr size_t HIPEP_MEMOS_PER_GRAPH = 8;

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

// a ggml-hip backend's
struct hipep_state {
    int                 device = 0;
    hipep_backend_ctx * sdk    = nullptr;

    // the reserved splits not compiled yet, and the reservation they belong to
    std::vector<hipep_reserved> reserved;
    uint64_t                    reservation = 0;

    // by the graph the scheduler hands over, the splits it held last, the latest first: one graph object may hold
    // splits of a few shapes in turn (a speculative draft's steps, and its steps taking in the accepted tokens)
    std::unordered_map<const ggml_cgraph *, std::list<hipep_memo>> memos;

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

void ggml_cuda_hipep_precompile(int device, void ** state, ggml_cgraph * cgraph,
                                const ggml_backend_graph_optimize_params * params) {
    if (!hipep_opts().enabled || !hipep_opts().precompile || params == nullptr || params->split_only ||
        !(params->reserve || params->prepare)) {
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
    if (params->prepare) {
        hipep_compile_reserved(s);
        return;
    }
    for (const hipep_segment & segment : hipep_segments_of(s->sdk, *cgraph, hipep_clears_of(*cgraph))) {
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
        const auto                     found  = std::chrono::steady_clock::now();
        segment.code                          = hipep_backend_find(s->sdk, &desc, &status);
        const double find_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - found).count();
        if (segment.code != nullptr && find_seconds > 0.05) {
            // a split no reserved graph had, loaded from the cache at its first run
            fprintf(stderr, "ggml-hip/hip-ep: device %d: a split of %zu tensors (%d nodes) loaded at its first run in %.1f s\n",
                    s->device, desc.n_tensors, segment.end - segment.begin, find_seconds);
        }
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
                                   const std::function<void(ggml_cgraph *)> & run_rest) {
    if (!hipep_opts().enabled || cgraph->n_nodes == 0) {
        return false;
    }
    using clock      = std::chrono::steady_clock;
    const auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };

    hipep_state * s = hipep_state_of(device, state);
    if (s->sdk == nullptr) {
        return false;
    }
    if (s->splits == 0 && !s->reserved.empty()) {
        hipep_compile_reserved(s);
    }
    clock::time_point start = clock::now();
    std::list<hipep_memo> & recent = s->memos[cgraph];
    // a graph the scheduler made once and llama.cpp reuses keeps its id: nothing of it changed
    if (recent.empty() || cgraph->uid == 0 || cgraph->uid != recent.front().uid) {
        std::vector<uintptr_t> fingerprint = hipep_fingerprint(*cgraph);
        auto                   found       = std::find_if(recent.begin(), recent.end(), [&](const hipep_memo & memo) {
            return memo.fingerprint == fingerprint;
        });
        if (found != recent.end()) {
            recent.splice(recent.begin(), recent, found);
        } else {
            hipep_memo memo;
            memo.fingerprint = std::move(fingerprint);
            memo.clears      = hipep_clears_of(*cgraph);
            memo.segments    = hipep_segments_of(s->sdk, *cgraph, memo.clears);
            recent.push_front(std::move(memo));
            if (recent.size() > HIPEP_MEMOS_PER_GRAPH) {
                recent.pop_back();
            }
        }
        recent.front().uid = cgraph->uid;
    }
    hipep_memo & memo = recent.front();
    s->collect_seconds += since(start);
    if (std::none_of(memo.segments.begin(), memo.segments.end(),
                     [](const hipep_segment & segment) { return segment.compiled && !segment.failed; })) {
        return false;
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

    const bool timed = hipep_opts().log || hipep_opts().profile;
    for (hipep_segment & segment : memo.segments) {
        start = clock::now();
        std::string why;
        const bool  ran = segment.compiled && hipep_run_compiled(s, segment, stream, why);
        if (!ran) {
            ggml_cgraph rest = hipep_subgraph(cgraph, segment.begin, segment.end);
            run_rest(&rest);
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
            std::string ops;
            if (!segment.compiled) {
                // what the library left to ggml-hip, by operation and type
                for (int i = segment.begin; i < segment.end; ++i) {
                    const ggml_tensor * node = cgraph->nodes[i];
                    if (!hipep_is_view(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
                        ops += std::string(" ") + ggml_op_desc(node) + "(" + ggml_type_name(node->type) + " " +
                               node->name + ")";
                    }
                }
            }
            fprintf(stderr, "ggml-hip/hip-ep: run (%d nodes): %s%s%s%s\n", segment.end - segment.begin,
                    ran ? "compiled" : "ggml-hip", why.empty() ? "" : ": ", why.c_str(), ops.c_str());
        }
    }
    return true;
}
