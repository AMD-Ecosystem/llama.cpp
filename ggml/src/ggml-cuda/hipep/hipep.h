#pragma once

// ggml-hip with hip-ep (GGML_HIP_HIPEP): each split runs by the code libhipep_backend compiles of it,
// and what it does not compile, or cannot run yet, by ggml-hip. GGML_HIP_HIPEP=0 turns it off.

#include "ggml-backend-impl.h"

#include <functional>
#include <utility>
#include <vector>

bool ggml_cuda_hipep_enabled();

// starts compiling what every split's code links against (libhipep_backend's runtime), on a thread of the library's,
// so that it is done while the model loads rather than when the first code is wanted
void ggml_cuda_hipep_prepare();

// ggml_backend_reads_split_outputs_t: the scheduler marks what each split hands on
bool ggml_cuda_hipep_reads_split_outputs();

// runs `cgraph`, its compiled runs by hip-ep and the rest by `run_rest`, after `stream` has done its work
// false: none of it is compiled, the caller runs it all; `state` is the backend's, made on first use
// `status`: GGML_STATUS_ALLOC_FAILED when there is no memory for ggml-hip to compute a run in place of hip-ep
bool ggml_cuda_hipep_graph_compute(int device, void * stream, void ** state, ggml_cgraph * cgraph,
                                   const std::function<void(ggml_cgraph *)> & run_rest, ggml_status & status);

// compiles the splits the scheduler reserved (ggml_cuda_hipep_plan keeps them), before the first step runs one
void ggml_cuda_hipep_precompile(int device, void ** state, const ggml_backend_graph_optimize_params * params);

// the alloc deps ggml-cuda adds while it optimizes a split: passed on to the scheduler through `scheduler`, and kept
// for ggml_cuda_hipep_plan - the memory ggml-hip computes a left-out run in keeps them as well
struct ggml_cuda_hipep_deps {
    explicit ggml_cuda_hipep_deps(ggml_backend_graph_optimize_params * scheduler);
    ggml_cuda_hipep_deps(const ggml_cuda_hipep_deps &)             = delete;
    ggml_cuda_hipep_deps & operator=(const ggml_cuda_hipep_deps &) = delete;

    ggml_backend_graph_optimize_params                   params = {};  // the scheduler's, adding through this
    ggml_backend_graph_optimize_params *                 scheduler;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> kept;         // a tensor, and the node it is kept until
};

// before the scheduler allocates a split (reserved or not): leaves out of ggml-alloc the nodes of its compiled runs
// whose values stay in the run - the library keeps those in memory of its own. ggml-hip computing such a run instead
// gets them from memory of their own then (ggml_cuda_hipep_graph_compute). a reserved split is also kept to compile
// `fusion`: ggml-cuda fuses nodes (GGML_CUDA_DISABLE_FUSION is not set)
void ggml_cuda_hipep_plan(int device, void ** state, ggml_cgraph * cgraph,
                          const ggml_backend_graph_optimize_params * params, const ggml_cuda_hipep_deps & deps,
                          bool fusion);

// ggml_backend_graph_pieces_t: from `begin` to the end of a split the scheduler computes in pieces, what the plan left
// out has memory, and ggml-hip computes the pieces
bool ggml_cuda_hipep_graph_pieces(int device, void ** state, ggml_cgraph * cgraph, bool begin);

void ggml_cuda_hipep_free(void * state);
