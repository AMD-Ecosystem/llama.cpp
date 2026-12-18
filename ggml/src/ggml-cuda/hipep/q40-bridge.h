#pragma once
#include "ggml-backend-impl.h"

#include <functional>
#ifdef GGML_HIP_HIPEP_Q40
// The scheduler calls this with the complete allocated graph and the assigned
// backend of every node, before any split executes. Never call with a split.
bool ggml_cuda_q40_certify(int                           device,
                           ggml_backend_t                backend,
                           ggml_cgraph *                 whole,
                           const ggml_backend_t *        node_backends,
                           const std::function<void()> & before_register = {});
void ggml_cuda_q40_buffer_open(int device, ggml_backend_buffer_t buffer);
void ggml_cuda_q40_buffer_close(ggml_backend_buffer_t buffer);
// Reading a prepared tensor as Q4_0 is an error. Full raw upload releases its
// prior generation; partial writes and every unadapted reader are rejected.
void ggml_cuda_q40_raw_read(const ggml_tensor * tensor);
void ggml_cuda_q40_raw_write(ggml_tensor * tensor, size_t offset, size_t size);
void ggml_cuda_q40_clear(ggml_backend_buffer_t buffer);
bool ggml_cuda_q40_graph(int                                        device,
                         void *                                     stream,
                         ggml_cgraph *                              graph,
                         const std::function<void(ggml_cgraph *)> & run_rest);
#else
inline bool ggml_cuda_q40_certify(int,
                                  ggml_backend_t,
                                  ggml_cgraph *,
                                  const ggml_backend_t *,
                                  const std::function<void()> & = {}) {
    return true;
}

inline void ggml_cuda_q40_buffer_open(int, ggml_backend_buffer_t) {}

inline void ggml_cuda_q40_buffer_close(ggml_backend_buffer_t) {}

inline void ggml_cuda_q40_raw_read(const ggml_tensor *) {}

inline void ggml_cuda_q40_raw_write(ggml_tensor *, size_t, size_t) {}

inline void ggml_cuda_q40_clear(ggml_backend_buffer_t) {}

inline bool ggml_cuda_q40_graph(int, void *, ggml_cgraph *, const std::function<void(ggml_cgraph *)> &) {
    return false;
}
#endif
