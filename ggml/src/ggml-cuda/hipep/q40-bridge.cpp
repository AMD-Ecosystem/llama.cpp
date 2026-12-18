#include "q40-bridge.h"

#include "ggml-impl.h"
#include "split-desc.h"

#include "hipep_backend.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <vector>

namespace {
struct Buffer {
    int                 device;
    uint64_t            next_generation = 1;
    hipep_backend_q40 * registry;

    struct Weight {
        uint64_t generation;
        int64_t  max_m;
        size_t   bytes;
    };

    std::map<void *, Weight> weights;

    explicit Buffer(int d) : device(d), registry(hipep_backend_q40_open(d)) {}

    ~Buffer() { hipep_backend_q40_close(registry); }
};

std::recursive_mutex                                     mutex;
std::map<ggml_backend_buffer_t, std::unique_ptr<Buffer>> buffers;

Buffer * owner(const ggml_tensor * t) {
    const auto * root = t;
    while (root->view_src) {
        root = root->view_src;
    }
    auto it = buffers.find(root->buffer);
    return it == buffers.end() ? nullptr : it->second.get();
}

bool overlap(const void * a, size_t an, const void * b, size_t bn) {
    auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x > UINTPTR_MAX - an || y > UINTPTR_MAX - bn || (x < y + bn && y < x + an);
}

bool prepared(const ggml_tensor * t) {
    if (!t || !t->data) {
        return false;
    }
    const size_t size = ggml_nbytes(t);
    const auto   end  = reinterpret_cast<uintptr_t>(t->data) + size;
    if (end < reinterpret_cast<uintptr_t>(t->data)) {
        return true;
    }
    for (auto & [id, b] : buffers) {
        auto it = b->weights.upper_bound(t->data);
        if (it != b->weights.begin()) {
            --it;
        }
        for (; it != b->weights.end() && reinterpret_cast<uintptr_t>(it->first) < end; ++it) {
            if (overlap(t->data, size, it->first, it->second.bytes) &&
                hipep_backend_q40_prepared(b->registry, it->first)) {
                return true;
            }
        }
    }
    return false;
}

bool supported(const ggml_tensor * node, const ggml_tensor * weight) {
    const auto * a = node->src[1];
    return node->op == GGML_OP_MUL_MAT && node->src[0] == weight && !weight->view_src &&
           weight->type == GGML_TYPE_Q4_0 && ggml_is_contiguous(weight) && weight->ne[0] % 32 == 0 &&
           weight->ne[2] == 1 && weight->ne[3] == 1 && a && !a->view_src && !node->view_src &&
           (a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_F32) &&
           (node->type == GGML_TYPE_F16 || node->type == GGML_TYPE_F32) && ggml_is_contiguous(a) &&
           ggml_is_contiguous(node) && a->ne[0] == weight->ne[0] && a->ne[2] == 1 && a->ne[3] == 1 &&
           node->ne[0] == weight->ne[1] && node->ne[1] == a->ne[1] && node->ne[2] == 1 && node->ne[3] == 1;
}
}  // namespace

void ggml_cuda_q40_buffer_open(int device, ggml_backend_buffer_t buffer) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (hipep_backend_q40_abi_version() != HIPEP_Q40_ABI_VERSION) {
        GGML_ABORT("Q4_0 SDK extension ABI mismatch");
    }
    if (buffers.count(buffer)) {
        GGML_ABORT("duplicate Q4_0 allocation lifetime");
    }
    auto b = std::make_unique<Buffer>(device);
    if (!b->registry) {
        GGML_ABORT("Q4_0 registry creation failed");
    }
    buffers.emplace(buffer, std::move(b));
}

void ggml_cuda_q40_buffer_close(ggml_backend_buffer_t buffer) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    buffers.erase(buffer);
}

void ggml_cuda_q40_clear(ggml_backend_buffer_t buffer) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto                                  it = buffers.find(buffer);
    if (it == buffers.end()) {
        return;
    }
    auto & b = *it->second;
    for (auto & [p, w] : b.weights) {
        if (hipep_backend_q40_release(b.registry, p, w.generation)) {
            GGML_ABORT("Q4_0 clear release failed");
        }
    }
    b.weights.clear();
}

void ggml_cuda_q40_raw_read(const ggml_tensor * t) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (prepared(t)) {
        GGML_ABORT("unadapted reader of prepared Q4_0 allocation");
    }
}

void ggml_cuda_q40_raw_write(ggml_tensor * t, size_t offset, size_t size) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    for (auto & [id, b] : buffers) {
        for (auto it = b->weights.begin(); it != b->weights.end();) {
            if (!overlap(t->data, ggml_nbytes(t), it->first, it->second.bytes)) {
                ++it;
                continue;
            }
            if (t->view_src || t->data != it->first || offset != 0 || size != it->second.bytes) {
                GGML_ABORT("partial upload or alias write to registered Q4_0 weight");
            }
            if (hipep_backend_q40_release(b->registry, it->first, it->second.generation)) {
                GGML_ABORT("Q4_0 reload release failed");
            }
            it = b->weights.erase(it);
        }
    }
}

bool ggml_cuda_q40_certify(int                           device,
                           ggml_backend_t                backend,
                           ggml_cgraph *                 whole,
                           const ggml_backend_t *        assignments,
                           const std::function<void()> & before_register) {
    if (!whole || !backend || whole->n_nodes < 0 || (whole->n_nodes && !whole->nodes)) {
        return false;
    }
    if (whole->n_nodes == 0) {
        return true;
    }
    if (!assignments) {
        return false;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex);

    struct Candidate {
        ggml_tensor * weight;
        Buffer *      buffer;
        size_t        bytes;
        uintptr_t     begin, end;
        bool          safe;
        int64_t       max_m = 0;
    };

    std::map<uintptr_t, Candidate> candidates;
    for (int i = 0; i < whole->n_nodes; ++i) {
        for (auto * src : whole->nodes[i]->src) {
            if (src && prepared(src) && (src->type != GGML_TYPE_Q4_0 || src->view_src)) {
                return false;
            }
            auto * b = src && src->type == GGML_TYPE_Q4_0 && src->data ? owner(src) : nullptr;
            if (!b || b->device != device) {
                continue;
            }
            const auto   begin = reinterpret_cast<uintptr_t>(src->data);
            const size_t bytes = ggml_nbytes(src);
            if (begin > UINTPTR_MAX - bytes) {
                return false;
            }
            const bool safe = src->buffer && !src->view_src &&
                              ggml_backend_buffer_get_usage(src->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
            auto [it, inserted] = candidates.emplace(begin, Candidate{ src, b, bytes, begin, begin + bytes, safe });
            if (!inserted && (it->second.weight != src || it->second.bytes != bytes)) {
                it->second.safe = false;
            }
        }
    }
    if (candidates.empty()) {
        return true;
    }
    std::vector<Candidate *> ranges;
    for (auto & [base, c] : candidates) {
        ranges.push_back(&c);
    }
    // Aliased weight ranges stay RAW, including nested views.
    for (size_t begin = 0; begin < ranges.size();) {
        size_t    end  = begin + 1;
        uintptr_t high = ranges[begin]->end;
        while (end < ranges.size() && ranges[end]->begin < high) {
            high = std::max(high, ranges[end]->end);
            ++end;
        }
        if (end - begin > 1) {
            for (size_t j = begin; j < end; ++j) {
                ranges[j]->safe = false;
            }
        }
        begin = end;
    }
    std::vector<Candidate *> disjoint;
    for (auto * c : ranges) {
        if (c->safe) {
            disjoint.push_back(c);
        }
    }
    auto visit = [&](const void * data, size_t bytes, const auto & use) {
        if (!data || !bytes) {
            return true;
        }
        const auto begin = reinterpret_cast<uintptr_t>(data);
        if (begin > UINTPTR_MAX - bytes) {
            return false;
        }
        const auto end = begin + bytes;
        auto       it  = std::upper_bound(disjoint.begin(), disjoint.end(), begin,
                                          [](uintptr_t x, const Candidate * c) { return x < c->begin; });
        if (it != disjoint.begin()) {
            --it;
        }
        for (; it != disjoint.end() && (*it)->begin < end; ++it) {
            auto & c = **it;
            if (c.safe && begin < c.end && c.begin < end) {
                use(c);
            }
        }
        return true;
    };
    const auto device_handle = ggml_backend_get_device(backend);
    if (!device_handle) {
        return false;
    }
    for (int i = 0; i < whole->n_nodes; ++i) {
        auto * node = whole->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            auto * src = node->src[j];
            if (!src) {
                continue;
            }
            if (!visit(src->data, ggml_nbytes(src), [&](Candidate & c) {
                    if (j != 0 || src != c.weight || !assignments[i] ||
                        ggml_backend_get_device(assignments[i]) != device_handle || !supported(node, c.weight)) {
                        c.safe = false;
                    } else {
                        c.max_m = std::max(c.max_m, node->src[1]->ne[1]);
                    }
                })) {
                return false;
            }
        }
        if (!visit(node->data, ggml_nbytes(node), [](Candidate & c) { c.safe = false; })) {
            return false;
        }
    }
    bool synchronized = false;
    for (auto & [base, c] : candidates) {
        auto * weight = c.weight;
        auto * b      = c.buffer;
        auto   found  = b->weights.find(weight->data);
        if (!c.safe || c.max_m == 0) {
            if (prepared(weight)) {
                return false;
            }
            if (found != b->weights.end()) {
                if (hipep_backend_q40_release(b->registry, weight->data, found->second.generation)) {
                    return false;
                }
                b->weights.erase(found);
            }
            continue;
        }
        if (found != b->weights.end()) {
            if (c.bytes != found->second.bytes) {
                return false;
            }
            if (c.max_m > found->second.max_m) {
                hipep_backend_q40_registration r{
                    weight->data, c.bytes, weight->ne[1], weight->ne[0], c.max_m, found->second.generation, 1, 1
                };
                if (hipep_backend_q40_register(b->registry, &r)) {
                    return false;
                }
                found->second.max_m = c.max_m;
            }
            continue;
        }
        if (!synchronized) {
            if (before_register) {
                before_register();
            }
            synchronized = true;
        }
        hipep_backend_q40_registration r{
            weight->data, c.bytes, weight->ne[1], weight->ne[0], c.max_m, b->next_generation++, 1, 1
        };
        const int rc = hipep_backend_q40_register(b->registry, &r);
        if (rc == 0) {
            b->weights.emplace(weight->data, Buffer::Weight{ r.generation, c.max_m, c.bytes });
        } else if (rc != -1 && rc != -2 && rc != -3) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_q40_graph(int                                        device,
                         void *                                     stream,
                         ggml_cgraph *                              graph,
                         const std::function<void(ggml_cgraph *)> & rest) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    bool                                  active = false;
    for (int i = 0; i < graph->n_nodes; ++i) {
        for (auto * src : graph->nodes[i]->src) {
            auto * b = src ? owner(src) : nullptr;
            if (b && b->device == device && b->weights.count(src->data)) {
                active = true;
            }
            if (src && prepared(src) && (!b || b->device != device)) {
                GGML_ABORT("prepared Q4_0 crossed device/backend");
            }
        }
    }
    if (!active) {
        return false;
    }
    for (int i = 0; i < graph->n_nodes;) {
        auto * node   = graph->nodes[i];
        auto * weight = node->src[0];
        auto * b      = weight ? owner(weight) : nullptr;
        if (b && b->device == device && b->weights.count(weight->data)) {
            if (!supported(node, weight)) {
                GGML_ABORT("new unsafe prepared Q4_0 reader");
            }
            hipep_split_tensors tensors;
            hipep_collect_op(node, tensors);
            std::vector<void *> data;
            for (auto * original : tensors.originals) {
                data.push_back(original->data);
            }
            auto      desc = tensors.desc();
            const int rc   = hipep_backend_q40_run(b->registry, &desc, data.data(), stream);
            if (rc) {
                GGML_ABORT("adapted Q4_0 call failed; raw fallback prohibited");
            }
            ++i;
        } else {
            const int begin = i;
            do {
                for (auto * src : graph->nodes[i]->src) {
                    if (src && prepared(src)) {
                        GGML_ABORT("unadapted prepared Q4_0 reader");
                    }
                }
                ++i;
                if (i == graph->n_nodes) {
                    break;
                }
                auto * next       = graph->nodes[i]->src[0];
                auto * next_owner = next ? owner(next) : nullptr;
                if (next_owner && next_owner->device == device && next_owner->weights.count(next->data)) {
                    break;
                }
            } while (true);
            ggml_cgraph remaining = *graph;
            remaining.nodes       = graph->nodes + begin;
            remaining.n_nodes     = i - begin;
            rest(&remaining);
        }
    }
    return true;
}
