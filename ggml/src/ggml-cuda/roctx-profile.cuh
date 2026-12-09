#pragma once

#include "ggml.h"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(GGML_USE_HIP) && !defined(GGML_HIP_NO_ROCTX)
#if __has_include(<rocprofiler-sdk-roctx/roctx.h>)
#include <rocprofiler-sdk-roctx/roctx.h>
#define GGML_ROCTX_AVAILABLE 1
#elif __has_include(<roctracer/roctx.h>)
#include <roctracer/roctx.h>
#define GGML_ROCTX_AVAILABLE 1
#endif
#endif

#ifdef GGML_ROCTX_AVAILABLE

static inline bool ggml_roctx_profile_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_ROCTX_PROFILE");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "OFF") != 0;
    }();
    return enabled;
}

static inline size_t ggml_roctx_append_escaped(char * dst, size_t cap, size_t pos, const char * s) {
    if (pos >= cap || s == nullptr) {
        return pos;
    }
    for (const unsigned char * p = (const unsigned char *) s; *p != '\0' && pos + 2 < cap; ++p) {
        const unsigned char c = *p;
        if (c == '"' || c == '\\') {
            if (pos + 3 >= cap) {
                break;
            }
            dst[pos++] = '\\';
            dst[pos++] = (char) c;
        } else if (c >= 0x20 && c < 0x7f) {
            dst[pos++] = (char) c;
        } else {
            dst[pos++] = '_';
        }
    }
    dst[pos] = '\0';
    return pos;
}

static inline size_t ggml_roctx_append_lit(char * dst, size_t cap, size_t pos, const char * lit) {
    if (pos >= cap || lit == nullptr) {
        return cap > 0 ? cap - 1 : 0;
    }
    const int n = std::snprintf(dst + pos, cap - pos, "%s", lit);
    if (n <= 0) {
        return pos;
    }
    const size_t next = pos + (size_t) n;
    return next < cap ? next : cap - 1;
}

template <typename Arg0, typename... Args>
static inline size_t ggml_roctx_append_fmt(char * dst, size_t cap, size_t pos, const char * fmt, Arg0 arg0, Args... args) {
    if (pos >= cap) {
        return cap > 0 ? cap - 1 : 0;
    }
    const int n = std::snprintf(dst + pos, cap - pos, fmt, arg0, args...);
    if (n <= 0) {
        return pos;
    }
    const size_t next = pos + (size_t) n;
    return next < cap ? next : cap - 1;
}

static inline size_t ggml_roctx_append_src_tensor(char * dst, size_t cap, size_t pos, const char * key, const ggml_tensor * t) {
    if (t == nullptr) {
        return pos;
    }
    pos = ggml_roctx_append_fmt(dst, cap, pos, ",\"%s\":[\"%s\",[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "],%zu,\"",
                                key, ggml_type_name(t->type),
                                t->ne[0], t->ne[1], t->ne[2], t->ne[3],
                                ggml_nbytes(t));
    pos = ggml_roctx_append_escaped(dst, cap, pos, t->name);
    pos = ggml_roctx_append_lit(dst, cap, pos, "\"]");
    return pos;
}

static inline int64_t ggml_roctx_infer_ntokens(const ggml_cgraph * cgraph, const char ** out_src) {
    *out_src = "unknown";
    if (cgraph == nullptr || cgraph->n_nodes <= 0) {
        return 0;
    }

    int64_t fallback_embd = 0;
    int64_t fallback_norm = 0;
    int64_t fallback_mm   = 0;

    auto inspect_tensor = [&](const ggml_tensor * t) -> int64_t {
        if (t == nullptr) {
            return 0;
        }
        if (std::strcmp(t->name, "inp_tokens") == 0) {
            *out_src = "inp_tokens";
            return t->ne[0];
        }
        if (std::strncmp(t->name, "mtp_tok_embd", 12) == 0 || std::strncmp(t->name, "mtp_hnorm", 9) == 0) {
            *out_src = "mtp_embd";
            return t->ne[1];
        }
        if (fallback_embd == 0 && std::strcmp(t->name, "inp_embd") == 0) {
            fallback_embd = t->ne[1];
        } else if (fallback_norm == 0 &&
                   (std::strcmp(t->name, "result_norm") == 0 || std::strstr(t->name, "attn_norm") != nullptr)) {
            fallback_norm = t->ne[1];
        }
        return 0;
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr) {
            continue;
        }
        if (int64_t exact = inspect_tensor(node)) {
            return exact;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (int64_t exact = inspect_tensor(node->src[s])) {
                return exact;
            }
        }
        if (fallback_mm == 0 && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[1] != nullptr) {
            fallback_mm = node->op == GGML_OP_MUL_MAT_ID ? node->src[1]->ne[2] : node->src[1]->ne[1];
        }
    }

    if (fallback_embd > 0) {
        *out_src = "inp_embd";
        return fallback_embd;
    }
    if (fallback_norm > 0) {
        *out_src = "norm";
        return fallback_norm;
    }
    if (fallback_mm > 0) {
        *out_src = "mul_mat";
        return fallback_mm;
    }
    return 0;
}

struct ggml_roctx_graph_scope {
    bool active = false;

    ggml_roctx_graph_scope(const ggml_cgraph * cgraph, int device, bool use_cuda_graph, bool cuda_graph_update_required) {
        if (!ggml_roctx_profile_enabled() || cgraph == nullptr) {
            return;
        }
        static std::atomic<uint64_t> s_graph_seq{0};
        const uint64_t seq = s_graph_seq.fetch_add(1, std::memory_order_relaxed);

        const char * ntok_src = "unknown";
        const int64_t ntok = ggml_roctx_infer_ntokens(cgraph, &ntok_src);
        const char * phase = ntok > 1 ? "prefill" : (ntok == 1 ? "decode" : "unknown");
        bool is_mtp = (std::strcmp(ntok_src, "mtp_embd") == 0);
        if (!is_mtp) {
            for (int i = 0; i < cgraph->n_nodes && i < 64; ++i) {
                const ggml_tensor * n = cgraph->nodes[i];
                if (n && (std::strncmp(n->name, "mtp_", 4) == 0 || std::strstr(n->name, "nextn") != nullptr ||
                          (n->src[0] && std::strstr(n->src[0]->name, "nextn") != nullptr))) {
                    is_mtp = true;
                    break;
                }
            }
        }

        char buf[416];
        std::snprintf(buf, sizeof(buf),
                      "{\"t\":\"graph\",\"seq\":%" PRIu64 ",\"dev\":%d,\"nodes\":%d,\"ntok\":%" PRId64
                      ",\"ntok_src\":\"%s\",\"phase\":\"%s\",\"gkind\":\"%s\",\"cg\":%d,\"cap\":%d}",
                      seq, device, cgraph->n_nodes, ntok, ntok_src, phase,
                      is_mtp ? "mtp" : "main",
                      use_cuda_graph ? 1 : 0, cuda_graph_update_required ? 1 : 0);
        roctxRangePushA(buf);
        active = true;
    }

    ~ggml_roctx_graph_scope() {
        if (active) {
            roctxRangePop();
        }
    }
};

struct ggml_roctx_op_scope {
    bool active = false;

    ggml_roctx_op_scope(const ggml_cgraph * cgraph, int idx) {
        if (!ggml_roctx_profile_enabled() || cgraph == nullptr || idx < 0 || idx >= cgraph->n_nodes) {
            return;
        }
        const ggml_tensor * node = cgraph->nodes[idx];
        if (node == nullptr) {
            return;
        }

        char buf[1536];
        size_t pos = 0;
        pos = ggml_roctx_append_fmt(buf, sizeof(buf), pos,
                                    "{\"t\":\"op\",\"i\":%d,\"op\":\"%s\",\"desc\":\"%s\",\"name\":\"",
                                    idx, ggml_op_name(node->op), ggml_op_desc(node));
        pos = ggml_roctx_append_escaped(buf, sizeof(buf), pos, node->name);
        pos = ggml_roctx_append_fmt(buf, sizeof(buf), pos,
                                    "\",\"dt\":\"%s\",\"ne\":[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "],\"nb\":%zu",
                                    ggml_type_name(node->type),
                                    node->ne[0], node->ne[1], node->ne[2], node->ne[3],
                                    ggml_nbytes(node));
        pos = ggml_roctx_append_src_tensor(buf, sizeof(buf), pos, "s0", node->src[0]);
        pos = ggml_roctx_append_src_tensor(buf, sizeof(buf), pos, "s1", node->src[1]);
        pos = ggml_roctx_append_src_tensor(buf, sizeof(buf), pos, "s2", node->src[2]);
        pos = ggml_roctx_append_lit(buf, sizeof(buf), pos, "}");

        roctxRangePushA(buf);
        active = true;
    }

    void record_fusion(const ggml_cgraph * cgraph, int idx, int nodes_to_skip) const {
        if (!active || nodes_to_skip <= 0 || cgraph == nullptr) {
            return;
        }
        const int last_idx = idx + nodes_to_skip;
        if (last_idx >= cgraph->n_nodes) {
            return;
        }
        const ggml_tensor * last_node = cgraph->nodes[last_idx];
        if (last_node == nullptr) {
            return;
        }

        char buf[1536];
        size_t pos = 0;
        pos = ggml_roctx_append_fmt(buf, sizeof(buf), pos, "{\"t\":\"fuse\",\"skip\":%d,\"ops\":[", nodes_to_skip);
        for (int k = idx; k <= last_idx; ++k) {
            const ggml_tensor * fn = cgraph->nodes[k];
            pos = ggml_roctx_append_fmt(buf, sizeof(buf), pos, "%s\"%s\"",
                                        k == idx ? "" : ",",
                                        fn ? ggml_op_desc(fn) : "NONE");
        }
        pos = ggml_roctx_append_lit(buf, sizeof(buf), pos, "],\"last_name\":\"");
        pos = ggml_roctx_append_escaped(buf, sizeof(buf), pos, last_node->name);
        pos = ggml_roctx_append_fmt(buf, sizeof(buf), pos,
                                    "\",\"dt\":\"%s\",\"ne\":[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "],\"nb\":%zu",
                                    ggml_type_name(last_node->type),
                                    last_node->ne[0], last_node->ne[1], last_node->ne[2], last_node->ne[3],
                                    ggml_nbytes(last_node));

        int extra_idx = 0;
        for (int k = idx + 1; k <= last_idx && extra_idx < 2; ++k) {
            const ggml_tensor * fn = cgraph->nodes[k];
            if (fn != nullptr && (fn->op == GGML_OP_MUL_MAT || fn->op == GGML_OP_MUL_MAT_ID) && fn->src[0] != nullptr) {
                char key[16];
                std::snprintf(key, sizeof(key), "ex_w%d", extra_idx++);
                pos = ggml_roctx_append_src_tensor(buf, sizeof(buf), pos, key, fn->src[0]);
            }
        }
        pos = ggml_roctx_append_lit(buf, sizeof(buf), pos, "}");

        roctxRangePushA(buf);
        roctxRangePop();
    }

    ~ggml_roctx_op_scope() {
        if (active) {
            roctxRangePop();
        }
    }
};

#else

struct ggml_roctx_graph_scope {
    ggml_roctx_graph_scope(const ggml_cgraph *, int, bool, bool) {}
};

struct ggml_roctx_op_scope {
    ggml_roctx_op_scope(const ggml_cgraph *, int) {}
    void record_fusion(const ggml_cgraph *, int, int) const {}
};

#endif // GGML_ROCTX_AVAILABLE
