#include "models.h"

#include "llama-impl.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef LLAMA_VART

#include <vart/vart_llm_runner_factory.hpp>
#include <vart/vart_npu_tensor.hpp>

#include <any>
#include <unordered_map>

// LlmRunner returns one merged tensor list per direction, the phase is the name prefix
static const std::string aie_prefill_prefix = "prefill_";
static const std::string aie_decode_prefix  = "decode_";

static const char * aie_input_ids_name      = "input_ids";
static const char * aie_attention_mask_name = "attention_mask";
static const char * aie_logits_name         = "logits";

// one tensor binding: VART metadata, the runner-allocated buffer and its host address
struct aie_io {
    vart::NpuTensorInfo info;
    vart::NpuTensor     tensor;
    void *              data = nullptr;
    std::string         base; // name without the phase prefix
};

// the tensors of one phase, one set per compiled batch slot
// all slots get the same inputs, the logits are read from slot 0
struct aie_phase {
    std::vector<std::vector<aie_io>> in;
    std::vector<std::vector<aie_io>> out;

    size_t logits_idx = 0; // index of the logits tensor in out[0]

    // logical (unpadded) logits shape: [rows, n_vocab] or [1, rows, n_vocab]
    vart::NpuTensorInfo logits_cpu;
    size_t logits_rows = 0;

    int64_t n_ids = 0; // compiled input_ids length
};

struct aie_session {
    // declared first so that it is destroyed last, after the tensors it allocated
    std::shared_ptr<vart::LlmRunner> runner;

    aie_phase prefill;
    aie_phase decode;

    int64_t n_vocab     = 0;
    int64_t max_seq_len = 0; // get_llm_config().max_sequence_length
    int64_t prefill_len = 0; // compiled prefill input_ids length, the largest ubatch
    int64_t pad_id      = 0;

    vart::StatusCode last_status = vart::StatusCode::SUCCESS;

    // token ids currently held in the VART KV cache, in order. VART can drop the whole cache
    // but it cannot rewind, so a shorter llama.cpp position is replayed from here.
    std::vector<int32_t> tokens;

    int32_t eos_id = -1; // tokenizer.ggml.eos_token_id, sampled to end a reply that does not fit

    bool warned_full = false; // the "window nearly full" warning was printed for this conversation
};

// LLAMA_AIE_TRACE=1: print the token ids sent to VART and the best token of every logits row read back,
// so a run can be compared id by id with vart_llm (vart_llm -l 6 prints "Prompt tokens" and "Step N sampled id")
static bool aie_trace_on() {
    static const bool on = [] {
        const char * v = std::getenv("LLAMA_AIE_TRACE");
        return v && *v && *v != '0';
    }();
    return on;
}

static void aie_write_int(void * dst, vart::DataType type, size_t i, int64_t v) {
    switch (type) {
        case vart::DataType::INT64:
        case vart::DataType::UINT64:
            static_cast<int64_t *>(dst)[i] = v;
            break;
        case vart::DataType::INT32:
        case vart::DataType::UINT32:
            static_cast<int32_t *>(dst)[i] = (int32_t) v;
            break;
        case vart::DataType::INT16:
        case vart::DataType::UINT16:
            static_cast<int16_t *>(dst)[i] = (int16_t) v;
            break;
        case vart::DataType::INT8:
        case vart::DataType::UINT8:
        case vart::DataType::BOOLEAN:
            static_cast<int8_t *>(dst)[i] = (int8_t) v;
            break;
        case vart::DataType::FLOAT32:
            static_cast<float *>(dst)[i] = (float) v;
            break;
        case vart::DataType::BF16:
            {
                const float f = (float) v;
                uint32_t bits;
                std::memcpy(&bits, &f, sizeof(bits));
                static_cast<uint16_t *>(dst)[i] = (uint16_t) (bits >> 16);
            } break;
        default:
            throw std::runtime_error("unsupported input tensor data type");
    }
}

// token ids, then pad_id up to the compiled length
static void aie_write_ids(aie_io & io, const int32_t * ids, size_t n, int64_t pad_id) {
    std::memset(io.data, 0, io.info.size_in_bytes);

    const size_t count = io.info.size;
    for (size_t i = 0; i < count; ++i) {
        aie_write_int(io.data, io.info.data_type, i, i < n ? (int64_t) ids[i] : pad_id);
    }
}

// n_ones leading ones, zeros after
static void aie_write_mask(aie_io & io, size_t n_ones) {
    std::memset(io.data, 0, io.info.size_in_bytes);

    const size_t count = std::min(n_ones, (size_t) io.info.size);
    for (size_t i = 0; i < count; ++i) {
        aie_write_int(io.data, io.info.data_type, i, 1);
    }
}

// unpermuted [rows, vocab] or [1, rows, vocab]
static bool aie_logits_layout_ok(const vart::NpuTensorInfo & info) {
    const size_t rank = info.shape.size();
    if (rank != 2 && rank != 3) {
        return false;
    }
    if (rank == 3 && info.shape.front() != 1) {
        return false;
    }
    if (info.memory_layout == vart::MemoryLayout::GENERIC) {
        if (info.memory_layout_order.size() != rank) {
            return false;
        }
        for (size_t i = 0; i < rank; ++i) {
            if ((size_t) info.memory_layout_order[i] != i) {
                return false;
            }
        }
        return true;
    }
    return (rank == 2 && info.memory_layout == vart::MemoryLayout::NC) ||
           (rank == 3 && info.memory_layout == vart::MemoryLayout::NHW);
}

// copy logical row `row` of a BF16 or F32 logits buffer (padded, strided HW layout) to n_vocab floats
// follows ReadLogitsBuffer in the vart_llm example, with the row given by the caller
static void aie_read_logits_row(const aie_io & io, const vart::NpuTensorInfo & cpu, size_t row, int64_t n_vocab, float * dst) {
    const vart::NpuTensorInfo & info = io.info;

    if (n_vocab <= 0 || !aie_logits_layout_ok(info) || !aie_logits_layout_ok(cpu)) {
        throw std::runtime_error("unsupported logits layout for " + info.name);
    }

    const size_t rank = info.shape.size();
    const size_t v    = (size_t) n_vocab;

    if (cpu.shape.size() != rank || info.strides.size() != rank ||
        (size_t) cpu.shape.back() != v || (size_t) info.shape.back() < v) {
        throw std::runtime_error("logits shape of " + info.name + " does not match the vocabulary");
    }

    const size_t rows_logical  = cpu.shape[rank - 2];
    const size_t rows_physical = info.shape[rank - 2];
    if (rows_logical == 0 || rows_physical < rows_logical || row >= rows_logical) {
        throw std::runtime_error(format("logits row %zu is outside %s (%zu rows)", row, info.name.c_str(), rows_logical));
    }

    size_t elem_size = 0;
    switch (info.data_type) {
        case vart::DataType::BF16:    elem_size = sizeof(uint16_t); break;
        case vart::DataType::FLOAT32: elem_size = sizeof(float);    break;
        default:
            throw std::runtime_error("logits of " + info.name + " are neither BF16 nor F32");
    }

    if (!info.size || info.size > info.size_in_bytes / elem_size) {
        throw std::runtime_error("invalid size of " + info.name);
    }

    const size_t bytes = info.allocation_size_in_bytes ? info.allocation_size_in_bytes : info.size_in_bytes;
    if (bytes < info.size_in_bytes) {
        throw std::runtime_error("invalid allocation size of " + info.name);
    }

    const size_t capacity   = bytes / elem_size;
    const size_t row_stride = info.strides[rank - 2];
    const size_t col_stride = info.strides.back();

    if (!row_stride || !col_stride || !capacity || row > (capacity - 1) / row_stride) {
        throw std::runtime_error("logits row is outside the buffer of " + info.name);
    }
    // rows only, no overlapping or blocked layouts
    if ((size_t) info.shape.back() - 1 > (row_stride - 1) / col_stride) {
        throw std::runtime_error("overlapping logits rows in " + info.name);
    }

    const size_t off = row * row_stride;
    if (v - 1 > (capacity - 1 - off) / col_stride) {
        throw std::runtime_error("logits row is outside the buffer of " + info.name);
    }

    if (info.data_type == vart::DataType::BF16) {
        const uint16_t * src = static_cast<const uint16_t *>(io.data);
        for (size_t i = 0; i < v; ++i) {
            const uint32_t bits = (uint32_t) src[off + i*col_stride] << 16;
            std::memcpy(dst + i, &bits, sizeof(float));
        }
    } else {
        const float * src = static_cast<const float *>(io.data);
        for (size_t i = 0; i < v; ++i) {
            dst[i] = src[off + i*col_stride];
        }
    }
}

static int aie_find(const std::vector<aie_io> & ios, const char * base) {
    for (size_t i = 0; i < ios.size(); ++i) {
        if (ios[i].base == base) {
            return (int) i;
        }
    }
    return -1;
}

// allocate the tensors of one phase for every batch slot and resolve input_ids, attention_mask and logits
static void aie_load_phase(vart::LlmRunner & runner, aie_phase & ph, const std::string & prefix,
        const std::vector<vart::NpuTensorInfo> & infos_in, const std::vector<vart::NpuTensorInfo> & infos_out,
        size_t n_batch_in, size_t n_batch_out) {
    auto alloc = [&](const std::vector<vart::NpuTensorInfo> & infos, size_t n_batch) {
        std::vector<std::vector<aie_io>> res(n_batch);
        for (auto & slot : res) {
            for (const auto & info : infos) {
                if (info.name.rfind(prefix, 0) != 0) {
                    continue;
                }
                aie_io io;
                io.info   = info;
                io.base   = info.name.substr(prefix.size());
                io.tensor = runner.allocate_npu_tensor(info);
                io.data   = io.tensor.get_virtual_address();
                if (!io.data) {
                    throw std::runtime_error("llama-aie: allocate_npu_tensor returned no host address for " + info.name);
                }
                slot.push_back(std::move(io));
            }
        }
        return res;
    };

    ph.in  = alloc(infos_in,  n_batch_in);
    ph.out = alloc(infos_out, n_batch_out);

    if (ph.in[0].empty() || ph.out[0].empty()) {
        throw std::runtime_error("llama-aie: model.rai has no " + prefix + "* tensors");
    }

    const int i_ids  = aie_find(ph.in[0],  aie_input_ids_name);
    const int i_mask = aie_find(ph.in[0],  aie_attention_mask_name);
    const int i_lgt  = aie_find(ph.out[0], aie_logits_name);
    if (i_ids < 0 || i_mask < 0 || i_lgt < 0) {
        throw std::runtime_error("llama-aie: model.rai must expose " + prefix + "input_ids, " +
                prefix + "attention_mask and " + prefix + "logits");
    }

    for (const auto & io : ph.in[0]) {
        if (io.base != aie_input_ids_name && io.base != aie_attention_mask_name) {
            LLAMA_LOG_WARN("%s: input %s is not input_ids or attention_mask, it is zero-filled\n", __func__, io.info.name.c_str());
        }
    }

    ph.n_ids      = (int64_t) ph.in[0][i_ids].info.size;
    ph.logits_idx = (size_t) i_lgt;
    ph.logits_cpu = runner.get_tensor_info_by_name(prefix + aie_logits_name, vart::TensorType::CPU);

    if (!aie_logits_layout_ok(ph.logits_cpu)) {
        throw std::runtime_error("llama-aie: unsupported logical shape of " + prefix + aie_logits_name);
    }
    ph.logits_rows = ph.logits_cpu.shape[ph.logits_cpu.shape.size() - 2];
}

// make the sampler emit EOS, so generation stops without aborting the process
static void aie_force_eos(const aie_session & s, ggml_tensor * dst) {
    const ggml_tensor * out_ids = dst->src[2];
    if (out_ids == nullptr || s.n_vocab <= 0) {
        return;
    }

    const size_t stride = dst->nb[1] / sizeof(float);
    for (int64_t r = 0; r < out_ids->ne[0]; ++r) {
        float * row = static_cast<float *>(dst->data) + r*stride;
        for (int64_t i = 0; i < s.n_vocab; ++i) {
            row[i] = -1e30f;
        }
        if (s.eos_id >= 0 && (int64_t) s.eos_id < s.n_vocab) {
            row[s.eos_id] = 0.0f;
        }
    }
}

// same message vart_llm prints. The reply already produced is kept; the process stays up.
static void aie_stop_window(const aie_session & s, ggml_tensor * dst, int64_t n_have) {
    LLAMA_LOG_WARN("%s: reached max tokens limit (%lld). The model.rai window is %lld tokens; ending the reply.\n",
            __func__, (long long) n_have, (long long) s.max_seq_len);
    aie_force_eos(s, dst);
}

// one execute() for ids[0, n_run). Logits of ubatch token t are at row (row_base + t).
// returns false when the window is full; the VART cache is unchanged in that case
static bool aie_forward(aie_session & s, const int32_t * ids, int64_t n_run, bool prefill,
        ggml_tensor * dst, int64_t row_base) {
    const ggml_tensor * out_ids  = dst->src[2]; // I32 [n_outputs], null when no token requests logits
    const int64_t       n_ubatch = dst->src[0]->ne[0];

    if (n_run > (prefill ? s.prefill.n_ids : s.decode.n_ids)) {
        throw std::runtime_error(format("ubatch of %lld tokens is larger than the compiled %s length %lld",
                (long long) n_run, prefill ? "prefill" : "decode", (long long) (prefill ? s.prefill.n_ids : s.decode.n_ids)));
    }

    aie_phase & ph = prefill ? s.prefill : s.decode;

    const bool trace = aie_trace_on();
    if (trace) {
        std::string list;
        for (int64_t i = 0; i < n_run; ++i) {
            list += std::to_string(ids[i]);
            list += ' ';
        }
        LLAMA_LOG_INFO("%s: %s, %lld tokens: %s\n", __func__, prefill ? "prefill" : "decode", (long long) n_run, list.c_str());
    }

    s.runner->set_llm_phase(prefill ? vart::LlmPhase::PREFILL : vart::LlmPhase::DECODE);

    for (auto & slot : ph.in) {
        for (auto & io : slot) {
            if (io.base == aie_input_ids_name) {
                aie_write_ids(io, ids, (size_t) n_run, s.pad_id);
            } else if (io.base == aie_attention_mask_name) {
                // decode keeps the mask at zero, the runner tracks the cache
                aie_write_mask(io, prefill ? (size_t) n_run : 0);
            } else {
                std::memset(io.data, 0, io.info.size_in_bytes);
            }
        }
    }

    std::vector<std::vector<vart::NpuTensor>> inputs(ph.in.size());
    for (size_t b = 0; b < ph.in.size(); ++b) {
        for (auto & io : ph.in[b]) {
            inputs[b].push_back(io.tensor);
        }
    }
    std::vector<std::vector<vart::NpuTensor>> outputs(ph.out.size());
    for (size_t b = 0; b < ph.out.size(); ++b) {
        for (auto & io : ph.out[b]) {
            outputs[b].push_back(io.tensor);
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    s.last_status = s.runner->execute(inputs, outputs);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // per call, shown with -lv 5: position range, status, time, and where VART's cache is
    LLAMA_LOG_DEBUG("%s: %s tokens %lld, status %d, %.2f ms, VART n_past %lld\n",
            __func__, prefill ? "prefill" : "decode", (long long) n_run,
            (int) s.last_status, ms, (long long) s.runner->get_llm_context_state().n_past);

    if (s.last_status == vart::StatusCode::CONTEXT_FULL) {
        return false;
    }
    if (s.last_status != vart::StatusCode::SUCCESS) {
        throw std::runtime_error(format("execute failed (status %d)", (int) s.last_status));
    }

    if (out_ids == nullptr) {
        return true;
    }

    const aie_io  & logits = ph.out[0][ph.logits_idx];
    const int32_t * oids   = static_cast<const int32_t *>(out_ids->data);

    for (int64_t r = 0; r < out_ids->ne[0]; ++r) {
        const int32_t t = oids[r];

        size_t row = (size_t) (row_base + t);
        if (ph.logits_rows == 1) {
            // the graph keeps only the logits of the last token of this forward
            if (t != n_ubatch - 1 || row_base + t != n_run - 1) {
                throw std::runtime_error(format("model.rai returns logits only for the last token, token %d of %lld was requested",
                        t, (long long) n_ubatch));
            }
            row = 0;
        }

        float * out_row = (float *) ((char *) dst->data + r*dst->nb[1]);
        aie_read_logits_row(logits, ph.logits_cpu, row, s.n_vocab, out_row);

        if (trace) {
            int64_t best = 0;
            for (int64_t i = 1; i < s.n_vocab; ++i) {
                if (out_row[i] > out_row[best]) {
                    best = i;
                }
            }
            LLAMA_LOG_INFO("%s: best token %lld (logit %.3f)\n", __func__, (long long) best, (double) out_row[best]);
        }
    }
    return true;
}

// remember ids llama.cpp cached at pos0, including ones VART refused, so a later rewind can replay them
static void aie_keep(aie_session & s, int32_t pos0, const int32_t * ids, int64_t n_tok) {
    if ((int64_t) s.tokens.size() < (int64_t) pos0) {
        return;
    }
    s.tokens.resize((size_t) pos0);
    s.tokens.insert(s.tokens.end(), ids, ids + n_tok);

    // llama.cpp ends the reply a few tokens before the window is full. The reply is still streaming to the
    // terminal here, so a warning would land in the middle of a word. llama-cli prints the visible notice
    // after the reply ends (finish_reason "length"); this line is only for -lv 5.
    if (!s.warned_full && (int64_t) s.tokens.size() + 4 >= s.max_seq_len) {
        LLAMA_LOG_DEBUG("%s: the model.rai window is nearly full (%lld of %lld tokens), the reply ends within a few tokens\n",
                __func__, (long long) s.tokens.size(), (long long) s.max_seq_len);
        s.warned_full = true;
    }
}

// one ubatch. A full window ends the reply. A rewind replays the prefix VART still holds.
static void aie_run(aie_session & s, ggml_tensor * dst) {
    const ggml_tensor * tok = dst->src[0]; // I32 [n_tokens]
    const ggml_tensor * pos = dst->src[1]; // I32 [n_tokens]

    const int64_t   n_tok = tok->ne[0];
    const int32_t * ids   = static_cast<const int32_t *>(tok->data);
    const int32_t * poss  = static_cast<const int32_t *>(pos->data);
    const int32_t   pos0  = poss[0];

    if (n_tok <= 0) {
        return;
    }
    for (int64_t i = 1; i < n_tok; ++i) {
        if (poss[i] != pos0 + i) {
            LLAMA_LOG_WARN("%s: token positions are not contiguous (%d then %d); ending the reply\n",
                    __func__, pos0, poss[i]);
            aie_force_eos(s, dst);
            return;
        }
    }

    // VART is the cache that matters. s.tokens remembers ids so a rewind can be replayed.
    const int64_t n_past = (int64_t) s.runner->get_llm_context_state().n_past;

    if (pos0 == 0) {
        s.runner->clear_llm_kvcache();
        s.tokens.clear();
        s.warned_full = false;
        if (n_tok > s.max_seq_len || n_tok > s.prefill.n_ids) {
            aie_stop_window(s, dst, n_tok);
            aie_keep(s, pos0, ids, n_tok);
            return;
        }
        // a single token at the start is still the prefill phase
        if (!aie_forward(s, ids, n_tok, true, dst, 0)) {
            aie_stop_window(s, dst, n_tok);
            aie_keep(s, pos0, ids, n_tok);
            return;
        }
        aie_keep(s, pos0, ids, n_tok);
        return;
    }

    if (pos0 != n_past) {
        if (pos0 < 0 || (int64_t) pos0 > (int64_t) s.tokens.size()) {
            LLAMA_LOG_WARN("%s: llama.cpp continues at position %d but the VART cache holds %lld tokens. "
                    "The missing tokens were not sent again, so this reply stops.\n",
                    __func__, pos0, (long long) n_past);
            aie_force_eos(s, dst);
            return;
        }

        // llama.cpp kept a prefix (/clear, or the prompt cache matching the template start)
        // and dropped the tail. VART cannot drop a tail, so replay the prefix plus the new tokens.
        LLAMA_LOG_WARN("%s: llama.cpp continues at position %d (VART held %lld tokens). "
                "Replaying the kept tokens with the new ones.\n",
                __func__, pos0, (long long) n_past);

        std::vector<int32_t> replay(s.tokens.begin(), s.tokens.begin() + pos0);
        replay.insert(replay.end(), ids, ids + n_tok);

        if ((int64_t) replay.size() > s.max_seq_len || (int64_t) replay.size() > s.prefill.n_ids) {
            aie_stop_window(s, dst, (int64_t) replay.size());
            aie_keep(s, pos0, ids, n_tok);
            return;
        }

        s.runner->clear_llm_kvcache();
        s.warned_full = false;
        if (!aie_forward(s, replay.data(), (int64_t) replay.size(), replay.size() > 1, dst, pos0)) {
            s.tokens = std::move(replay);
            aie_stop_window(s, dst, (int64_t) s.tokens.size());
            return;
        }
        s.tokens = std::move(replay);
        return;
    }

    if ((int64_t) pos0 + n_tok > s.max_seq_len) {
        aie_stop_window(s, dst, (int64_t) pos0);
        aie_keep(s, pos0, ids, n_tok);
        return;
    }

    // a single token after the start of the conversation is a decode step
    const bool prefill = n_tok > 1;
    if (!aie_forward(s, ids, n_tok, prefill, dst, 0)) {
        aie_stop_window(s, dst, (int64_t) pos0);
        aie_keep(s, pos0, ids, n_tok);
        return;
    }
    aie_keep(s, pos0, ids, n_tok);
}

// runs on the ggml CPU backend once per ubatch, on one thread (n_tasks = 1)
// a full context window stops the reply. Any other exception must not cross the C frames of ggml.
static void aie_node_fn(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);

    if (ith != 0) {
        return;
    }

    auto * s = static_cast<aie_session *>(userdata);
    if (s == nullptr) {
        GGML_ABORT("llama-aie: the VART runner is not loaded");
    }

    try {
        aie_run(*s, dst);
    } catch (const std::exception & e) {
        GGML_ABORT("llama-aie: %s", e.what());
    }
}

// VART runner log level: WARNING by default. Set LLAMA_AIE_VART_LOG=INFO or DEBUG to see more from VART.
static std::string aie_vart_log_level() {
    const char * v = std::getenv("LLAMA_AIE_VART_LOG");
    return (v && *v) ? std::string(v) : std::string("WARNING");
}

void llama_model_llama_aie::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_RAI_PATH, rai_path);

    switch (hparams.n_layer()) {
        case 16: type = LLM_TYPE_1B; break; // Llama 3.2 1B
        case 28: type = LLM_TYPE_3B; break; // Llama 3.2 3B
        default: type = LLM_TYPE_UNKNOWN;
    }

    // the memory-fit pass loads the model without allocating: keep the NPU out of it
    if (no_alloc()) {
        return;
    }

    auto s = std::make_unique<aie_session>();

    uint32_t eos_id = 0;
    ml.get_key(LLM_KV_TOKENIZER_EOS_ID, eos_id);
    s->eos_id = (int32_t) eos_id;

    std::unordered_map<std::string, std::any> opts {
        { "log_level",              aie_vart_log_level()   },
        { "input_tensor_type",      std::string("CPU")     },
        { "output_tensor_type",     std::string("HW")      },
        // VE2 decode hangs with a shared ELF context
        { "use_shared_elf_context", false                  },
        { "llm_multi_turn",         true                   },
        // llama.cpp owns the positions, VART must not shift the cache on its own
        { "llm_kvcache_shift",      false                  },
    };

    LLAMA_LOG_INFO("%s: creating the VART runner for %s\n", __func__, rai_path.c_str());

    s->runner = vart::LlmRunnerFactory::create_runner(vart::RunnerType::VAIML, rai_path, opts);
    if (!s->runner) {
        throw std::runtime_error("llama-aie: create_runner returned null for " + rai_path);
    }

    const vart::LLMConfigInfo cfg = s->runner->get_llm_config();

    s->n_vocab     = (int64_t) cfg.vocab_size;
    s->max_seq_len = (int64_t) cfg.max_sequence_length;
    s->pad_id      = (int64_t) cfg.pad_token_id;

    if (s->max_seq_len <= 0) {
        throw std::runtime_error("llama-aie: get_llm_config() returned no max_sequence_length");
    }

    const auto infos_in  = s->runner->get_tensors_info(vart::TensorDirection::INPUT,  vart::TensorType::CPU);
    const auto infos_out = s->runner->get_tensors_info(vart::TensorDirection::OUTPUT, vart::TensorType::HW);

    const size_t n_batch_in  = std::max<size_t>(1, s->runner->get_batch_size(vart::TensorDirection::INPUT));
    const size_t n_batch_out = std::max<size_t>(1, s->runner->get_batch_size(vart::TensorDirection::OUTPUT));

    aie_load_phase(*s->runner, s->prefill, aie_prefill_prefix, infos_in, infos_out, n_batch_in, n_batch_out);
    aie_load_phase(*s->runner, s->decode,  aie_decode_prefix,  infos_in, infos_out, n_batch_in, n_batch_out);

    if (s->n_vocab <= 0) {
        s->n_vocab = (int64_t) s->decode.logits_cpu.shape.back();
    }

    s->prefill_len = s->prefill.n_ids;

    LLAMA_LOG_INFO("%s: n_vocab = %lld, max_seq_len = %lld, prefill_len = %lld, decode_len = %lld, pad_id = %lld, batch = %zu/%zu\n",
            __func__, (long long) s->n_vocab, (long long) s->max_seq_len, (long long) s->prefill_len,
            (long long) s->decode.n_ids, (long long) s->pad_id, n_batch_in, n_batch_out);
    LLAMA_LOG_INFO("%s: logits rows: prefill = %zu, decode = %zu\n", __func__, s->prefill.logits_rows, s->decode.logits_rows);

    // the compiled window replaces context_length from the GGUF
    hparams.n_ctx_train = (uint32_t) s->max_seq_len;

    aie = std::move(s);
}

#else

struct aie_session {
    int64_t n_vocab     = 0;
    int64_t max_seq_len = 0;
    int64_t prefill_len = 0;
};

static void aie_node_fn(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(dst);
    GGML_UNUSED(nth);
    GGML_UNUSED(userdata);

    if (ith != 0) {
        return;
    }

    GGML_ABORT("llama-aie: built without LLAMA_VART");
}

void llama_model_llama_aie::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_RAI_PATH, rai_path);

    if (no_alloc()) {
        return;
    }

    throw std::runtime_error("llama-aie: this build has no VART support, rebuild with -DLLAMA_VART=ON to run " + rai_path);
}

#endif // LLAMA_VART

llama_model_llama_aie::llama_model_llama_aie(const llama_model_params & params) : llama_model_base(params) {}

llama_model_llama_aie::~llama_model_llama_aie() = default;

void llama_model_llama_aie::load_arch_tensors(llama_model_loader &) {
    // the weights are inside model.rai
}

std::unique_ptr<llm_graph_context> llama_model_llama_aie::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// the token ids of the ubatch, without an embedding lookup (the thin GGUF has no tok_embd)
class llm_graph_input_aie_tokens : public llm_graph_input_i {
public:
    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch->token && "llama-aie: model.rai takes token ids, not embeddings");

        ggml_backend_tensor_set(tokens, ubatch->token, 0, ubatch->n_tokens*ggml_element_size(tokens));
    }

    ggml_tensor * tokens = nullptr; // I32 [n_tokens]
};

// one custom node runs the whole model: token ids and positions in, logits of the output tokens out
llama_model_llama_aie::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & m = static_cast<const llama_model_llama_aie &>(model);

    if (cparams.n_seq_max != 1) {
        throw std::runtime_error("llama-aie: model.rai holds a single KV cache, use one sequence (-np 1)");
    }
    if (cparams.embeddings) {
        throw std::runtime_error("llama-aie: model.rai returns logits only, embeddings are not supported");
    }

    // the session is null in the memory-fit pass
    if (m.aie) {
        if (n_tokens > m.aie->prefill_len) {
            throw std::runtime_error(format("llama-aie: a ubatch of %lld tokens is larger than the compiled prefill length %lld, "
                    "pass -ub %lld -b %lld or less", (long long) n_tokens, (long long) m.aie->prefill_len,
                    (long long) m.aie->prefill_len, (long long) m.aie->prefill_len));
        }
        if ((int64_t) m.vocab.n_tokens() != m.aie->n_vocab) {
            throw std::runtime_error(format("llama-aie: the GGUF vocabulary has %u tokens but model.rai has %lld",
                    m.vocab.n_tokens(), (long long) m.aie->n_vocab));
        }
        // llama_context pads n_ctx to 256, larger contexts would run past the VART window
        // (the memory-fit pass sizes n_ctx from the GGUF context_length, before the runner exists)
        const int64_t n_ctx_max = (m.aie->max_seq_len + 255)/256*256;
        if ((int64_t) cparams.n_ctx_seq > n_ctx_max) {
            throw std::runtime_error(format("llama-aie: n_ctx = %u is larger than the model.rai window of %lld tokens, pass -c %lld or less",
                    cparams.n_ctx_seq, (long long) m.aie->max_seq_len, (long long) m.aie->max_seq_len));
        }
    }

    auto inp = std::make_unique<llm_graph_input_aie_tokens>();

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);
    ggml_set_name(inp->tokens, "inp_tokens");

    ggml_tensor * tokens = inp->tokens;
    res->add_input(std::move(inp));

    ggml_tensor * inp_pos = build_inp_pos();

    // the ubatch may request no logits, the node still has to feed its tokens to VART
    ggml_tensor * out_ids = n_outputs > 0 ? build_inp_out_ids() : nullptr;

    ggml_tensor * args[3] = { tokens, inp_pos, out_ids };

    // the CPU backend skips empty nodes, so the node keeps at least one row
    ggml_tensor * cur = ggml_custom_4d(ctx0, GGML_TYPE_F32,
            m.vocab.n_tokens(), std::max<int64_t>(n_outputs, 1), 1, 1,
            args, out_ids ? 3 : 2, aie_node_fn, 1, m.aie.get());

    cb(cur, "result_output", -1);

    ggml_build_forward_expand(gf, cur);

    res->t_logits = n_outputs > 0 ? cur : nullptr;
}
