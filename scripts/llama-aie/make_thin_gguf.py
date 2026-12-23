#!/usr/bin/env python3
"""Build a thin GGUF for architecture "llama-aie" from a VAIML model package.

The GGUF holds metadata and the tokenizer only. The compiled model is
referenced by llama-aie.rai_path and runs through VART-ML.
Standard library only (Python 3.6 or newer).

Examples:
    python3 make_thin_gguf.py --rai-path /path/to/model/model.rai
    python3 make_thin_gguf.py --pkg /path/to/AMD-OLMo-1B-SFT-DPO_E2E-hw-vek385_vaiml

The package folder must contain:
    model/model.rai                              unless --rai-path is given
    model/**/flexmlrt-hsi.json                   compiled window (optional, see --context-length)
    onnx_models/<name>/genai_config.json         shape, vocab, special-token ids
    onnx_models/<name>/tokenizer.json            BPE vocab and merges
    onnx_models/<name>/tokenizer_config.json     add_bos_token (optional)
    onnx_models/<name>/chat_template.jinja       chat template (optional)
"""

import argparse
import glob
import json
import logging
import os
import struct
import sys

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3

T_UINT32 = 4
T_INT32 = 5
T_FLOAT32 = 6
T_BOOL = 7
T_STRING = 8
T_ARRAY = 9

TOK_NORMAL = 1
TOK_CONTROL = 3
TOK_USER = 4
TOK_UNUSED = 5

ARCH = "llama-aie"

# tokenizer.ggml.pre for the "type" field of genai_config.json
PRE_BY_MODEL_TYPE = {
    "llama": "llama-bpe",
    "olmo": "olmo",
}


def pack_str(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


class KvWriter(object):
    def __init__(self):
        self.buf = bytearray()
        self.count = 0

    def _key(self, key):
        self.buf += pack_str(key)
        self.count += 1

    def string(self, key, value):
        self._key(key)
        self.buf += struct.pack("<I", T_STRING) + pack_str(value)

    def u32(self, key, value):
        self._key(key)
        self.buf += struct.pack("<II", T_UINT32, value)

    def f32(self, key, value):
        self._key(key)
        self.buf += struct.pack("<If", T_FLOAT32, value)

    def boolean(self, key, value):
        self._key(key)
        self.buf += struct.pack("<I", T_BOOL) + (b"\x01" if value else b"\x00")

    def string_array(self, key, values):
        self._key(key)
        self.buf += struct.pack("<IIQ", T_ARRAY, T_STRING, len(values))
        for v in values:
            self.buf += pack_str(v)

    def i32_array(self, key, values):
        self._key(key)
        self.buf += struct.pack("<IIQ", T_ARRAY, T_INT32, len(values))
        self.buf += struct.pack("<%di" % len(values), *values)

    def u32_array(self, key, values):
        self._key(key)
        self.buf += struct.pack("<IIQ", T_ARRAY, T_UINT32, len(values))
        self.buf += struct.pack("<%dI" % len(values), *values)


def as_list(value):
    return list(value) if isinstance(value, (list, tuple)) else [value]


def find_tok_dir(pkg):
    """The one folder under onnx_models that has genai_config.json and tokenizer.json."""
    hits = []
    for cfg in sorted(glob.glob(os.path.join(pkg, "onnx_models", "*", "genai_config.json"))):
        d = os.path.dirname(cfg)
        if os.path.isfile(os.path.join(d, "tokenizer.json")):
            hits.append(d)
    if not hits:
        sys.exit("no onnx_models/<name>/ with genai_config.json and tokenizer.json under " + pkg)
    if len(hits) > 1:
        sys.exit("more than one tokenizer folder under " + pkg + ", pick one with --tok-dir:\n  " + "\n  ".join(hits))
    return hits[0]


def load_tokenizer(tok_dir, vocab_size):
    with open(os.path.join(tok_dir, "tokenizer.json"), "r", encoding="utf-8") as f:
        doc = json.load(f)

    model = doc["model"]
    if model.get("type", "BPE") != "BPE":
        sys.exit("tokenizer model type %s is not supported, only BPE" % model.get("type"))

    by_id = {}
    type_by_id = {}
    for text, tid in model["vocab"].items():
        by_id[tid] = text
        type_by_id[tid] = TOK_NORMAL
    for item in doc.get("added_tokens", []):
        tid = item["id"]
        by_id[tid] = item["content"]
        type_by_id[tid] = TOK_CONTROL if item.get("special") else TOK_USER

    if max(by_id) + 1 > vocab_size:
        sys.exit("tokenizer has %d ids but genai_config vocab_size is %d" % (max(by_id) + 1, vocab_size))

    # the model vocab is padded to vocab_size; ids the tokenizer does not define are unused tokens
    tokens = []
    types = []
    n_unused = 0
    for i in range(vocab_size):
        if i in by_id:
            tokens.append(by_id[i])
            types.append(type_by_id[i])
        else:
            tokens.append("[UNUSED_%d]" % i)
            types.append(TOK_UNUSED)
            n_unused += 1

    merges = []
    for m in model["merges"]:
        if isinstance(m, list):
            if len(m) != 2:
                sys.exit("merge entry with %d parts" % len(m))
            merges.append(m[0] + " " + m[1])
        else:
            merges.append(m)
    if not merges:
        sys.exit("tokenizer has no merges")
    return tokens, types, merges, n_unused


def compiled_window(pkg):
    """max_sequence_length from the llm_config of the compiled model, or None."""
    model_dir = os.path.join(pkg, "model")
    base_depth = model_dir.rstrip(os.sep).count(os.sep)
    for root, dirs, files in os.walk(model_dir):
        if root.count(os.sep) - base_depth >= 6:
            dirs[:] = []
        if "flexmlrt-hsi.json" not in files:
            continue
        with open(os.path.join(root, "flexmlrt-hsi.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f).get("llm_config", {})
        if cfg.get("max_sequence_length"):
            return int(cfg["max_sequence_length"])
    return None


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    here = os.path.dirname(os.path.abspath(__file__))

    ap = argparse.ArgumentParser(description="Write a thin GGUF for architecture llama-aie")
    ap.add_argument("--pkg", help="VAIML model package folder (the one with model/ and onnx_models/)")
    ap.add_argument("--rai-path", help="model.rai file on this machine, checked for existence (default: <pkg>/model/model.rai)")
    ap.add_argument("--target-rai-path", help="model.rai path to store in the GGUF, as seen where llama.cpp runs "
                                              "(default: the --rai-path value). Use it when the GGUF is made on one "
                                              "machine and run on another, e.g. host -> board.")
    ap.add_argument("--tok-dir", help="folder with genai_config.json and tokenizer.json "
                                      "(default: the only one under <pkg>/onnx_models)")
    ap.add_argument("--pre", help="tokenizer.ggml.pre (default: from the genai model type: "
                                  + ", ".join("%s -> %s" % kv for kv in sorted(PRE_BY_MODEL_TYPE.items())) + ")")
    ap.add_argument("--out", help="output file (default: thin-<package name>.gguf in the current folder)")
    ap.add_argument("--chat-template-file",
                    help="Jinja chat template to store in the GGUF. Default for --pre olmo: olmo_chat_template.jinja "
                         "next to this script, which renders what AMD's vart_llm sends "
                         "(<|user|>\\n{prompt}\\n<|assistant|>\\n). For other models: the chat_template.jinja of the package.")
    ap.add_argument("--package-chat-template", action="store_true",
                    help="store the chat_template.jinja of the package even for --pre olmo")
    ap.add_argument("--context-length", type=int,
                    help="llama-aie.context_length (default: max_sequence_length of the compiled model)")
    args = ap.parse_args()

    if args.pkg is None and args.rai_path is None:
        ap.error("give --rai-path (the model.rai file) or --pkg (the model package folder)")

    rai_path = os.path.abspath(args.rai_path) if args.rai_path else None
    if args.pkg:
        pkg = os.path.abspath(args.pkg)
    else:
        # <pkg>/model/model.rai
        pkg = os.path.dirname(os.path.dirname(rai_path))
    if rai_path is None:
        rai_path = os.path.join(pkg, "model", "model.rai")
    if not os.path.isfile(rai_path):
        sys.exit("model.rai not found: " + rai_path)

    tok_dir = os.path.abspath(args.tok_dir) if args.tok_dir else find_tok_dir(pkg)
    logging.info("tokenizer folder %s", tok_dir)

    with open(os.path.join(tok_dir, "genai_config.json"), "r", encoding="utf-8") as f:
        gm = json.load(f)["model"]
    dec = gm["decoder"]
    if "head_size" not in dec:
        dec["head_size"] = dec["hidden_size"] // dec["num_attention_heads"]
    vocab_size = int(gm["vocab_size"])

    pre = args.pre or PRE_BY_MODEL_TYPE.get(gm.get("type", ""))
    if pre is None:
        sys.exit("no tokenizer pre-type for model type '%s', pass --pre" % gm.get("type"))

    tokens, types, merges, n_unused = load_tokenizer(tok_dir, vocab_size)
    logging.info("tokenizer: %d tokens (%d unused padding ids), %d merges", len(tokens), n_unused, len(merges))

    eos_ids = [int(x) for x in as_list(gm["eos_token_id"])]
    bos_id = gm.get("bos_token_id")
    pad_id = gm.get("pad_token_id")

    add_bos = False
    cfg_path = os.path.join(tok_dir, "tokenizer_config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            add_bos = bool(json.load(f).get("add_bos_token", False))

    chat = None
    chat_path = os.path.join(tok_dir, "chat_template.jinja")
    if args.chat_template_file:
        chat_path = os.path.abspath(args.chat_template_file)
        if not os.path.isfile(chat_path):
            sys.exit("chat template not found: " + chat_path)
    elif pre == "olmo" and not args.package_chat_template:
        # The package template relies on the newline after each '}}' in the Jinja source, which llama.cpp's
        # Jinja engine drops. Without those newlines the model sees <|user|>\n{p}<|assistant|> instead of
        # <|user|>\n{p}\n<|assistant|>\n, and answers worse than vart_llm.
        chat_path = os.path.join(here, "olmo_chat_template.jinja")
    if os.path.isfile(chat_path):
        logging.info("chat template %s", chat_path)
        with open(chat_path, "r", encoding="utf-8-sig", newline="") as f:
            chat = f.read()

    n_ctx = args.context_length or compiled_window(pkg)
    if not n_ctx:
        n_ctx = gm["context_length"]
        logging.warning("warning: no compiled max_sequence_length under model/, using genai context_length %d; "
                        "pass -c with the compiled window to llama.cpp", n_ctx)

    stored_rai = args.target_rai_path or rai_path

    kv = KvWriter()
    kv.string("general.architecture", ARCH)
    kv.string("general.name", os.path.basename(pkg))
    kv.u32("general.file_type", 0)

    kv.u32(ARCH + ".context_length", n_ctx)
    kv.u32(ARCH + ".embedding_length", dec["hidden_size"])
    kv.u32(ARCH + ".block_count", dec["num_hidden_layers"])
    kv.u32(ARCH + ".attention.head_count", dec["num_attention_heads"])
    kv.u32(ARCH + ".attention.head_count_kv", dec.get("num_key_value_heads", dec["num_attention_heads"]))
    kv.u32(ARCH + ".attention.key_length", dec["head_size"])
    kv.u32(ARCH + ".attention.value_length", dec["head_size"])
    kv.u32(ARCH + ".rope.dimension_count", dec["head_size"])
    kv.string(ARCH + ".rai_path", stored_rai)

    kv.string("tokenizer.ggml.model", "gpt2")
    kv.string("tokenizer.ggml.pre", pre)
    kv.string_array("tokenizer.ggml.tokens", tokens)
    kv.i32_array("tokenizer.ggml.token_type", types)
    kv.string_array("tokenizer.ggml.merges", merges)
    kv.u32("tokenizer.ggml.eos_token_id", eos_ids[0])
    if bos_id is not None:
        kv.u32("tokenizer.ggml.bos_token_id", bos_id)
    if pad_id is not None:
        kv.u32("tokenizer.ggml.padding_token_id", pad_id)
    kv.boolean("tokenizer.ggml.add_bos_token", add_bos)
    kv.boolean("tokenizer.ggml.add_eos_token", False)
    if chat:
        kv.string("tokenizer.chat_template", chat)

    out = os.path.abspath(args.out) if args.out else os.path.abspath("thin-%s.gguf" % os.path.basename(pkg))
    out_dir = os.path.dirname(out)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    logging.info("writing %s", out)
    with open(out, "wb") as f:
        f.write(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 0, kv.count))
        f.write(bytes(kv.buf))

    logging.info("ok: %d bytes, %d kv pairs, 0 tensors, %d tokens, %d merges",
                 os.path.getsize(out), kv.count, len(tokens), len(merges))
    logging.info("rai_path stored in GGUF: %s", stored_rai)
    logging.info("context_length %d, eos %s, pad %s, pre %s", n_ctx, eos_ids, pad_id, pre)
    logging.info("check with: python3 %s %s", os.path.join(here, "list_gguf.py"), out)


if __name__ == "__main__":
    main()
