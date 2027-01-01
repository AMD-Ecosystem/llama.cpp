#!/usr/bin/env python3
"""List the header, key/value metadata, and tensor info of a GGUF file.

Standard library only (Python 3.6 or newer).

    python3 list_gguf.py <file.gguf> [max-array-items]

Long arrays (tokens, merges) print the first few items and the count.
"""

import logging
import os
import struct
import sys

GGUF_MAGIC = 0x46554747

TYPE_NAMES = ["UINT8", "INT8", "UINT16", "INT16", "UINT32", "INT32", "FLOAT32",
              "BOOL", "STRING", "ARRAY", "UINT64", "INT64", "FLOAT64"]

SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    10: "<Q", 11: "<q",
}


def type_name(t):
    return TYPE_NAMES[t] if t < len(TYPE_NAMES) else "UNKNOWN(%d)" % t


def read_exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise EOFError("unexpected end of file")
    return data


def read_u32(f):
    return struct.unpack("<I", read_exact(f, 4))[0]


def read_u64(f):
    return struct.unpack("<Q", read_exact(f, 8))[0]


def read_string(f):
    n = read_u64(f)
    return read_exact(f, n).decode("utf-8", errors="replace")


def read_value(f, t, max_items):
    if t in SCALARS:
        fmt = SCALARS[t]
        return str(struct.unpack(fmt, read_exact(f, struct.calcsize(fmt)))[0])
    if t == 6:
        return "%.9g" % struct.unpack("<f", read_exact(f, 4))[0]
    if t == 12:
        return repr(struct.unpack("<d", read_exact(f, 8))[0])
    if t == 7:
        return "true" if read_exact(f, 1) != b"\x00" else "false"
    if t == 8:
        return quote(read_string(f))
    if t == 9:
        return read_array(f, max_items)
    raise ValueError("unknown gguf type %d" % t)


def read_array(f, max_items):
    elem_type = read_u32(f)
    n = read_u64(f)
    shown = []
    for i in range(n):
        item = read_value(f, elem_type, max_items)
        if i < max_items:
            shown.append(item)
    text = ", ".join(shown)
    if n > max_items:
        text += ", ..."
    return "array<%s>(%d) [%s]" % (type_name(elem_type), n, text)


def quote(s):
    if len(s) > 200:
        s = s[:200] + "...(%d chars)" % len(s)
    return '"' + s.replace("\n", "\\n") + '"'


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) < 2:
        sys.exit("usage: list_gguf.py <file.gguf> [max-array-items]")
    path = sys.argv[1]
    max_items = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    with open(path, "rb") as f:
        if read_u32(f) != GGUF_MAGIC:
            sys.exit("not a GGUF file (bad magic)")
        version = read_u32(f)
        n_tensors = read_u64(f)
        n_kv = read_u64(f)

        logging.info("file     %s", path)
        logging.info("bytes    %d", os.path.getsize(path))
        logging.info("version  %d", version)
        logging.info("tensors  %d", n_tensors)
        logging.info("kv pairs %d", n_kv)
        logging.info("")
        logging.info("== metadata ==")
        for _ in range(n_kv):
            key = read_string(f)
            t = read_u32(f)
            value = read_value(f, t, max_items)
            logging.info("%s [%s] = %s", key, type_name(t), value)

        logging.info("")
        logging.info("== tensors ==")
        if n_tensors == 0:
            logging.info("(none)")
        for _ in range(n_tensors):
            name = read_string(f)
            n_dims = read_u32(f)
            dims = [read_u64(f) for _ in range(n_dims)]
            ggml_type = read_u32(f)
            offset = read_u64(f)
            logging.info("%s  dims=[%s]  ggml_type=%d  offset=%d",
                         name, ", ".join(str(d) for d in dims), ggml_type, offset)


if __name__ == "__main__":
    main()
