#!/usr/bin/env python3
"""Prepare the fixed 28-layer Q6_K projection benchmark input with local ggml."""

import argparse
import ctypes as c
from pathlib import Path
import runpy


def prepare(model, library, output):
    header = runpy.run_path(str(Path(__file__).resolve().parents[2] / "gguf_header.py"))["parse"](model)
    tensors = {t["name"]: t for t in header["tensors"]}
    # Use the caller's local ggml reference functions. The largest matrix
    # has 16,777,216 values. Only fixed dimensions reach native code.
    ggml = c.CDLL(str(library.resolve()))
    decode = ggml.dequantize_row_q4_K
    encode = ggml.quantize_row_q6_K_ref
    decode.argtypes = (c.c_void_p, c.POINTER(c.c_float), c.c_int64)
    encode.argtypes = (c.POINTER(c.c_float), c.c_void_p, c.c_int64)
    decode.restype = encode.restype = None
    with model.open("rb") as stream, output.open("xb") as out:
        def write(name, shape):
            t = tensors[f"blk.{layer}.{name}.weight"]
            if t["ne"] != shape or t["type"] not in (12, 14):
                raise ValueError(t["name"])
            count = shape[0] * shape[1] * (16 if len(shape) == 3 else 1)
            size = count // 256 * (144 if t["type"] == 12 else 210)
            stream.seek(header["data_start"] + t["offset"])
            data = stream.read(size)
            if len(data) != size:
                raise EOFError(t["name"])
            if t["type"] == 12:
                floats = (c.c_float * count)()
                decode(data, floats, count)
                data = c.create_string_buffer(count // 256 * 210)
                encode(floats, data, count)
            out.write(data)

        for layer in range(28):
            for name, width in [("q", 4096), ("k", 256), ("v", 256), ("gate", 4096)]:
                write("attn_" + name, [2048, width])
            write("attn_output", [4096, 2048])
            for name in ("gate", "up", "down"):
                dims = [2048, 512 if layer else 8192]
                if name == "down":
                    dims.reverse()
                if layer:
                    write(f"ffn_{name}_exps", dims + [160])
                    write(f"ffn_{name}_shexp", dims)
                else:
                    write("ffn_" + name, dims)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("ggml_base", type=Path)
    parser.add_argument("--output", type=Path, default=Path("target/mini-down.q6"))
    args = parser.parse_args()
    prepare(args.model, args.ggml_base, args.output)
