"""Extract small raw fixtures from the first Qwen4 UD-Q4_K_S shard, outside git."""
import math
import os
from pathlib import Path
import runpy
import sys

source = sys.argv[1]
header = runpy.run_path("tools/gguf_header.py")["parse"](source)
target = Path(os.environ["CARGO_TARGET_DIR"])
with open(source, "rb") as f:
    for name, ty, size, filename in [
        ("blk.0.hc_attn_down_inject.weight", 8, 1024 * 2176, "rows"),
        ("blk.10.ffn_gate_exps.weight", 12, 8 * 4096 * 144, "gate"),
        ("blk.10.ffn_up_exps.weight", 12, 8 * 4096 * 144, "up"),
        ("blk.0.ffn_down_exps.weight", 13, 8192 * 176, "q5"),
        ("blk.0.attn_qkv_gate.weight", 8, 16384 * 34, "qkv"),
        ("blk.3.attn_output.weight", 8, 16384 * 34, "out"),
        ("blk.0.ffn_down_shexp.weight", 8, 16384 * 34, "shared"),
        ("blk.0.ssm_out.weight", 8, 16384 * 34, "gdn"),
        ("output.weight", 14, 4096 * 8 * 210, "plane"),
    ]:
        t = next(t for t in header["tensors"] if t["name"] == name)
        # gguf_header does not size Q5_K. Each complete block holds 256 weights.
        available = t["bytes"]
        if ty == 13 and t["ne"][0] == 512:
            available = math.prod(t["ne"]) // 256 * 176
        if t["type"] != ty or not available or available < size or (ty == 14 and t["ne"][0] != 2048):
            raise ValueError(name)
        f.seek(header["data_start"] + t["offset"])
        raw = f.read(size)
        if len(raw) != size:
            raise EOFError(name)
        (target / filename).write_bytes(raw)
