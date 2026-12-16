"""Extract small raw fixtures from the first Qwen4 UD-Q4_K_S shard, outside git."""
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
        ("output.weight", 14, 4096 * 8 * 210, "plane"),
    ]:
        t = next(t for t in header["tensors"] if t["name"] == name)
        if t["type"] != ty or t["bytes"] < size or (ty == 14 and t["ne"][0] != 2048):
            raise ValueError(name)
        f.seek(header["data_start"] + t["offset"])
        raw = f.read(size)
        if len(raw) != size:
            raise EOFError(name)
        (target / filename).write_bytes(raw)
