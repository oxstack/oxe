"""Count single-instruction QEMU TBs in the three kernels built by asm_tsunami_b.sh."""

import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


def trace(exe):
    objdump = os.getenv("OBJDUMP", "objdump")
    symbols = subprocess.check_output([objdump, "-tC", exe], text=True)
    runner = shlex.split(os.getenv("RUNNER", "qemu-aarch64 -cpu max"))
    for name, pattern in [
        ("Q8", r"oxe_pf_q80_dense_run|oxe_pf_gemm_q8_0$"),
        ("PFG", r"pg_mk_f32_elem"),
        ("GDN", r"oxe_gated_delta_net_step_f32_x4_from$"),
    ]:
        ranges = []
        for line in symbols.splitlines():
            if re.search(pattern, line):
                address, _, _, _, size, _ = line.split(maxsplit=5)
                ranges.append(f"0x{address}+0x{size}")
        if not ranges:
            raise RuntimeError(f"missing {name} symbol in {exe}")
        log = f"{exe}.{name}.trace"
        subprocess.run(
            [*runner, "-one-insn-per-tb", "-d", "exec,nochain", "-dfilter", ",".join(ranges),
             "-D", log, exe, "trace"],
            stdout=subprocess.DEVNULL, check=True,
        )
        with open(log) as f:
            count = sum(line.startswith("Trace ") for line in f)
        if not count:
            raise RuntimeError(f"empty trace for {name}")
        print(exe, name, count)


for variant in ("ref", "asm"):
    trace(Path(sys.argv[1]) / variant)
