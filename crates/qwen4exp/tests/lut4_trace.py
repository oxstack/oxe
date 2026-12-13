"""Join single-instruction QEMU traces to GNU objdump output from lut4_ab.sh."""
import re
import subprocess
import sys
from pathlib import Path

exe = Path(sys.argv[1])
ops = {}
kernel = False
for line in exe.with_suffix(".s").read_text().splitlines():
    if symbol := re.match(r"^\w+ <(.*)>:", line):
        kernel = symbol[1].startswith(("lut4_", "pf_lut4_", "pf_expert_lut4_"))
    if kernel and (ins := re.match(r"\s*([a-f0-9]+):\s+\w+\s+(.+)", line)):
        ops[int(ins[1], 16)] = ins[2]

log = exe.with_suffix(".log")
print("lanes instructions SP-stores SP-loads SMMLA SDOT TBL")
for lanes in range(1, 17):
    subprocess.run(
        ["qemu-aarch64-static", "-cpu", "max", "-one-insn-per-tb", "-d", "exec,nochain",
         "-dfilter", f"{min(ops):#x}..{max(ops):#x}", "-D", log, exe, str(lanes)],
        check=True,
    )
    executed = [ops[int(line.split("/")[1], 16)] for line in log.read_text().splitlines()
                if line.startswith("Trace")]
    stores = sum("[sp" in op and op.startswith("st") for op in executed)
    loads = sum("[sp" in op and op.startswith("ld") for op in executed)
    smmla, sdot, tbl = (sum(op.startswith(m) for op in executed) for m in ("smmla", "sdot", "tbl"))
    # Two groups x eight blocks x eight sub-blocks x eight lookups.
    if tbl != 1024 or smmla + sdot < 1024 * ((lanes + 1) // 2):
        raise RuntimeError(f"incomplete trace for {lanes} lanes")
    print(lanes, len(executed), stores, loads, smmla, sdot, tbl)
