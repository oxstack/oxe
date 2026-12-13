"""Count executed instructions and direct stack accesses in standalone loops."""
from collections import Counter, defaultdict
import re
import subprocess
import sys

exe, objdump, qemu = sys.argv[1:]
disasm = subprocess.check_output([objdump, "-dC", exe], text=True)
ops, names = {}, {}
name = None
for line in disasm.splitlines():
    if sym := re.match(r"^[0-9a-f]+ <(.*)>:", line):
        name = re.match(r"void (head|panel|qsa_k[18]_dup)<(true|false)>", sym[1])
    if name and (ins := re.match(r"\s*([0-9a-f]+):\s+\w+\s+(.+)", line)):
        pc = int(ins[1], 16)
        names[pc] = name.groups()
        ops[pc] = ins[2]

help_text = subprocess.check_output([qemu, "-help"], text=True)
step = "-one-insn-per-tb" if "-one-insn-per-tb" in help_text else "-singlestep"
log = exe + ".trace"
subprocess.run([qemu, "-cpu", "max", step, "-d", "exec,nochain", "-dfilter",
                f"{min(ops):#x}..{max(ops):#x}", "-D", log, exe, "trace"], check=True)
traces = defaultdict(list)
with open(log) as stream:
    for line in stream:
        if line.startswith("Trace"):
            pc = int(line.split("/")[1], 16)
            if pc in ops:
                label = names[pc]
                if label[0].startswith("qsa_"):
                    label = ("panel", "false")
                traces[label].append(pc)

print("kernel asm | wrapper instructions | inner instructions / distinct PCs / SP stores / SP loads")
for kernel in ("head", "panel"):
    for mode in ("false", "true"):
        pcs = traces[kernel, mode]
        counts = Counter(pcs)
        repeats = 16 if kernel == "head" and mode == "true" else 32
        start = next(pc for pc in pcs if counts[pc] == repeats)
        offsets = [i for i, pc in enumerate(pcs) if pc == start]
        addresses = pcs[offsets[1]:offsets[2]]
        inner = [ops[pc] for pc in addresses]
        # One loop trip consumes 4 (intrinsics) or 8 (asm) decode channels,
        # or one 8x16 output tile with two 32-key folds.
        if kernel == "panel":
            products = [i for i, op in enumerate(inner)
                        if op.startswith(("fmul", "fmla")) and ".8h" in op]
            assert len(products) == 1024
            # Exclude the completed halves being handed to the FP32 fold.
            live = inner[products[0]:products[511]+1] + inner[products[512]:products[-1]+1]
            print("  FP16 live SP stores / loads",
                  sum("[sp" in op and op.startswith("st") for op in live),
                  sum("[sp" in op and op.startswith("ld") for op in live))
        else:
            assert sum(op.startswith("frecpe") for op in inner) == 32 // repeats
        stores = sum("[sp" in op and op.startswith("st") for op in inner)
        loads = sum("[sp" in op and op.startswith("ld") for op in inner)
        if any(op.startswith("bl\t") and "qsa_k" not in op for op in inner):
            raise RuntimeError("out-of-line kernel in trace")
        print(kernel, mode, len(pcs), len(inner), len(set(addresses)), stores, loads)
