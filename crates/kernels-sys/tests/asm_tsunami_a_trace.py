"""Join QEMU guest PCs to GNU objdump, counting executed VL dot loops."""
import collections
import os
import re
import subprocess
import sys
import tempfile


def inspect(binary):
    ranges = []
    for line in subprocess.check_output(["aarch64-linux-gnu-objdump", "-tC", binary], text=True).splitlines():
        if "oxe_vl_" in line and " F .text" in line:
            fields = line.split()
            ranges.append("0x" + fields[0] + "+0x" + fields[4])
    code = {}
    edges = []
    for line in subprocess.check_output(["aarch64-linux-gnu-objdump", "-d", binary], text=True).splitlines():
        m = re.match(r"\s*([0-9a-f]+):\s+\w+\s+(\S+)\s*(.*)", line)
        if not m:
            continue
        pc, op, args = int(m[1], 16), m[2], m[3]
        code[pc] = (op, "[sp" in args)
        if op.startswith(("b.", "cb", "tb")) or op == "b":
            target = re.search(r"([0-9a-f]+) <", args)
            if target and int(target[1], 16) < pc:
                edges.append((int(target[1], 16), pc))
    return ",".join(ranges), code, sorted(edges, key=lambda edge: edge[1]-edge[0])


def measure(binary):
    ranges, code, edges = inspect(binary)
    qemu = os.environ.get("QEMU", "qemu-aarch64")
    step = "-singlestep" if "-singlestep" in subprocess.check_output([qemu, "-help"], text=True) else "-one-insn-per-tb"
    with tempfile.TemporaryDirectory() as tmp:
        for t in (3, 5, 80):
            for nl in range(1, 17):
                trace = tmp + "/exec"
                subprocess.run([qemu, "-cpu", "max", step, "-d", "exec,nochain", "-dfilter", ranges,
                                "-D", trace, binary, str(t), str(nl)], stdout=subprocess.DEVNULL, check=True)
                with open(trace) as f:
                    pcs = collections.Counter(int(line.split("/")[1], 16) for line in f if line.startswith("Trace "))
                dots = {pc for pc in pcs if code[pc][0] in ("sdot", "smmla")}
                assert sum(pcs[pc] for pc in dots) == 1024*((nl+1)//2)
                loops = set()
                # Smallest executed backward branch interval containing each dot.
                for start, end in edges:
                    if end in pcs and any(start <= pc <= end for pc in dots):
                        loops.update(range(start, end+4, 4))
                        dots.difference_update(loops)
                assert not dots
                hot = pcs.keys() & loops
                print(t, nl, sum(pcs.values()), sum(pcs[i] for i in hot),
                      *(sum(pcs[i] for i in hot if code[i][1] and code[i][0].startswith(op))
                        for op in ("st", "ld")),
                      *(sum(pcs[i] for i in hot if code[i][0] == op) for op in ("sdot", "smmla")),
                      flush=True)


if __name__ == "__main__":
    measure(sys.argv[1])
