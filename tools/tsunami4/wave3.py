"""Compare the actual GDN paths in separate processes, including first-use dispatch."""
import argparse
import hashlib
import os
import re
from pathlib import Path
import subprocess
import tempfile

from replay_traffic import ROOT, fixture, section


def check_leaves(args, directory):
    sources = [ROOT / "csrc/oxe_gdn_qsa_asm.S", ROOT.parent / "kernels-sys/csrc/oxe_wave2.S"]
    expected = {
        "fg_w3_" + name for name in
        ("slab", "stream", "replay", "squares", "l2", "conv", "scores", "packed", "upper", "query_q8")
    } | {"oxe_w3_" + name for name in ("neox", "interleaved", "gate", "mat4")}
    seen = set()
    for source in sources:
        obj = directory / source.with_suffix(".o").name
        subprocess.run([args.cxx, "-march=armv8.6-a+i8mm+dotprod+fp16", "-DKERNELS_SYS_WAVE2",
                        "-c", source, "-o", obj], check=True)
        listing = subprocess.check_output([args.objdump, "-d", obj], text=True)
        current = None
        for line in listing.splitlines():
            match = re.match(r"^[0-9a-f]+ <(.*)>:", line)
            if match:
                current = match[1]
                if current in expected:
                    seen.add(current)
            elif current in expected and re.search(r"\b(?:w?sp|bl|blr)\b", line):
                raise SystemExit(f"{current} stack access or call: {line}")
    if seen != expected:
        raise SystemExit(f"missing assembly entries: {expected - seen}")
    print(f"{len(seen)} Wave 3 entries without stack references or calls")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--qemu")
    parser.add_argument("--objdump", default="objdump")
    parser.add_argument("--bench", action="store_true", help="time GDN operations on native hardware")
    parser.add_argument("--full", action="store_true", help="exercise 30 layers x 32 heads")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        check_leaves(args, d)
        fixture(d, False)
        graph = (ROOT / "csrc/flash_graph.cpp").read_text()
        inc = d / "kernels.inc"
        decls = section(graph, "#ifdef FG_WAVE3", "// Keep a 4x16")
        # Stop at the end of the reduction, including its own dispatch guard.
        ops = section(graph, "static inline float32x4_t fg_neon_sigmoid_f32x4", "\n    return sum;\n}") + "\n    return sum;\n}"
        inc.write_text(decls + inc.read_text() + "\n" + ops)
        exe = d / "wave3"
        subprocess.run([args.cxx, "-std=c++17", "-O3", "-march=armv8.6-a+i8mm+dotprod",
                        "-static", f"-DFULL={int(args.full)}", "-DFG_WAVE3", "-I", tmp, "-I", ROOT / "csrc",
                        ROOT / "tests/wave3.cpp", ROOT / "csrc/oxe_gdn_qsa_asm.S", "-o", exe], check=True)
        cmd = ([args.qemu, "-cpu", "max"] if args.qemu else []) + [exe]
        if args.bench:
            if args.qemu:
                parser.error("--bench requires native execution")
            cmd.append("--bench")
        env = os.environ.copy()
        env.pop("OXE_ASM_KERNELS", None)
        # Keep the full 30-layer snapshot out of the Python heap.
        with tempfile.TemporaryFile() as ref, tempfile.TemporaryFile() as got:
            subprocess.run(cmd, env=dict(env, OXE_ASM_KERNELS="off"), stdout=ref, check=True)
            subprocess.run(cmd, env=dict(env, OXE_ASM_KERNELS="on") if args.bench else env,
                           stdout=got, check=True)
            ref.seek(0)
            got.seek(0)
            digest = hashlib.sha256()
            size = 0
            while True:
                a, b = ref.read(65536), got.read(65536)
                if a != b:
                    pos = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]),
                               min(len(a), len(b)))
                    raise SystemExit(f"GDN mismatch at byte {size + pos}")
                if not a:
                    break
                digest.update(a)
                size += len(a)
            if not size:
                raise SystemExit("empty GDN trace")
            print(f"GDN decode, verify, replay, deferred tree, conv and L2: {size} identical bytes")
            print("GDN SHA-256", digest.hexdigest())


if __name__ == "__main__":
    main()
