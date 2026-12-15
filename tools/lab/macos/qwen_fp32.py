"""Build a private projection reference against the lab's pinned llama.cpp.

The source checkout stays unmodified. Run from the repo root with paths to
the checkout and a new scratch directory, then use the emitted executable
with a Qwen4 GGUF and the qwen_metal_reference output directory.
"""

import shutil
import subprocess
import sys
from pathlib import Path

source, scratch = [Path(arg).resolve() for arg in sys.argv[1:]]
scratch.mkdir(mode=0o700)
tree = scratch / "source"
shutil.copytree(source, tree, ignore=shutil.ignore_patterns(".git", "build"))
cpu = tree / "ggml/src/ggml-cpu/ggml-cpu.c"
code = cpu.read_text()
for suffix in ("", "_id"):
    marker = f"void ggml_compute_forward_mul_mat{suffix}("
    if code.count(marker) != 1:
        raise SystemExit("unexpected ggml CPU implementation")
    start = code.index("{", code.index(marker)) + 1
    routed = "true" if suffix else "false"
    code = code[:start] + f"""
    if (dst->src[0]->type!=GGML_TYPE_F32 && dst->src[1]->type==GGML_TYPE_F32) {{
        oxe_fp32_projection(params,dst,{routed});
        ggml_compute_forward_mul_mat{suffix}_scale(params, dst);
        return;
    }}
""" + code[start:]
shim = Path(__file__).with_name("qwen_fp32.inc").read_text()
marker = "void ggml_compute_forward_mul_mat("
cpu.write_text(code.replace(marker, shim + "\n" + marker, 1))
build = scratch / "build"
subprocess.run([
    "cmake", "-S", tree, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
    "-DGGML_METAL=OFF", "-DGGML_BLAS=OFF", "-DGGML_CPU_REPACK=OFF",
    "-DGGML_CPU_KLEIDIAI=OFF", "-DGGML_OPENMP=OFF", "-DGGML_ACCELERATE=OFF",
    "-DGGML_NATIVE=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_TOOLS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF",
], check=True)
subprocess.run(["cmake", "--build", build, "--target", "llama", "--parallel", "6"], check=True)
lib = build / "bin"
subprocess.run([
    "clang++", "-std=c++17", "-O2", "-DOXE_LAB_FP32",
    Path(__file__).with_name("metal_reference.cpp"), "-I", tree / "include",
    "-I", tree / "ggml/include", "-L", lib, f"-Wl,-rpath,{lib}",
    "-lllama", "-o", scratch / "qwen_fp32",
], check=True)
