#!/usr/bin/env python3
"""Check deferred GDN replay or benchmark it on a 12-core Snapdragon X Elite.

Host: python3 tools/tsunami4/replay_traffic.py
ARM:  python3 tools/tsunami4/replay_traffic.py --cxx aarch64-linux-gnu-g++ --qemu qemu-aarch64
ARM graph: add --graph "$OXF_GGML_PROD" "$QWEN4EXP_OUT_DIR" and export QEMU_LD_PREFIX
Yoga kernel: python3 tools/tsunami4/replay_traffic.py --bench 30 --threads 12
Yoga server: python3 tools/tsunami4/replay_traffic.py --live "$MODEL" "$DRAFT"

The kernel benchmark measures commit + next verify on generated Qwen4 tensors.
Counts are logical dense-state bytes, not memory-controller measurements.
"""
import argparse
import json
import os
import platform
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2] / "crates/qwen4exp"


def section(source, start, end):
    i = source.index(start)
    return source[i:source.index(end, i)]


def fixture(directory, count):
    graph = (ROOT / "csrc/flash_graph.cpp").read_text()
    mtp = (ROOT / "csrc/flash_mtp.inc").read_text()
    if count:
        # The non-NEON replay oracle has one scalar bank load per element.
        scalar = "float x = base[i * n + j];"
        assert graph.count(scalar) == 1
        graph = graph.replace(scalar, "count_read(base + i * n + j, 4); " + scalar)
    kernels = [
        section(graph, "constexpr int FG_GRAPH_SLOTS =", '#include "pending_gdn.inc"'),
        section(graph, "static inline void fg_gdn_delta_replay(", "#ifndef FG_GDN_REPLAY_SELFTEST"),
        '#include "pending_gdn.inc"',
        'using GdnPending = PendingGdn<L,H,K>;',
        section(graph, "static inline void fg_stream_store_f32(", "static inline void repack_quant_row"),
        section(graph, "static inline __attribute__((always_inline)) void fg_prfm_l1strm(", "\n}").rstrip() + "\n}",
        section(graph, "template <bool UseStnp = false>\nstatic inline __attribute__((always_inline)) void fg_gdn_slab4_step",
                "// Row-slab fused multi-step snapshot"),
    ]
    (directory / "kernels.inc").write_text("\n".join(kernels))
    fields = [
        section(graph, "    struct Pend {", "    // Speculative tree verify topology"),
        section(graph, "    struct PendQkv {", "    inline float * gdn_bank_ptr"),
    ]
    (directory / "fields.inc").write_text("\n".join(fields))

    commit = section(mtp, "int fg_commit(fg_ctx *", "int fg_decode_h(")
    code = [
        section(mtp, "static void fg_gdn_replay_two_bank_path(", "\n#endif"),
        section(mtp, "static void fg_apply_pend_conv_and_toks(", "// Recompute one completed"),
        commit.replace("#if defined(__ARM_NEON)", "#if 1"),
        section(graph, "static std::vector<std::pair<void *, size_t>> recurrent_slices(", "// Self-test (no model): fixed-chunk"),
    ]
    (directory / "transactions.inc").write_text("\n".join(code))


def graph_test(directory, args):
    """Use a built qwen4exp OUT_DIR for the production ARM graph dependencies."""
    prod, objects = args.graph
    graph = (ROOT / "csrc/flash_graph.cpp").read_text()
    test = graph[graph.index("int fg_selftest_qsa_skip_iq("):]
    model = section(test, "    constexpr ModelShape S", "    fg_ctx * ctx_ref")
    # Retain the small random model's width and expert count, but use
    # 30 recurrent layers, 32 value heads and the real vocabulary.
    model = model.replace("S{64, 4, 4, 16, 4, 64, 16,", "S{64, 40, 4, 16, 4, 64, 32,")
    model = model.replace("256 * ggml_tensor_overhead()", "2048 * ggml_tensor_overhead()")
    (directory / "model.inc").write_text(model.replace("N_CTX = 2560", "N_CTX = 256"))
    deps = []
    for name in ("flash_dense", "pf_attn", "pf_phase", "pf_kernels"):
        obj, = objects.glob(f"*-{name}.o")
        deps.append(obj)
    exe = directory / "graph"
    subprocess.run([args.cxx, "-march=armv8.6-a+i8mm+dotprod+fp16+bf16+nosve", "-O1",
                    "-ffunction-sections", "-fdata-sections", "-fopenmp", "-std=c++17",
                    "-DNDEBUG", "-DFG_PENDING_GRAPH", "-I", directory, "-I", prod / "include",
                    "-I", ROOT / "csrc", ROOT / "tests/pending_gdn.cpp", *deps,
                    "-Wl,--gc-sections,--wrap=GOMP_barrier,--start-group",
                    prod / "lib/libggml-cpu.a", prod / "lib/libggml-base.a",
                    objects / "liboxf_pf.a", objects / "liboxf_flash.a",
                    "-Wl,--end-group", "-o", exe], check=True)
    # For a dynamic cross-build, set QEMU_LD_PREFIX to the ARM sysroot.
    runner = [args.qemu, "-cpu", "max"] if args.qemu else []
    subprocess.run([*runner, exe], check=True, env=dict(os.environ, OMP_THREAD_LIMIT="1"))


def live(model, draft):
    """Strict Yoga smoke benchmark. Keep the platform thread defaults."""
    root = ROOT.parents[1]
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "server",
                    "--features", "flash", "--bin", "oxe-server"], cwd=root, check=True)
    metadata = subprocess.check_output(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=root)
    server = Path(json.loads(metadata)["target_directory"]) / "release/oxe-server"
    payload = json.dumps(dict(model="q4:strict", prompt="Write a Python AVL tree with insert, delete and tests.\n",
                              temperature=0, n_predict=256, return_tokens=True, cache_prompt=False)).encode()
    tokens = None
    for mode in ("1", "defer"):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen([server, "--engine", "qwen4", "--model", model, "--draft-model", draft,
                                 "--spec-type", "draft-dflash2", "--spec-draft-n-max", "7",
                                 "--ctx-size", "4096", "--port", str(port), "--alias", "q4", "--echo", "off"],
                                env=dict(os.environ, OXE_GDN_DELTA_REPLAY=mode))
        try:
            deadline = time.monotonic() + 600
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(url + "/health", timeout=2):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("oxe-server failed to become ready")
            req = Request(url + "/completion", payload, {"Content-Type": "application/json"})
            with urlopen(req, timeout=600) as response:
                result = json.load(response)
            if not result.get("tokens") or (tokens is not None and tokens != result["tokens"]):
                raise RuntimeError("empty or mismatched strict token IDs")
            tokens = result["tokens"]
            print(mode, result["timings"])
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
    print(f"Matched {len(tokens)} strict token IDs")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--qemu")
    parser.add_argument("--bench", type=int, default=0, metavar="PAIRS")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--live", nargs=2, metavar=("MODEL", "DRAFT"))
    parser.add_argument("--graph", nargs=2, type=Path, metavar=("GGML_PROD", "QWEN4EXP_OUT_DIR"))
    args = parser.parse_args()
    if args.live:
        return live(*args.live)
    if args.bench < 0 or not 1 <= args.threads <= 16 or (args.qemu and args.bench):
        parser.error("use native hardware for timing, 1..16 threads, nonnegative pairs")
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if args.graph:
            return graph_test(directory, args)
        arm = args.qemu or platform.machine() == "aarch64"
        flags = ["-march=armv8.6-a+i8mm+dotprod"] if arm else ["-march=native"]
        flags += ["-static"] if args.qemu else ["-fopenmp"]
        runner = [args.qemu, "-cpu", "max"] if args.qemu else []
        for full in ([True] if args.bench else [False, True]):
            count = full and not args.bench
            fixture(directory, count)
            exe = directory / "pending"
            defines = ["-DCOUNT_READS"] if count else []
            if count and not args.qemu:
                defines.append("-DFULL_SWEEP")
            subprocess.run([args.cxx, "-std=c++17", "-O3", "-ffp-contract=off", *flags, *defines,
                            f"-DFULL={int(full)}", "-I", tmp, "-I", str(ROOT / "csrc"), str(ROOT / "tests/pending_gdn.cpp"),
                            "-o", str(exe)], check=True)
            subprocess.run([*runner, str(exe), str(args.bench), str(args.threads)], check=True)


if __name__ == "__main__":
    main()
