#!/usr/bin/env python3
"""Check the Wave 16 wire limits and count isolated HVX packets without an SDK."""
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3] / "npu/oxn"
DSP = ROOT / "dsp"


def function(file, name):
    text = (DSP / file).read_text()
    start = text.rindex("\n", 0, text.index(" " + name + "(")) + 1
    end = text.index("\n}", start) + 2
    return text[start:end] + "\n"


def check_host(work):
    source = work / "check.c"
    source.write_text(
        '#include <assert.h>\n#include <stdatomic.h>\n#include "oxn_w8a8.h"\n'
        + function("oxn_hmx_w8a8.c", "w8a8_striped_tiles")
        + function("oxn_hmx_w8a8.c", "w8a8_claim_tile")
        + """
int main(void) {
    struct oxn_slot_view slots[OXN_MAX_SLOTS] = {{16384}};
    uint32_t a[OXN_BATCH_NARGS] = {0, 0, 256, OXN_BATCH_F_FULL_PASS}, detail;
    assert(!oxn_batch_check(a, slots, &detail));
    struct oxn_cmd pair[2] = {
        { .op = OXN_OP_GEMM_W8A8, .a = {0,0,1,0,2,128,96,128,1280,128,OXN_W8A8_F_SWIGLU} },
        { .op = OXN_OP_GEMM_W8A8, .a = {2,128,1,0,3,0,96,640,128,128,OXN_W8A8_F_X_TILES} }
    };
    const uint32_t edge = 96 * 640 * 2;
    assert(oxn_ffn_edge_bytes(pair, edge + (2u<<20)) == edge);
    assert(!oxn_ffn_edge_bytes(pair, edge + (2u<<20) - 1));
    pair[1].a[1] = 0;
    assert(!oxn_ffn_edge_bytes(pair, 8u<<20));
    pair[1].a[1] = 128;
    pair[0].a[6] = pair[1].a[6] = UINT32_MAX;
    assert(!oxn_ffn_edge_bytes(pair, 8u<<20));
    a[3] = OXN_BATCH_F_VTCM_FFN;
    assert(oxn_batch_check(a, slots, &detail));
    a[2] = 2;
    assert(!oxn_batch_check(a, slots, &detail));
    a[3] |= OXN_BATCH_F_FULL_PASS;
    assert(oxn_batch_check(a, slots, &detail));
    a[3] = OXN_BATCH_F_FULL_PASS;
    a[2] = 257;
    assert(oxn_batch_check(a, slots, &detail));
    a[2] = 65;
    a[3] = 0;
    assert(oxn_batch_check(a, slots, &detail));
    a[2] = 1;
    slots[0].bytes = 64;
    assert(oxn_batch_check(a, slots, &detail)); /* odd count needs padding */
    slots[0].bytes = UINT32_MAX;
    a[1] = UINT32_MAX - 127;
    assert(oxn_batch_check(a, slots, &detail));
    for (unsigned n = 1; n <= 256; ++n)
    for (unsigned nw = 1; nw <= 8; ++nw)
    for (unsigned dedicated = 0; dedicated <= 1; ++dedicated) {
        atomic_uint next = 0;
        unsigned seen[256] = {0};
        unsigned striped = w8a8_striped_tiles(dedicated, nw, n);
        /* Maximal skew: finish one worker before starting the next. */
        for (unsigned tid = 0; tid < nw; ++tid)
        for (unsigned i = tid;; i += nw) {
            unsigned t = w8a8_claim_tile(&next, i, striped, n);
            if (t >= n) break;
            assert(!seen[t]++);
        }
        for (unsigned i = 0; i < n; ++i) assert(seen[i] == 1);
    }
}
"""
    )
    binary = work / "check"
    subprocess.run(["cc", "-std=c11", "-I", ROOT / "common", source, "-o", binary], check=True)
    subprocess.run([binary], check=True)
    print("Wire limits and worker coverage passed")


def inspect_hvx(work):
    source = work / "probe.c"
    source.write_text(
        "#include <stdint.h>\n#include <hexagon_types.h>\n#include <hexagon_protos.h>\n"
        "#define hvx_vmem(A) *((HVX_Vector *)(A))\n"
        + function("ggml/hvx-base.h", "hvx_vec_splat_f32")
        + function("oxn_moe_w4a8_hvx.h", "moe_w4a8_unpack_col_hvx").removeprefix("static ")
        + function("oxn_k1_hvx.h", "unpack_and_interleave_4bit_x2")
        + function("oxn_k1_hvx.h", "accum_4bit_32x1").removeprefix("static inline ")
    )
    obj = work / "probe.o"
    subprocess.run([
        "clang", "--target=hexagon", "-mv73", "-mhvx", "-mhvx-length=128b",
        "-O3", "-ffreestanding", "-c", source, "-o", obj,
    ], check=True)
    dis = subprocess.check_output([
        "llvm-objdump", "-d", "--mcpu=hexagonv73", "--mattr=+hvxv73,+hvx-length128b", obj,
    ], text=True)
    if "<unknown>" in dis:
        raise RuntimeError("Incomplete disassembly")
    symbols = re.split(r"^[0-9a-f]+ <(\w+)>:", dis, flags=re.M)
    for name, body in zip(symbols[1::2], symbols[2::2]):
        packets = re.findall(r"\{([^}]+)\}", body)
        words = len(re.findall(r"^\s*[0-9a-f]+:", body, re.M))
        paired = sum("vrmpy" in p and "= vmem" in p for p in packets)
        print(f"{name}  {words} words  {len(packets)} packets  "
              f"{body.count('vrmpy')} vrmpy  {paired} packets with vrmpy and load")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check_host(Path(directory))
        if inc := os.environ.get("FASTRPC_INC"):
            probe = Path(directory) / "dispatch"
            subprocess.run([
                "cc", "-std=gnu11", "-O2", "-I", inc, "-I", ROOT / "common",
                "-I", ROOT / "host", Path(__file__).with_name("wave16_dispatch.c"),
                "-ldl", "-lm", "-o", probe,
            ], check=True)
            subprocess.run([probe], check=True)
        inspect_hvx(Path(directory))
