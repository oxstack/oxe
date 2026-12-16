"""Count static instructions by symbol. Include alternate paths, prologues and exits."""
import collections
import json
import re
import subprocess
import sys

selected = {
    "fg_q2_rows", "fg_w3_slab", "fg_w3_scores", "fg_w3_packed", "fg_w3_replay",
    "oxe_plane_interval", "oxe_plane_refine", "oxe_plane_scan", "pf_lut4_decode",
    "ggml_vec_dot_q2_0_q8_0", "ggml_vec_dot_q2_K_q8_K",
    "_ZL25ggml_q3x8_dot_row_dotprodPK12block_q3_Kx8iPKaPKfmiPf.constprop.0",
    "_Z12oxe_gu_panelILi4EEviPKvPKS1_PKPfiRK9OxeGateUp",
    "_ZL19fg_gdn_delta_replayPfPKfPKS1_S3_S1_ii",
    "gcc_rows", "clang_rows", "gcc_q2", "clang_q2", "gcc_wy", "clang_wy",
    "gcc_slab", "clang_slab", "gcc_scores", "clang_scores", "lab_q2", "lab_q2k",
    "lab_slab", "lab_wy", "lab_pldl1keep",
}
selected.update(f"routed_{n}" for n in [1, 2, 3, 4, 8])
selected.update(f"ggml_{op}_q{q}_K_8x8_q8_K" for op in ["gemm", "gemv"] for q in range(3, 7))
result = {}
for binary in sys.argv[1:]:
    names = subprocess.check_output(["nm", binary], text=True)
    for name in sorted(selected & {s.split()[-1] for s in names.splitlines() if s}):
        dis = subprocess.check_output(["objdump", "-d", "--disassemble=" + name, binary], text=True)
        counts = collections.Counter()
        for line in dis.splitlines():
            match = re.match(r"\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+(\w+)\s*(.*)", line)
            if match:
                op, arg = match.groups()
                counts["instructions"] += 1
                if op in {"prfm", "addv", "faddp", "sdot", "usdot", "smmla", "fmla", "fmadd"}:
                    counts[op] += 1
                if op in {"ldp", "ldr", "ldur"} and arg.startswith("q"):
                    counts[op + "_q"] += 1
                if "[sp" in arg:
                    counts["sp_relative"] += 1
        result[name] = counts
print(json.dumps(result, indent=2))
