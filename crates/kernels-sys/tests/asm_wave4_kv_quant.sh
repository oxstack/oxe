#!/usr/bin/env bash
# Native Linux AArch64. Optional first argument pins the timing process to a CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -m) == aarch64 ]]
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
v=../../vendor/ggml-subset
flags=(-O3 -DNDEBUG -fno-fast-math -ffunction-sections -fdata-sections
       -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme
       -I"$v" -I"$v/generated" -I"$v/generated/upstream"/{src,src/ggml-cpu,include})
g++ "${flags[@]}" -std=gnu++17 -c "$v/generated/upstream/src/ggml-cpu/vec.cpp" -o "$d/vec.o"
build() {
    local mode=$1
    local defs=(-DNO_ASM_KERNELS)
    if [[ $mode == on ]]; then
        defs=(-DKERNELS_SYS_WAVE2 -DKERNELS_SYS_WAVE4_KV)
        gcc "${flags[@]}" "${defs[@]}" -c csrc/oxe_wave2.S -o "$d/on-wave2.o"
    fi
    gcc "${flags[@]}" "${defs[@]}" -c csrc/oxe_wave4_kv_quant.S -o "$d/$mode-wave4.o"
    for unit in ops shim; do
        g++ "${flags[@]}" "${defs[@]}" -std=gnu++17 -c csrc/oxe_$unit.cpp -o "$d/$mode-$unit.o"
    done
    g++ "${flags[@]}" "${defs[@]}" -std=gnu++17 -Wl,--gc-sections tests/asm_wave4_kv_quant.cpp \
        "$d/vec.o" "$d/$mode"-*.o -o "$d/$mode"
}
OXE_ASM_KERNELS=off build off & pid=$!
OXE_ASM_KERNELS=on build on
wait "$pid"
objdump -d "$d/on-wave4.o" > "$d/dis"
test "$(grep -c '<oxe_w4_.*>:$' "$d/dis")" -eq 16
if grep -E '\b(w?sp|x29|bl|blr)\b' "$d/dis"; then exit 1; fi
test -z "$(nm --defined-only "$d/off-wave4.o" 2>/dev/null)"
pin=()
if [[ $# -gt 0 ]]; then pin=(taskset -c "$1"); fi
# Reverse order each round to limit clock and thermal drift. Only the
# first pair needs to write the full differential to disk.
for round in 0 1 2 3 4; do
    order=(off on)
    if ((round % 2)); then order=(on off); fi
    for mode in "${order[@]}"; do
        output=/dev/null
        if ((round == 0)); then output=$d/$mode.bin; fi
        OXE_ASM_KERNELS=$mode "${pin[@]}" "$d/$mode" "$output" > "$d/$mode-$round.txt"
    done
    if ((round == 0)); then
        test "$(wc -c < "$d/on.bin")" -eq 56008492
        cmp "$d/off.bin" "$d/on.bin"
        echo "Exact match (56008492 bytes), 16 stack-free leaf kernels"
    fi
done
python3 - "$d" <<'REPORT'
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
def timings(mode):
    runs = [dict(line.split() for line in path.read_text().splitlines())
            for path in sorted(root.glob(f"{mode}-*.txt"))]
    if len(runs) != 5 or not all(r.keys() == runs[0].keys() for r in runs):
        raise SystemExit("incomplete benchmark")
    return {k: median(float(r[k]) for r in runs) for k in runs[0]}

off, on = timings("off"), timings("on")
if not off or off.keys() != on.keys():
    raise SystemExit("mismatched benchmarks")
print("case off_ns on_ns speedup")
for key in off:
    print(f"{key} {off[key]:.1f} {on[key]:.1f} {off[key] / on[key]:.3f}x")
REPORT
