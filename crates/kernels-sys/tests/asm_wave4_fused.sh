#!/usr/bin/env bash
# Native: taskset -c 2 tests/asm_wave4_fused.sh [iterations]
# Cross: ARM=/path/to/arm-gnu-toolchain tests/asm_wave4_fused.sh
set -euo pipefail
cd "$(dirname "$0")/.."
prefix=
run=()
iters=${1:-500}
if [[ $(uname -m) != aarch64 ]]; then
    if [[ -n ${ARM:-} ]]; then
        export PATH="$ARM/bin:$PATH"
        prefix=aarch64-none-linux-gnu-
    else
        prefix=aarch64-linux-gnu-
    fi
    run=("${QEMU:-qemu-aarch64-static}" -cpu max)
    iters=0
fi
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
v=../../vendor/ggml-subset
flags=(-O3 -DNDEBUG -fno-fast-math -ffunction-sections -fdata-sections
       -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme
       -I"$v" -I"$v/generated" -I"$v/generated/upstream"/{src,src/ggml-cpu,include})
"${prefix}gcc" -O3 -DNDEBUG -fno-fast-math -I"$v" -I"$v/generated" -c "$v/generated/quants_base.c" -o "$d/base.o"
"${prefix}g++" "${flags[@]}" -std=gnu++17 -c "$v/generated/upstream/src/ggml-cpu/vec.cpp" -o "$d/vec.o"
build() {
    local mode=$1
    local defs=(-DNO_ASM_KERNELS)
    if [[ $mode == on ]]; then defs=(-DKERNELS_SYS_WAVE2 -DKERNELS_SYS_WAVE4); fi
    local p=$d/$mode
    "${prefix}gcc" "${flags[@]}" "${defs[@]}" -c csrc/oxe_wave2.S -o "$p.asm.o"
    "${OBJDUMP:-${prefix}objdump}" -d "$p.asm.o" >"$p.dis"
    if [[ $mode == on ]]; then
        # The same object also holds Wave 4B leaves. Require every fused entry by name.
        for leaf in lanes rms4 gate gate4 neox_f16 pair_f16 neox_q80 pair_q80 router gdn_gate; do
            grep -q " <oxe_w4_${leaf}>:$" "$p.dis"
        done
        if grep -E '\b(w?sp|x29|bl|blr)\b' "$p.dis"; then exit 1; fi
    fi
    "${prefix}gcc" "${flags[@]}" "${defs[@]}" -c csrc/oxe_quants.c -o "$p.c.o"
    for unit in ops shim; do
        "${prefix}g++" "${flags[@]}" "${defs[@]}" -std=gnu++17 -DOXE_VL_ONLY=0 -c csrc/oxe_$unit.cpp -o "$p.$unit.o"
    done
    "${prefix}g++" "${flags[@]}" "${defs[@]}" -ffp-contract=off -std=gnu++17 tests/asm_wave4_fused.cpp "$p".*.o "$d"/{vec,base}.o -static -Wl,--gc-sections -o "$p"
}
build off & pid=$!
build on
wait "$pid"
for mode in off on; do
    echo "$mode"
    "${run[@]}" "$d/$mode" "$iters" > "$d/$mode.out"
done
test "$(wc -c < "$d/on.out")" -eq 6040576
cmp "$d/off.out" "$d/on.out"
echo "Bitwise match ($(wc -c < "$d/on.out") bytes), ten assembly leaves, no stack accesses"
