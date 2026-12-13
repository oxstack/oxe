#!/usr/bin/env bash
# ARM=/path/to/arm-gnu-toolchain QEMU=qemu-aarch64-static bash tests/asm_tsunami_wave2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
gnu=aarch64-none-linux-gnu
export PATH="${ARM:?set ARM to the Arm GNU toolchain directory}/bin:$PATH"
qemu=${QEMU:-qemu-aarch64}
v=../../vendor/ggml-subset
d=$(mktemp -d)
echo "Outputs and disassembly in $d"
flags=(-O3 -DNDEBUG -fno-fast-math -ffunction-sections -fdata-sections
       -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme
       -I"$v" -I"$v/generated" -I"$v/generated/upstream"/{src,src/ggml-cpu,include})
build() {
    local cc=$1 mode=$2 p=$d/$1-$2
    local c=("$gnu-gcc") cpp=("$gnu-g++")
    if [[ $cc == clang ]]; then
        local target=(--target="$gnu" --gcc-toolchain="$ARM" --sysroot="$ARM/$gnu/libc")
        c=(clang "${target[@]}")
        cpp=(clang++ "${target[@]}")
    fi
    local defs=(-DKERNELS_SYS_WAVE2)
    if [[ $mode == off ]]; then defs+=(-DNO_ASM_KERNELS); fi
    "${c[@]}" "${flags[@]}" "${defs[@]}" -c csrc/oxe_wave2.S -o "$p.S.o"
    "$gnu-objdump" -d "$p.S.o" >"$p.dis"
    if [[ $mode == on ]]; then
        test "$(grep -c -E '^[[:xdigit:]]+ <[^.]+>:$' "$p.dis")" -eq 17
        if grep -E '\b(w?sp|x29)\b|\bbl(r)?\b' "$p.dis"; then exit 1; fi
    else
        ! grep -q 'Disassembly of section' "$p.dis" || exit 1
    fi
    "${c[@]}" "${flags[@]}" "${defs[@]}" -c csrc/oxe_quants.c -o "$p.c.o"
    for unit in ops shim; do
        "${cpp[@]}" "${flags[@]}" "${defs[@]}" -std=gnu++17 -DOXE_VL_ONLY=0 -c csrc/oxe_$unit.cpp -o "$p.$unit.o"
    done
    "${cpp[@]}" "${flags[@]}" -std=gnu++17 -c "$v/generated/upstream/src/ggml-cpu/vec.cpp" -o "$p.vec.o"
}
# Match ggml-base's production GCC contraction rules and baseline architecture.
"$gnu-gcc" -O3 -DNDEBUG -fno-fast-math -I"$v" -I"$v/generated" -c "$v/generated/quants_base.c" -o "$d/base.o"
pids=()
for cc in gcc clang; do
    for mode in on off; do build "$cc" "$mode" & pids+=("$!"); done
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$gnu-g++" "${flags[@]}" -std=gnu++17 -c tests/asm_tsunami_wave2.cpp -o "$d/test.o"
for cc in gcc clang; do
    for mode in off on; do
        p=$d/$cc-$mode
        "$gnu-g++" -static -Wl,--gc-sections "$d/test.o" "$d/base.o" "$p".*.o -o "$p"
        echo "$cc $mode"
        "$qemu" -cpu max "$p" >"$p.out"
        test "$(wc -c <"$p.out")" -eq 15792010
    done
    cmp "$d/$cc-off.out" "$d/$cc-on.out"
    echo "$cc bitwise match, 17 leaf kernels, no stack access"
done
