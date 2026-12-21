#!/usr/bin/env bash
# Run from the repo root with the Arm GNU Linux bundle in $ARM.
set -euo pipefail
gnu=aarch64-none-linux-gnu
export PATH="${ARM:?set ARM to the Arm GNU toolchain directory}/bin:$PATH"
qemu=${QEMU:-qemu-aarch64}
k=crates/kernels-sys
v=vendor/ggml-subset
d=$(mktemp -d)
echo "Objects, disassembly and outputs in $d"
flags=(-O3 -DNDEBUG -fno-fast-math -std=gnu++17 -march=armv8.4-a+i8mm+dotprod+fp16
       -I"$v" -I"$v/generated" -I"$k/csrc" -I"$v/generated/upstream"/{src,src/ggml-cpu,include})

"$gnu-g++" -O2 -I"$v" -I"$v/generated" -c "$k/tests/asm_parity.cpp" -o "$d/shim.o"
"$gnu-g++" -O2 -c "$k/tests/pfa2x_parity.cpp" -o "$d/pfa2x.o"

trace() {
    local width=$1
    shift
    "$qemu" -cpu max -one-insn-per-tb -d exec,nochain -dfilter "$ranges" \
        -D "$d/trace" "$bin" "$@" "$width" >/dev/null
    echo "$cc $mode $unit $width $(grep -c '^Trace' "$d/trace")"
}

"$gnu-g++" "${flags[@]}" -c "$k/csrc/oxe_wide_q5k.S" -o "$d/q5.o"
for cc in gcc clang; do
    cxx=("$gnu-g++")
    if [[ $cc == clang ]]; then
        cxx=(clang++ --target="$gnu" --gcc-toolchain="$ARM" --sysroot="$ARM/$gnu/libc")
    fi
    for mode in off on; do
        defs=()
        if [[ $mode == on ]]; then
            defs=(-DKERNELS_SYS_Q4K_ASM -DKERNELS_SYS_Q6K_ASM -DKERNELS_SYS_PFA2X_ASM)
        fi
        for unit in shim pfa2x; do
            bin=$d/$cc-$mode-$unit
            "${cxx[@]}" "${flags[@]}" "${defs[@]}" -c "$k/csrc/oxe_$unit.cpp" -o "$bin.o"
            "$gnu-objdump" -dC "$bin.o" >"$bin.dis"
            "$gnu-g++" -static "$d/$unit.o" "$bin.o" "$d/q5.o" -o "$bin"
            args=()
            bytes=1935744
            if [[ $unit == shim ]]; then
                args=(4)
                bytes=2545920
            fi
            "$qemu" -cpu max "$bin" "${args[@]}" >"$bin.out"
            test "$(wc -c <"$bin.out")" -eq "$bytes"
            if [[ $mode == on ]]; then
                cmp "$d/$cc-off-$unit.out" "$bin.out"
                echo "$cc $unit matched $((bytes / 4)) floats"
            fi
            ranges=$("$gnu-nm" -SC "$bin" | awk '
                / [tT] .*oxe_vl_q4k_(run|1lane)| [tT] .*px_| [tT] oxe_pfa2x_unit/ {
                    print "0x"$1"+0x"$2
                }' | paste -sd,)
            if [[ $unit == shim ]]; then
                for lanes in {1..16}; do trace "$lanes" 4; done
            else
                for fold in 8 16 32; do trace "$fold"; done
            fi
        done
    done
done
