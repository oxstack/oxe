#!/usr/bin/env bash
# Run from repository root. See ARM64-TSUNAMI-A.md for cross toolchain setup.
set -euo pipefail
k=crates/kernels-sys
d=${OUT:-$(mktemp -d)}
mkdir -p "$d"
echo "Results in $d"
flags=(-O3 -DNDEBUG -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -w -fno-fast-math -std=gnu++17
       -march="${ARCH:-armv8.4-a+i8mm+dotprod+fp16}"
       -Ivendor/ggml-subset -Ivendor/ggml-subset/generated -I"$k/csrc")
case ${1:-} in
    native)
        [[ $(uname -m) == aarch64 ]] || { echo "Requires ARM64 Linux" >&2; exit 1; }
        gcc=("${CXX:-g++}")
        compilers=(gcc)
        runner=(taskset -c "${CPU:-0}")
        ;;
    cross)
        triple=${TRIPLE:-aarch64-none-linux-gnu}
        gcc=("$triple-g++")
        clang=(clang++ --target="$triple" --gcc-toolchain="${ARM:?set ARM to the GCC prefix}"
               --sysroot="${SYSROOT:-$ARM/$triple/libc}")
        compilers=(gcc clang)
        runner=("${QEMU:-qemu-aarch64}" -cpu max)
        ;;
    *) echo "usage: $0 native|cross" >&2; exit 2 ;;
esac

"${gcc[@]}" "${flags[@]}" -c "$k/csrc/oxe_wide_q5k.S" -o "$d/q5.o"
"${gcc[@]}" "${flags[@]}" -c "$k/tests/asm_tsunami_a.cpp" -o "$d/test.o"
for cc in "${compilers[@]}"; do
    cxx=("${gcc[@]}")
    if [[ $cc == clang ]]; then cxx=("${clang[@]}"); fi
    for mode in off on; do
        defs=()
        if [[ $mode == on ]]; then defs=(-DKERNELS_SYS_Q4K_ASM -DKERNELS_SYS_Q6K_ASM); fi
        b=$d/$cc-$mode
        "${cxx[@]}" "${flags[@]}" "${defs[@]}" -c "$k/csrc/oxe_shim.cpp" -o "$b.o"
        "${gcc[@]}" -static "$d/test.o" "$b.o" "$d/q5.o" -o "$b"
        for t in 3 5 80; do
            "${runner[@]}" "$b" "$t" >"$b.$t"
            bytes=835584
            if [[ $t == 80 ]]; then bytes=496128; fi
            test "$(wc -c <"$b.$t")" -eq "$bytes"
            if [[ $mode == on ]]; then
                cmp "$d/$cc-off.$t" "$b.$t"
                echo "$cc type $t matched $bytes bytes"
            fi
        done
        if [[ $1 == cross ]]; then
            aarch64-linux-gnu-objdump -dC "$b.o" >"$b.dis"
            python3 "$k/tests/asm_tsunami_a_trace.py" "$b" >"$b.metrics"
        fi
    done
    if [[ $1 == native ]]; then
        for t in 3 5 80; do
            for nl in {1..16}; do
                for mode in off on on off; do
                    echo "$mode" >&2
                    "${runner[@]}" "$d/$cc-$mode" "$t" "$nl" "${REPS:-20}" >"$d/$mode.bin"
                    if [[ $mode == on ]]; then cmp "$d/off.bin" "$d/on.bin"; fi
                done
            done
        done
    fi
done
