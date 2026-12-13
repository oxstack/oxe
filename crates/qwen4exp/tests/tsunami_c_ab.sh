#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
v=vendor/ggml-flash
u=$v/generated/upstream
c=crates/qwen4exp/csrc
t=crates/qwen4exp/tests
flags=(-O3 -DNDEBUG -march=armv8.4-a+i8mm+dotprod+fp16 -ffunction-sections -fdata-sections
       -I"$c" -I"$v" -I"$v/generated" -I"$u/include" -I"$u/src" -I"$u/src/ggml-cpu")
link=(-Wl,--gc-sections)
runner=()
case ${1:-qemu} in
    qemu)
        triple=${TRIPLE:-aarch64-none-linux-gnu}
        prefix=$triple-
        runner=("${QEMU:-qemu-aarch64-static}" -cpu max)
        link+=(-static)
        compilers=(gcc clang)
        ;;
    native)
        prefix=
        compilers=("${CC:-gcc}")
        ;;
    *) echo "usage: $0 [qemu|native [iterations]]" >&2; exit 2 ;;
esac
"${prefix}gcc" "${flags[@]}" -c "$t/tsunami_c_parity.c" -o "$work/test.o"
for compiler in "${compilers[@]}"; do
    cc=("$compiler")
    if [[ -n $prefix ]]; then
        cc=("${prefix}gcc")
        if [[ $compiler == clang ]]; then
            root=$(dirname "$(dirname "$(command -v "${prefix}gcc")")")
            cc=(clang --target="$triple" --gcc-toolchain="$root" --sysroot="$("${prefix}gcc" -print-sysroot)")
        fi
    fi
    for mode in off on; do
        echo "$compiler $mode"
        defs=(-DPF_ATTN_INTRINSICS)
        if [[ $mode == on ]]; then defs=(-DQWEN4_LUT4_ASM); fi
        for src in "$c/pf_kernels.c" "$t/tsunami_c_pair.c" "$t/tsunami_c_dot.cpp"; do
            opts=(-std=gnu11 -ffp-contract=off -fno-fast-math)
            if [[ $src == *.cpp ]]; then opts=(-std=c++17); fi
            "${cc[@]}" "${flags[@]}" "${defs[@]}" "${opts[@]}" -c "$src" -o "$work/${src##*/}.o"
        done
        exe=$work/$mode
        "${prefix}g++" "${link[@]}" "$work"/*.o -o "$exe"
        "${runner[@]}" "$exe" >"$exe.bin"
        sha256sum "$exe.bin"
        if [[ ! -e $work/ref ]]; then cp "$exe.bin" "$work/ref"; fi
        cmp "$work/ref" "$exe.bin"
        "${runner[@]}" "$exe" qk >"$exe.qk"
        test "$(wc -c <"$exe.qk")" -eq 660480
        sha256sum "$exe.qk"
        if [[ ! -e $work/ref.qk ]]; then cp "$exe.qk" "$work/ref.qk"; fi
        cmp "$work/ref.qk" "$exe.qk"
        if [[ -n $prefix ]]; then
            "${prefix}objdump" -d "$exe" >"$exe.s"
            python3 -I "$t/tsunami_c_trace.py" "$exe" "${runner[0]}"
        fi
    done
    if [[ -z $prefix ]]; then
        for mode in off on on off; do
            echo "$compiler $mode"
            "$work/$mode" "${2:-100000}"
        done
    fi
done
