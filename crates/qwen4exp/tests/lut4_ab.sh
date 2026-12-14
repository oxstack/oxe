#!/usr/bin/env bash
# Run from the repo root. Standalone, so neither ggml-prod nor model files are needed.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
v=vendor/ggml-flash
u=$v/generated/upstream
c=crates/qwen4exp/csrc
t=crates/qwen4exp/tests
flags=(-O3 -DNDEBUG -D_GNU_SOURCE -std=gnu11 -ffp-contract=off -fno-fast-math
       -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme
       -I"$c" -I"$v" -I"$v/generated" -I"$u/include" -I"$u/src" -I"$u/src/ggml-cpu"
       -ffunction-sections -fdata-sections)
hash=(sha256sum)
case ${1:-qemu} in
    qemu)
        gnu=aarch64-none-linux-gnu
        linker=$gnu-gcc
        compilers=(gcc clang)
        runner=(qemu-aarch64-static -cpu max)
        link_flags=(-static -Wl,--gc-sections)
        ;;
    native)
        linker=${CC:-gcc}
        compilers=("$linker")
        runner=(env)
        link_flags=(-Wl,--gc-sections)
        if [[ $(uname -s) == Darwin ]]; then
            link_flags=(-Wl,-dead_strip)
            hash=(shasum -a 256)
        fi
        ;;
    *) echo "usage: $0 [qemu|native]" >&2; exit 2 ;;
esac
"$linker" "${flags[@]}" -c "$t/lut4_parity.c" -o "$work/test.o"
for compiler in "${compilers[@]}"; do
    cc=("$linker")
    if [[ ${1:-qemu} == qemu && $compiler == clang ]]; then
        cc=(clang --target="$gnu" --sysroot="$("$linker" -print-sysroot)")
    fi
    for mode in off on; do
        echo "$compiler OXE_ASM_KERNELS=$mode"
        objects=("$work/lut4.o")
        defines=(-UQWEN4_LUT4_ASM)
        if [[ $mode == on ]]; then
            defines=(-DQWEN4_LUT4_ASM)
            "${cc[@]}" "${flags[@]}" -c "$c/pf_lut4.S" -o "$work/asm.o"
            objects+=("$work/asm.o")
        fi
        "${cc[@]}" "${flags[@]}" "${defines[@]}" -c "$c/pf_expert_lut4.c" -o "$work/lut4.o"
        "$linker" "${link_flags[@]}" "$work/test.o" "${objects[@]}" -lm -o "$work/$mode"
        "${runner[@]}" "$work/$mode" >"$work/$mode.bin"
        "${hash[@]}" "$work/$mode.bin"
        if [[ ${1:-qemu} == qemu ]]; then
            "$gnu-objdump" -d "$work/$mode" >"$work/$mode.s"
            python3 -I "$t/lut4_trace.py" "$work/$mode"
        fi
    done
    cmp "$work/off.bin" "$work/on.bin"
    if [[ ${1:-qemu} == native ]]; then
        for mode in off on on off; do
            echo "$compiler OXE_ASM_KERNELS=$mode"
            "$work/$mode" bench "${2:-100}"
        done
    fi
done
