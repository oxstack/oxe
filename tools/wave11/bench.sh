#!/usr/bin/env bash
# Compare against the pre-Wave-11 production asm paths in the same process.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base=6171b0a80e4c7583af35bb6458a4c56b67e08e2b
k=crates/kernels-sys/csrc
q=crates/qwen4exp/csrc
v=vendor/ggml-subset
u=$v/generated/upstream
flags=(-O3 -DNDEBUG -ffunction-sections -fdata-sections -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme)
inc=(-I"$v" -I"$v/generated" -I"$u/src" -I"$u/include" -I"$u/src/ggml-cpu" -I"$k" -I"$q")
for file in "$k"/{oxe_shim.cpp,oxe_pf_tiles.inc,oxe_pfg.cpp} "$q"/{pf_kernels.c,pf_tile_asm.inc,flash_v_row.inc}; do
    git show "$base:$file" >"$tmp/${file##*/}"
done
for version in old new; do
    src=$k
    pf=$q
    extra=(-DKERNELS_SYS_WAVE11)
    if [[ $version == old ]]; then
        src=$tmp
        pf=$tmp
        extra=()
    fi
    g++ "${flags[@]}" "${inc[@]}" "${extra[@]}" -DKERNELS_SYS_Q4K_ASM -std=gnu++17 \
        -c "$src/oxe_shim.cpp" -o "$tmp/$version.o"
    gcc "${flags[@]}" "${inc[@]}" -DQWEN4_LUT4_ASM -ffp-contract=off \
        -c "$pf/pf_kernels.c" -o "$tmp/$version-pf.o"
done
for obj in "$tmp"/old*.o; do
    nm -g --defined-only "$obj" | awk 'NF==3 {print $3,"ref_"$3}' >"$tmp/symbols"
    objcopy --redefine-syms="$tmp/symbols" "$obj"
done
gcc "${flags[@]}" -c "$k/oxe_wide_q5k.S" -o "$tmp/q5.o"
gcc "${flags[@]}" -c "$k/oxe_wave11_prefill.S" -o "$tmp/tiles.o"
gcc "${flags[@]}" -c "$q/wave11_prefill.S" -o "$tmp/expert.o"
gcc "${flags[@]}" -DFG_WAVE8 -c "$q/wave11_prefill.S" -o "$tmp/value.o"
g++ "${flags[@]}" -I"$tmp" "${inc[@]}" tools/wave11/bench.cpp "$tmp"/*.o -Wl,--gc-sections -o "$tmp/bench"
taskset -c "${1:-7}" "$tmp/bench"
