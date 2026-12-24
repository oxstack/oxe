#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run from the repository root in a scope with MemorySwapMax=0.
set -euo pipefail
scope=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
[[ $(cat "$scope/memory.swap.max") == 0 ]] || { echo 'Expected MemorySwapMax=0' >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export OXE_FORBID_FALLBACK=1 OMP_PROC_BIND=TRUE OMP_PLACES=cores OMP_DYNAMIC=FALSE
src=crates/kernels-sys/csrc
git show 5133e560d870f703216095142dac60acf8489163:"$src/oxe_mixed.c" >"$tmp/base.c"
flags=(-O3 -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme
       -Ivendor/ggml-subset -Ivendor/ggml-subset/generated)
gcc "${flags[@]}" -Doxe_mixed=base -c "$tmp/base.c" -o "$tmp/base.o"
gcc "${flags[@]}" -DKERNELS_SYS_WAVE2 -fopenmp tools/bench/oryon/mixed.c "$tmp/base.o" \
    "$src/oxe_mixed.c" "$src/oxe_mixed_dot.S" -o "$tmp/mixed"
gcc -O2 -ffp-contract=off tools/bench/oryon/solve.c crates/nemoexp/src/graph/{gdp_wy,reflect}.S \
    -o "$tmp/solve" -lm
"$tmp/solve"
echo 'cores type lanes baseline_us candidate_us speedup'
grep CmaFree /proc/meminfo
for pass in 1 2 3; do
    for n in 6 7 8; do
        start=1
        if [[ $n == 8 ]]; then start=0; fi
        OMP_NUM_THREADS=$n taskset -c "$start-$((start+n-1))" "$tmp/mixed"
    done
done
nano=crates/nemoexp/src
git archive 5133e560d870f703216095142dac60acf8489163 \
    "$nano"/{graph/gdp_wy,graph/reflect,tiles}.S "$src/oxe_asm_macros.h" | tar x -C "$tmp"
for f in graph/gdp_wy graph/reflect tiles; do
    gcc -c "$tmp/$nano/$f.S" -o "$tmp/reference.o"
    objcopy --prefix-symbols=base_ "$tmp/reference.o" "$tmp/${f##*/}.o"
done
gcc -O3 -fopenmp tools/bench/oryon/nano.c "$tmp"/{gdp_wy,reflect,tiles}.o \
    "$nano"/{graph/gdp_wy,graph/reflect,tiles}.S -o "$tmp/nano"
echo 'cores kernel baseline_ns candidate_ns speedup'
for n in 6 7 8; do
    start=1
    if [[ $n == 8 ]]; then start=0; fi
    OMP_NUM_THREADS=$n taskset -c "$start-$((start+n-1))" "$tmp/nano"
done
cat "$scope/memory.swap.peak"
grep CmaFree /proc/meminfo
