#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
lab=tools/lab/m4-night
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive e71461ed crates/kernels-sys/csrc | tar -x -C "$tmp"
src=$tmp/crates/kernels-sys/csrc
for arm in base trial; do
    if [[ $arm == trial ]]; then
        (cd "$tmp" && git apply -) < "$lab/experts.patch"
    fi
    clang++ -std=gnu++17 -O3 -DNDEBUG -ffp-contract=off -march=armv8.6-a+i8mm+dotprod \
        -DKERNELS_SYS_WAVE2 -DKERNELS_SYS_WAVE4 -DKERNELS_SYS_WAVE4_KV \
        -DKERNELS_SYS_Q4K_ASM -DKERNELS_SYS_Q6K_ASM \
        -I"$src" -Ivendor/ggml-subset -Ivendor/ggml-subset/generated \
        "$lab/expert.cpp" "$src/oxe_wave2.S" "$src/oxe_wave4_kv_quant.S" \
        -Wl,-dead_strip -o "$tmp/$arm"
done
for arm in base trial trial base base trial; do
    echo "$arm" >&2
    "$tmp/$arm" > "$tmp/$arm.bin"
    if [[ ! -e "$tmp/ref" ]]; then cp "$tmp/$arm.bin" "$tmp/ref"; fi
    cmp "$tmp/ref" "$tmp/$arm.bin"
done
shasum -a 256 < "$tmp/base.bin"
