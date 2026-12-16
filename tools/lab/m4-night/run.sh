#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src=../../../crates/kernels-sys/csrc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Move the two scale instructions into the dot stream, prefetch the next
# activation and low plane. Keep the same reduction and rounding order.
sed -e 's/oxe_plane_/trial_plane_/g' \
    -e '/^    sshll v6/d' -e '/^    ext v7/d' \
    -e '/^    sdot v24/a\
    sshll v6.4s, v7.4h, #0
' -e '/^    sdot v25/a\
    ext v7.16b, v7.16b, v7.16b, #8
' -e '/^    block 1/i\
    prfm pldl1strm, [x2, #320]\
    prfm pldl1strm, [x4, #64]
' "$src/oxe_plane_head_asm.S" > "$tmp/trial.S"
clang -march=armv9.2-a+sme2 -c tile.S -o "$tmp/tile.o"
clang++ -std=c++17 -march=armv8.6-a+i8mm+dotprod -O3 -I"$src" bench.cpp \
    "$src/oxe_plane_head_asm.S" "$tmp/trial.S" "$tmp/tile.o" \
    -framework Accelerate -o "$tmp/bench"
if [[ $# -gt 0 ]]; then otool -tvV "$tmp/bench" > "$1"; fi
"$tmp/bench"
