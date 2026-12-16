#!/bin/bash
set -euo pipefail
# Run at repository root after building kernels-sys in release mode.
out=${1:?pass the release kernels-sys build output directory}
lab=tools/lab/m4-panels
tmp=$(mktemp -d)
trap 'for file in "$tmp"/*; do if test -f "$file"; then rm "$file"; fi; done; rmdir "$tmp"' EXIT
export MACOSX_DEPLOYMENT_TARGET=15.0
clang -march=armv9.2-a+sme2 -c crates/kernels-sys/csrc/lab_q80.S -o "$tmp/q.o"
clang -O3 -march=armv9.2-a+sme2 -c "$lab/za.c" -o "$tmp/za.o"
clang++ -std=c++17 -O3 -mcpu=apple-m1 "$lab/bench.cpp" "$tmp/"*.o \
    "$out/"*.a -Wl,-dead_strip -framework Metal -framework Foundation -o "$tmp/bench"
"$tmp/bench"
