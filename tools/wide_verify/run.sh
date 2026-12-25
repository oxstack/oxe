#!/usr/bin/env bash
# Run from the repository root after cargo build --release -p kernels-sys.
set -euo pipefail
src=crates/kernels-sys/csrc
tmp=$(mktemp -d target/wide.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
out=$(dirname "$(find target/release/build -name liboxe_ggml_cpp.a -print -quit)")
baseline=bbdb118e738453710ca265f187de19c00cb30c8d
git show "$baseline:$src/oxe_vl.inc" >"$tmp/old.vl"
git show "$baseline:$src/oxe_vl_q80.inc" >"$tmp/old.inc"
cp "$src/oxe_vl.inc" "$tmp/new.vl"
cp "$src/oxe_vl_q80.inc" "$tmp/new.inc"
for impl in old new; do
    cat >"$tmp/$impl.cpp" <<CPP
#include <cstdio>
#define __ARM_FEATURE_MATMUL_INT8 1
#define M1_PACKED_TILES
#include "repack_subset.cpp"
#define OXE_VL_ONLY 80
#define oxe_vl_q80_nlanes ${impl}_dot
#include "$impl.inc.wrapper"
CPP
    sed "s/^#include \"oxe_vl_q80.inc\"/#include \"$impl.inc\"/" "$tmp/$impl.vl" >"$tmp/$impl.inc.wrapper"
    g++ -O3 -w -ffp-contract=off -march=armv8.2-a+dotprod+fp16 -include crates/apple-cpu/dotprod.h \
        -Ivendor/ggml-subset -Ivendor/ggml-subset/generated -I"$src" -c "$tmp/$impl.cpp" -o "$tmp/$impl.o"
    objdump -d "$tmp/$impl.o" >"$tmp/$impl.dis"
    grep -qw sdot "$tmp/$impl.dis"
    if grep -Eq '\b(smmla|ummla|usmmla|bfmmla|bfdot)\b' "$tmp/$impl.dis"; then
        echo "Unexpected matrix extension in DotProd kernel" >&2
        exit 1
    fi
    objcopy -G "${impl}_dot" "$tmp/$impl.o"
done
gcc -march=armv8.6-a -c tools/wide_verify/q80.S -o "$tmp/wide.o"
objdump -d "$tmp/wide.o" >"$tmp/wide.dis"
if grep -Eq '\b(sp|prfm)\b' "$tmp/wide.dis"; then
    echo "Unexpected stack access or prefetch in wide kernel" >&2
    exit 1
fi
g++ -O3 -march=armv8.6-a tools/wide_verify/bench.cpp "$tmp"/*.o \
    -Wl,--start-group "$out"/*.a -Wl,--end-group -o "$tmp/bench"
taskset -c "${1:-7}" "$tmp/bench"
