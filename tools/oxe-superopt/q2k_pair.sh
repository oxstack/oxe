#!/usr/bin/env bash
# Run from a checkout containing both revisions. Pin the caller with taskset.
set -eu
cd "$(git rev-parse --show-toplevel)"
mkdir -p target
work=$(mktemp -d target/q2k.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
src=crates/kernels-sys/csrc
kernel=oxe_dspark_q2k_8x8_7lane
git show "${1:-cc4c0a9e}:$src/$kernel.S" >"$work/baseline.inc"
cp "$src/$kernel.S" "$work/candidate.inc"
for version in baseline candidate; do
    # Keep production entry, return and platform symbol macros.
    sed '/^\.macro finish /,/^\.endm/ { /^\.endm/q; }' "$src/oxe_wave2.S" >"$work/$version.S"
    sed "s/$kernel/$version/g" "$work/$version.inc" >>"$work/$version.S"
    echo '#endif' >>"$work/$version.S"
done
cc -O3 -march=armv8.6-a+i8mm+fp16 -DKERNELS_SYS_WAVE2 -I"$src" \
    tools/oxe-superopt/q2k_pair.c "$work"/*.S -o "$work/compare"
"$work/compare"
