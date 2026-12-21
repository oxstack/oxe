#!/usr/bin/env bash
# Run from repository root on Linux ARM64. Compare every output bit between builds.
set -euo pipefail
export CARGO_BUILD_JOBS=4
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
for mode in off on; do
    OXE_ASM_KERNELS=$mode OXE_W14_RANGE=on cargo test --locked -p kernels-sys --lib portable_snapshot \
        -- --ignored --nocapture | sed -n 's/^.*bits \(\[.*\]\)$/\1/p' >"$d/$mode"
    test -s "$d/$mode"
done
cmp "$d/off" "$d/on"
c++ -O2 -std=c++17 -march=native crates/kernels-sys/tests/plane_mapping.cpp -o "$d/plane"
"$d/plane"
src=crates/kernels-sys/csrc
c++ -O3 -std=c++17 -march=armv8.6-a+dotprod+fp16 -DKERNELS_SYS_PLANE_ASM -DKERNELS_SYS_PLANE3 \
    crates/kernels-sys/tests/plane3.cpp "$src/oxe_plane_head3_arm64.S" \
    "$src/oxe_plane_head_asm.S" "$src/oxe_wave12_decode.S" "$src/oxe_wave14_head_dense.S" -o "$d/plane3"
"$d/plane3" "$@"
