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
