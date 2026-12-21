#!/usr/bin/env bash
# Run from the repository root on Linux ARM64. Pass bench for pinned ABBA.
set -euo pipefail
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
export CARGO_TARGET_DIR="$d/target"
for mode in off on; do
    flags=${CXXFLAGS:-}
    if [[ $mode == on ]]; then flags+=" -DKERNELS_SYS_REQUIRE_WIDE"; fi
    CXXFLAGS="$flags" OXE_ASM_KERNELS=$mode WIDE_SNAPSHOT="$d/$mode" \
        cargo test --locked --release -p kernels-sys --test vl_kbench wide_snapshot -- --ignored
    test -s "$d/$mode"
    if [[ ${1:-} == bench ]]; then
        # Resolve each shim's own leaves before hiding all but the public entry.
        lib=$(find "$d/target/release" -name liboxe_ggml_cpp.a -print -quit)
        ld -r --gc-sections -u oxe_vl_gemv "$lib" -o "$d/$mode.raw"
        objcopy --keep-global-symbol=oxe_vl_gemv "$d/$mode.raw" "$d/$mode.o"
        objcopy --redefine-sym "oxe_vl_gemv=wide_$mode" "$d/$mode.o"
    fi
done
cmp "$d/off" "$d/on"
echo "Bitwise match across $(wc -c <"$d/on") bytes"
if [[ ${1:-} == bench ]]; then
    g++ -O3 -std=c++20 -pthread -Wl,--gc-sections crates/kernels-sys/tests/tsunami_p.cpp \
        "$d/off.o" "$d/on.o" "$(dirname "$lib")/liboxe_wave2.a" -o "$d/bench"
    "$d/bench"
fi
