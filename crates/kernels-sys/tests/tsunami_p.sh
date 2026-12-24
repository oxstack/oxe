#!/usr/bin/env bash
# Run from the repository root on Linux ARM64. Pass bench for pinned ABBA.
set -euo pipefail
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
# Resolve the shim's own leaves before hiding all but the public entry.
extract_kernel() {
    local mode=$1 archive=$2
    ld -r --gc-sections -u oxe_vl_gemv "$archive" -o "$d/$mode.raw"
    objcopy --keep-global-symbol=oxe_vl_gemv "$d/$mode.raw" "$d/$mode.o"
    objcopy --redefine-sym "oxe_vl_gemv=wide_$mode" "$d/$mode.o"
}

build_benchmark() {
    g++ -O3 -std=c++20 -pthread -Wl,--gc-sections crates/kernels-sys/tests/tsunami_p.cpp \
        "$d/off.o" "$d/on.o" "$(dirname "$1")/liboxe_wave2.a" -o "$d/bench"
}

# compare takes baseline and candidate release archives (liboxe_ggml_cpp.a).
if [[ ${1:-} == compare ]]; then
    extract_kernel off "$2"
    extract_kernel on "$3"
    build_benchmark "$3"
    "$d/bench" shapes
    exit
fi
export CARGO_TARGET_DIR="$d/target"
for mode in off on; do
    flags=${CXXFLAGS:-}
    if [[ $mode == on ]]; then flags+=" -DKERNELS_SYS_REQUIRE_WIDE"; fi
    CXXFLAGS="$flags" OXE_ASM_KERNELS=$mode WIDE_SNAPSHOT="$d/$mode" \
        cargo test --locked --release -p kernels-sys --test vl_kbench -- --include-ignored wide_snapshot verify_native_panels
    test -s "$d/$mode"
    if [[ ${1:-} == bench ]]; then
        lib=$(find "$d/target/release" -name liboxe_ggml_cpp.a -print -quit)
        extract_kernel "$mode" "$lib"
    fi
done
cmp "$d/off" "$d/on"
echo "Bitwise match across $(wc -c <"$d/on") bytes"
if [[ ${1:-} == bench ]]; then
    build_benchmark "$lib"
    "$d/bench"
fi
