#!/bin/bash
# Model-free tests of the production step shaders on Apple Silicon.
set -eu
cd "$(dirname "$0")/../../.."
tmp=$(mktemp -d)
trap 'rm -f "$tmp/quants.o" "$tmp/step_source.h" "$tmp/metal_step" "$tmp/step.metal" "$tmp/step.air"; rmdir "$tmp"' EXIT
{
    echo 'R"metal(#include <metal_stdlib>
using namespace metal;
#define RESIDENT_PANEL 1
#define QWEN_GROUPED 1
#define QWEN_STEP 1'
    cat crates/kernels-sys/csrc/apple_matrix.metal crates/qwen4exp/csrc/grouped.metal \
        crates/metal/src/gdn.metal crates/qwen4exp/csrc/{qsa,chain,step}.metal
    echo ')metal"'
} >"$tmp/step_source.h"
# Hosted runners may have the compiler but no exposed Metal device.
if xcrun --find metal >/dev/null 2>&1; then
    sed '1s/^R"metal(//;$d' "$tmp/step_source.h" >"$tmp/step.metal"
    xcrun -sdk macosx metal -std=metal3.2 -c "$tmp/step.metal" -o "$tmp/step.air"
fi
subset=vendor/ggml-subset
clang -O2 -I"$subset" -I"$subset/generated" -c "$subset/generated/quants_base.c" -o "$tmp/quants.o"
clang++ -std=c++17 -march=armv8.6-a+dotprod+i8mm -I"$subset" -I"$subset/generated" "$tmp/quants.o" -O2 -fobjc-arc -framework Foundation -framework Metal \
    -I"$tmp" crates/qwen4exp/tests/metal_step.mm -o "$tmp/metal_step"
"$tmp/metal_step"
