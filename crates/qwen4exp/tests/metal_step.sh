#!/bin/bash
# Model-free tests of the production step shaders on Apple Silicon.
set -eu
cd "$(dirname "$0")/../../.."
tmp=$(mktemp -d)
trap 'rm -f "$tmp/quants.o" "$tmp/step_source.h" "$tmp/metal_step"; rmdir "$tmp"' EXIT
{
    echo 'R"metal(#include <metal_stdlib>
using namespace metal;
#define RESIDENT_PANEL 1
#define QWEN_GROUPED 1
#define QWEN_STEP 1'
    cat crates/kernels-sys/csrc/apple_matrix.metal crates/qwen4exp/csrc/grouped.metal \
        crates/metal/src/gdn.metal crates/qwen4exp/csrc/{qsa,chain,step}.metal
    cat crates/qwen4exp/csrc/planes.metal
    echo ')metal"'
} >"$tmp/step_source.h"
subset=vendor/ggml-subset
clang -O2 -I"$subset" -I"$subset/generated" -c "$subset/generated/quants_base.c" -o "$tmp/quants.o"
clang++ -std=c++17 -march=armv8.6-a+dotprod+i8mm -I"$subset" -I"$subset/generated" "$tmp/quants.o" -O2 -fobjc-arc -framework Foundation -framework Metal \
    -I"$tmp" crates/qwen4exp/tests/metal_step.mm -o "$tmp/metal_step"
"$tmp/metal_step" "$@"
