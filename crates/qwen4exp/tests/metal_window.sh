#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/quants.o "$tmp"/grouped_source.h "$tmp"/metal_window; rmdir "$tmp"' EXIT
{
    echo 'R"moe(#include <metal_stdlib>
using namespace metal;
#define RESIDENT_PANEL 1
#define QWEN_GROUPED 1'
    cat crates/kernels-sys/csrc/apple_matrix.metal crates/qwen4exp/csrc/grouped.metal
    echo ')moe"'
} >"$tmp/grouped_source.h"
subset=vendor/ggml-subset
clang -O2 -I"$subset" -I"$subset/generated" -c "$subset/generated/quants_base.c" -o "$tmp/quants.o"
clang++ -std=c++17 -march=armv8.6-a+dotprod+i8mm -I"$subset" -I"$subset/generated" "$tmp/quants.o" \
    crates/qwen4exp/tests/metal_dense.mm -O2 -fobjc-arc -framework Foundation -framework Metal \
    -I"$tmp" -Icrates/qwen4exp/csrc -I"${OXF_GGML_PROD:-target/ggml-prod}/include" \
    crates/qwen4exp/tests/metal_window.mm -o "$tmp/metal_window"
"$tmp/metal_window"
