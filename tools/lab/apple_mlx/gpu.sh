#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
d=$(mktemp -d)
trap 'rm -r "$d"' EXIT
g++ -O3 -std=c++17 gpu.cpp -lvulkan -o "$d/gpu"
for bits in 4 8; do
    for m in 1 1024 2048 4096; do
        flags=(-DQ"$bits")
        if [[ $m == 1 ]]; then flags+=(-DMV); fi
        glslc --target-env=vulkan1.3 -O "${flags[@]}" fused.comp -o "$d/test.spv"
        spirv-val --target-env vulkan1.3 "$d/test.spv"
        "$d/gpu" "$m" "$bits" "$d/test.spv"
    done
done
echo 'Q4_K packed word variant'
glslc --target-env=vulkan1.3 -O -DQ4 -DMV -DPACKED fused.comp -o "$d/test.spv"
spirv-val --target-env vulkan1.3 "$d/test.spv"
"$d/gpu" 1 4 "$d/test.spv"
