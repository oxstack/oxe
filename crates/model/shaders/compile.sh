#!/bin/sh
set -eu
cd "$(dirname "$0")"
for group in 6 8 16; do
    glslc --target-env=vulkan1.2 -O -DGQA="$group" gqa.comp -o "gqa$group.spv"
    spirv-val --target-env vulkan1.2 "gqa$group.spv"
done
glslc --target-env=vulkan1.2 -O -DGQA=16 -DMIXED gqa.comp -o gqa16_half.spv
spirv-val --target-env vulkan1.2 gqa16_half.spv
