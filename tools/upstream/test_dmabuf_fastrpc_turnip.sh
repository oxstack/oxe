#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/check.comp" <<'GLSL'
#version 450
layout(local_size_x = 64) in;
layout(binding = 0, std430) buffer Shared { uint data[]; };
// Each invocation owns a disjoint 1 KiB tile, including its checksum.
void main() {
    uint base = gl_GlobalInvocationID.x * 256u;
    uint h = 2166136261u;
    for (uint j = 0u; j < 255u; ++j) {
        uint v = data[base + j];
        h = (h ^ v) * 16777619u;
        data[base + j] = ~v;
    }
    data[base + 255u] = h;
}
GLSL
glslangValidator -V --target-env vulkan1.1 --vn check_spv -o "$tmp/check.h" "$tmp/check.comp"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -I"$tmp" test_dmabuf_fastrpc_turnip.c -lvulkan -o "$tmp/probe"
"$tmp/probe" "$@"
