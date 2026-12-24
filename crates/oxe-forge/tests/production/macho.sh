#!/usr/bin/env bash
# Cross-assemble without linking or requiring an SDK. Only the freestanding
# intrinsic headers and declarations used by the generated leaves are needed.
set -eu
cd "$(dirname "$0")/../../../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
mkdir "$d/include"
for h in math stdio stdlib string; do : >"$d/include/$h.h"; done
echo '#include <stdint.h>' >"$d/include/cstdint"
cat >"$d/include/assert.h" <<'HEADER'
#include <stddef.h>
#define assert(x) ((void)0)
#define memcpy __builtin_memcpy
#define memset __builtin_memset
HEADER
cat >"$d/cxx" <<'CXX'
#!/bin/sh
exec clang++ --target=arm64-apple-macos12 -ffreestanding -I"$(dirname "$0")/include" "$@"
CXX
chmod +x "$d/cxx"
rustc --edition=2021 crates/oxe-forge/tests/production/generate.rs -o "$d/gen"
CXX="$d/cxx" "$d/gen" "$d" apple-macho -ffp-contract=off
for f in dense forge forge_mm; do
    clang --target=arm64-apple-macos12 -mcpu=apple-m1 -c "$d/$f.S" -o "$d/$f.o"
    file "$d/$f.o" | grep 'Mach-O 64-bit arm64'
done
