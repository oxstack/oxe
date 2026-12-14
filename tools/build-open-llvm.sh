#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Host-native, Hexagon-only LLVM. Never merge a new build into an old compiler.
set -euo pipefail
rev=a5871cf9003edf4c738f8741a61ac33e64717f0a
prefix=$HOME/.local/opt/oxe-open-llvm-hexagon
if [[ -e $prefix ]]; then
    if "$prefix/bin/clang" --version | grep -F "$rev"; then
        for tool in llvm-mc llvm-objdump ld.lld; do
            [[ -x $prefix/bin/$tool ]] || { echo "Incomplete LLVM prefix $prefix" >&2; exit 1; }
        done
        exit 0
    fi
    echo "Existing $prefix does not match $rev. Move it aside before building." >&2
    exit 1
fi
mkdir -p "$(dirname "$prefix")"
work=$(mktemp -d "$prefix.build.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
src=$work/src
git init -q "$src"
git -C "$src" sparse-checkout init --cone
git -C "$src" sparse-checkout set llvm clang lld cmake third-party libc mlir libunwind
git -C "$src" remote add origin https://github.com/llvm/llvm-project.git
git -C "$src" fetch --filter=blob:none --depth=1 origin "$rev"
git -C "$src" checkout --detach "$rev"
cmake -G Ninja -S "$src/llvm" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$work/install" -DLLVM_TARGETS_TO_BUILD=Hexagon \
    '-DLLVM_ENABLE_PROJECTS=clang;lld' -DLLVM_PARALLEL_LINK_JOBS=1 \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DCLANG_ENABLE_STATIC_ANALYZER=OFF -DCLANG_ENABLE_ARCMT=OFF \
    -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_LIBXML2=OFF
cmake --build "$work/build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-3}" --target \
    install-clang install-clang-resource-headers install-lld install-llvm-mc install-llvm-objdump install-llvm-ar
"$work/install/bin/clang" --version | grep -F "$rev"
mv -T "$work/install" "$prefix"
