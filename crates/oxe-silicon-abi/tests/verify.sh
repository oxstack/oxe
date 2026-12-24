#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
flags=(-O3 -std=c99 -D_POSIX_C_SOURCE=200809L -ffp-contract=off -Iinclude src/oxe_silicon_burst_engine.c tests/burst.c -pthread -lm)
cc "${flags[@]}" -o "$dir/native"
"$dir/native"
"${ARM_CC:-aarch64-linux-gnu-gcc}" -static "${flags[@]}" -o "$dir/arm"
"${QEMU:-qemu-aarch64}" -cpu max "$dir/arm"
