#!/usr/bin/env bash
# Native Linux ARM64. CPU=7 bash crates/kernels-sys/tests/asm_wave6.sh
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -m) == aarch64 ]]
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cpu=${CPU:-7}
export CARGO_TARGET_DIR="$scratch/target"
for mode in off on; do
    export OXE_ASM_KERNELS=$mode
    export WAVE5_SNAPSHOT="$scratch/$mode-5" WAVE6_SNAPSHOT="$scratch/$mode-6"
    cargo test --locked --release --test wave5 cross_build -- --ignored --nocapture
    cargo test --locked --release --test wave6 parity -- --nocapture
    unset WAVE5_SNAPSHOT WAVE6_SNAPSHOT
    echo "OXE_ASM_KERNELS=$mode"
    taskset -c "$cpu" cargo test --locked --release --test wave5 speed -- --ignored --nocapture --test-threads=1
    taskset -c "$cpu" cargo test --locked --release --test wave6 bench -- --ignored --nocapture
done
for t in 5 6; do
    cmp "$scratch/off-$t" "$scratch/on-$t"
    sha256sum "$scratch/on-$t"
done
prod=${OXF_GGML_PROD:-$HOME/.cache/local-ai/snapdragon-engine/ggml-prod}
g++ -O3 -DNDEBUG -std=c++17 -mcpu=oryon-1+rng+crc+nopauth+dotprod+i8mm+nosve+nosme \
    -fopenmp -I"$prod/include" tests/asm_wave6_qwen.cpp csrc/oxe_wave6_qwen.S \
    "$prod/lib/libggml-base.a" -o "$scratch/qwen"
taskset -c "$cpu" "$scratch/qwen"
# Audit the actual linked leaves, including the graph-only code.
shopt -s nullglob
objects=("$CARGO_TARGET_DIR"/release/build/kernels-sys{-,/}*/out/*wave*.o)
(( ${#objects[@]} > 0 ))
objdump -d "${objects[@]}" "$scratch/qwen" |
    awk '/^[0-9a-f]+ <.*>:/ { show = /<oxe_w6_/ } show' > "$scratch/leaves"
grep '^.*<oxe_w6_.*>:$' "$scratch/leaves"
if grep -E '\b(w?sp|x29|bl|blr)\b' "$scratch/leaves"; then exit 1; fi
