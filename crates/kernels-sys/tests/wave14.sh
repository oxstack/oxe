#!/usr/bin/env bash
# Build the pinned production shim separately from the candidate leaves.
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
git archive 371b6a4a8e1e183e568905847b7f3dfea3d9c629 crates/kernels-sys/csrc | tar -x -C "$d"
src=crates/kernels-sys/csrc
v=vendor/ggml-subset
arch=-march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme
asm=(-DKERNELS_SYS_WAVE12 -DKERNELS_SYS_WAVE2 -DKERNELS_SYS_Q4K_ASM -DKERNELS_SYS_Q6K_ASM
     -DKERNELS_SYS_WAVE4_KV -DKERNELS_SYS_WAVE8_DOWN -DKERNELS_SYS_WAVE11 -DKERNELS_SYS_PLANE_ASM)
g++ "$arch" -O3 -DNDEBUG -fno-fast-math -ffunction-sections -fdata-sections -std=gnu++17 \
    -I"$v" -I"$v/generated" "${asm[@]}" -c "$d/$src/oxe_shim.cpp" -o "$d/ref.o"
gcc "$arch" "${asm[@]}" -DKERNELS_SYS_WAVE4 -c "$d/$src/oxe_wave2.S" -o "$d/ref-asm.o"
gcc "$arch" -DWAVE14_TRIAL -c "$src/oxe_wave14_head_dense.S" -o "$d/trial.o"
gcc "$arch" -DWAVE14_TRIAL -DWAVE14_VERIFY -c "$src/oxe_wave14_head_dense.S" -o "$d/verify.o"
objcopy --prefix-symbols=wide_ "$d/verify.o"
gcc "$arch" -c "$d/$src/oxe_wave12_decode.S" -o "$d/base.o"
gcc "$arch" -c "$d/$src/oxe_wave8_down.S" -o "$d/down.o"
if objdump -d "$d/trial.o" "$d/verify.o" | grep -E '\b(sp|bl|blr)\b'; then
    echo 'Unexpected stack access or call' >&2
    exit 1
fi
rustc --edition=2021 -O crates/kernels-sys/tests/wave14/runner.rs -o "$d/run" \
    -C link-arg="$d/down.o" -C link-arg="$d/base.o" -C link-arg="$d/ref.o" -C link-arg="$d/ref-asm.o" -C link-arg="$d/trial.o" \
    -C link-arg="$d/verify.o" -C link-arg=-lstdc++ -C link-arg=-lc -C link-arg=-lm
taskset -c "${CPU:-7}" "$d/run" "$@"
