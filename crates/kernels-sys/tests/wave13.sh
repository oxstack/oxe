#!/usr/bin/env bash
# Compare the release shim with stack-free LDNP trials and a temporal control.
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
git archive 62292f7d4d97427df67f904b61823aa794938113 crates/kernels-sys/csrc | tar -x -C "$d"
src=crates/kernels-sys/csrc
v=vendor/ggml-subset
arch=-march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme
asm=(-DKERNELS_SYS_WAVE2 -DKERNELS_SYS_Q4K_ASM -DKERNELS_SYS_Q6K_ASM
     -DKERNELS_SYS_WAVE4_KV -DKERNELS_SYS_WAVE8_DOWN -DKERNELS_SYS_WAVE11 -DKERNELS_SYS_PLANE_ASM)
g++ "$arch" -O3 -DNDEBUG -fno-fast-math -ffunction-sections -fdata-sections -std=gnu++17 \
    -I"$v" -I"$v/generated" "${asm[@]}" -c "$d/$src/oxe_shim.cpp" -o "$d/ref.o"
gcc "$arch" "${asm[@]}" -DKERNELS_SYS_WAVE4 -c "$d/$src/oxe_wave2.S" -o "$d/ref-asm.o"
gcc "$arch" -DWAVE13_TEST -c "$src/oxe_wave13_ldnp.S" -o "$d/trial.o"
if objdump -d "$d/trial.o" | grep -E '\b(sp|bl|blr)\b'; then
    echo 'Unexpected stack access or call' >&2
    exit 1
fi
rustc --edition=2021 -O crates/kernels-sys/tests/wave13/runner.rs -o "$d/run" \
    -C link-arg="$d/ref.o" -C link-arg="$d/ref-asm.o" -C link-arg="$d/trial.o" \
    -C link-arg=-lstdc++ -C link-arg=-lc -C link-arg=-lm
taskset -c "${CPU:-7}" "$d/run" "$@"
