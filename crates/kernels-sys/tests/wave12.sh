#!/usr/bin/env bash
# Link both production shims into a single differential test executable.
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
case ${WAVE12_REF_ASM:-1} in
  0) defs=(-DNO_ASM_KERNELS) ;;
  1) defs=("${asm[@]}") ;;
  *) exit 2 ;;
esac
build_shim() {
    local dir=$1 name=$2
    shift 2
    g++ "$arch" -O3 -DNDEBUG -fno-fast-math -ffunction-sections -fdata-sections -std=gnu++17 \
        -I"$v" -I"$v/generated" "$@" -c "$dir/oxe_shim.cpp" -o "$d/$name.o"
    gcc "$arch" "$@" -DKERNELS_SYS_WAVE4 -c "$dir/oxe_wave2.S" -o "$d/$name-asm.o"
}
build_shim "$d/$src" ref "${defs[@]}"
build_shim "$src" new "${asm[@]}" -DKERNELS_SYS_WAVE12
gcc "$arch" -c "$src/oxe_wide_q5k.S" -o "$d/q5.o"
gcc "$arch" -c "$src/oxe_wave12_decode.S" -o "$d/decode.o"
# Bind each shim to its own assembly before hiding the new copy's other
# symbols. Both timed calls include the real activation setup and tails.
ld -r "$d/new.o" "$d/new-asm.o" "$d/decode.o" "$d/q5.o" -o "$d/combined.o"
objcopy --redefine-sym oxe_vl_q4k_1lane=trial_q4 --keep-global-symbol=trial_q4 \
        --redefine-sym oxe_vl_q6k_1lane=trial_q6 --keep-global-symbol=trial_q6 \
        --redefine-sym oxe_vl_q80_1lane=trial_q8 --keep-global-symbol=trial_q8 \
        "$d/combined.o" "$d/trial.o"
rustc --edition=2021 -O crates/kernels-sys/tests/wave12/main.rs -o "$d/run" \
    -C link-arg="$d/ref.o" -C link-arg="$d/ref-asm.o" -C link-arg="$d/trial.o" \
    -C link-arg=-lstdc++ -C link-arg=-lc -C link-arg=-lm
taskset -c "${CPU:-7}" "$d/run" "$@"
