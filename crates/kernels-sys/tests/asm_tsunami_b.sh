#!/usr/bin/env bash
# From any directory, run with GCC or Clang, natively or under qemu-user.
set -euo pipefail
cd "$(dirname "$0")"
dir=${OUT:-$(mktemp -d)}
mkdir -p "$dir"
echo "Build and disassembly in $dir"
vendor=../../../vendor/ggml-subset
u=$vendor/generated/upstream
flags=(-O3 -DNDEBUG -fno-fast-math -std=gnu++17 -ffunction-sections -fdata-sections
       "-march=${ARCH:-armv8.4-a+i8mm+dotprod+fp16}" -DKERNELS_SYS_Q4K_ASM -DKERNELS_SYS_Q6K_ASM)
read -ra compiler <<< "${CXX:-g++}"
read -ra runner <<< "${RUNNER:-}"
"${compiler[@]}" "${flags[@]}" -c ../csrc/oxe_wide_q5k.S -o "$dir/q5.o"
for variant in ref asm; do
    opts=()
    if [[ $variant == ref ]]; then opts=(-DNO_ASM_KERNELS); fi
    exe=$dir/$variant
    "${compiler[@]}" "${flags[@]}" "${opts[@]}" -I"$vendor" -I"$vendor/generated" -I../csrc \
        -c ../csrc/oxe_shim.cpp -o "$exe.shim.o"
    "${compiler[@]}" "${flags[@]}" "${opts[@]}" -I"$u/src" -I"$u/src/ggml-cpu" -I"$u/include" \
        -c asm_tsunami_b.cpp -o "$exe.test.o"
    for src in ../csrc/oxe_ops.cpp "$u/src/ggml-cpu/vec.cpp"; do
        "${compiler[@]}" "${flags[@]}" "${opts[@]}" -I"$u/src" -I"$u/src/ggml-cpu" -I"$u/include" \
            -c "$src" -o "$exe.$(basename "$src" .cpp).o"
    done
    "${LINK:-${compiler[0]}}" -static -no-pie -Wl,--gc-sections "$exe.test.o" "$exe.shim.o" "$exe.oxe_ops.o" "$exe.vec.o" "$dir/q5.o" -o "$exe"
    "${OBJDUMP:-objdump}" -Cd "$exe" > "$exe.dump"
    "${runner[@]}" "$exe" > "$exe.bin"
done
cmp "$dir/ref.bin" "$dir/asm.bin"
echo "Bitwise match ($(wc -c < "$dir/asm.bin") bytes)"
if [[ ${1:-} == bench ]]; then
    for variant in ref asm asm ref; do
        echo "$variant"
        "${runner[@]}" "$dir/$variant" bench
    done
fi
