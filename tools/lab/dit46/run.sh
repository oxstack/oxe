#!/usr/bin/env bash
# M2 CPU numbering, one Vulkan device, and a 32-lane compute subgroup.
set -euo pipefail
cd "$(dirname "$0")"
src=$PWD
if (( $(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) < 2097152 )); then
    echo "Need 2 GiB available for the 128-channel convolution benchmark" >&2
    exit 1
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export CARGO_TARGET_DIR="$work/target"
cargo build --release --locked -p kernels-sys
gcc -O3 -ffp-contract=off -march=armv8.6-a+bf16+i8mm -c \
    ../../../crates/int8-gemm/csrc/i8g_kernels.c -o "$work/i.o"
gcc -O3 -march=armv8.6-a+fp16fml -c ../../../crates/int8-gemm/csrc/i8g_fattn.c -o "$work/f.o"
g++ -O3 -march=armv8.6-a+bf16+i8mm -fopenmp cpu.cpp tile.S "$work/i.o" "$work/f.o" \
    -Wl,--start-group "$CARGO_TARGET_DIR"/release/build/kernels-sys-*/out/*.a \
    -Wl,--end-group -o "$work/cpu"
g++ -std=c++20 -O3 gpu.cpp -lvulkan -o "$work/gpu"
cd "$work"
for op in fp16 fp32 dit16 dit32 attn sub sub256 conv ada norm qkrope rope3; do
    case $op in
        fp16|dit16) flags=(-DHALF -DGEMM) ;;
        fp32|dit32) flags=(-DGEMM) ;;
        sub256) flags=(-DSUB -DWIDE) ;;
        *) flags=("-D${op^^}") ;;
    esac
    glslc -O --target-env=vulkan1.2 "${flags[@]}" "$src/lab.comp" -o "$op.spv"
done
echo device,op,size,run,ms,gops_or_GBs
./gpu
for t in 4 8; do
    export OMP_NUM_THREADS=$t OMP_PROC_BIND=true OMP_PLACES="{$((8-t))}:$t:1"
    ./cpu
    ./cpu integer
    ./cpu flash
    ./cpu conv
done
