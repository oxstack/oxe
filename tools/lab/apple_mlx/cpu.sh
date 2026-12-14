#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
lab=tools/lab/apple_mlx
src=crates/kernels-sys/csrc/oxe_wave14_head_dense.S
d=$(mktemp -d)
trap 'rm -r "$d"' EXIT
cargo build --release --locked -p kernels-sys
for s in stock 0 64 128; do
    if [[ $s == stock ]]; then
        cp "$src" "$d/test.S"
    else
        python3 "$lab/variant.py" "$s" < "$src" > "$d/test.S"
    fi
    for mode in decode verify; do
        flags=(-DWAVE14_TRIAL)
        if [[ $mode == verify ]]; then flags+=(-DWAVE14_VERIFY); fi
        gcc -I"$(dirname "$src")" -march=armv8.6-a+nosve "${flags[@]}" -c "$d/test.S" -o "$d/tmp"
        objcopy --prefix-symbols="${mode}${s}_" "$d/tmp" "$d/$mode$s.o"
    done
done
lib=$(find target/release/build/kernels-sys-*/out -name liboxe_wave2.a -printf '%T@ %h\n' | sort -nr | head -1 | cut -d' ' -f2-)
g++ -O3 -std=c++17 -fopenmp "$lab/cpu.cpp" "$d"/*.o -Wl,--start-group "$lib"/*.a -Wl,--end-group -o "$d/cpu"
OMP_PLACES='{4},{5},{6},{7}' OMP_PROC_BIND=true OMP_NUM_THREADS=4 "$d/cpu"
