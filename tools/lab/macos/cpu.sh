#!/bin/bash
# Build the current release kernels. Requires libomp.
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=crates/kernels-sys/csrc
lab=tools/lab/apple_mlx
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
omp=$(brew --prefix libomp)
for variant in stock 0 64 128; do
    if [[ $variant == stock ]]; then
        cp "$src/oxe_wave14_head_dense.S" "$d/trial.S"
    else
        python3 "$lab/variant.py" "$variant" < "$src/oxe_wave14_head_dense.S" > "$d/trial.S"
    fi
    for mode in decode verify; do
        flags=(-DWAVE14_TRIAL)
        if [[ $mode == verify ]]; then flags+=(-DWAVE14_VERIFY); fi
        sed "s/oxe_w14_/${mode}${variant}_oxe_w14_/g" "$d/trial.S" > "$d/run.S"
        clang -I"$src" -march=armv8.6-a "${flags[@]}" -c "$d/run.S" -o "$d/$mode$variant.o"
    done
done
# Ask Cargo for this build's output directory. Multiple toolchains may coexist.
lib=$(cargo build --locked --release -p kernels-sys --message-format=json |
    python3 -c 'import json, sys
from pathlib import Path
dirs = [m["out_dir"] for m in map(json.loads, sys.stdin)
        if "out_dir" in m and (Path(m["out_dir"]) / "liboxe_wave2.a").is_file()]
if len(dirs) != 1:
    sys.exit("expected one assembly-enabled kernel archive")
print(dirs[0])')
flags=(-O3 -std=c++17 -Xpreprocessor -fopenmp -I"$omp/include" -L"$omp/lib" -lomp)
clang++ "${flags[@]}" "$lab/cpu.cpp" "$d"/*.o "$lib"/*.a -o "$d/cpu"
clang -O3 -ffp-contract=off -march=armv8.6-a -c crates/int8-gemm/csrc/i8g_kernels.c -o "$d/i8.o"
clang++ "${flags[@]}" tools/lab/macos/wide.cpp "$d/i8.o" -o "$d/wide"
for n in "$(sysctl -n hw.perflevel0.physicalcpu)" "$(sysctl -n hw.physicalcpu)"; do
    export OMP_NUM_THREADS=$n
    echo "$n workers"
    "$d/cpu"
    "$d/wide"
done
