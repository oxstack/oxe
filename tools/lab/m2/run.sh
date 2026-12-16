#!/usr/bin/env bash
# Run at the repository root after a flash release build in a fresh target.
set -euo pipefail
lab=tools/lab/m2
target=${CARGO_TARGET_DIR:?set CARGO_TARGET_DIR to the release build location}
t=$target/m2-lab
mkdir -p "$t"
export TMPDIR="$t"
k=("$target"/release/build/kernels-sys-*/out)
q=("$target"/release/build/qwen4exp-*/out)
[[ ${#k[@]} == 1 && ${#q[@]} == 1 ]]
graph=crates/qwen4exp/csrc/flash_graph.cpp
git show e71461eda40000093c9227f09175dd5d035081d9:$graph |
    sed -n '/^void fg_q2_rows(/,/^}/p' >"$t/base.inc"
sed -n '/^\/\/ Native GGUF rows\./,/^void fg_q2_rows(/p' "$graph" | sed '$d' >"$t/rows.inc"
sed -n '/^void fg_q2_rows(/,/^}/p' "$graph" >>"$t/rows.inc"
sed 's/rows.inc/base.inc/' "$lab/loops.cpp" >"$t/base.cpp"
m2=(-O3 -ffp-contract=fast -mcpu=apple-m2)
graph_flags=(-DROWS -O3 -mcpu=oryon-1+rng+crc+nopauth+dotprod+i8mm+nosve+nosme)
g++ "${graph_flags[@]}" -Dfg_q2_rows=baseline \
    -c "$t/base.cpp" -o "$t/base.o"
g++ "${graph_flags[@]}" -I"$t" -c "$lab/loops.cpp" -o "$t/prod.o"
gfortran "${m2[@]}" -c "$lab/loops.f90" -o "$t/f.o"
gcc -mcpu=apple-m2 -c "$lab/dot.S" -o "$t/a.o"
v=vendor/ggml-subset
f=vendor/ggml-flash
u=$f/generated/upstream
for cc in gcc clang; do
    cxx=g++
    if [[ $cc == clang ]]; then cxx=clang++; fi
    flags=("${m2[@]}" -ffunction-sections -fdata-sections -DNDEBUG)
    "$cxx" "${m2[@]}" -Ddot_cpp=dot_$cc -Dfold_cpp=fold_$cc -c "$lab/loops.cpp" -o "$t/$cc-loops.o"
    "$cxx" "${m2[@]}" -DROWS -I"$t" -c "$lab/loops.cpp" -o "$t/$cc.o"
    "$cxx" "${flags[@]}" -DNO_ASM_KERNELS -I$v -I$v/generated \
        -c crates/kernels-sys/csrc/oxe_shim.cpp -o "$t/$cc-shim.o"
    "$cc" "${flags[@]}" -I$f -I$f/generated -I$u/include -I$u/src -I$u/src/ggml-cpu \
        -c $f/oxf_kernels.c -o "$t/$cc-iq.o"
done
for cc in gcc clang prod; do
    extra=()
    defs=(-DALTERNATIVES)
    if [[ $cc != prod ]]; then
        defs=()
        extra=("$t/$cc-shim.o" "$t/$cc-iq.o")
    fi
    g++ -O3 -mcpu=apple-m2 -ffp-contract=off "${defs[@]}" -c "$lab/bench.cpp" -o "$t/bench.o"
    g++ -Wl,--gc-sections "$t"/{bench,base,a,f,gcc-loops,clang-loops}.o "$t/$cc.o" "${extra[@]}" \
        -Wl,--start-group "$k"/*.a "$q/liboxf_flash.a" -Wl,--end-group -o "$t/$cc"
    objdump -d "$t/$cc" >"$t/$cc.dis"
done
for cc in gcc clang prod; do
    taskset -c 7 "$t/$cc" >"$t/$cc.txt"
done
for cc in clang gcc; do
    taskset -c 7 "$t/$cc" >"$t/$cc.repeat1.txt"
done
for cc in gcc clang; do
    taskset -c 7 "$t/$cc" >"$t/$cc.repeat2.txt"
done
