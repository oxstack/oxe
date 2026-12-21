#!/usr/bin/env bash
# Native: CPU=0 REPS=30 ./asm_wave4_oryon.sh native
# Cross: ARM=/path/to/arm-gnu-toolchain QEMU=qemu-aarch64-static ./asm_wave4_oryon.sh cross
set -euo pipefail
cd "$(dirname "$0")/.."
d=${OUT:-$(mktemp -d)}
mkdir -p "$d"
echo "Results in $d"
case ${1:-} in
    native)
        [[ $(uname -m) == aarch64 ]] || exit 2
        run=(taskset -c "${CPU:-0}")
        triple= ;;
    cross)
        export PATH="${ARM:?}/bin:$PATH"
        triple=${TRIPLE:-aarch64-none-linux-gnu}-
        run=("${QEMU:-qemu-aarch64}" -cpu max) ;;
    *) echo "usage: $0 native|cross" >&2; exit 2 ;;
esac
v=../../vendor/ggml-subset
flags=(-O3 -DNDEBUG -fno-fast-math -ffunction-sections -fdata-sections
       -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme
       -I"$v" -I"$v/generated" -I"$v/generated/upstream"/{src,src/ggml-cpu,include})
cpp=("${triple}g++" "${flags[@]}" -std=gnu++17)
build() {
    local mode=$1 p=$d/$1
    local defs=(-DNO_ASM_KERNELS)
    if [[ $mode == on ]]; then
        defs=(-DFG_WAVE4 -DKERNELS_SYS_WAVE2 -DKERNELS_SYS_Q4K_ASM -DKERNELS_SYS_Q6K_ASM)
    fi
    "${cpp[@]}" "${defs[@]}" -c csrc/oxe_shim.cpp -o "$p.shim.o"
    "${cpp[@]}" "${defs[@]}" -c csrc/oxe_ops.cpp -o "$p.ops.o"
    "${triple}gcc" "${flags[@]}" "${defs[@]}" -c csrc/oxe_wave2.S -o "$p.asm.o"
    "${cpp[@]}" "${defs[@]}" -c tests/asm_wave4_v.cpp -o "$p-v.o"
    local q=../qwen4exp/csrc
    "${triple}gcc" -I../../vendor/ggml-flash/generated/upstream/src "${flags[@]}" "${defs[@]}" \
        -ffp-contract=off -c "$q/pf_expert_iq4xs.c" -o "$p-iq.o"
    local iq=("$p-iq.o")
    if [[ $mode == on ]]; then
        "${triple}gcc" "${flags[@]}" -c "$q/iq4xs_decode.S" -o "$p-iqasm.o"
        iq+=("$p-iqasm.o")
    fi
    "${triple}g++" -static -Wl,--gc-sections "$p-v.o" "${iq[@]}" -o "$p-v"
    "${triple}objdump" -dC "$p".{asm,ops,shim}.o "$p-v.o" "${iq[@]}" > "$p.dis"
    if [[ $mode == on ]]; then
        "${triple}objdump" -d "$p.asm.o" > "$p.leaves"
        python3 tests/asm_wave4_audit.py --check "$p.dis" > "$p.loops"
        if grep -E '\b(w?sp|x29|bl|blr)\b' "$p.leaves"; then exit 1; fi
    fi
}
"${triple}gcc" "${flags[@]}" -c csrc/oxe_wide_q5k.S -o "$d/q5.o"
build off & off=$!
build on & on=$!
"${cpp[@]}" -c "$v/generated/upstream/src/ggml-cpu/vec.cpp" -o "$d/vec.o"
"${cpp[@]}" -c tests/asm_tsunami_a.cpp -o "$d/gemv.o"
"${cpp[@]}" -c tests/asm_wave4_oryon.cpp -o "$d/attn.o"
wait "$off"
wait "$on"
for mode in off on; do
    for test in gemv attn; do
        "${triple}g++" -static -Wl,--gc-sections "$d/$test.o" "$d/$mode".{asm,ops,shim}.o "$d/vec.o" "$d/q5.o" -o "$d/$mode-$test"
    done
    {
        for t in 4 6 80; do "${run[@]}" "$d/$mode-gemv" "$t"; done
        "${run[@]}" "$d/$mode-attn"
        "${run[@]}" "$d/$mode-v"
    } > "$d/$mode.bin"
done
test "$(wc -c <"$d/off.bin")" -eq 7626960
cmp "$d/off.bin" "$d/on.bin"
echo "Bitwise match across $(wc -c <"$d/on.bin") bytes"
if [[ $1 == native ]]; then
    first=1
    for mode in off on on off; do
        echo "$mode" >&2
        # Include the actual timed shapes in the differential. Output
        # serialization happens after each timer stops.
        {
            for t in 4 6 80; do
                for m in {1..16}; do
                    "${run[@]}" "$d/$mode-gemv" "$t" "$m" "${REPS:-20}"
                done
            done
            "${run[@]}" "$d/$mode-attn" "${ATTN_REPS:-${REPS:-20}}"
            "${run[@]}" "$d/$mode-v" "${REPS:-20}"
        } > "$d/$mode.timed"
        if (( ! first )); then
            cmp "$d/reference.timed" "$d/$mode.timed"
        else
            mv "$d/$mode.timed" "$d/reference.timed"
            first=0
        fi
    done
    echo "Timed shapes matched across $(wc -c <"$d/reference.timed") bytes"
fi
