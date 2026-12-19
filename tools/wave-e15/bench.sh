#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
q=crates/qwen4exp/csrc
u=vendor/ggml-flash/generated/upstream
flags=(-O3 -std=gnu11 -DNDEBUG -falign-functions=128 -ffunction-sections -ffp-contract=off -fno-fast-math
       -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme -DQWEN4_LUT4_ASM -DFG_WAVE4
       -I"$u/src" -I"$u/include" -I"$u/src/ggml-cpu")
for spec in pf_expert:iq2s pf_expert_down:iq4nl pf_expert_iq4xs:iq4xs; do
    src="$q/${spec%:*}.c"
    name=pf_expert_${spec#*:}_rows
    gcc "${flags[@]}" -c "$src" -o "$d/$name.o"
    objcopy -G "ref_$name" --redefine-sym "$name=ref_$name" "$d/$name.o" "$d/ref_$name.o"
    gcc "${flags[@]}" -DPF_UNPACK_ASM -c "$src" -o "$d/$name.o"
done
gcc "${flags[@]}" -c "$q/pf_unpack.S" -o "$d/unpack.o"
llvm-objdump -d "$d/unpack.o" > "$d/dis"
if grep -E '\b(sp|bl|blr)\b' "$d/dis" >&2; then exit 1; fi
gcc "${flags[@]}" -Wl,--gc-sections "$d"/*.o "$q/pf_kernels.c" "$q/wave11_prefill.S" \
    tools/wave-e15/bench.c -o "$d/bench"
nm "$d/bench" | grep -E ' ((ref_)?pf_expert_iq.*_rows|pf_unpack_.*)$' > "$d/addresses"
cat "$d/addresses" >&2
awk 'substr($1,length($1)-1) !~ /^(00|80)$/ {exit 1} END {if (NR != 9) exit 1}' "$d/addresses"
taskset -c 7 "$d/bench"
