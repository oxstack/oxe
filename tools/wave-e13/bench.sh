#!/usr/bin/env bash
# Linux ARM64, GCC. Columns are kernel, seed, pair, reference ns, assembly ns.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
q=crates/qwen4exp/csrc
k=crates/kernels-sys/csrc
up=vendor/ggml-subset/generated/upstream
arch=-march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme
flags=(-I. -O3 -falign-functions=128 -ffunction-sections)
for src in "$q"/{pf_dense_asm,mtp_screen_asm}.S "$k"/oxe_pfg_elem.S; do
    obj="$tmp/$(basename "$src").o"
    gcc "$arch" -c "$src" -o "$obj"
    llvm-objdump -d "$obj" > "$obj.dis"
    if grep -E '\bsp\b' "$obj.dis" >&2; then exit 1; fi
done
gcc "${flags[@]}" "$arch" -ffp-contract=off -c "$q/pf_kernels.c" -o "$tmp/ref.o"
g++ "${flags[@]}" "$arch" -std=gnu++17 -I"$up/src" -I"$up/src/ggml-cpu" -I"$up/include" \
    tools/wave-e13/prefill.cpp "$tmp"/{ref,pf_dense_asm.S,oxe_pfg_elem.S}.o -Wl,--gc-sections -o "$tmp/prefill"
g++ "${flags[@]}" -mcpu=oryon-1+rng+crc+nopauth+dotprod+i8mm+nosve+nosme -std=c++17 \
    tools/wave-e13/screen.cpp "$tmp/mtp_screen_asm.S.o" -o "$tmp/screen"
for exe in "$tmp"/{prefill,screen}; do
    nm "$exe" | grep -E ' (original|fg_mtp_screen4|pf_tile8x4_one|pf_q6k_decode_row|pf_dense_.*|oxe_pfg_elem|.*pg_mkILi.*)$' > "$tmp/addresses"
    awk 'substr($1,length($1)-1) !~ /^(00|80)$/ {exit 1}' "$tmp/addresses"
    cat "$tmp/addresses" >&2
    taskset -c "${1:-7}" "$exe"
done
