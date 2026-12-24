#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../../.."
export CXX=${CXX:-aarch64-linux-gnu-g++}
cc=${CC:-aarch64-linux-gnu-gcc}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
test=crates/oxe-forge/tests/production
v=vendor/ggml-subset
rustc --edition=2021 "$test/generate.rs" -o "$dir/gen"
profile=${1:-oryon}
contract=-ffp-contract=off
if [[ $profile == oryon ]] && ! "$CXX" --version | grep -qi clang; then
    contract=-ffp-contract=fast
fi
"$dir/gen" "$dir" "$profile" "$contract"
# Exercise the Apple prefetch profile with ELF symbol spelling on Linux.
if [[ $profile == apple ]]; then
    sed -i 's/_forge_/forge_/g' "$dir/dense.S"
fi
flags=(-O3 -DNDEBUG "$contract" -march=armv8.2-a+dotprod -I"$v" -I"$v/generated")
"$CXX" "${flags[@]}" -ffunction-sections -c "$v/generated/repack_subset.cpp" -o "$dir/ref.o"
{ head -n 21 crates/kernels-sys/csrc/prefill_glue.S; cat crates/kernels-sys/csrc/oxe_wave6_dense.S; } > "$dir/ref.S"
sed -n '2,/^w7_kernel oxe_w7_q4_m2_dot/{ /^w7_kernel oxe_w7_q4_m2_dot/!p; }' crates/kernels-sys/csrc/oxe_wave7.S >> "$dir/ref.S"
echo "w7_kernel oxe_w7_single,6,1,0" >> "$dir/ref.S"
"$cc" "${flags[@]}" -static -Wl,--gc-sections "$test/check.c" "$dir"/*.S "$dir/ref.o" -lm -o "$dir/check"
"${QEMU:-qemu-aarch64}" -cpu max "$dir/check"
