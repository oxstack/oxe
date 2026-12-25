#!/usr/bin/env bash
# Run at the repo root. Set SYSROOT, GCC_ROOT, QEMU and LD64 as needed.
set -euo pipefail
mkdir -p target
tmp=$(mktemp -d target/round8.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
export TMPDIR=$PWD/$tmp
cc=aarch64-linux-gnu-gcc
sysroot=${SYSROOT:-$($cc -print-sysroot)}
clang=(clang --target=aarch64-linux-gnu --sysroot="$sysroot")
if [[ -n ${GCC_ROOT:-} ]]; then clang+=(--gcc-toolchain="$GCC_ROOT"); fi
lld=("${LD64:-ld64.lld}")
if [[ -z ${LD64:-} ]] && ! command -v ld64.lld >/dev/null; then
    host=$(rustc -vV | awk '/^host:/ {print $2}')
    lld=("$(rustc --print sysroot)/lib/rustlib/$host/bin/rust-lld" -flavor darwin)
fi
# The STQ global_asm! block and Wave 2 include their dependent macros.
cat crates/nemoexp/csrc/oxe_stq{,_rows,_wide,_verify}_arm64.S >"$tmp/stq.S"
sources=(
    crates/int8-gemm/csrc/i8g_tiles.S
    crates/kernels-sys/csrc/oxe_{minicpm5_down,oxq3p_arm64,q4k_narrow,wave2,wave11_prefill,wave12_decode,wave13_ldnp,wide_q4k,wide_q6k}.S
    "$tmp/stq.S" crates/nemoexp/csrc/oxe_vq_arm64.S
    crates/nemoexp/src/graph/{dsa,gdp_wy,qk,reflect}.S
    crates/nemoexp/src/{e4m3,fp8_batch,mxfp4_decode,mxfp4_fp16,native16,q4,q4_sparse,q5_batch,q5_planes,quant32,tiles}.S
    crates/oxq2h/csrc/oxq2h{,_trellis,_vq,_vq_panel}_arm64.S
    crates/qwen4exp/csrc/{pf_dense_asm,pf_lut4,qsa_decode}.S
)
arch=-march=armv8.6-a+i8mm+fp16fml
for f in "${sources[@]}"; do
    obj=$tmp/$(basename "$f")
    "$cc" -Wa,--fatal-warnings "$arch" -DKERNELS_SYS_WAVE2 -DKERNELS_SYS_WAVE4 -DKERNELS_SYS_WAVE4_KV -c "$f" -o "$obj.gcc.o"
    "${clang[@]}" -Werror "$arch" -DKERNELS_SYS_WAVE2 -DKERNELS_SYS_WAVE4 -DKERNELS_SYS_WAVE4_KV -c "$f" -o "$obj.clang.o"
    for tool in gcc clang; do
        aarch64-linux-gnu-objcopy -O binary -j .text "$obj.$tool.o" "$obj.$tool.text"
    done
    # Validate the emitted instructions before linking either ELF build.
    cmp "$obj.gcc.text" "$obj.clang.text"
    clang --target=arm64-apple-macos15 -Werror -Wa,-defsym,OXE_DARWIN=1 "$arch" -DKERNELS_SYS_WAVE2 -DKERNELS_SYS_WAVE4 -DKERNELS_SYS_WAVE4_KV -c "$f" -o "$obj.mac.o"
done
"${lld[@]}" -arch arm64 -platform_version macos 15.0 15.0 -fatal_warnings -U _oxe_w10_lanes -U _oxe_ggml_cpp_v86_oxe_w8_down2 -dylib "$tmp"/*.mac.o -o "$tmp/check.dylib"
echo "${#sources[@]} assembly units per toolchain"
for tool in gcc clang; do
    compiler=("$cc")
    if [[ $tool == clang ]]; then compiler=("${clang[@]}"); fi
    "${compiler[@]}" -O3 -Wall -Werror -ffp-contract=off "$arch" -c tools/lab/round8/parity.c -o "$tmp/ref.o"
    aarch64-linux-gnu-ld -r --fatal-warnings "$tmp"/*."$tool".o -o "$tmp/all.o"
    "$cc" -Wl,--fatal-warnings "$tmp/ref.o" "$tmp"/{i8g_tiles,gdp_wy,reflect,quant32,tiles,qsa_decode}.S."$tool".o -lm -o "$tmp/parity"
    "${QEMU:-qemu-aarch64}" -cpu max -L "$sysroot" "$tmp/parity"
done
