#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Native Linux build, using a Hexagon-enabled upstream LLVM installation.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
bin=$HOME/.local/opt/oxe-open-llvm-hexagon/bin
out=
lab=0
while (($#)); do
    case $1 in
        --llvm-bin) bin=${2:?missing LLVM bin directory}; shift 2 ;;
        --out) out=${2:?missing output directory}; shift 2 ;;
        --jit-lab) lab=1; shift ;;
        -h|--help) echo "Usage: $0 [--llvm-bin DIR] [--jit-lab] --out DIR"; exit ;;
        *) echo "Unknown argument $1" >&2; exit 2 ;;
    esac
done
: "${out:?pass --out DIR}"
for tool in clang llvm-mc llvm-objdump ld.lld; do
    [[ -x $bin/$tool ]] || { echo "Missing $bin/$tool" >&2; exit 1; }
done
unset CPATH C_INCLUDE_PATH COMPILER_PATH
mkdir -p "$out"
work=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
abi=$here/open_abi
# There is no __stack_chk_guard / __stack_chk_fail in the v73 import contract.
cc=("$bin/clang" -target hexagon-unknown-elf -mv73 -mhvx -mhvx-length=128B -mhmx
    -O2 -fno-strict-aliasing -fPIC -G0 -std=gnu11 -fvisibility=hidden -DNDEBUG -fno-stack-protector -ffreestanding -nostdinc
    -isystem "$("$bin/clang" -print-resource-dir)/include"
    -I"$work" -I"$abi" -I"$here" -I"$here/ggml" -I"$here/../common")
if ((lab)); then cc+=(-DOXN_JIT_LAB); fi
# Resolve existing include names only within this private build.
redirect_headers() {
    local target=$1 name
    shift
    for name in "$@"; do
        printf '#include "%s.h"\n' "$target" >"$work/$name.h"
    done
}
redirect_headers runtime math stdio stdlib string assert AEEStdErr HAP_farf HAP_mem HAP_perf
redirect_headers threads qurt qurt_hvx qurt_memory
redirect_headers resources HAP_compute_res HAP_power
mc=("$bin/llvm-mc" -triple=hexagon -mcpu=hexagonv73 -mattr=+hvxv73,+hvx-length128b,+hmx -filetype=obj)
# Check register fields as well as opcodes. The linked audit separately checks
# every integer activation has an adjacent weight in the same packet.
cat >"$work/packet.s" <<'ASM'
.text
mxclracc
{ activation.ub = mxmem(r31, r0):deep
  weight.b = mxmem(r1, r30) }
mxmem(r28, r3):after:retain.ub = acc
mxmem(r5, r6):after.ub = acc
mxmem(r7, r8):after.uh = acc:2x1
mxmem(r9, r10):after.hf = acc
ASM
python3 -I "$abi/lower.py" "$work/packet.s" | "${mc[@]}" -o "$work/packet.o"
words=$("$bin/llvm-objdump" -d "$work/packet.o" | awk '/^[[:space:]]*[0-9a-f]+:/ {print $6}' | paste -sd ' ')
if [[ $words != 'a6e0c011 921f40e0 9201fee0 a6fcc30e a6e5c606 a6e7e80b a6e9ea04' ]]; then
    echo "HMX packet check failed: $words" >&2
    exit 1
fi
objects=()
for src in oxn_entry oxn_moe_fitq oxn_hmx_fitq oxn_fitq_decode oxn_gemm oxn_hmx_w8a8 oxn_dmatest oxn_k1 oxn_native oxn_moe_ffn oxn_hc_chain oxn_attn oxn_hmx_dsa oxn_vtcm_draft oxn_nemo_mxfp4 oxn_nemo_gdp ggml/dma-queue; do
    base=$work/${src##*/}
    "${cc[@]}" -S -fno-integrated-as "$here/$src.c" -o "$base.s"
    python3 -I "$abi/lower.py" "$base.s" | "${mc[@]}" -o "$base.o"
    objects+=("$base.o")
done
# These empty DSOs supply SONAMEs only. The unsigned process supplies the code.
"${mc[@]}" /dev/null -o "$work/empty.o"
for lib in libc.so libgcc.so; do
    "$bin/ld.lld" -shared -soname "$lib" "$work/empty.o" -o "$work/$lib"
done
name=liboxn_skel_v73.so
so=$work/$name
"$bin/ld.lld" -shared -soname "$name" --hash-style=sysv -T "$abi/v73.ld" -z nognustack -z norelro -z max-page-size=4096 -o "$so" "${objects[@]}" \
    --no-as-needed "$work/libc.so" "$work/libgcc.so"
python3 -I "$here/ggml/htp-swiv.py" -i "$so" -o "$so"
readelf -h "$so" | grep 'Flags:.*0x73'
readelf -h "$so" | grep 'Type:.*DYN'
# The CDSP loader requires file offsets to match the virtual addresses.
readelf -lW "$so" | awk '
    $1 == "LOAD" {
        loads++
        offset = $2; addr = $3
        sub(/^0x0*/, "", offset); sub(/^0x0*/, "", addr)
        if (offset != addr || $NF != "0x1000" || $2 !~ /000$/) bad = 1
        if (loads == 1 && (offset != "" || $7 != "R" || $8 != "E")) bad = 1
        if (loads == 2 && $7 != "RW") bad = 1
    }
    $1 == "DYNAMIC" { dynamic++ }
    END { exit bad || loads != 2 || dynamic != 1 }
' || { echo "Unexpected CDSP load segments" >&2; exit 1; }
readelf -SW "$so" | grep 'LOUSER+0x53574956'
readelf -d "$so" | grep -F "Library soname: [$name]"
needed=$(readelf -d "$so" | awk '/NEEDED/ {print $5}' | sort)
[[ $needed == $'[libc.so]\n[libgcc.so]' ]] || { echo "Unexpected dependencies $needed" >&2; exit 1; }
readelf --dyn-syms -W "$so" >"$work/symbols"
awk '$7=="UND" && NF>7 {print $8}' "$work/symbols" | sort -u >"$work/imports"
cp "$abi/imports.txt" "$work/allowed"
if ((lab)); then printf "%s\n" dlopen dlsym dlclose >>"$work/allowed"; fi
unknown=$(comm -23 "$work/imports" <(sort "$work/allowed"))
[[ -z $unknown ]] || { echo "Unverified firmware imports: $unknown" >&2; exit 1; }
awk '$7!="UND" && $5=="GLOBAL" {print $8}' "$work/symbols" | grep -x oxn_skel_handle_invoke
"$bin/llvm-objdump" -d --mcpu=hexagonv73 --mattr=+hvxv73,+hvx-length128b,+hmx "$so" |
    python3 -I "$abi/audit.py"
# Require the FITQ driver in the linked image, including a complete scalar
# disassembly. Only the separate W8A8 pool jobs may issue vector instructions.
"$bin/llvm-objdump" -d --mcpu=hexagonv73 --mattr=+hvxv73,+hvx-length128b,+hmx \
    --disassemble-symbols=oxn_bf16_run,oxn_moe_fitq_run,oxn_fitq_run,op_fitq2 "$so" >"$work/fitq-t0"
for symbol in op_fitq2 oxn_bf16_run oxn_moe_fitq_run oxn_fitq_run; do grep -Fq "<$symbol>:" "$work/fitq-t0"; done
grep -E '^[[:space:]]*[0-9a-f]+:' "$work/fitq-t0" >"$work/fitq-t0-insns"
[[ -s "$work/fitq-t0-insns" ]] || { echo "Empty FITQ T0 disassembly" >&2; exit 1; }
if grep -E '<unknown>|\b(v[0-9]+|q[0-3]|vmem[a-z]*|vgather|vscatter)\b' "$work/fitq-t0-insns"; then
    echo "Unsafe FITQ T0 instruction" >&2; exit 1
fi
if ((lab)); then
    # Never replace an installed skeleton, even if --out points at it.
    ln -T "$so" "$out/$name"
else
    mv "$so" "$out/$name"
fi
sha256sum "$out/$name"
