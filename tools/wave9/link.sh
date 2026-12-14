#!/bin/bash
# Use a private output path. A later workspace build can replace the
# unqualified debug/oxe-server, even while it is being inspected.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [[ -z ${FASTRPC_INC:-} ]]; then
    bash tools/ci/fetch_fastrpc_inc.sh "$tmp/fastrpc"
    export FASTRPC_INC="$tmp/fastrpc/inc"
fi
export OXE_ASM_KERNELS=on CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}/wave9-link"
for features in flash flash,flash-npu-device; do
    cargo build --locked -p server --bin oxe-server --features "$features"
    bin=$CARGO_TARGET_DIR/debug/oxe-server
    # These are local ELF symbols in the final executable. Check actual
    # branch targets, since nm -g omits the graph's private symbols.
    objdump -d "$bin" | awk '$3 ~ /^(bl|b)$/ && $5 ~ /^<(fg_w[89]_|oxe_w(8|10)_)/ {print $5}' |
        sort -u >"$tmp/calls"
    for symbol in fg_w8_qk fg_w8_pv fg_w8_gdn fg_w9_qk2 fg_w9_combine oxe_w10_lanes; do
        grep -Fx "<$symbol>" "$tmp/calls"
    done
    # The down specialization is GCC-only. Gate/up uses function pointers.
    nm "$bin" >"$tmp/names"
    if grep -E ' [Tt] oxe_w8_down2$' "$tmp/names"; then
        grep -Fx '<oxe_w8_down2>' "$tmp/calls"
    fi
    for symbol in oxe_w9_gu4 oxe_w9_gu6 oxe_w9_v2_pair4 oxe_w9_v2_gu6 oxe_w10_gu4 oxe_w10_gu6; do
        grep -E " [Tt] $symbol$" "$tmp/names"
    done
    echo "$features linked"
done
