#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [[ -z ${FASTRPC_INC:-} ]]; then
    bash tools/ci/fetch_fastrpc_inc.sh "$tmp/fastrpc"
    export FASTRPC_INC="$tmp/fastrpc/inc"
fi
export OXE_ASM_KERNELS=on CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}/wave11-link"
for features in flash flash,flash-npu-device; do
    cargo build --locked -p server --bin oxe-server --features "$features"
    objdump -d "$CARGO_TARGET_DIR/debug/oxe-server" |
        awk '$3 ~ /^(bl|b)$/ && $5 ~ /^<(pf|oxe)_wave11_/ {print $5}' | sort -u >"$tmp/calls"
    for symbol in oxe_wave11_{q4k,q6k,q80,pg,unpack4} pf_wave11_{s16,s32,v4}; do
        grep -Fx "<$symbol>" "$tmp/calls"
    done
    echo "$features linked"
done
