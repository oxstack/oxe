#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
prod=${OXF_GGML_PROD:-$HOME/.cache/local-ai/snapdragon-engine/ggml-prod}
src=crates/qwen4exp/csrc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Use the original graph functions, including their original scratch layouts.
base=fc2ee025fa226891d80216956ecdd93d5908f810
check=tools/wave8/check.cpp
if [[ ${WAVE9:-0} == 1 ]]; then
    base=c11cca21b6f09d1f6d996491ab26e585fdf1190a
    check=tools/wave9/check.cpp
fi
if [[ ${WAVE10:-0} == 1 ]]; then check=tools/wave10/check.cpp; fi
git show "$base":"$src"/flash_graph.cpp |
    sed -n -e '/^struct Qwen4VerifyUnionTls/,/^\/\/ Preserve each lane/p' \
           -e '/^static inline void qwen4_attn_block_gqa(/,/^}/p' \
           -e '/^static inline void fg_gdn_steps_x4_linear(/,/^}/p' |
    sed -e 's/sh->u_qd\[t\]\[h\]\[blk_i\]/sh->u_qd[h \/ 8][t][blk_i][h % 8]/g' \
        -e 's/sh->u_qd\[t\]\[g \* 8 + q_i\]\[bi\]/sh->u_qd[g][t][bi][q_i]/g' \
        -e 's/Qwen4VerifyUnionTls/BaselineTls/g;s/qwen4_attention_verify_union/baseline_union/g;s/qwen4_attn_block_gqa(/baseline_block(/g;s/fg_gdn_steps_x4_linear/baseline_gdn/g' >"$tmp/baseline.inc"
if [[ ${WAVE9:-0} == 1 ]]; then
    git show "$base":"$src"/flash_graph.cpp |
        sed -n '/^static void fg_moe_combine_op(/,/^}/p' |
        sed 's/fg_moe_combine_op/baseline_combine/g' >>"$tmp/baseline.inc"
fi
export OXE_ASM_KERNELS=on
out=$(cargo build --locked -p kernels-sys --message-format=json |
    python3 -c 'import sys,json
for line in sys.stdin:
    msg=json.loads(line)
    if msg["reason"]=="build-script-executed" and "kernels-sys" in msg["package_id"]: print(msg["out_dir"])')
g++ -O3 -DNDEBUG -std=c++17 -mcpu=oryon-1+rng+crc+nopauth+dotprod+i8mm+nosve+nosme -fopenmp \
    -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$prod/include" -I"$src" -I"$tmp" \
    -DFG_WAVE3 -DFG_WAVE4 -DFG_WAVE6 -DFG_WAVE8 "$check" "$src"/{wave8,wave9,wave11_prefill,oxe_gdn_qsa_asm}.S \
    crates/kernels-sys/csrc/oxe_wave6_qwen.S -Wl,--start-group "$out"/*.a "$prod"/lib/libggml-base.a \
    -Wl,--end-group -o "$tmp/check"
OXE_ASM_KERNELS=off "$tmp/check" --check
taskset -c "${1:-7}" "$tmp/check" "${@:2}"
