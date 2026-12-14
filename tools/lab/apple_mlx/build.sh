#!/bin/bash
# Run at the lab revision. Rebuild the server and its scratch-only variant.
set -euo pipefail
cd "$(dirname "$0")/../../.."
lab=$PWD/tools/lab/apple_mlx
base=56f857dbbe15efbe6ef65bf9d8d21f3bb55513cf
s=crates/kernels-sys/csrc/oxe_wave14_head_dense.S
d=$(mktemp -d)
trap 'rm -r "$d"' EXIT
cargo build --locked --release --bin oxe-server
git archive "$base" | tar -x -C "$d"
python3 "$lab/variant.py" "${1:-128}" < "$d/$s" > "$d/trial.S"
mv "$d/trial.S" "$d/$s"
export CARGO_TARGET_DIR=$PWD/target/trial
cd "$d"
python3 "$lab/attention.py" --instrument-scratch
cargo build --locked --release --bin oxe-server
cargo test --locked --release -p model --lib vk_attn_live_adreno -- --nocapture --test-threads=1
