#!/usr/bin/env bash
# Run from the repository root with a private temporary target directory.
set -euo pipefail
: "${CARGO_TARGET_DIR:?use a fresh temporary target directory}"
export OUT_DIR="$CARGO_TARGET_DIR"
if [[ $# == 0 ]]; then
  cargo build --locked --release -p oxe-gpu --features jit
  deps="$OUT_DIR/release/deps"
else
  deps=$1
fi
ash=("$deps"/libash-*.rlib)
core=("$deps"/liboxe_core-*.rlib)
[[ ${#core[@]} == 1 && -f ${core[0]} ]]
gguf=("$deps"/libgguf-*.rlib)
[[ ${#ash[@]} == 1 && ${#gguf[@]} == 1 && -f ${ash[0]} && -f ${gguf[0]} ]]
for shader in quant step coop; do
  # Match gpu/build.rs. Some SPIR-V 1.6 emitters use LocalSizeId, which requires maintenance4.
  glslangValidator -V --target-env vulkan1.4 --target-env spirv1.5 "crates/vulkan/$shader.comp" -o "$OUT_DIR/$shader.spv"
  spirv-val --target-env vulkan1.4 "$OUT_DIR/$shader.spv"
done
for name in qualify control; do
  rustc --edition 2021 -C panic=abort -C lto=thin -C opt-level=2 -L "dependency=$deps" \
    --extern "oxe_core=${core[0]}" --extern "ash=${ash[0]}" --extern "gguf=${gguf[0]}" \
    "crates/vulkan/$name.rs" -o "$OUT_DIR/$name"
done
