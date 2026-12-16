#!/bin/bash
set -eu
d=${CARGO_TARGET_DIR:?}
lab=tools/night-oryon
g=vendor/ggml-flash/generated
u=$g/upstream
sed -n '/^static inline .*void fg_gdn_slab4_step(/,/^}/p' crates/qwen4exp/csrc/flash_graph.cpp > "$d/body"
grep -q 'void fg_gdn_slab4_step(' "$d/body"
{ echo 'template <bool UseStnp = false>'; cat "$d/body"; } > "$d/slab.inc"
sed -n '/^\/\/ Native GGUF rows/,/^int32_t fg_vec_dot_type(/{ /^int32_t fg_vec_dot_type(/!p; }' crates/qwen4exp/csrc/flash_graph.cpp > "$d/rows.inc"
sed -n '/3. Register-blocked triangular WY solve/,/4. Intra-chunk 4x16/p' crates/qwen4exp/csrc/flash_graph.cpp | sed '/const float .* vp =/c            const float * vp = values + t * 128;' > "$d/wy.inc"
grep -q vfmsq_n_f32 "$d/wy.inc"
flags=(-O3 -mcpu=native -ffp-contract=off)
for cc in gcc clang; do
    "$cc" "${flags[@]}" -DNDEBUG -ffunction-sections -I"$u/include" -I"$u/src" -I"$u/src/ggml-cpu" \
        -Dggml_vec_dot_q2_0_q8_0="${cc}_q2" -c "$g/arm_quants_subset.c" -o "$d/$cc.o"
    objcopy -G "${cc}_q2" "$d/$cc.o"
    "$cc" "${flags[@]}" -std=c++17 -I"$d" -DSCORE="${cc}_scores" -DWY="${cc}_wy" -DREF="${cc}_slab" -c "$lab/ref.cpp" -o "$d/$cc-slab.o"
    "$cc" -O3 -mcpu=native -ffp-contract=fast -std=c++17 -I"$d" -Dfg_q2_rows="${cc}_rows" -c "$lab/rows.cpp" -o "$d/$cc-rows.o"
done
source "$lab/plane.sh"
g++ "${flags[@]}" -std=c++17 -Wl,--gc-sections "$lab/bench.cpp" "$lab"/{gdn,q2,wy,q2k}.S crates/qwen4exp/csrc/oxe_q2_0.S \
    -I"$src" "$src/oxe_plane_head_asm.S" "$d"/pldl*.S \
    "$d"/{clang,gcc}{,-slab,-rows}.o -o "$d/lab"
objdump -d "$d/lab" > "$d/lab.dis"
