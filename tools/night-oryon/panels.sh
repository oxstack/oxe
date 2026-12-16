#!/bin/bash
# The alternate translation unit is built only in the lab target.
set -eu
d=${CARGO_TARGET_DIR:?}
lab=tools/night-oryon
src=crates/kernels-sys/csrc
base="$d/base-archive"
test -f "$base/liboxe_ggml_cpp.a"
arch=-march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme
if [[ ${1:-} == sweep || ${1:-} == elite ]]; then
mkdir -p "$d/alt"
cp "$src"/{oxe_shim.cpp,oxe_vl*.inc} "$d/alt/"
if [[ $1 == sweep ]]; then
    git show e71461eda40000093c9227f09175dd5d035081d9:"$src/oxe_vl_q4k_asm.inc" > "$d/alt/oxe_vl_q4k_asm.inc"
else
    # Double the four-panel Q8 lookahead. Keep the same hint and line offsets.
    sed -i 's/#536]/#1080]/g;s/#664]/#1208]/g;s/#544]/#1088]/g;s/#672]/#1216]/g' "$d/alt/oxe_vl_q80_asm.inc"
fi
sed -i 's/prfm pldl1strm/prfm pldl2keep/g' "$d/alt"/oxe_vl_q{3,5}k_asm.inc
python3 -I - "$d"/alt/oxe_vl_q{4,6}k_asm.inc <<'PY'
import re
import sys
from pathlib import Path

def paired(m):
    first, last, ptr = m.groups()
    i = int(first)
    assert int(last) == i + 3
    return (f"ldp q{i}, q{i+1}, [{ptr}]\n"
            f"        ldp q{i+2}, q{i+3}, [{ptr}, #32]\n"
            f"        add {ptr}, {ptr}, #64")

for file in sys.argv[1:]:
    p = Path(file)
    text, count = re.subn(r"ld1 \{v(\d+)\.16b-v(\d+)\.16b\}, \[(.*?)\], #64", paired, p.read_text())
    assert count > 0
    p.write_text(text)
PY
defs=(-DKERNELS_SYS_{WAVE13,WAVE4_KV,WAVE2,Q4K_ASM,WAVE8_DOWN,Q6K_ASM,WAVE12,WAVE14,WAVE11,PLANE_ASM})
g++ "$arch" -O3 -DNDEBUG -std=gnu++17 -ffunction-sections -fdata-sections -fno-fast-math \
    -Ivendor/ggml-subset -Ivendor/ggml-subset/generated -I"$src" "${defs[@]}" \
    -Doxe_vl_gemv=lab_vl -Doxe_w10_lanes=lab_pair -c "$d/alt/oxe_shim.cpp" -o "$d/alt.o"
else
    # Use the actual branch object for the final paired comparison.
    archives=("$d"/release/build/kernels-sys/*/out/liboxe_ggml_cpp.a)
    [[ ${#archives[@]} == 1 ]]
    archive=${archives[0]}
    member=$(ar t "$archive" | grep -- '-oxe_shim.o$')
    ar p "$archive" "$member" > "$d/shim.o"
    objcopy --redefine-sym oxe_vl_gemv=lab_vl --redefine-sym oxe_w10_lanes=lab_pair \
        "$d/shim.o" "$d/alt.o"
fi
objcopy -G lab_vl -G lab_pair "$d/alt.o"
g++ "$arch" -std=gnu++17 -O3 -Wl,--gc-sections "$lab/panels.cpp" "$d/alt.o" \
    -Wl,--start-group "$base"/liboxe*.a -Wl,--end-group -o "$d/panels"
