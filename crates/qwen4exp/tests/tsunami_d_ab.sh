#!/usr/bin/env bash
# Native: CXX=g++ taskset -c 4 ./tsunami_d_ab.sh
# Cross: CXX=aarch64-linux-gnu-g++ QEMU=qemu-aarch64 ./tsunami_d_ab.sh
set -euo pipefail
cd "$(dirname "$0")"
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
# Pull the actual graph loops and math helpers into a model-free translation unit.
python3 - "$d" <<'PY'
import pathlib, sys
out = pathlib.Path(sys.argv[1])
def extract(name, source, start, end):
    s = pathlib.Path("../csrc", source).read_text()
    i = s.index(start)
    (out / name).write_text(s[i:s.index(end, i)])
extract("sigmoid.h", "flash_graph.cpp", "static inline float32x4_t fg_neon_sigmoid_f32x4", "// 4x unrolled")
extract("gdn.h", "flash_fuse_gdn.inc", "#ifdef FG_TSUNAMI_D_ASM\n                static_assert(SSM_D", "                if (is_qk) {\n                    const bool is_q")
extract("pv.h", "qsa_union.inc", "static inline float32x4_t qsa_fold_lo", "static inline void qsa_quant_q8_32")
extract("panel.h", "qsa_union.inc", "                const float32x4_t a0 = vld1q_f32(&sc.alpha", "\n            }\n        }\n\n        // 4.")
PY
read -ra compiler <<< "${CXX:-c++}"
flags=(-O3 -std=c++17 -march=armv8.4-a+i8mm+dotprod+fp16 -I"$d" -I../csrc -fno-pie)
runner=()
if [[ -n ${QEMU:-} ]]; then
    flags+=(-static)
    runner=("$QEMU" -cpu max)
fi
"${compiler[@]}" "${flags[@]}" -c tsunami_d_parity.cpp -o "$d/test.o"
"${compiler[@]}" "${flags[@]}" -no-pie "$d/test.o" -o "$d/off"
"${compiler[@]}" "${flags[@]}" -no-pie "$d/test.o" ../csrc/pf_lut4.S -o "$d/on"
"${runner[@]}" "$d/off" off
OXE_ASM_KERNELS=off "${runner[@]}" "$d/on" off
unset OXE_ASM_KERNELS
"${runner[@]}" "$d/on"
if [[ -n ${QEMU:-} ]]; then
    python3 tsunami_d_trace.py "$d/on" "${OBJDUMP:-aarch64-linux-gnu-objdump}" "$QEMU"
else
    "${runner[@]}" "$d/on" bench
fi
