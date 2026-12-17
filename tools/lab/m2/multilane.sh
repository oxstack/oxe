#!/usr/bin/env bash
# Pass the cached Nanbeige4.3-3B Q6_K GGUF, then main and branch release
# *-flash_graph.o paths. See V090-M2-Q2K-MULTILANE.md for build commands.
set -euo pipefail
t=${CARGO_TARGET_DIR:?}
lab=tools/lab/m2
prod=${GGML_PROD:-$HOME/.cache/local-ai/snapdragon-engine/ggml-prod}
flags=(-O3 -std=c++17 -mcpu=oryon-1+rng+crc+nopauth+dotprod+i8mm+nosve+nosme)
# Keep only the two entry points and the original grouped reference visible.
for name in baseline candidate; do
    src=$2
    if [[ $name == candidate ]]; then src=$3; fi
    objcopy --keep-global-symbol=fg_q2_rows --redefine-sym "fg_q2_rows=$name" \
        --redefine-sym fg_q2_grouped=grouped "$src" "$t/$name.o"
    objcopy --globalize-symbol="$name" "$t/$name.o"
done
objcopy --globalize-symbol=grouped "$t/baseline.o"
g++ "${flags[@]}" -Wl,--gc-sections "$lab/multilane.cpp" "$t"/{baseline,candidate}.o \
    crates/qwen4exp/csrc/oxe_q2_0.S "$prod/lib/libggml-base.a" -fopenmp -o "$t/multi"
python3 -B - "$1" <<'PY' | taskset -c 7 "$t/multi"
import sys
sys.path.insert(0, 'tools')
import gguf_header
h = gguf_header.parse(sys.argv[1])
t = next(t for t in h['tensors'] if t['name'] == 'token_embd.weight')
assert t['type'] == 8 and t['ne'][0] == 3072 and t['ne'][1] >= 4096
with open(sys.argv[1], 'rb') as f:
    f.seek(h['data_start'] + t['offset'])
    sys.stdout.buffer.write(f.read(4096 * 3072 // 32 * 34))
PY
