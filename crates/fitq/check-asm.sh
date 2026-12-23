#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
cd "$(dirname "$0")"
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
for file in csrc/*.S; do
    "${CC:-cc}" -c "$file" -o "$d/$(basename "$file").o"
done
"${OBJDUMP:-objdump}" -d "$d"/*.o > "$d/asm"
if grep -Ei '[[:space:]](tbl|tbx)([.]|[[:space:]])' "$d/asm"; then exit 1; fi
# The strip saves callee registers and grouped input uses a fixed tile
# buffer. The canonical decoders and both dot loops must remain spill-free.
for file in "$d"/fitq_dot_*.o; do
    "${OBJDUMP:-objdump}" -d "$file" > "$d/object"
    sed -n '/<Lt15>:/,/<fitq_strip_.*>:/p' "$d/object" > "$d/dot"
    grep -Eq '<Ldual_(dot|1)>:' "$d/dot"
    if grep -Ei '\[sp' "$d/dot"; then exit 1; fi
done
for op in sdot smmla fcvtns; do grep -q "[[:space:]]$op[[:space:]]" "$d/asm"; done
echo 'ARM64 FITQ: SDOT SMMLA FCVTNS present; 0 TBL/TBX'
