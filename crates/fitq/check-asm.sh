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
# The dual macros expand into both dot objects. Restrict TBL at its source
# so only fitq_dual.inc can splice coarse 24-bit and 32-bit windows.
for file in csrc/*.S csrc/*.inc; do
    [ "$file" = csrc/fitq_dual.inc ] && continue
    if grep -Ei '^[[:space:]]*tbl([.]|[[:space:]])' "$file"; then exit 1; fi
done
if grep -Ei '[[:space:]]tbx([.]|[[:space:]])' "$d/asm"; then exit 1; fi
# The strip saves callee registers and grouped input uses a fixed tile
# buffer. The canonical decoders and both dot loops must remain spill-free.
for file in "$d"/fitq_dot_*.o; do
    "${OBJDUMP:-objdump}" -d "$file" > "$d/object"
    sed -n '/<Lt15>:/,/<fitq_strip_.*>:/p' "$d/object" > "$d/dot"
    grep -Eq '<Ldual_(dot|1)>:' "$d/dot"
    if grep -Ei '\[sp' "$d/dot"; then exit 1; fi
done
for op in sdot smmla fcvtns; do grep -q "[[:space:]]$op[[:space:]]" "$d/asm"; done
echo 'ARM64 FITQ: SDOT SMMLA FCVTNS present; 0 TBX, 0 dot-loop stack accesses'
