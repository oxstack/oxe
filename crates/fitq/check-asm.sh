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
if grep -Ei '[[:space:]](tbl|tbx)[[:space:]]' "$d/asm"; then exit 1; fi
# Both dot entry points (including the dual-bank loops) are stack-free.
"${OBJDUMP:-objdump}" -d "$d"/fitq_dot_*.o > "$d/dot"
if grep -Ei '\[sp' "$d/dot"; then exit 1; fi
for op in sdot smmla fcvtns; do grep -q "[[:space:]]$op[[:space:]]" "$d/asm"; done
echo 'ARM64 FITQ: SDOT SMMLA FCVTNS present; 0 TBL/TBX'
