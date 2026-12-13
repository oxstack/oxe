#!/usr/bin/env bash
# Offline compile and decode only. No target execution or linking.
set -euo pipefail
export LC_ALL=C

if (( $# != 1 )); then
    echo "Usage: $0 /path/to/llvm-build/bin" >&2
    exit 2
fi
clang=$1/clang
mc=$1/llvm-mc
dump=$1/llvm-objdump
for tool in "$clang" "$mc" "$dump"; do
    [[ -x $tool ]] || { echo "Missing executable $tool" >&2; exit 2; }
done
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
target=(-target hexagon -mv73 -ffreestanding -nostdinc -Werror)
asm=(-triple=hexagon -mcpu=hexagonv73 -filetype=obj)
require() {
    if ! grep -Eq -- "$1" "$2"; then
        cat "$2" >&2
        echo "Missing expected pattern $1 in $2" >&2
        exit 1
    fi
}
reject() {
    local pattern=$1
    shift
    if "$@" >"$tmp/log" 2>&1; then
        echo "Unexpected success: $*" >&2
        exit 1
    fi
    require "$pattern" "$tmp/log"
}

"$clang" --version
cat >"$tmp/clear.c" <<'C'
#if __HMX__ != 1 || __HMX_ARCH__ != 73 || __HVX_ARCH__ != 73
#error Expected v73 HMX and HVX
#endif
void clear_acc(void) {
    __asm__ volatile("mxclracc.hf");
}
C
"$clang" "${target[@]}" -mhvx -mhmx -O2 -c "$tmp/clear.c" -o "$tmp/clear.o"
"$dump" -d --mattr=+hmx "$tmp/clear.o" >"$tmp/dis"
cat "$tmp/dis"
require 'a6e0c013.*mxclracc\.hf' "$tmp/dis"
if grep -qi unknown "$tmp/dis"; then exit 1; fi

# Check both flag orders and independence from vector features.
"$clang" "${target[@]}" -mno-hmx -mhmx -E -x c - >/dev/null <<'C'
#if __HMX_ARCH__ != 73 || defined(__HVX__)
#error HMX alone must not enable HVX
#endif
C
for mode in default disabled; do
    flags=(-mhvx)
    if [[ $mode == disabled ]]; then flags+=(-mhmx -mno-hmx); fi
    "$clang" "${target[@]}" "${flags[@]}" -E -x c - >/dev/null <<'C'
#if defined(__HMX__) || defined(__HMX_ARCH__) || !defined(__HVX__)
#error Expected only HVX
#endif
C
done

echo 'mxclracc.hf' >"$tmp/clear.s"
reject 'error: invalid instruction' "$mc" "${asm[@]}" -mattr=-hmx "$tmp/clear.s" -o /dev/null
"$mc" "${asm[@]}" -mattr=+hmx "$tmp/clear.s" -o "$tmp/mc.o"
"$dump" -d --mattr=+hmx "$tmp/mc.o" >"$tmp/dis"
require 'a6e0c013.*mxclracc\.hf' "$tmp/dis"
"$dump" -d --mattr=-hmx "$tmp/mc.o" >"$tmp/dis"
require 'unknown' "$tmp/dis"

echo 'activation.hf = mxmem(r0,r0)' >"$tmp/lone.s"
reject 'activation without a weight' "$mc" "${asm[@]}" -mattr=+hmx "$tmp/lone.s" -o /dev/null
"$mc" "${asm[@]}" -mattr=+hmx -o "$tmp/pair.o" <<'ASM'
{
  activation.hf = mxmem(r0,r0)
  weight.hf = mxmem(r0,r1)
}
ASM
"$dump" -d --mattr=+hmx "$tmp/pair.o" >"$tmp/dis"
require 'activation\.hf' "$tmp/dis"
require 'weight\.hf' "$tmp/dis"
echo 'PASS v73 HMX offline compile, feature isolation, packet checks and disassembly'
