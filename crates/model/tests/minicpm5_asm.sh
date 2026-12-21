#!/usr/bin/env bash
# Trace the Q4_K_M target directly. One worker makes every breakpoint count
# deterministic. Use a separate, untraced process for performance measurements.
set -euo pipefail
target=${1:?pass target GGUF and DSpark GGUF}
draft=${2:?pass target GGUF and DSpark GGUF}
cargo build --release --locked -p model --example minicpm5_wave2
exe=${CARGO_TARGET_DIR:-target}/release/examples/minicpm5_wave2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export OXE_PLANE_HEAD=on OXE_CPM5_MEGAKERNEL=on OXE_W14_RANGE=on

# 28 attention pairs of 4096 rows and one dense FFN pair of 8192 rows.
# Down uses 14 layers of Q4_K and 13 of Q6_K.
cat >"$tmp/count" <<'GDB'
set pagination off
set debuginfod enabled off
set print thread-events off
set $q = 0
set $gu = 0
set $downfour = 0
set $downsix = 0
break oxe_q_gate_q4
commands
 silent
 set $q = $q + $x4 * 8
 continue
end
break oxe_w13_gu4
commands
 silent
 set $gu = $gu + 1
 continue
end
break oxe_cpm5_down_q4k_k512_1
commands
 silent
 if $x3 == 256
  set $downfour = $downfour + 1
 end
 continue
end
break oxe_cpm5_down_q6k_k512_1
commands
 silent
 if $x3 == 256
  set $downsix = $downsix + 1
 end
 continue
end
run
printf "paired rows %u, gu %u, down4 %u down6 %u\n", $q,$gu,$downfour,$downsix
if $_exitcode != 0 || $q != 122880 || $gu != 432 || $downfour != 224 || $downsix != 208
 quit 1
end
GDB
gdb -nx -batch -x "$tmp/count" --args "$exe" "$target" "$draft" 1 audit

# A passing top-two comparison alone could mean both paths ran wide GEMV.
# Require a call into the assembly scan for every width from two to sixteen.
cat >"$tmp/scan" <<'GDB'
set pagination off
set debuginfod enabled off
set print thread-events off
set $lanes=0
break oxe_plane_scan
commands
 silent
 set $lanes=$lanes | (1 << $x3)
 continue
end
run
printf "lane mask %x\n",$lanes
if $_exitcode != 0 || ($lanes & 131068) != 131068
 quit 1
end
GDB
gdb -nx -batch -x "$tmp/scan" --args "$exe" "$target" "$draft" 1 head
