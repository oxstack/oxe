#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build liboxn_skel_v73.so (Hexagon v73 HMX/HVX DSP skeleton) from open-source
# npu/oxn/dsp/ sources against a user-supplied Qualcomm Hexagon SDK (BYO-SDK).
#
# Nothing from the Qualcomm SDK is copied into this repository: SDK headers and
# target libraries are referenced only at build time, and all build outputs go
# to --out (default: ${TMPDIR:-/tmp}/oxn-dsp-build).
#
# Usage:
#   HEXAGON_SDK_ROOT=/path/to/Hexagon_SDK/6.7.0.0 npu/oxn/dsp/build.sh [--out DIR]
#   npu/oxn/dsp/build.sh --sdk /path/to/Hexagon_SDK [--out DIR] [--sysroot DIR]
#
# Options:
#   --sdk PATH       Path to Qualcomm Hexagon SDK (or set HEXAGON_SDK_ROOT)
#   --tools PATH     Path to HEXAGON_Tools/<ver>/Tools (or set HEXAGON_TOOLS_ROOT)
#   --out DIR        Output directory for objects & liboxn_skel_v73.so
#                    (default: ${OUT_DIR:-${TMPDIR:-/tmp}/oxn-dsp-build})
#   --sysroot DIR    x86_64 runtime sysroot for qemu-x86_64 on ARM64 Linux hosts
#                    (default: ${X86_SYSROOT:-$HOME/.local/opt/x86_64-sysroot})
#   -h, --help       Show this help text
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMON_DIR="$(cd "$HERE/../common" && pwd)"

SDK_INPUT="${HEXAGON_SDK_ROOT:-}"
TOOLS_INPUT="${HEXAGON_TOOLS_ROOT:-}"
OUT="${OUT_DIR:-${TMPDIR:-/tmp}/oxn-dsp-build}"
SYSROOT_INPUT="${X86_SYSROOT:-}"

while [ $# -gt 0 ]; do
  case "$1" in
    --sdk)     SDK_INPUT=${2:?--sdk needs a path}; shift 2 ;;
    --tools)   TOOLS_INPUT=${2:?--tools needs a path}; shift 2 ;;
    --out)     OUT=${2:?--out needs a path}; shift 2 ;;
    --sysroot) SYSROOT_INPUT=${2:?--sysroot needs a path}; shift 2 ;;
    -h|--help)
      sed -n '3,21p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "build.sh: unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$SDK_INPUT" ]; then
  echo "ERROR: Hexagon SDK path not set. Pass --sdk PATH or export HEXAGON_SDK_ROOT." >&2
  exit 1
fi
if [ ! -d "$SDK_INPUT" ]; then
  echo "ERROR: Hexagon SDK directory not found: $SDK_INPUT" >&2
  exit 1
fi

# Resolve actual SDK root (handles .../Hexagon_SDK, .../Hexagon_SDK/6.7.0.0, or extracted zip dirs)
resolve_sdk_root() {
  local base="$1"
  if [ -d "$base/incs" ] && [ -d "$base/rtos/qurt/computev73" ]; then
    printf '%s\n' "$base"
    return 0
  fi
  local found
  found=$(find "$base" -maxdepth 4 -type d -path '*/rtos/qurt/computev73' 2>/dev/null | sort -V | tail -n 1 || true)
  if [ -n "$found" ]; then
    printf '%s\n' "${found%/rtos/qurt/computev73}"
    return 0
  fi
  return 1
}

SDK="$(resolve_sdk_root "$SDK_INPUT" || true)"
if [ -z "$SDK" ] || [ ! -d "$SDK/incs" ] || [ ! -d "$SDK/rtos/qurt/computev73" ]; then
  echo "ERROR: could not locate Hexagon SDK v73 headers (incs/ and rtos/qurt/computev73/) under: $SDK_INPUT" >&2
  exit 1
fi

# Resolve HEXAGON_Tools/<ver>/Tools directory
resolve_tools_dir() {
  local cand="$1"
  if [ -n "$cand" ]; then
    if [ -x "$cand/bin/hexagon-clang" ]; then
      printf '%s\n' "$cand"
      return 0
    elif [ -x "$cand/Tools/bin/hexagon-clang" ]; then
      printf '%s\n' "$cand/Tools"
      return 0
    fi
    return 1
  fi
  local clang_path
  clang_path=$(find "$SDK/tools" -maxdepth 5 \( -type f -o -type l \) -name 'hexagon-clang' 2>/dev/null | sort -V | tail -n 1 || true)
  if [ -n "$clang_path" ]; then
    printf '%s\n' "$(dirname "$(dirname "$clang_path")")"
    return 0
  fi
  return 1
}

TOOLS="$(resolve_tools_dir "$TOOLS_INPUT" || true)"
if [ -z "$TOOLS" ] || [ ! -e "$TOOLS/bin/hexagon-clang" ]; then
  echo "ERROR: could not find hexagon-clang under $SDK/tools (or HEXAGON_TOOLS_ROOT)." >&2
  exit 1
fi

CLANG_BIN="$TOOLS/bin/hexagon-clang"
QURT="$SDK/rtos/qurt/computev73"
HOST_ARCH="$(uname -m)"

# Read ELF e_machine of hexagon-clang using python3 (already required for htp-swiv.py)
CLANG_ARCH="$(python3 -I - "$CLANG_BIN" <<'PY'
import os, struct, sys
p = os.path.realpath(sys.argv[1])
with open(p, "rb") as f:
    hdr = f.read(20)
if len(hdr) < 20 or hdr[:4] != b"\x7fELF":
    print("unknown")
    sys.exit(0)
e_machine = struct.unpack("<H", hdr[18:20])[0]
print({62: "x86_64", 183: "aarch64"}.get(e_machine, f"elf-{e_machine}"))
PY
)"

export LD_LIBRARY_PATH="$TOOLS/lib/iss${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

HCC=()
RUNNER_DESC=""

try_runner() {
  local desc="$1"
  shift
  if "$@" --version >/dev/null 2>&1; then
    HCC=("$@")
    RUNNER_DESC="$desc"
    return 0
  fi
  return 1
}

if [ "$HOST_ARCH" = "$CLANG_ARCH" ]; then
  try_runner "native ($HOST_ARCH)" "$CLANG_BIN" || {
    echo "ERROR: failed to execute native $CLANG_BIN --version" >&2
    exit 1
  }
elif [ "$CLANG_ARCH" = "x86_64" ] && [ "$HOST_ARCH" = "aarch64" ]; then
  # Qualcomm's Hexagon SDK 6.7.0.0 ships x86_64 hexagon-clang; on ARM64 Linux
  # try binfmt_misc (qemu-x86_64 + QEMU_LD_PREFIX), box64, or explicit qemu-x86_64.
  SYSROOT_CANDS=()
  [ -n "$SYSROOT_INPUT" ] && SYSROOT_CANDS+=("$SYSROOT_INPUT")
  SYSROOT_CANDS+=("$HOME/.local/opt/x86_64-sysroot" "/usr/x86_64-linux-gnu" "")

  for sr in "${SYSROOT_CANDS[@]}"; do
    if [ -n "$sr" ] && [ ! -d "$sr" ]; then
      continue
    fi
    if [ -n "$sr" ]; then
      export QEMU_LD_PREFIX="$sr"
      if try_runner "binfmt_misc qemu-x86_64 (QEMU_LD_PREFIX=$sr)" "$CLANG_BIN"; then
        break
      fi
    else
      unset QEMU_LD_PREFIX || true
      if try_runner "binfmt_misc qemu-x86_64 (system ld-prefix)" "$CLANG_BIN"; then
        break
      fi
    fi
  done

  if [ ${#HCC[@]} -eq 0 ] && command -v box64 >/dev/null 2>&1; then
    unset QEMU_LD_PREFIX || true
    try_runner "box64" box64 "$CLANG_BIN" || true
  fi

  if [ ${#HCC[@]} -eq 0 ]; then
    QEMU_BIN=""
    for qb in qemu-x86_64 qemu-x86_64-static; do
      if command -v "$qb" >/dev/null 2>&1; then
        QEMU_BIN="$qb"
        break
      fi
    done
    if [ -n "$QEMU_BIN" ]; then
      for sr in "${SYSROOT_CANDS[@]}"; do
        if [ -n "$sr" ] && [ -d "$sr" ]; then
          export QEMU_LD_PREFIX="$sr"
          if try_runner "$QEMU_BIN -L $sr" "$QEMU_BIN" -L "$sr" "$CLANG_BIN"; then
            break
          fi
        elif [ -z "$sr" ]; then
          unset QEMU_LD_PREFIX || true
          if try_runner "$QEMU_BIN" "$QEMU_BIN" "$CLANG_BIN"; then
            break
          fi
        fi
      done
    fi
  fi

  if [ ${#HCC[@]} -eq 0 ]; then
    cat >&2 <<EOF
ERROR: cannot execute Qualcomm hexagon-clang on this ARM64 host.

  Compiler binary : $CLANG_BIN
  Compiler arch   : $CLANG_ARCH (Qualcomm Hexagon SDK 6.7.0.0 ships x86_64 tools only)
  Host arch       : $HOST_ARCH

To build liboxn_skel_v73.so on ARM64 Linux, choose one of:
  1. On-device x86_64 emulation (tested on Snapdragon X Linux):
     - Install qemu-user-static + binfmt_misc registration for x86_64
     - Provide an x86_64 Linux runtime sysroot (glibc, libgcc_s, zlib) at
       ~/.local/opt/x86_64-sysroot or pass --sysroot / export X86_SYSROOT=...
     - Or install box64 on PATH.
  2. Cross-build on any x86_64 Linux machine (or container with --platform linux/amd64):
       npu/oxn/dsp/build.sh --sdk /path/to/Hexagon_SDK --out /tmp/oxn-dsp
     Then copy liboxn_skel_v73.so back to this Snapdragon host and install with:
       tools/setup-hexagon-npu.sh --skel /path/to/liboxn_skel_v73.so
EOF
    exit 1
  fi
else
  echo "ERROR: unsupported host/compiler architecture combination: host=$HOST_ARCH, hexagon-clang=$CLANG_ARCH" >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 is required to stamp the ELF SWIV section (ggml/htp-swiv.py)." >&2
  exit 1
fi

mkdir -p "$OUT"

echo "==> Building liboxn_skel_v73.so"
echo "    SDK root   : $SDK"
echo "    Tools root : $TOOLS"
echo "    Runner     : $RUNNER_DESC"
echo "    Output dir : $OUT"

DSP_CFLAGS=(
  -mv73 -mhvx -mhvx-length=128B -mhmx
  -O2 -fPIC -G0 -std=gnu11
  -Wall -Wno-unused-function -Wno-gnu-zero-variadic-macro-arguments
  -fvisibility=hidden -DNDEBUG
  -I"$HERE" -I"$HERE/ggml" -I"$COMMON_DIR"
  -I"$SDK/incs" -I"$SDK/incs/stddef"
  -I"$QURT/include" -I"$QURT/include/qurt" -I"$QURT/include/posix"
)

NICE_CMD=()
if command -v nice >/dev/null 2>&1; then
  NICE_CMD=(nice -n 19)
fi

SRCS=(
  oxn_entry
  oxn_gemm
  oxn_hmx_w8a8
  oxn_vae_conv
  oxn_moe_fitq
  oxn_hmx_fitq
  oxn_fitq_decode
  oxn_dmatest
  oxn_k1
  oxn_native
  oxn_moe_ffn
  oxn_hc_chain
  oxn_attn
  oxn_hmx_dsa
  oxn_vtcm_draft
  oxn_nemo_mxfp4
  oxn_nemo_gdp
)

OBJS=()
for f in "${SRCS[@]}"; do
  "${NICE_CMD[@]}" "${HCC[@]}" "${DSP_CFLAGS[@]}" -c "$HERE/$f.c" -o "$OUT/$f.o"
  OBJS+=("$OUT/$f.o")
done

"${NICE_CMD[@]}" "${HCC[@]}" "${DSP_CFLAGS[@]}" -c "$HERE/ggml/dma-queue.c" -o "$OUT/dma-queue.o"
OBJS+=("$OUT/dma-queue.o")

OUT_SO="$OUT/liboxn_skel_v73.so"
"${NICE_CMD[@]}" "${HCC[@]}" \
  -mv73 -G0 -fPIC -shared -nostdlib \
  -Wl,-soname,liboxn_skel_v73.so \
  -o "$OUT_SO" "${OBJS[@]}" \
  -L"$TOOLS/target/hexagon/lib/v73/G0/pic" \
  -Wl,--no-as-needed -lc -lgcc

python3 -I "$HERE/ggml/htp-swiv.py" -i "$OUT_SO" -o "$OUT_SO"

# Basic static ELF sanity checks (if readelf is available)
if command -v readelf >/dev/null 2>&1; then
  readelf -h "$OUT_SO" | grep -q "Flags:.*0x73" || { echo "ERROR: built ELF is not Hexagon v73" >&2; exit 4; }
  readelf -h "$OUT_SO" | grep -q "DYN" || { echo "ERROR: built ELF is not a shared object" >&2; exit 4; }
  readelf -d "$OUT_SO" | grep -q "SONAME.*liboxn_skel_v73.so" || { echo "ERROR: unexpected SONAME" >&2; exit 4; }
  readelf --dyn-syms -W "$OUT_SO" | awk '$7!="UND" && $5=="GLOBAL" {print $8}' | grep -qx oxn_skel_handle_invoke || {
    echo "ERROR: oxn_skel_handle_invoke not exported" >&2; exit 4;
  }
  readelf -S -W "$OUT_SO" | grep -q "LOUSER+0x53574956" || { echo "ERROR: missing SWIV section" >&2; exit 4; }
  needed=$(readelf -d "$OUT_SO" | awk '/NEEDED/ {gsub(/[\[\]]/,"",$5); print $5}' | sort | tr '\n' ' ')
  for n in $needed; do
    if [ "$n" != "libc.so" ] && [ "$n" != "libgcc.so" ]; then
      echo "ERROR: unexpected DT_NEEDED library: $n" >&2
      exit 4
    fi
  done
  echo "    ELF check  : OK (v73 DYN, SONAME=liboxn_skel_v73.so, SWIV present, NEEDED: ${needed:-none})"
fi

if command -v sha256sum >/dev/null 2>&1; then
  echo "    SHA-256    : $(sha256sum "$OUT_SO" | awk '{print $1}')"
fi
echo "==> Built: $OUT_SO"
