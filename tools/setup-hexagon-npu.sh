#!/usr/bin/env bash
# BYO-SDK helper for enabling Hexagon v73 HMX prefill acceleration on Snapdragon X Linux.
#
# Licensing boundary:
#   - `oxe-server` (MIT) + BSD-3 `qualcomm/fastrpc` (`libcdsprpc.so`) are open source.
#   - Qualcomm's `fastrpc_shell_unsigned_3` (from the Qualcomm Hexagon SDK) and any
#     Hexagon DSP skeleton (`liboxn_skel_v73.so`) compiled against the Qualcomm Hexagon SDK
#     are subject to Qualcomm's SDK EULA and are NOT redistributed by OXE.
#   - This script installs ONLY the files you supply from your own local Hexagon SDK
#     installation and prints the systemd/models.toml config to enable `--oxe-npu-prefill device`.
#
# Usage:
#   tools/setup-hexagon-npu.sh --shell /path/to/fastrpc_shell_unsigned_3 --skel /path/to/liboxn_skel_v73.so [--dest /usr/share/qcom/hexagon/v73]
#   tools/setup-hexagon-npu.sh --sdk /path/to/Hexagon_SDK --skel /path/to/liboxn_skel_v73.so [--dest /usr/share/qcom/hexagon/v73]
set -euo pipefail

DEST="/usr/share/qcom/hexagon/v73"
SHELL_BIN=""
SKEL_BIN=""
SDK_ROOT=""

while [ $# -gt 0 ]; do
  case "$1" in
    --shell) SHELL_BIN=${2:?--shell needs a path}; shift 2 ;;
    --skel)  SKEL_BIN=${2:?--skel needs a path}; shift 2 ;;
    --sdk)   SDK_ROOT=${2:?--sdk needs a path}; shift 2 ;;
    --dest)  DEST=${2:?--dest needs a path}; shift 2 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

echo "==> Checking Snapdragon X FastRPC runtime..."
if [ ! -e /dev/fastrpc-cdsp ] && [ ! -e /dev/fastrpc-cdsp-secure ]; then
  echo "ERROR: neither /dev/fastrpc-cdsp nor /dev/fastrpc-cdsp-secure exists." >&2
  echo "       Ensure the qcom_fastrpc kernel driver and CDSP firmware are active." >&2
  exit 1
fi

FASTRPC_LIB=""
for cand in /usr/lib/libcdsprpc.so /usr/lib64/libcdsprpc.so /usr/lib/aarch64-linux-gnu/libcdsprpc.so; do
  if [ -r "$cand" ]; then
    FASTRPC_LIB=$cand
    break
  fi
done
if [ -z "$FASTRPC_LIB" ]; then
  echo "ERROR: libcdsprpc.so not found (install open-source qualcomm/fastrpc)." >&2
  exit 1
fi
echo "    FastRPC lib : $FASTRPC_LIB"

if [ -z "$SHELL_BIN" ] && [ -n "$SDK_ROOT" ]; then
  SHELL_BIN=$(find "$SDK_ROOT" -name 'fastrpc_shell_unsigned_3' -type f 2>/dev/null | head -n 1 || true)
fi

if [ -z "$SHELL_BIN" ] || [ ! -f "$SHELL_BIN" ]; then
  echo "ERROR: missing fastrpc_shell_unsigned_3 (pass --shell PATH or --sdk HEXAGON_SDK_ROOT)." >&2
  exit 1
fi
if [ -z "$SKEL_BIN" ] || [ ! -f "$SKEL_BIN" ]; then
  echo "ERROR: missing liboxn_skel_v73.so (pass --skel PATH)." >&2
  exit 1
fi

echo "==> Installing user-supplied Hexagon v73 DSP files into $DEST..."
if [ -w "$(dirname "$DEST")" ] || [ -w "$DEST" ]; then
  mkdir -p "$DEST"
  install -m 0644 "$SHELL_BIN" "$DEST/fastrpc_shell_unsigned_3"
  install -m 0644 "$SKEL_BIN"  "$DEST/liboxn_skel_v73.so"
else
  sudo mkdir -p "$DEST"
  sudo install -m 0644 "$SHELL_BIN" "$DEST/fastrpc_shell_unsigned_3"
  sudo install -m 0644 "$SKEL_BIN"  "$DEST/liboxn_skel_v73.so"
fi
if [ "$DEST" = "/usr/share/qcom/hexagon/v73" ]; then
  if [ -w /usr/lib ]; then
    ln -sfn "$DEST" /usr/lib/dsp
  else
    sudo ln -sfn "$DEST" /usr/lib/dsp
  fi
fi

echo "==> Installed:"
ls -lh "$DEST/fastrpc_shell_unsigned_3" "$DEST/liboxn_skel_v73.so"

cat <<EOF

==> Next steps to enable Hexagon HMX prefill in oxe:

1. In ~/.config/oxe/models.toml, add an [environment] block (oxe serve clears
   ambient environment variables when spawning oxe-server):
     [environment]
     OXN_ATTENDED = "1"
     FASTRPC_LIB = "$FASTRPC_LIB"
     ADSP_LIBRARY_PATH = "$DEST"

2. Add "--oxe-npu-prefill", "device" to your model's arguments array in
   ~/.config/oxe/models.toml.

3. Restart oxe:
     systemctl --user restart oxe.service
EOF
