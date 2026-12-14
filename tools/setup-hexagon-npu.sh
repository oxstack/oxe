#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One-command setup helper for enabling Hexagon v73 HMX/HVX prefill offload
# on Snapdragon X Linux.
#
# Licensing boundary:
#   - `oxe-server` (MIT), `npu/oxn/dsp/` (MIT, incl. vendored MIT ggml-hexagon
#     helpers), and `qualcomm/fastrpc` (`libcdsprpc.so`, BSD-3) are open source.
#   - Qualcomm's Hexagon SDK (`Hexagon_SDK_Linux_6.7.0.zip`), `fastrpc_shell_unsigned_3`
#     (matching your device's booted `qccdsp8380.mbn` firmware), and the compiled
#     `liboxn_skel_v73.so` built against Qualcomm SDK headers/libs are subject to
#     Qualcomm's SDK license and are NOT redistributed by OXE.
#   - With `--download`, YOU download the official Hexagon SDK directly from
#     Qualcomm after accepting Qualcomm's license, and build `liboxn_skel_v73.so`
#     locally from `npu/oxn/dsp/`.
#
# Usage:
#   # Mode 1: Download Qualcomm Hexagon SDK 6.7.0.0 (after EULA confirmation),
#   #         build liboxn_skel_v73.so from npu/oxn/dsp/, and install:
#   tools/setup-hexagon-npu.sh --download [--accept-qualcomm-eula] [--shell PATH] [--dest DIR]
#
#   # Mode 2: Use an existing local Hexagon SDK to compile liboxn_skel_v73.so
#   #         from npu/oxn/dsp/ and install (skip download):
#   tools/setup-hexagon-npu.sh --sdk /path/to/Hexagon_SDK [--shell PATH] [--skel PATH] [--dest DIR]
#
#   # Mode 3: Install prebuilt fastrpc_shell_unsigned_3 and liboxn_skel_v73.so:
#   tools/setup-hexagon-npu.sh --shell /path/to/fastrpc_shell_unsigned_3 \
#                              --skel  /path/to/liboxn_skel_v73.so [--dest DIR]
#
#   # Optional: install udev rules granting local user access to /dev/fastrpc-*
#   #           and /dev/cpu_dma_latency (standalone or combined with any mode):
#   tools/setup-hexagon-npu.sh --install-udev
#
#   tools/setup-hexagon-npu.sh --open-llvm --llvm-bin DIR --build-only --out DIR
#
# Options:
#   --open-llvm              Compile with upstream LLVM, without the SDK or emulation.
#                            Installation still requires the device shell.
#   --build-llvm             Build or reuse pinned upstream LLVM in the default prefix.
#   --llvm-bin DIR           Defaults to ~/.local/opt/oxe-open-llvm-hexagon/bin
#   --download               Download official Qualcomm Hexagon SDK 6.7.0.0 to
#                            ${XDG_CACHE_HOME:-$HOME/.cache}/oxe/hexagon-sdk/
#                            after EULA confirmation, build, and install
#   --accept-qualcomm-eula   Confirm acceptance of Qualcomm's Hexagon SDK license
#                            non-interactively (for use with --download)
#   --sdk PATH               Path to an existing local Qualcomm Hexagon SDK install
#   --shell PATH             Path to fastrpc_shell_unsigned_3 (auto-detected from
#                            --sdk or existing /usr/share/qcom/hexagon/v73 if omitted)
#   --skel PATH              Path to prebuilt liboxn_skel_v73.so (skips DSP compile)
#   --dest DIR               Install directory (default: /usr/share/qcom/hexagon/v73;
#                            use ~/.local/lib/oxe/dsp for rootless user-local skel)
#   --sysroot DIR            x86_64 runtime sysroot for qemu-x86_64 on ARM64 Linux
#                            (forwarded to npu/oxn/dsp/build.sh)
#   --build-only             Compile liboxn_skel_v73.so only (skip /dev/fastrpc-cdsp
#                            check and installation; useful on x86_64 build hosts)
#   --out DIR                Build output directory (used with --build-only or compile)
#   --install-udev           Install /etc/udev/rules.d/99-oxe-hexagon-npu.rules granting
#                            local user access (MODE=0660, GROUP=video, TAG+=uaccess) to
#                            /dev/fastrpc-* and /dev/cpu_dma_latency
#   -h, --help               Show this help message
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DSP_BUILD_SCRIPT="$REPO_ROOT/npu/oxn/dsp/build.sh"

QUALCOMM_SDK_VERSION="6.7.0.0"
QUALCOMM_SDK_URL="https://softwarecenter.qualcomm.com/api/download/software/sdks/Hexagon_SDK/Linux/Debian/6.7.0.0/Hexagon_SDK_Linux_6.7.0.zip"
SDK_CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/oxe/hexagon-sdk"

SYS_DSP_DIR="/usr/share/qcom/hexagon/v73"
DEST="$SYS_DSP_DIR"
SHELL_BIN=""
SKEL_BIN=""
SDK_ROOT=""
OPEN_LLVM=0
BUILD_LLVM=0
LLVM_BIN=""
SYSROOT_DIR=""
OUT_DIR=""
DO_DOWNLOAD=0
ACCEPT_EULA=0
BUILD_ONLY=0
INSTALL_UDEV=0

usage() {
  sed -n '3,60p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --download)             DO_DOWNLOAD=1; shift ;;
    --accept-qualcomm-eula) ACCEPT_EULA=1; shift ;;
    --open-llvm)            OPEN_LLVM=1; shift ;;
    --build-llvm)           BUILD_LLVM=1; shift ;;
    --llvm-bin)             LLVM_BIN=${2:?--llvm-bin needs a path}; shift 2 ;;
    --sdk)                  SDK_ROOT=${2:?--sdk needs a path}; shift 2 ;;
    --shell)                SHELL_BIN=${2:?--shell needs a path}; shift 2 ;;
    --skel)                 SKEL_BIN=${2:?--skel needs a path}; shift 2 ;;
    --dest)                 DEST=${2:?--dest needs a path}; shift 2 ;;
    --sysroot)              SYSROOT_DIR=${2:?--sysroot needs a path}; shift 2 ;;
    --out)                  OUT_DIR=${2:?--out needs a path}; shift 2 ;;
    --build-only)           BUILD_ONLY=1; shift ;;
    --install-udev)         INSTALL_UDEV=1; shift ;;
    -h|--help)
      usage
      exit 0
      ;;
    *) echo "ERROR: unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
done

install_udev_rules() {
  local rules_path="/etc/udev/rules.d/99-oxe-hexagon-npu.rules"
  local tmp_rules
  tmp_rules="$(mktemp "${TMPDIR:-/tmp}/oxe-udev.XXXXXX")"
  cat >"$tmp_rules" <<'RULES'
# OXE: grant local desktop/seat users and video group access to Qualcomm FastRPC & DMA latency QoS
KERNEL=="fastrpc-*", MODE="0660", GROUP="video", TAG+="uaccess"
KERNEL=="cpu_dma_latency", MODE="0660", GROUP="video", TAG+="uaccess"
RULES
  echo "==> Installing Hexagon NPU udev rules to $rules_path..."
  if [ -d /etc/udev/rules.d ] && [ -w /etc/udev/rules.d ]; then
    install -m 0644 "$tmp_rules" "$rules_path"
  else
    sudo mkdir -p /etc/udev/rules.d
    sudo install -m 0644 "$tmp_rules" "$rules_path"
  fi
  rm -f "$tmp_rules"
  if command -v udevadm >/dev/null 2>&1; then
    if [ "$(id -u)" -eq 0 ]; then
      udevadm control --reload-rules && udevadm trigger --name-match='fastrpc-*' --name-match='cpu_dma_latency' || true
    else
      sudo udevadm control --reload-rules && sudo udevadm trigger --name-match='fastrpc-*' --name-match='cpu_dma_latency' || true
    fi
  fi
  echo "    Installed: $rules_path"
}

if ((OPEN_LLVM)); then
  if ((DO_DOWNLOAD || ACCEPT_EULA)) || [[ -n $SDK_ROOT$SKEL_BIN$SYSROOT_DIR ]]; then
    echo "ERROR: --open-llvm conflicts with SDK, download, sysroot and prebuilt modes" >&2
    exit 2
  fi
  DSP_BUILD_SCRIPT="$REPO_ROOT/npu/oxn/dsp/build-open-llvm.sh"
  if ((BUILD_LLVM)) && [[ -n $LLVM_BIN ]]; then
    echo "ERROR: --build-llvm uses the default prefix, omit --llvm-bin" >&2
    exit 2
  fi
elif ((BUILD_LLVM)) || [[ -n $LLVM_BIN ]]; then
  echo "ERROR: --build-llvm and --llvm-bin require --open-llvm" >&2
  exit 2
fi

if [ "$OPEN_LLVM" -eq 0 ] && [ "$DO_DOWNLOAD" -eq 0 ] && [ -z "$SDK_ROOT" ] && [ -z "$SKEL_BIN" ]; then
  if [ "$INSTALL_UDEV" -eq 1 ]; then
    install_udev_rules
    exit 0
  fi
  echo "ERROR: choose a mode: --open-llvm, --download, --sdk PATH, --shell PATH --skel PATH, or --install-udev (try --help)." >&2
  exit 2
fi

if [ "$DO_DOWNLOAD" -eq 1 ] && [ -n "$SDK_ROOT" ]; then
  echo "ERROR: pass either --download or --sdk PATH, not both." >&2
  exit 2
fi

# ---------------------------------------------------------------------------
# Helper: resolve extracted SDK root containing rtos/qurt/computev73
# ---------------------------------------------------------------------------
find_sdk_root() {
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

# ---------------------------------------------------------------------------
# Step 1 (optional): Download & extract Qualcomm Hexagon SDK 6.7.0.0
# ---------------------------------------------------------------------------
if [ "$DO_DOWNLOAD" -eq 1 ]; then
  cat <<EOF
==> Qualcomm Hexagon SDK ${QUALCOMM_SDK_VERSION} (Bring-Your-Own-SDK download)

    Official download URL:
      ${QUALCOMM_SDK_URL}

    License notice:
      Qualcomm's Hexagon SDK is proprietary software licensed directly by
      Qualcomm Technologies, Inc. under the Qualcomm Hexagon SDK License / EULA.
      OXE does NOT bundle or redistribute Qualcomm SDK files; by continuing,
      you confirm that you have reviewed and accept Qualcomm's license terms
      for downloading and using the Hexagon SDK on this machine.
EOF

  if [ "$ACCEPT_EULA" -ne 1 ]; then
    if [ ! -t 0 ]; then
      echo "" >&2
      echo "ERROR: non-interactive stdin; re-run interactively to confirm Qualcomm's license," >&2
      echo "       or pass --accept-qualcomm-eula if you accept Qualcomm's Hexagon SDK license." >&2
      exit 1
    fi
    printf "\nType 'yes' to confirm you accept Qualcomm's Hexagon SDK license and download it: "
    read -r reply
    if [ "$reply" != "yes" ]; then
      echo "Aborted: Qualcomm Hexagon SDK license was not accepted." >&2
      exit 1
    fi
  else
    echo "    EULA confirmation: accepted via --accept-qualcomm-eula"
  fi

  mkdir -p "$SDK_CACHE_DIR"
  ZIP_PATH="$SDK_CACHE_DIR/Hexagon_SDK_Linux_6.7.0.zip"
  EXTRACT_DIR="$SDK_CACHE_DIR/extracted"

  EXISTING_SDK="$(find_sdk_root "$EXTRACT_DIR" || true)"
  if [ -n "$EXISTING_SDK" ]; then
    echo "==> Reusing already-extracted Hexagon SDK at: $EXISTING_SDK"
    SDK_ROOT="$EXISTING_SDK"
  else
    if [ ! -s "$ZIP_PATH" ]; then
      echo "==> Downloading Hexagon SDK ${QUALCOMM_SDK_VERSION} to $ZIP_PATH..."
      TMP_ZIP="$ZIP_PATH.part"
      rm -f "$TMP_ZIP"
      if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --continue-at - -o "$TMP_ZIP" "$QUALCOMM_SDK_URL"
      elif command -v wget >/dev/null 2>&1; then
        wget -c -O "$TMP_ZIP" "$QUALCOMM_SDK_URL"
      else
        echo "ERROR: neither curl nor wget is installed." >&2
        exit 1
      fi
      mv -f "$TMP_ZIP" "$ZIP_PATH"
    else
      echo "==> Reusing cached archive: $ZIP_PATH"
    fi

    echo "==> Extracting $ZIP_PATH into $EXTRACT_DIR..."
    rm -rf "$EXTRACT_DIR"
    mkdir -p "$EXTRACT_DIR"
    if command -v unzip >/dev/null 2>&1; then
      unzip -q "$ZIP_PATH" -d "$EXTRACT_DIR"
    elif command -v bsdtar >/dev/null 2>&1; then
      bsdtar -xf "$ZIP_PATH" -C "$EXTRACT_DIR"
    elif command -v python3 >/dev/null 2>&1; then
      python3 -I -m zipfile -e "$ZIP_PATH" "$EXTRACT_DIR"
    else
      echo "ERROR: install unzip, bsdtar, or python3 to extract $ZIP_PATH." >&2
      exit 1
    fi

    SDK_ROOT="$(find_sdk_root "$EXTRACT_DIR" || true)"
    if [ -z "$SDK_ROOT" ]; then
      echo "ERROR: extracted archive did not contain rtos/qurt/computev73/ under $EXTRACT_DIR" >&2
      exit 1
    fi
    echo "    Extracted SDK root: $SDK_ROOT"
  fi
fi

# ---------------------------------------------------------------------------
# Step 2 (optional): Build liboxn_skel_v73.so from open-source npu/oxn/dsp/
# ---------------------------------------------------------------------------
TEMP_BUILD_DIR=""
cleanup() {
  if [ -n "$TEMP_BUILD_DIR" ] && [ -d "$TEMP_BUILD_DIR" ]; then
    rm -rf "$TEMP_BUILD_DIR"
  fi
}
trap cleanup EXIT

if [ -z "$SKEL_BIN" ]; then
  if [ "$OPEN_LLVM" -eq 0 ] && [ -z "$SDK_ROOT" ]; then
    echo "ERROR: missing liboxn_skel_v73.so (pass --skel PATH, --sdk HEXAGON_SDK_ROOT, or --download)." >&2
    exit 1
  fi
  if [ ! -x "$DSP_BUILD_SCRIPT" ]; then
    echo "ERROR: DSP build script not found at $DSP_BUILD_SCRIPT" >&2
    exit 1
  fi

  if [ -n "$OUT_DIR" ]; then
    BUILD_OUT="$OUT_DIR"
  else
    TEMP_BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/oxn-dsp-build.XXXXXX")"
    BUILD_OUT="$TEMP_BUILD_DIR"
  fi

  BUILD_ARGS=(--out "$BUILD_OUT")
  if ((OPEN_LLVM)); then
    if ((BUILD_LLVM)); then "$SCRIPT_DIR/build-open-llvm.sh"; fi
    if [[ -n $LLVM_BIN ]]; then BUILD_ARGS+=(--llvm-bin "$LLVM_BIN"); fi
  else
    BUILD_ARGS+=(--sdk "$SDK_ROOT")
  fi
  if [ -n "$SYSROOT_DIR" ]; then
    BUILD_ARGS+=(--sysroot "$SYSROOT_DIR")
  fi

  "$DSP_BUILD_SCRIPT" "${BUILD_ARGS[@]}"
  SKEL_BIN="$BUILD_OUT/liboxn_skel_v73.so"
fi

if [ ! -f "$SKEL_BIN" ]; then
  echo "ERROR: liboxn_skel_v73.so not found at: $SKEL_BIN" >&2
  exit 1
fi

if [ "$BUILD_ONLY" -eq 1 ]; then
  TEMP_BUILD_DIR=""  # Keep the result even when --out was omitted.
  echo "==> Build-only complete: $SKEL_BIN"
  exit 0
fi

# ---------------------------------------------------------------------------
# Step 3: Verify Snapdragon X FastRPC runtime on this host
# ---------------------------------------------------------------------------
echo "==> Checking Snapdragon X FastRPC runtime..."
if [ ! -e /dev/fastrpc-cdsp ] && [ ! -e /dev/fastrpc-cdsp-secure ]; then
  echo "ERROR: neither /dev/fastrpc-cdsp nor /dev/fastrpc-cdsp-secure exists." >&2
  echo "       Ensure the qcom_fastrpc kernel driver and CDSP firmware are active." >&2
  echo "       (If cross-building on a non-Snapdragon host, pass --build-only --out DIR.)" >&2
  exit 1
fi

FASTRPC_LIB_FOUND=""
FASTRPC_CANDS=()
[ -n "${FASTRPC_LIB:-}" ] && FASTRPC_CANDS+=("$FASTRPC_LIB")
FASTRPC_CANDS+=(/usr/lib/libcdsprpc.so /usr/lib64/libcdsprpc.so /usr/lib/aarch64-linux-gnu/libcdsprpc.so)
for cand in "${FASTRPC_CANDS[@]}"; do
  if [ -r "$cand" ]; then
    FASTRPC_LIB_FOUND="$cand"
    break
  fi
done
if [ -z "$FASTRPC_LIB_FOUND" ]; then
  echo "ERROR: libcdsprpc.so not found (install open-source qualcomm/fastrpc, e.g. fastrpc package)." >&2
  exit 1
fi
echo "    FastRPC lib : $FASTRPC_LIB_FOUND"

# ---------------------------------------------------------------------------
# Step 4: Locate fastrpc_shell_unsigned_3
# ---------------------------------------------------------------------------
SHELL_INSTALLED_AT=""
if [ -z "$SHELL_BIN" ] && [ -n "$SDK_ROOT" ]; then
  SHELL_BIN=$(find "$SDK_ROOT" -name 'fastrpc_shell_unsigned_3' -type f 2>/dev/null | head -n 1 || true)
fi

if [ -n "$SHELL_BIN" ]; then
  if [ ! -f "$SHELL_BIN" ]; then
    echo "ERROR: --shell file not found: $SHELL_BIN" >&2
    exit 1
  fi
else
  # Qualcomm's Hexagon SDK 6.7.0.0 Linux archive does not bundle fastrpc_shell_unsigned_3
  # (it must match the device's booted qccdsp8380.mbn firmware). Reuse an existing install
  # if already present on the system.
  for cand in "$DEST/fastrpc_shell_unsigned_3" "$SYS_DSP_DIR/fastrpc_shell_unsigned_3" "/usr/lib/dsp/fastrpc_shell_unsigned_3"; do
    if [ -f "$cand" ]; then
      SHELL_INSTALLED_AT="$cand"
      break
    fi
  done
  if [ -z "$SHELL_INSTALLED_AT" ]; then
    cat >&2 <<EOF
ERROR: fastrpc_shell_unsigned_3 was not found in the SDK or system DSP directories.
       Qualcomm's Hexagon SDK 6.7.0.0 archive does not include fastrpc_shell_unsigned_3
       (it must match your Snapdragon device's booted qccdsp8380.mbn firmware).
       Supply it with --shell /path/to/fastrpc_shell_unsigned_3, or install it into
       ${SYS_DSP_DIR}/fastrpc_shell_unsigned_3 and re-run.
       (Your newly compiled skeleton is ready at: $SKEL_BIN)
EOF
    # Preserve the compiled skeleton if it was built in a temp directory
    if [ -n "$TEMP_BUILD_DIR" ]; then
      PRESERVED="${TMPDIR:-/tmp}/liboxn_skel_v73.so"
      cp -f "$SKEL_BIN" "$PRESERVED"
      echo "       Saved compiled skeleton to: $PRESERVED" >&2
    fi
    exit 1
  fi
  echo "    Existing shell : $SHELL_INSTALLED_AT"
fi

# ---------------------------------------------------------------------------
# Step 5: Install DSP artifacts into $DEST
# ---------------------------------------------------------------------------
install_file() {
  local src="$1"
  local dst="$2"
  local parent
  parent="$(dirname "$dst")"
  if [[ $parent == "$HOME/"* ]]; then
    mkdir -p "$parent"
    install -m 0644 "$src" "$dst"
  elif [ -d "$parent" ] && [ -w "$parent" ]; then
    install -m 0644 "$src" "$dst"
  elif [ ! -d "$parent" ] && [ -w "$(dirname "$parent")" ]; then
    mkdir -p "$parent"
    install -m 0644 "$src" "$dst"
  else
    sudo mkdir -p "$parent"
    sudo install -m 0644 "$src" "$dst"
  fi
}

echo "==> Installing Hexagon v73 DSP files into $DEST..."
if [ -n "$SHELL_BIN" ]; then
  # Avoid copying a file onto itself
  if [ ! -e "$DEST/fastrpc_shell_unsigned_3" ] || [ "$(realpath "$SHELL_BIN")" != "$(realpath "$DEST/fastrpc_shell_unsigned_3")" ]; then
    install_file "$SHELL_BIN" "$DEST/fastrpc_shell_unsigned_3"
  fi
  SHELL_INSTALLED_AT="$DEST/fastrpc_shell_unsigned_3"
fi

if [ ! -e "$DEST/liboxn_skel_v73.so" ] || [ "$(realpath "$SKEL_BIN")" != "$(realpath "$DEST/liboxn_skel_v73.so")" ]; then
  install_file "$SKEL_BIN" "$DEST/liboxn_skel_v73.so"
fi

if [ "$DEST" = "$SYS_DSP_DIR" ]; then
  if [ -w /usr/lib ]; then
    ln -sfn "$DEST" /usr/lib/dsp
  else
    sudo ln -sfn "$DEST" /usr/lib/dsp
  fi
fi

echo "==> Installed:"
ls -lh "$SHELL_INSTALLED_AT" "$DEST/liboxn_skel_v73.so"

if [ "$INSTALL_UDEV" -eq 1 ]; then
  install_udev_rules
fi

# Compute semicolon-separated DSP_LIBRARY_PATH / ADSP_LIBRARY_PATH hint
if [ "$DEST" = "$SYS_DSP_DIR" ]; then
  DSP_PATH_HINT="$SYS_DSP_DIR"
else
  DSP_PATH_HINT="${DEST};${SYS_DSP_DIR}"
fi

cat <<EOF

==> Next steps to enable Hexagon HMX prefill in oxe:

1. In ~/.config/oxe/models.toml, add an [environment] block (oxe serve clears
   ambient environment variables when spawning oxe-server):
     [environment]
     OXN_ATTENDED = "1"
     FASTRPC_LIB = "$FASTRPC_LIB_FOUND"
     DSP_LIBRARY_PATH = "$DSP_PATH_HINT"
     ADSP_LIBRARY_PATH = "$DSP_PATH_HINT"

   Note: oxe also auto-probes ~/.local/lib/oxe/dsp and ${SYS_DSP_DIR} when
   using "--oxe-npu-prefill", "auto".

2. Add "--oxe-npu-prefill", "device" (or "auto") to your model's arguments
   array in ~/.config/oxe/models.toml.

3. Restart oxe:
     systemctl --user restart oxe.service
EOF
if [ "$INSTALL_UDEV" -eq 0 ]; then
  cat <<'EOF'

4. Optional (for non-root access to /dev/fastrpc-* and /dev/cpu_dma_latency):
     tools/setup-hexagon-npu.sh --install-udev
EOF
fi
