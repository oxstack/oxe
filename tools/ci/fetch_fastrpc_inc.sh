#!/usr/bin/env bash
# Fetch the pinned open-source (BSD-3-Clause) Qualcomm FastRPC ABI headers needed to compile
# `oxe-server --features flash,flash-npu-device` (host-side dlopen shim only; no Qualcomm
# Hexagon SDK binaries or proprietary blobs).
#   tools/ci/fetch_fastrpc_inc.sh WORK_DIR
set -euo pipefail

FASTRPC_REPO=https://github.com/qualcomm/fastrpc.git
FASTRPC_REV=cee3789f0dad7238908acf3c6fded7d17a71ba6a
FASTRPC_LIC_SHA256=683e80f5436e6b0761139e626d2c764870ea0ed19b14916ef4c82772b99c4d44

WORK=${1:?usage: fetch_fastrpc_inc.sh WORK_DIR}
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)

pgit() {
  env -u GIT_ASKPASS -u SSH_ASKPASS -u GIT_CONFIG_PARAMETERS -u GIT_CONFIG_COUNT \
    GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0 \
    git -c credential.helper= -c core.askPass= -c http.extraHeader= \
        -c core.hooksPath=/dev/null -c init.defaultBranch=main -c advice.detachedHead=false "$@"
}

if [ ! -d "$WORK/.git" ]; then
  pgit init -q "$WORK"
  pgit -C "$WORK" remote add origin "$FASTRPC_REPO"
fi
pgit -C "$WORK" fetch -q --depth 1 origin "$FASTRPC_REV"
pgit -C "$WORK" checkout -q --detach FETCH_HEAD
test "$(pgit -C "$WORK" rev-parse HEAD)" = "$FASTRPC_REV"

echo "$FASTRPC_LIC_SHA256  $WORK/LICENSE.txt" | sha256sum -c -
test -f "$WORK/inc/remote.h"
test -f "$WORK/inc/AEEStdErr.h"
echo "fastrpc headers ready: $WORK/inc (BSD-3-Clause, rev $FASTRPC_REV)"
