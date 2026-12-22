#!/usr/bin/env bash
# Package release binaries into one tarball with a usr/bin/ tree, the licences, the notices and a
# README.txt.
#   tools/ci/package.sh NAME VERSION DIST_DIR TARGET_DIR BIN [BIN...]
# Writes DIST_DIR/NAME-VERSION-PLATFORM-aarch64.tar.gz and its .sha256.
# The licence scan covers the workspace package that owns each binary (binary_packages.py).
# Used by .github/workflows/release-build.yml.
set -euo pipefail
NAME=$1 VERSION=$2 DIST=$3 TARGET=$4
shift 4
[ $# -ge 1 ] || { echo "no binaries given" >&2; exit 2; }
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) platform=darwin ;;
  Linux-*) platform=linux ;;
  *) echo "unsupported build platform" >&2; exit 1 ;;
esac
if ! command -v sha256sum >/dev/null; then
  sha256sum() { shasum -a 256 "$@"; }
fi
STEM="$NAME-$VERSION-$platform-aarch64"
stage_root=$(mktemp -d)
trap 'rm -rf -- "$stage_root"' EXIT
STAGE=$stage_root/$STEM
mkdir -p "$STAGE/usr/bin" "$STAGE/licenses" "$DIST"

for b in "$@"; do
  [ -f "$TARGET/release/$b" ] || { echo "missing binary: $TARGET/release/$b" >&2; exit 1; }
  install -m 0755 "$TARGET/release/$b" "$STAGE/usr/bin/$b"
done
# Build into fresh staging after any cache restore. Never pick up a local
# skeleton from the checkout, the SDK build, or a previous target directory.
if [[ $platform == linux && ${BUNDLE_OPEN_LLVM:-0} == 1 ]]; then
  "$ROOT/tools/setup-hexagon-npu.sh" --open-llvm --build-only --out "$STAGE/usr/lib/oxe/dsp"
fi
cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$ROOT/THIRD_PARTY_NOTICES" "$STAGE/"
cp "$ROOT/vendor/ggml-subset/LICENSE" "$STAGE/licenses/ggml-subset-LICENSE"
packages=$("$ROOT/tools/ci/binary_packages.py" "$@")
for package in $packages; do
  features=()
  if [[ $package == server ]]; then
    if [[ $platform == linux && -n ${FASTRPC_LICENSE:-} ]]; then
      features=(--features "flash,flash-npu-device")
      cp "$FASTRPC_LICENSE" "$STAGE/licenses/fastrpc-LICENSE"
      "$ROOT/tools/ci/flash_licenses.sh" package "${OXF_GGML_PROD:?expected the release ggml build directory}" "$STAGE"
    elif [[ $platform == linux || -n ${OXF_GGML_PROD:-} ]]; then
      features=(--features flash)
      "$ROOT/tools/ci/flash_licenses.sh" package "${OXF_GGML_PROD:?expected the release ggml build directory}" "$STAGE"
      if [[ $platform == darwin ]]; then
        libomp_lic=$(find -H /opt/homebrew/opt/libomp -maxdepth 3 \( -iname 'LICENSE*' -o -iname 'COPYING*' \) -type f 2>/dev/null | head -n1 || true)
        if [[ -z $libomp_lic ]]; then
          echo "error: libomp licence not found under /opt/homebrew/opt/libomp" >&2
          exit 1
        fi
        cp "$libomp_lic" "$STAGE/licenses/libomp-LICENSE"
      fi
    fi
  elif [[ $package == oxe-cli && $platform == linux && -n ${FASTRPC_LICENSE:-} ]]; then
    features=(--features npu-device)
  fi
  (cd "$ROOT" && tools/ci/crate_licenses.sh "$package" "$STAGE/licenses/crates/$package" ${features[@]+"${features[@]}"})
done

if [[ $platform == darwin ]]; then
  cat > "$STAGE/README.txt" <<EOF
$NAME $VERSION for Apple Silicon M1–M4 (macOS 15+ arm64)
M1 uses NEON DotProd and Metal V3 for eligible prompts.
M2–M4 use I8MM, BF16 and SME2 when detected at runtime.
Run usr/bin/oxe-server --model /path/to/model.gguf
Model weights are supplied separately. See LICENSE, NOTICE and licenses/.
EOF
  COPYFILE_DISABLE=1 tar -C "$stage_root" -czf "$DIST/$STEM.tar.gz" "$STEM"
  (cd "$DIST" && sha256sum "$STEM.tar.gz" > "$STEM.tar.gz.sha256")
  exit 0
fi

# Highest glibc symbol version any binary needs.
glibc=$(for b in "$STAGE"/usr/bin/*; do objdump -T "$b"; done | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -n1)
glibc=${glibc#GLIBC_}
sums=$(cd "$STAGE/usr/bin" && sha256sum -- *)
repo=${GITHUB_REPOSITORY:-oxstack/oxe}

cat > "$STAGE/README.txt" <<EOF
$NAME $VERSION for Linux on ARM64 (aarch64)
$(printf '%*s' $((${#NAME} + ${#VERSION} + 26)) '' | tr ' ' '=')

Built by GitHub Actions from the tagged source of https://github.com/$repo
  source commit: ${GITHUB_SHA:-unknown}
  ref:           ${GITHUB_REF_NAME:-unknown}
  workflow run:  ${GITHUB_SERVER_URL:-https://github.com}/$repo/actions/runs/${GITHUB_RUN_ID:-unknown}
  toolchain:     $(rustc --version), $(cc --version | head -n1)
Nobody builds these binaries by hand; the release workflows are
$repo/.github/workflows/release.yml (tag) and dev-build.yml (rolling dev).

Binaries (usr/bin/):
$sums

CPU: ARMv8.6-A with dotprod, i8mm, fp16 and bf16, no SVE needed. Tuned for and measured
on the Snapdragon X Elite (X1E80100). Qwen4 text inference is also verified on the
Lenovo IdeaCentre Mini 01Q8X10 (Snapdragon X Plus X1P42100). The Rust code is
compiled with target-cpu=oryon-1 and the vendored ggml kernels with
-march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme. A core without i8mm or bf16 is expected
to stop with "Illegal instruction"; this has not been tested.
OS:  Linux aarch64 with glibc $glibc or newer.

oxe-server includes the native Flash and Qwen4 CPU engines plus optional Hexagon v73 NPU
host support (dlopen of open-source libcdsprpc.so only; no Qualcomm Hexagon SDK binaries are
bundled). The pinned build sources and licences are recorded in FLASH-SOURCE-LICENSES.json and
licenses/.

Usage: README.md of https://github.com/$repo. No model weights are included.

Verify after downloading both platform archives and SHA256SUMS from the same release:
  sha256sum -c SHA256SUMS
  gh attestation verify $STEM.tar.gz --repo $repo \\
    --signer-workflow $repo/.github/workflows/release.yml   (tag release)
  gh attestation verify $STEM.tar.gz --repo $repo \\
    --signer-workflow $repo/.github/workflows/dev-build.yml (rolling dev prerelease)

Licences: LICENSE (MIT, this project), NOTICE, THIRD_PARTY_NOTICES, licenses/ (the vendored
ggml subset, and every Rust crate in licenses/crates/).
EOF

epoch=${SOURCE_DATE_EPOCH:-$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || date +%s)}
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$epoch" \
    -C "$(dirname "$STAGE")" -czf "$DIST/$STEM.tar.gz" "$STEM"
(cd "$DIST" && sha256sum "$STEM.tar.gz" > "$STEM.tar.gz.sha256")
echo "glibc>=$glibc"
cat "$DIST/$STEM.tar.gz.sha256"
