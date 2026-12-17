#!/usr/bin/env bash
# Usage: build_dmg.sh [--app-only | --image-only] [oxe oxe-server]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$root/dist"
app="$out/OXE Arcade.app"
version=${FILE_VERSION:-$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$root/Cargo.toml")}
version=${version#v}
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$ ]]
mode=both
case ${1:-} in --app-only|--image-only) mode=$1; shift;; esac
if [[ $mode != --image-only && $# != 2 ]]; then
    echo "Pass paths to both oxe and oxe-server" >&2
    exit 2
fi
if [[ $mode != --image-only ]]; then
    (cd "$root" && OX_BUILD_VERSION="$version" cargo build --release --locked -p oxe-app)
    mkdir -p "$out"
    "${DMG_PYTHON:-python3}" "$here/assets.py" "$out"
    rm -rf "$app"
    bin="$app/Contents/MacOS"
    mkdir -p "$bin" "$app/Contents/Resources"
    cp "$out/OXEArcade.icns" "$app/Contents/Resources/"
    plist="$app/Contents/Info.plist"
    cp "$here/Info.plist" "$plist"
    for field in CFBundleShortVersionString CFBundleVersion; do
        plutil -replace "$field" -string "${version%%-*}" "$plist"
    done
    plutil -insert OXEVersion -string "$version" "$plist"
    cp "${CARGO_TARGET_DIR:-$root/target}/release/oxe-app" "$bin/OXE Arcade"
    cp "$1" "$bin/oxe"
    cp "$2" "$bin/oxe-server"
    engine=$(cd "$(dirname "$1")/../.." && pwd)
    if [[ -d "$engine/licenses" ]]; then
        cp "$engine/LICENSE" "$engine/NOTICE" "$engine/THIRD_PARTY_NOTICES" "$app/Contents/Resources/"
        cp -R "$engine/licenses" "$app/Contents/Resources/"
    else
        repo=$(cd "$root/../.." && pwd)
        cp "$repo/LICENSE" "$repo/NOTICE" "$repo/THIRD_PARTY_NOTICES" "$app/Contents/Resources/"
        mkdir -p "$app/Contents/Resources/licenses"
        cp "$repo/vendor/ggml-subset/LICENSE" "$app/Contents/Resources/licenses/ggml-subset-LICENSE"
        if [[ -n ${OXF_GGML_PROD:-} ]]; then
            "$repo/tools/ci/flash_licenses.sh" package "$OXF_GGML_PROD" "$app/Contents/Resources"
        fi
        libomp_lic=$(find -H /opt/homebrew/opt/libomp -maxdepth 3 \( -iname 'LICENSE*' -o -iname 'COPYING*' \) -type f 2>/dev/null | head -n1 || true)
        if [[ -n $libomp_lic ]]; then
            cp "$libomp_lic" "$app/Contents/Resources/licenses/libomp-LICENSE"
        fi
        (cd "$repo" && tools/ci/crate_licenses.sh oxe-cli "$app/Contents/Resources/licenses/crates/oxe-cli")
        server_features=()
        if [[ -n ${OXF_GGML_PROD:-} ]]; then server_features=(--features flash); fi
        (cd "$repo" && tools/ci/crate_licenses.sh server "$app/Contents/Resources/licenses/crates/server" ${server_features[@]+"${server_features[@]}"})
    fi
    for exe in "$bin"/*; do
        lipo "$exe" -verify_arch arm64
        if otool -L "$exe" | tail -n +2 | grep -Ev '^[[:space:]]+(/System/Library/|/usr/lib/)'; then
            echo "Unexpected dylib dependency in $exe" >&2
            exit 1
        fi
        /usr/bin/codesign --force --sign - "$exe"
    done
    /usr/bin/codesign --force --sign - --entitlements "$here/entitlements.plist" "$app"
fi
/usr/bin/codesign --verify --deep --strict "$app"
if [[ $mode != --app-only ]]; then
    dmg="$out/OXE-Arcade-v$version-darwin-aarch64.dmg"
    rm -f "$dmg"
    "${DMGBUILD_BIN:-dmgbuild}" -s "$here/dmg-settings.py" -D "app=$app" "OXE Arcade" "$dmg"
    /usr/bin/hdiutil verify "$dmg"
fi
