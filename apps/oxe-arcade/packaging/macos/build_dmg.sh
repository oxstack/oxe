#!/usr/bin/env bash
# Usage: build_dmg.sh [--app-only | --image-only] [oxe oxe-server]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$root/dist"
app="$out/OXE Arcade.app"
version=${FILE_VERSION:-0.8.0}
version=${version#v}
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$ ]]
mode=both
case ${1:-} in --app-only|--image-only) mode=$1; shift;; esac
[[ $# == 0 || $# == 2 ]] || exit 2
if [[ $mode != --image-only ]]; then
    (cd "$root" && cargo build --release --locked -p oxe-app)
    mkdir -p "$out"
    python3 "$here/assets.py" "$out"
    rm -rf "$app"
    bin="$app/Contents/MacOS"
    mkdir -p "$bin" "$app/Contents/Resources"
    cp "$out/OXEArcade.icns" "$app/Contents/Resources/"
    plist="$app/Contents/Info.plist"
    cp "$here/Info.plist" "$plist"
    for field in CFBundleShortVersionString CFBundleVersion; do
        plutil -replace "$field" -string "${version%%-*}" "$plist"
    done
    cp "${CARGO_TARGET_DIR:-$root/target}/release/oxe-app" "$bin/OXE Arcade"
    if [[ $# == 2 ]]; then
        cp "$1" "$bin/oxe"
        cp "$2" "$bin/oxe-server"
    fi
    for exe in "$bin"/*; do
        lipo -verify_arch arm64 "$exe"
        if otool -L "$exe" | tail -n +2 | grep -Ev '^[[:space:]]+(/System/Library/|/usr/lib/)'; then
            echo "Unexpected dylib dependency in $exe" >&2
            exit 1
        fi
        codesign --force --sign - "$exe"
    done
    codesign --force --sign - --entitlements "$here/entitlements.plist" "$app"
fi
codesign --verify --deep --strict "$app"
if [[ $mode != --app-only ]]; then
    dmg="$out/OXE-Arcade-$version-darwin-aarch64.dmg"
    rm -f "$dmg"
    dmgbuild -s "$here/dmg-settings.py" -D "app=$app" "OXE Arcade" "$dmg"
    hdiutil verify "$dmg"
fi
