#!/usr/bin/env bash
# Works on headless macOS runners. Check the actual mounted Finder metadata.
set -euo pipefail
dmg=${1:?pass a disk image}
mountpoint=$(mktemp -d)
/usr/bin/hdiutil attach -readonly -nobrowse -mountpoint "$mountpoint" "$dmg"
trap '/usr/bin/hdiutil detach "$mountpoint"' EXIT
(
    cd "$mountpoint"
    app="OXE Arcade.app"
    /usr/bin/codesign --verify --deep --strict "$app"
    plutil -lint "$app/Contents/Info.plist"
    test "$(readlink Applications)" = /Applications
    version=$(plutil -extract OXEVersion raw "$app/Contents/Info.plist")
    [[ "$(plutil -extract CFBundleShortVersionString raw "$app/Contents/Info.plist")" == "${version%%-*}" ]]
    [[ "${dmg##*/}" == "OXE-Arcade-v$version-darwin-aarch64.dmg" ]]
    for name in "OXE Arcade" oxe oxe-server; do
        exe="$app/Contents/MacOS/$name"
        test -f "$exe" && test -x "$exe" || { echo "Missing executable: $exe" >&2; exit 1; }
    done
    for notice in LICENSE NOTICE THIRD_PARTY_NOTICES licenses/ggml-subset-LICENSE \
        licenses/BigMoeOnEdge-LICENSE licenses/llama.cpp-LICENSE licenses/libomp-LICENSE \
        licenses/crates/oxe-cli/INDEX.txt licenses/crates/server/INDEX.txt; do
        test -s "$app/Contents/Resources/$notice" || { echo "Missing notice: $notice" >&2; exit 1; }
    done
    cmp .VolumeIcon.icns "$app/Contents/Resources/OXEArcade.icns"
    for exe in "$app/Contents/MacOS/"*; do
        lipo "$exe" -verify_arch arm64
        if otool -L "$exe" | tail -n +2 | grep -Ev '^[[:space:]]+(/System/Library/|/usr/lib/)'; then
            echo "Unexpected dylib dependency in $exe" >&2
            exit 1
        fi
    done
    for name in "OXE Arcade" oxe oxe-server; do
        actual=$("$app/Contents/MacOS/$name" --version)
        echo "$actual"
        [[ "$actual" == "$name $version" ]] || exit 1
    done
    "${DMG_PYTHON:-python3}" - <<'PY'
from ds_store import DSStore
from PIL import Image
from pathlib import Path
import subprocess
import tempfile

with DSStore.open(".DS_Store", "r") as store:
    fields = {(r.filename, r.code): r.value for r in store}
assert fields["Applications", b"Iloc"] == (516, 218)
assert fields["OXE Arcade.app", b"Iloc"] == (164, 218)
assert "680, 420" in fields[".", b"bwsp"]["WindowBounds"]
assert fields[".", b"icvp"]["backgroundImageAlias"]
for suffix, scale in [("", 1), ("@2x", 2)]:
    with Image.open(f".background/dmg-background{suffix}.png") as image:
        assert image.size == (680 * scale, 420 * scale)
# iconutil decodes Apple's ic04 and ic05 representations too.
with tempfile.TemporaryDirectory() as tmp:
    icons = Path(tmp) / "test.iconset"
    subprocess.run(["iconutil", "-c", "iconset", ".VolumeIcon.icns", "-o", icons], check=True)
    for pt in (16, 32, 128, 256, 512):
        for suffix, scale in [("", 1), ("@2x", 2)]:
            with Image.open(icons / f"icon_{pt}x{pt}{suffix}.png") as image:
                assert image.size == (pt * scale,) * 2
PY
)
