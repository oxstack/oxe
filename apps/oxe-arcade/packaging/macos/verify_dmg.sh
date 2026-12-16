#!/usr/bin/env bash
# Works on headless macOS runners. Check the actual mounted Finder metadata.
set -euo pipefail
dmg=${1:?pass a disk image}
mountpoint=$(mktemp -d)
hdiutil attach -readonly -nobrowse -mountpoint "$mountpoint" "$dmg"
trap 'hdiutil detach "$mountpoint"' EXIT
(
    cd "$mountpoint"
    app="OXE Arcade.app"
    codesign --verify --deep --strict "$app"
    plutil -lint "$app/Contents/Info.plist"
    test "$(readlink Applications)" = /Applications
    test -x "$app/Contents/MacOS/OXE Arcade"
    cmp .VolumeIcon.icns "$app/Contents/Resources/OXEArcade.icns"
    for exe in "$app/Contents/MacOS/"*; do
        lipo -verify_arch arm64 "$exe"
        if otool -L "$exe" | tail -n +2 | grep -Ev '^[[:space:]]+(/System/Library/|/usr/lib/)'; then
            echo "Unexpected dylib dependency in $exe" >&2
            exit 1
        fi
    done
    python3 - <<'PY'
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
