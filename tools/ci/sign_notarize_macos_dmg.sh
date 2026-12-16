#!/usr/bin/env bash
# Sourced only after the CLI archive passes notarization. Reuse its ephemeral
# keychain, unexported signing identity and notarytool authentication array.
set +x
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true && ${GITHUB_REF_TYPE:-} == tag &&
   ${GITHUB_WORKFLOW_REF:-} == */.github/workflows/release.yml@refs/tags/* ]] || exit 1
arcade=apps/oxe-arcade
app="$arcade/dist/OXE Arcade.app"
DMG="$arcade/dist/OXE-Arcade-v${FILE_VERSION#v}-darwin-aarch64.dmg"
sign_arcade() {
    codesign --force --timestamp --sign "$APPLE_SIGNING_IDENTITY" --keychain "$KEYCHAIN" "$@" >/dev/null 2>&1
}
notarize_arcade() {
    xcrun notarytool submit "$1" "${auth[@]}" --wait --timeout 30m --output-format json \
        > "$WORK/arcade-result.json" 2>/dev/null
    jq -e '.status == "Accepted"' "$WORK/arcade-result.json" >/dev/null
}
for name in oxe oxe-server; do
    exe="$app/Contents/MacOS/$name"
    if [[ -f $exe ]]; then sign_arcade --options runtime "$exe"; fi
done
sign_arcade --options runtime --entitlements "$arcade/packaging/macos/entitlements.plist" "$app"
ditto -c -k --keepParent "$app" "$WORK/arcade.zip"
notarize_arcade "$WORK/arcade.zip"
xcrun stapler staple "$app"
xcrun stapler validate "$app"
codesign --verify --deep --strict "$app"
spctl --assess --type execute "$app"
"$arcade/packaging/macos/build_dmg.sh" --image-only
sign_arcade "$DMG"
notarize_arcade "$DMG"
xcrun stapler staple "$DMG"
xcrun stapler validate "$DMG"
codesign --verify --deep --strict "$DMG"
spctl --assess --type open --context context:primary-signature "$DMG"
mkdir -p dist
cp "$DMG" dist/
