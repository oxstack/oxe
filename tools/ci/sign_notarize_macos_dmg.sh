#!/usr/bin/env bash
# Sourced separately for the app and image. Each invocation has a fresh
# keychain, unexported signing identity and notarytool authentication array.
set +x
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true && ${GITHUB_REF_TYPE:-} == tag &&
   ${GITHUB_WORKFLOW_REF:-} == */.github/workflows/release.yml@refs/tags/* ]] || exit 1
arcade=apps/oxe-arcade
app="$arcade/dist/OXE Arcade.app"
DMG="$arcade/dist/OXE-Arcade-v${FILE_VERSION#v}-darwin-aarch64.dmg"
sign_arcade() {
    /usr/bin/codesign --force --timestamp --sign "$APPLE_SIGNING_IDENTITY" --keychain "$KEYCHAIN" "$@" >/dev/null 2>&1
}
notarize_arcade() {
    /usr/bin/xcrun notarytool submit "$1" "${auth[@]}" --wait --timeout 30m --output-format json \
        > "$WORK/arcade-result.json" 2>/dev/null
    jq -e '.status == "Accepted"' "$WORK/arcade-result.json" >/dev/null
}
if [[ $3 == --arcade ]]; then
    # Replace the ad-hoc helpers with the signed, notarized CLI binaries.
    for name in oxe oxe-server; do
        /bin/cp "$BIN_DIR/$name" "$app/Contents/MacOS/$name"
        /usr/bin/codesign --verify --strict "$app/Contents/MacOS/$name"
    done
    sign_arcade --options runtime --entitlements "$arcade/packaging/macos/entitlements.plist" "$app"
    /usr/bin/ditto -c -k --keepParent "$app" "$WORK/arcade.zip"
    notarize_arcade "$WORK/arcade.zip"
    /usr/bin/xcrun stapler staple "$app"
    /usr/bin/xcrun stapler validate "$app"
    /usr/bin/codesign --verify --deep --strict "$app"
    /usr/sbin/spctl --assess --type execute "$app"
    return 0
fi
[[ $3 == --image-only ]]
/usr/bin/hdiutil verify "$DMG"
sign_arcade "$DMG"
notarize_arcade "$DMG"
/usr/bin/xcrun stapler staple "$DMG"
/usr/bin/xcrun stapler validate "$DMG"
/usr/bin/codesign --verify --deep --strict "$DMG"
/usr/sbin/spctl --assess --type open --context context:primary-signature "$DMG"
mkdir -p dist
cp "$DMG" dist/
