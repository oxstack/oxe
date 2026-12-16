#!/usr/bin/env bash
# Run from the checkout on a dedicated macOS runner. Never trace credentials.
set +x
set -euo pipefail
umask 077
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin

if [[ ${1:-} != --cleanup ]]; then
    case ${1:-false} in
        true|false) required=${1:-false} ;;
        *) echo "Expected true, false or --cleanup" >&2; exit 1 ;;
    esac
    for name in APPLE_DEVELOPER_ID_P12_BASE64 APPLE_DEVELOPER_ID_P12_PASSWORD \
        APPLE_SIGNING_IDENTITY APPLE_NOTARY_KEY_BASE64 APPLE_NOTARY_KEY_ID APPLE_NOTARY_ISSUER_ID; do
        if [[ -z ${!name:-} ]]; then
            if [[ $required == true ]]; then
                echo "::error::Missing $name for required macOS signing" >&2
                exit 1
            fi
            echo "::notice::Missing $name. Skipping optional macOS signing and notarization."
            exit 0
        fi
        export -n "${name?}"
    done
fi

KEYCHAIN="${RUNNER_TEMP:?}/oxe-signing.keychain-db"
WORK="$RUNNER_TEMP/oxe-signing"
ZIP="$RUNNER_TEMP/oxe-notary.zip"
KEY_FILE="$WORK/notary.p8"

cleanup() {
    local failed=0
    if [[ -f $WORK/search-list ]]; then
        xargs /usr/bin/security list-keychains -d user -s < "$WORK/search-list" || failed=1
    fi
    if [[ -f $KEYCHAIN ]]; then
        /usr/bin/security delete-keychain "$KEYCHAIN" || failed=1
    fi
    rm -f "$KEYCHAIN" "$ZIP" || failed=1
    rm -rf "$WORK" || failed=1
    return "$failed"
}

if [[ ${1:-} == --cleanup ]]; then
    cleanup
    exit 0
fi
mkdir "$WORK"
trap 'cleanup || exit 1' EXIT
trap 'exit 1' HUP INT TERM

echo "Preparing temporary signing keychain"
/usr/bin/security list-keychains -d user > "$WORK/search-list"
KEYCHAIN_PASS=$(openssl rand -hex 24)
/usr/bin/security create-keychain -p "$KEYCHAIN_PASS" "$KEYCHAIN"
/usr/bin/security unlock-keychain -p "$KEYCHAIN_PASS" "$KEYCHAIN"
/usr/bin/security list-keychains -d user -s "$KEYCHAIN"
printf '%s' "$APPLE_DEVELOPER_ID_P12_BASE64" | base64 -D > "$WORK/signing.p12"
printf '%s' "$APPLE_NOTARY_KEY_BASE64" | base64 -D > "$KEY_FILE"
# security and codesign can print the certificate subject even on success.
/usr/bin/security import "$WORK/signing.p12" -k "$KEYCHAIN" -P "$APPLE_DEVELOPER_ID_P12_PASSWORD" \
    -T /usr/bin/codesign -T /usr/bin/security >/dev/null 2>&1
/usr/bin/security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$KEYCHAIN_PASS" "$KEYCHAIN" >/dev/null 2>&1
rm -f "$WORK/signing.p12"

auth=(--key "$KEY_FILE" --key-id "$APPLE_NOTARY_KEY_ID" --issuer "$APPLE_NOTARY_ISSUER_ID")
if [[ ${3:-} == --image-only ]]; then
    source tools/ci/sign_notarize_macos_dmg.sh
    exit 0
fi

mkdir "$WORK/bin"
BIN_DIR=${2:-./target/release}
for bin in "$BIN_DIR/oxe" "$BIN_DIR/oxe-server"; do
    echo "Signing $bin"
    /usr/bin/codesign --force --options runtime --timestamp --sign "$APPLE_SIGNING_IDENTITY" \
        --keychain "$KEYCHAIN" "$bin" >/dev/null 2>&1
    /usr/bin/codesign --verify --strict --verbose=2 "$bin"
    details=$(/usr/bin/codesign --display --verbose=4 "$bin" 2>&1)
    grep -q '^Authority=Developer ID Application:' <<< "$details"
    grep -Eq '^Timestamp=.+' <<< "$details"
    grep -Eq 'flags=.*[(]runtime[)]' <<< "$details"
    echo "Verified Developer ID Application, hardened runtime and secure timestamp"
    "$bin" --version
    cp "$bin" "$WORK/bin/"
done

# Standalone Mach-O files cannot be stapled. Gatekeeper retrieves Apple's
# online ticket on first assessment of the signed binaries in the tarball.
/usr/bin/ditto -c -k --keepParent "$WORK/bin" "$ZIP"
echo "Waiting for Apple notarization"
result="$WORK/result.json"
rc=0
/usr/bin/xcrun notarytool submit "$ZIP" "${auth[@]}" --wait --timeout 30m --output-format json \
    > "$result" 2>/dev/null || rc=$?
if [[ $rc == 0 ]] && jq -e '.status == "Accepted"' "$result" >/dev/null 2>&1; then
    echo "Apple notarization accepted"
    if [[ ${3:-} == --arcade ]]; then
        source tools/ci/sign_notarize_macos_dmg.sh
    fi
    exit 0
fi

echo "::error::Apple notarization failed or timed out (exit $rc)" >&2
# Only report issue locations and codes. Free-form messages can include identity data.
if id=$(jq -er '.id | select(test("^[0-9a-fA-F-]{36}$"))' "$result" 2>/dev/null); then
    /usr/bin/xcrun notarytool log "$id" "${auth[@]}" 2>/dev/null |
        jq '{status, statusCode, issues: [.issues[]? | {severity, code, path, architecture, docUrl}]}'
fi
exit 1
