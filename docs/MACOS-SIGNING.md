# Verifying Apple Silicon releases

For official tags starting with v0.8.0, verify the Sigstore SLSA provenance
of the downloaded archive, then check both Apple Developer ID signatures.
Run these commands in a clean download directory with the tag you installed.

```sh
tag=v0.8.0
archive="oxe-$tag-darwin-aarch64.tar.gz"
gh attestation verify "$archive" --repo oxstack/oxe \
  --signer-workflow oxstack/oxe/.github/workflows/release.yml
tar -xzf "$archive"
cd "oxe-$tag-darwin-aarch64"
for bin in usr/bin/oxe usr/bin/oxe-server; do
  codesign -dvv "$bin"
  codesign --verify --strict --check-notarization "$bin"
done
```

Look for a Developer ID Application authority, a secure timestamp and the
runtime flag. Standalone Mach-O executables cannot carry stapled tickets.
Gatekeeper can contact Apple on first assessment. Leave quarantine intact.

An optional policy check with `spctl --assess --type execute --verbose=4 usr/bin/oxe`
can report “the code is valid but does not seem to be an app” for either
command-line executable. Use the `codesign --check-notarization` check above
to verify the ticket independently of that app assessment.

## Release checks

Configure the GitHub `release` environment with a required reviewer and
allow deployments only from tags matching `v*`. Restrict who can create
those tags with a tag ruleset. Store these six secrets **only** in that
environment and remove any repository or organization copies available
to this repository.

- `APPLE_DEVELOPER_ID_P12_BASE64`
- `APPLE_DEVELOPER_ID_P12_PASSWORD`
- `APPLE_SIGNING_IDENTITY`
- `APPLE_NOTARY_KEY_BASE64`
- `APPLE_NOTARY_KEY_ID`
- `APPLE_NOTARY_ISSUER_ID`

[release-build.yml](../.github/workflows/release-build.yml) produces unsigned
archives. PRs, `dev-build.yml` and manual branch dispatches have no access
to the environment secrets. Only the `sign-darwin-aarch64` job in
[release.yml](../.github/workflows/release.yml) signs and notarizes the
macOS binaries on public repository `v*` tags. Both signing and publication
use `environment: release`. Missing credentials, signing failures, rejected
notarization or incorrect versions block publication. Checksums and
provenance cover the repacked signed archive.

To test signing before a stable release, push a release candidate tag such
as `v0.8.0-rc.1`. Have the required reviewer approve signing, then check
both version strings and **Apple notarization accepted** before approving
publication. This rehearsal publishes a GitHub prerelease.

Both binaries use hardened runtime without entitlements. Metal compiles
shader source for the GPU. The resident Vulkan JIT emits SPIR-V, and the
direct Vulkan `dlopen` sites in `model` and `qwen4exp` are Linux-only.
Neither binary maps generated CPU instructions on macOS. Revisit this
audit if a backend introduces executable mappings or runtime library loading.
