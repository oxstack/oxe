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

Run **dev-build** manually on the candidate branch before tagging. This
builds artifacts without publishing. Check the macOS signing step for both
version strings and **Apple notarization accepted**. Missing credentials skip
signing on manual builds, so a green run alone is insufficient. Ordinary
development pushes omit Apple credentials. Tagged releases require all six
secrets declared in [release-build.yml](../.github/workflows/release-build.yml)
and fail before packaging if signing, execution or notarization fails.

Both binaries use hardened runtime without entitlements. Metal compiles
shader source for the GPU. The resident Vulkan JIT emits SPIR-V, and the
direct Vulkan `dlopen` sites in `model` and `qwen4exp` are Linux-only.
Neither binary maps generated CPU instructions on macOS. Revisit this
audit if a backend introduces executable mappings or runtime library loading.
