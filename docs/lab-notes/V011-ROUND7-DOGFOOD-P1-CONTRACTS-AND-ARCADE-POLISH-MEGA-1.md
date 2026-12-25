# V011 Round 7 dogfood, contracts and Arcade polish

[Implementation](https://github.com/oxstack/oxe/commit/6bdedf256c85dd1938a3a308b18d02ac71043fbb) built on [PR #763](https://github.com/oxstack/oxe/commit/f2f4e472c8f42fdcdd84d4d58f2077682346f11e).

## What changed

- Standalone FITQ2 folders carry architecture and available runtime metadata. A regression removes the source checkpoint before registration, serving and authenticated CLI use. The child is a fixture. A separate tokenizer test checks JSON ranks. Packs without enough source metadata still need compatible configuration and tokenizer files for inference.
- Tuning fingerprints use size, modification time and up to 1 MiB of the GGUF header. This cache key does not verify payload integrity. Linux probes stay behind platform checks.
- Schema generation closes an open thinking span before constrained decoding. Legacy completions keep their OpenAI response shape and stream terminator. Cached messages enforce tool choice. Mixed batches retain conservative decode settings while allowing draft proposals. Shutdown interrupts future turns and marks health as draining.
- The router keeps the mesh worker on compatible reloads. Changing its model requires restart. The CLI and cluster handle additional aliases, authenticated requests, multipart edits and audio routes. Image requests enforce body and mesh tensor limits. Catalogs cannot supply mesh credentials.
- Arcade moves service and settings work off the UI thread, retries interrupted event streams, keeps Chat available during pulls and clears sensitive state on navigation. Local cockpit requests share a two-second deadline. Image Studio handles suffixed routes and registration refreshes.

## Verification

Linux x86_64 with Rust 1.100.1, locked dependencies, test optimization level zero and debug info disabled. The CLI fixtures ran in a private temporary directory outside Git worktrees. Fixture router ports use a separate range from typical ephemeral child ports after an intermittent authorization failure during parallel tests.

| Check | Result |
| --- | --- |
| Root formatting and Clippy across all targets with warnings denied | Passed |
| Native check, Clippy and tests for fitq, oxe-mesh, oxe-cli and server | Passed |
| Environment documentation and startup validation | 2 and 25 passed |
| Arcade workspace formatting, check, Clippy and tests | 78 tests passed |
| Image API tests, image headroom and standalone tokenizer ranks | 37 passed with 1 ignored, 2 passed and 1 passed respectively |
| Repository scan | Zero findings |

ARM-only image kernels remain for ARM64 CI. The local checks do not establish hardware throughput, live model quality, interactive desktop behavior or macOS runtime behavior.
