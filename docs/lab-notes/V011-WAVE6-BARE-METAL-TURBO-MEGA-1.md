# Wave 6 · ARM64 projections, layer dispatch and turbo copy

This change stacks on #741 at `2fe9589c`. Measurements below use an x86_64 Linux build host. They establish no device throughput, end-to-end acceleration or production model quality. Keep Forge off pending physical-device ABBA runs with identical weights, cache state and prompt schedules.

## Projection checks

`OXE_FORGE_DISPATCH=auto` requires a matching build profile and CPU. Use `on` to test eligible ARM64 projections. The counters count output vectors across the process. Disabled dispatch has no misses. The packed GEMM generator specializes the pinned four-row interleaved reduction independently of the GEMV pair kernels. The Clang build disables implicit contraction in both translation units. A first differential run caught a one-ULP Q4_K discrepancy at K=2048 and N=512 without this setting.

QEMU 11.1.3 with CPU max ran the production harness for both Oryon and Apple schedules. GCC 14.3.1 and Clang 23.1.5 each passed 1,296 row comparisons per profile, 5,184 total with zero differing bits. The freestanding test also passed 48 tiles. The Mach-O check cross-assembled dense, GEMV and GEMM objects with Clang for arm64. It exercises syntax only.

The dispatch test uses deterministic packed data at [production sizes](V011-MESH-AND-FORGE-BURST-1.md), including MiniCPM5 2048 × 1024/2048/4096/8192, Qwen4 2048 × 512/2048/4096, and Nanbeige 2560 × 10240 and 3072 × 10752. It also checks all eight K specializations, three formats, a split output and a padded GEMM stride. This measures coverage at the projection boundary. Full-model fallback counts need a run with the actual weights.

| C++ compiler | Profile | Q4_K | Q6_K | Q8_0 | Fallbacks | Max ULP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GCC | Oryon | 533 | 533 | 534 | 0 | 0 |
| GCC | Apple | 533 | 533 | 534 | 0 | 0 |
| Clang | Oryon | 533 | 533 | 534 | 0 | 0 |
| Clang | Apple | 533 | 533 | 534 | 0 | 0 |

Each format covers 13 shapes with 36 GEMV rows across widths 1 through 8, one expert row and four GEMM rows per shape. The extra Q8_0 vector checks a split range. The test compares output bits with the matching compiler's pinned kernels.

Reproduce with a configured AArch64 Cargo linker and QEMU runner. Set CC and CXX for the standalone script. Clang targeting the GNU cross sysroot used `-fno-addrsig` for GNU assembly.

```sh
for profile in oryon apple; do
  bash crates/oxe-forge/tests/production/verify.sh "$profile"
  OXE_FORGE_PROFILE="$profile" OXE_FORGE_DISPATCH=on OXE_FORBID_FALLBACK=1 \
    cargo test --locked --target aarch64-unknown-linux-gnu -p kernels-sys --test forge_dispatch -- --ignored
done
bash crates/oxe-forge/tests/production/macho.sh
```

## Layer stage

`LayerTeam::layer` borrows one arena with the layout in `oxe_engine.h`. A fixed tape normalizes each input, projects paired output columns, applies caller-supplied cosine and sine pairs and adds a residual. Use identity pairs on unrotated channels. The caller supplies consecutive lane group size for barrier fan-in. Linux workers spin briefly then park on private futexes. No per-call heap allocation or token ring is required. The FP32 stage is opt-in through the model API.

The scalar Rust differential passed natively and under AArch64 QEMU at M=1, 4, 8 and 16, K=37 and N=46 with 1, 3 and 8 workers, 25 submissions each and 0 ULP error. Native and emulated C checks also passed invalid arguments, team reuse, ring wraparound and cancellation.

```sh
cargo test --release --locked -p oxe-silicon-abi --test layer -- --include-ignored --nocapture --test-threads=1
```

Two workers, 500 warm-ups and nine samples of 10,000 calls gave a median **289 ns** per C stage at M=1, K=1, N=2 and **270 ns** per empty Rust pool job with one barrier. The C measurement includes arithmetic. This is a dispatch comparison with different work and scheduling, with no demonstrated speedup.

## Serving contracts

On greedy turbo requests the short dense DFlash2 verifier counts fully matched live or workspace SAM tokens. Each run of eight earns one step from 16 to 32 to 64 rows including the anchor, at most one step per proposal. Rejection or a position discontinuity resets to 16. The wide packed path requires the existing Linux Nanbeige verifier checks. Other shapes retain their verifier limits. The target still checks every accepted token.

An explicitly loaded OXS2 sidecar records only aggregate hits and attempts from contiguous turbo decode. A single atomic compare and exchange may drop a sample during a drain. A background worker reads the counts every 25 ms and halves the history after 32 samples. Below one hit in eight it suppresses speculative prefetch while continuing to score forecasts. No labels enter target acceptance or persisted state.

```sh
oxe qual MODEL.gguf all 8192
cargo test --locked -p server --lib sse_throughput -- --ignored --nocapture
```

The CLI returns one JSON report. The standalone binary retains JSON lines. Top-1 agreement and unordered top-five set equality are teacher-forced diagnostics. The pass gates cover mean and p99 KL, two-sided hard locks and JSON keys, strict replay, cache isolation, free-running JSON, tool call, exact code copy, edit and three retrieval probes. Copy compares every byte including whitespace.

The negative control ran `oxe qual fixture.gguf all 1024` under AArch64 QEMU on one CPU using a synthetic one-layer tied-weight Llama fixture from `model::testkit::transformer_layers` with context metadata extended to 1024. All three modes returned mean and p99 KL 0, 100% top-1 and top-five set agreement and zero hard-lock violations. All three failed JSON, tool, edit, exact-copy and retrieval probes. The report correctly returned `passed=false` and exit status 2 for these untrained weights. Its K=32 weights do not exercise Forge. No production GGUF was supplied.

SSE holds only already verified text, with an inter-token gap at most 10 ms and an 8 ms deadline checked on each token. First token, logprobs, stop and end-of-burst handling stay immediate. The formatter microbenchmark measures one million synthetic tokens with no sockets, network backpressure or model evaluation.

| Input grouping | Frames | Median input tokens/s across five runs |
| --- | ---: | ---: |
| One at a time | 1,000,000 | 9,665,895 |
| Bursts of 16 | 62,501 | 15,424,758 |

The extra frame in the second row is the first token. The 8 ms threshold is a check while draining queued tokens. OS scheduling and transport stalls can still delay delivery.
