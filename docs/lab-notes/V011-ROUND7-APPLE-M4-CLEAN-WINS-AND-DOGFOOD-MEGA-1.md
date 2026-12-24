# Round 7 on Apple M4 Pro

Development measurements on Apple M4 Pro, 48 GiB, macOS 27.3 arm64, Metal.
These are local qualification results for v0.11.0 development. The workspace
still reports 0.9.9. No release or cross-backend numerical claim follows.

The first series used the benchmark paths in
[3e63e952](https://github.com/oxstack/oxe/tree/3e63e9529f67d735ed5cec72d87e7cef9d89ae62).
The binary was built during development before the final CLI discovery
and test changes. The harness opens the indicated drafts directly and
does not use CLI discovery. The later tool guard is measured separately.
The integration retains fd67601f, #760 and #761. Main's #761 squash
had the same tree as merging 5133e560 with 423d7479.

## Method

Rust 1.100.1, locked release builds with incremental compilation disabled,
LTO off and eight codegen units. Build the server library tests with
`--features flash` and run `native_metal_modes_abba --ignored --nocapture`.
Use fresh processes in A1, B1, B2, A2 order. Each process uses eight
threads, 5,120 context positions, `OXE_METAL=auto`, `OXE_PREWARM=1`
and `OXE_FORBID_FALLBACK=1`. The flag covers instrumented paths only.
MiniCPM5 and Nanbeige reuse copy-on-write clones of existing repacked
caches. Qwen4 reuses an existing expert file. A cold MiniCPM5 launch
hit the file cap before repacking. A separate Qwen4 pilot overlapped
compilation. Both were excluded and the entire series restarted.

A sets `OXE_METAL_ACTIVITY=off`. B uses the new default. Qwen4 also
changes drafter, so its difference measures both changes together.
Within each prompt the order is plain, strict, fast, turbo, turbo,
fast, strict, plain. Each arm restores a strict prompt snapshot.
The five cases cover prose, Rust, a warm edit, a 4,096-token copy and
JSON tool arguments. Divide 640 retained tokens by total decode seconds
per mode per process, including last-burst overshoot. Copy uses 128.
`tools/lab/m4-night/year1_abba.py` checks the order, both 320-token
strict comparisons against plain on the same backend, prompt sizes and
the digest across all four processes. Relaxed modes may change tokens.
The Metal counter measures net allocation during each decode arm.
It excludes model setup, process RSS and allocations outside that counter.

## Qwen4-35B-A3B UD-Q4_K_S

A uses a BF16 DFlash2 GGUF at depth seven, loaded with the engine's
Q4_K draft quantization. B uses embedded MTP at depth three.
Strict means were 78.45 and 98.81 tok/s (+25.9%). DFlash2 led on strict
copy. The fast B2 JSON passes took 1,922 and 994 ms and are included.
Native MTP strict took 28 calls across the two JSON passes in each run.
Fast took 40 and turbo took 62 and 61. The relaxed continuations lost
repeated spans. This motivated testing exact argument boundaries.

Strict 320-token SHA-256 `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 51.144 | 50.954 | 51.100 | 51.097 |
| plain copy tok/s | 49.422 | 47.950 | 47.487 | 47.869 |
| strict tok/s | 78.773 | 98.381 | 99.230 | 78.133 |
| strict copy tok/s | 162.402 | 148.204 | 150.970 | 160.341 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 77.909 | 97.964 | 80.427 | 77.913 |
| fast copy tok/s | 161.116 | 164.639 | 165.098 | 160.456 |
| fast matching sequences | 6/10 | 7/10 | 6/10 | 6/10 |
| turbo tok/s | 81.950 | 99.024 | 97.358 | 80.913 |
| turbo copy tok/s | 160.337 | 164.986 | 164.662 | 160.701 |
| turbo matching sequences | 6/10 | 6/10 | 6/10 | 6/10 |
| 4K prefill ms | 5272.346 | 5331.217 | 5274.724 | 5268.071 |
| cold edit ms | 1223.038 | 1159.971 | 1171.962 | 1171.466 |
| warm edit ms | 820.934 | 888.512 | 911.727 | 809.212 |

## MiniCPM5-15B-A2.5B Q4_K_M with DSpark

The Metal drafter uses seven proposals and 16 verification lanes.
B averaged 99.12 strict, 98.73 fast and 97.95 turbo tok/s. Fast took
85 and 90 calls across each pair of warm edits compared with 69 and 77
strict. Turbo used fewer calls overall but did not offset their cost.
Aggressive expert pruning stays opt-in given the earlier measured drift.

Strict 320-token SHA-256 `828db09cd0f279b5cb60b5f63d326a212c1cb1c766817c275008824797e6cb95`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 76.937 | 76.406 | 77.009 | 77.086 |
| plain copy tok/s | 68.229 | 67.275 | 68.116 | 67.425 |
| strict tok/s | 99.073 | 99.374 | 98.870 | 96.785 |
| strict copy tok/s | 191.267 | 191.687 | 190.876 | 190.952 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 101.297 | 98.847 | 98.618 | 99.575 |
| fast copy tok/s | 190.546 | 191.405 | 190.363 | 190.101 |
| fast matching sequences | 10/10 | 10/10 | 10/10 | 9/10 |
| turbo tok/s | 98.418 | 98.463 | 97.431 | 98.475 |
| turbo copy tok/s | 190.508 | 190.836 | 190.523 | 191.567 |
| turbo matching sequences | 5/10 | 6/10 | 4/10 | 4/10 |
| 4K prefill ms | 4078.641 | 4149.648 | 4071.403 | 4073.283 |
| cold edit ms | 749.070 | 747.304 | 743.844 | 760.391 |
| warm edit ms | 280.528 | 257.349 | 256.602 | 263.468 |

## Nanbeige 4.3 3B Q6_K with Q4_K_M DFlash2

Strict 320-token SHA-256 `553d924b21b2cc28e4b79bd768346f015ce6ce1d4b3fb5ad06ac845f5f058d3c`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 30.322 | 27.082 | 27.668 | 29.198 |
| plain copy tok/s | 26.657 | 21.767 | 25.822 | 24.431 |
| strict tok/s | 39.087 | 32.112 | 37.227 | 39.210 |
| strict copy tok/s | 72.480 | 53.930 | 67.224 | 67.651 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 39.328 | 35.170 | 35.637 | 32.741 |
| fast copy tok/s | 72.614 | 65.395 | 66.525 | 70.467 |
| fast matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| turbo tok/s | 37.671 | 32.772 | 26.283 | 33.019 |
| turbo copy tok/s | 54.410 | 53.703 | 46.691 | 53.809 |
| turbo matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| 4K prefill ms | 11404.698 | 12710.364 | 11739.249 | 12205.872 |
| cold edit ms | 2176.845 | 2181.651 | 2217.970 | 2182.404 |
| warm edit ms | 2081.131 | 1910.411 | 1898.740 | 1778.446 |

Nanbeige used resident Metal for eligible prompt chunks and hybrid
decode. B strict averaged 34.67 tok/s versus 39.15 in A. This series
did not reproduce the earlier activity gain. Plain speed also changed.
The activity guard is an App Nap control, with an explicit off switch.
The 4K turbo copy generated 80 tokens to retain 64 because the initial
benchmark omitted the worker's remaining-output limit. The table keeps
that cost. No model satisfied the requested mode ordering consistently.

### Metal allocation accounting

Each of the four processes per model recorded 40 decode intervals.

| Model | First plain (B) | First speculative (B) | First 4K (B) | Other intervals (B) |
|---|---:|---:|---:|---:|
| Qwen4 DFlash2 | 2,681,634,816 | 62,914,560 | 21,299,200 | 0 |
| Qwen4 MTP | 2,679,996,416 | 62,914,560 | 21,299,200 | 0 |
| MiniCPM5 DSpark | 170,000,384 | 250,806,272 | 0 | 0 |
| Nanbeige | 0 | 0 | 0 | 0 |

The existing DSpark scratch arena remains enabled. Zero net growth after
warmup does not establish zero allocations during initialization.

## Klein 1024²

Run the release `image-flow` integration test `metal_klein` with
`--features metal-fixtures`, selecting the ignored
`resident_projection_trajectory` test. The seeded full-size synthetic
fixture uses four Euler updates and a resident synthetic VAE. The timings
exclude setup. A sets `OXE_METAL_KLEIN64=off` and B leaves it unset.
The 64×64 tile is the resident default on Apple Silicon with at least
36 GiB. The queue retains the 32×32 path for unsupported pipelines.

| Seconds | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| DiT | 29.665 | 27.257 | 27.918 | 29.075 |
| VAE | 1.498 | 1.452 | 1.545 | 1.460 |
| Total | 31.166 | 28.711 | 29.466 | 30.538 |

Mean total time fell from 30.852 to 29.088 seconds (5.7%).
Each step and VAE check reported zero net Metal growth. All four runs
matched these FP32 SHA-256 digests. PSNR was not remeasured.

- Latent `12b8cee19d16b36af5499b04a90bf80d17397116f343b5a72a7bacdf037445df`
- RGB `7f1ba0a8ebb42e3dc3e5acc876d8f8aa27f50cb137e4ebb676c69b7046ff08db`

## Live service and tuning

[Admission and service changes](https://github.com/oxstack/oxe/tree/030160331ee2b40a9b3db834df971fc8e5e6c2a0)
were tested on loopback with a temporary `oxe serve`, the MiniCPM5
target above and automatic DSpark. Use a physical, private runtime
directory with no symlink components and an isolated home and cache.
The first runtime directory used a symlink and was rejected. A direct
launch then failed because automatic CPU-sized placement exceeded
the resident Metal context. With Metal required, automatic admission
now limits the context to 32,768. Explicit sizes are preserved.
The child confirmed resident decode, verification and DSpark with
`OXE_FORBID_FALLBACK=1`. The final run used temperature zero.

| Check | Observed |
|---|---|
| Non-streaming strict chat | HTTP 200, 32 tokens, cold |
| Follow-up with assistant history | HTTP 200, 330 cached tokens |
| Streaming | 9 nonempty deltas and DONE |
| Mid-stream disconnect | Client closed after two deltas. Next request completed |
| Fast, turbo, strict | All returned their requested mode. Final strict message matched initial strict |
| JSON schema | Validated `{"color":"blue"}` against a single-value enum, 6 tokens |
| Health and status | Both HTTP 200. Health also passed after schema request |
| Slots and metrics | Both HTTP 200, one slot, 482 bytes of Prometheus text |
| Shutdown | Exit 0, no request timeouts |

The listener forwards read-only slots and metrics from a ready child
for local callers. No model load is triggered by a scrape. A disconnect
followed by successful service tests recovery, not the precise GPU
cancellation time.

Qwen4 admission at 16,384 context reported native MTP by default with
both drafts present and selected the companion with `--spec-type
draft-dflash2`. Native preference was already in the merged base.
The explicit type had previously failed to search past an embedded head.

On MiniCPM5, fresh and cached `oxe tune` took 690 and 25 ms respectively.
Both chose 6 decode cores, 12 prefill cores, verification width 8 and
Forge off. A later pair of cached calls took 465 and 40 ms under build
load. The CPU witnesses require finite bitwise equality (0 ULP).
The tuning key reads up to 16 MiB of header, size and modification
time. Model integrity checks and first-time repack hashing are separate.
The optional lossy FITQ2 overlay trial requires a faster projection with
relative RMS error at most 25% on each panel. This engineering threshold
was tested with synthetic vectors. No full overlay or quality sweep was
run. The CPU Fq3p5 projection mask also separates persisted draft states.

## Follow-up runs

The second Qwen4 ABBA holds activity on and native MTP at depth three
throughout. A uses the original binary. B uses
[f6c4696c](https://github.com/oxstack/oxe/tree/f6c4696c0654ea828ccbfcf54a8671b80d4f54c4)
with the greedy Metal tool-argument guard and the production copy
budget in the harness. Release debug information was disabled for B.
The budget hook only changes the Nanbeige engine in this comparison.
The guard recognizes an incomplete named tool call at its argument
value boundary. It does not parse or validate a schema.

Strict 320-token SHA-256 `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 50.984 | 51.330 | 51.077 | 50.999 |
| plain copy tok/s | 48.206 | 49.169 | 48.314 | 47.352 |
| strict tok/s | 98.461 | 95.990 | 99.949 | 96.704 |
| strict copy tok/s | 152.048 | 149.880 | 149.577 | 147.912 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 97.026 | 96.241 | 100.626 | 90.360 |
| fast copy tok/s | 165.490 | 165.002 | 164.811 | 164.699 |
| fast matching sequences | 7/10 | 8/10 | 10/10 | 6/10 |
| turbo tok/s | 97.993 | 94.464 | 106.091 | 100.171 |
| turbo copy tok/s | 165.706 | 166.687 | 165.233 | 164.831 |
| turbo matching sequences | 6/10 | 8/10 | 8/10 | 6/10 |
| 4K prefill ms | 5334.075 | 5273.495 | 5274.877 | 5274.685 |
| cold edit ms | 1168.033 | 1162.906 | 1163.240 | 1158.011 |
| warm edit ms | 870.401 | 896.661 | 818.392 | 846.373 |

On JSON, fast and turbo required 40 and 62 verification calls per
process in A. Each required 28 in B, and all eight guarded fast and
turbo continuations matched plain. B1 still contained a 1,343 ms
turbo JSON pass. The B means were 97.97 strict, 98.43 fast and
100.28 turbo tok/s. Only B2 achieved the requested ordering individually.

A single Nanbeige follow-up with the same B binary and activity on
retained all 320 strict tokens per pass, matched all ten sequences in
each relaxed mode and measured 0 B net decode growth. The 4K turbo
copy now generated exactly 64 tokens in three calls on both passes.
Rates were 32.844 strict, 37.651 fast and 36.816 turbo tok/s across
the five prompts, and 65.011, 61.171 and 60.120 on copy alone. This
fixes the benchmark overrun. The live worker already supplied the
budget. A single repeat does not qualify a new throughput default.

## Validation

Rust 1.100.1 passed workspace formatting, locked all-target Clippy with
warnings denied, both environment documentation tests and 25 server
startup checks. The repository scan reported zero findings. Five local
session tests passed, including both directions of a prompt-policy
switch. Three tuning tests, two thermal tests and the focused draft
discovery, draft identity and tool-boundary tests passed. No completed
suite hung or logged an inference fallback. Build scripts warned about
unavailable optional Vulkan shaders. The Metal runs do not test Vulkan.

Arcade passed `cargo check --locked` and `cargo test --locked` with
78 tests passed after the Metal compiler received access to a writable
module cache. The deployment target was macOS 15.0. The physical host
ran macOS 27.3, so macOS 15 runtime behavior and GUI interaction remain
unverified. A background local file lookup overlapped benchmarking.
No thermal or system-wide I/O isolation was attempted.
