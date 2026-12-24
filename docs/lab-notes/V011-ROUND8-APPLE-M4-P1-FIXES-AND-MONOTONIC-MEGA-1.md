# Round 8 on Apple M4 Pro

Development measurements for v0.11.0 on Apple M4 Pro, 48 GiB, macOS arm64,
Metal. The workspace version remains 0.9.9. The [audit build](https://github.com/oxstack/oxe/tree/f065213992c12818f7c3293f3cd8138b1fd0014c)
includes #763 and #765 over main at 2ba3960c. The later mainline
squash c7f8031e had the same tree as #763 and was merged without
changing the audit build's source.

All measured runs passed strict parity and steady-state allocation
checks. Universal mode ordering, Qwen4 at 105 strict tok/s and consistent
Klein completion within 29 seconds remain open.

## Protocol

Rust 1.100.1, locked release, incremental compilation disabled, LTO off,
eight codegen units. Build the server library test with the flash feature.
Run the ignored `native_metal_modes_abba` test in a fresh process per column,
with `OXE_METAL=auto`, `OXE_PREWARM=1`, `OXE_FORBID_FALLBACK=1`,
eight threads and a 5,120-position context. All models reused existing
weight caches. MiniCPM5 and Nanbeige used copy-on-write clones.
The pilots, including two Nanbeige starts stopped by a scratch file limit,
are excluded. Compilation finished before the measured series.

Each of prose, Rust, warm edit, 4,096-token copy and tool JSON starts
from a strict prompt snapshot. Each process runs plain, strict, fast,
turbo and the reverse order. Report 640 retained tokens per mode divided
by elapsed decode seconds, including overshoot. Strict comparisons check
two passes of 320 tokens against same-backend plain greedy decoding.
The digest covers a single 320-token reference. Relaxed outputs may differ.
The Metal counter measures net allocated bytes over each decode arm.
It excludes initialization, host RSS and allocations outside the counter.
No cross-backend numerical or release claim follows from these tests.

## Qwen4-35B-A3B UD-Q4_K_S

Native MTP depth three throughout. A uses defaults. B sets
`OXE_METAL_DENSE8=on` and `OXE_METAL_CONC=off`. Validate all four logs
in order with `tools/lab/m4-night/year1_abba.py`.

Strict 320-token SHA-256 `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 50.015 | 49.677 | 50.307 | 51.678 |
| plain copy tok/s | 47.572 | 45.293 | 47.216 | 49.361 |
| strict tok/s | 99.132 | 96.192 | 95.778 | 99.096 |
| strict copy tok/s | 148.460 | 143.157 | 145.220 | 150.356 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 98.912 | 97.893 | 98.043 | 100.942 |
| fast copy tok/s | 166.037 | 163.520 | 163.317 | 165.369 |
| fast matching sequences | 10/10 | 8/10 | 10/10 | 10/10 |
| turbo tok/s | 102.688 | 103.627 | 100.946 | 105.167 |
| turbo copy tok/s | 164.844 | 163.860 | 162.407 | 165.113 |
| turbo matching sequences | 8/10 | 8/10 | 8/10 | 8/10 |
| 4K prefill ms | 5289.869 | 5267.687 | 5265.855 | 5270.897 |
| cold edit ms | 1175.236 | 1158.844 | 1160.701 | 1162.439 |
| warm edit ms | 2002.672 | 944.137 | 898.739 | 894.126 |

Strict means were 99.114 and 95.985 tok/s (−3.16%). Both B runs
trailed both A runs and the 105 tok/s target. Keep defaults. A averaged
99.114 strict, 99.927 fast and 103.928 turbo. A1 had a fast inversion
and an unusually slow warm edit. No observations were removed.

## MiniCPM5-15B-A2.5B Q4_K_M and DSpark

A uses the seven-proposal drafter and 16 verification lanes with the
default neural width policy. B limits the next neural tree after a
two-token commit to six lanes in fast and four in turbo. Copy width
is unchanged. Both models' A1 measurements preceded the candidate build.
B1, B2 and A2 followed it, in order for each model. No builds overlapped
measurement.

Strict 320-token SHA-256 `828db09cd0f279b5cb60b5f63d326a212c1cb1c766817c275008824797e6cb95`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 77.449 | 77.022 | 77.508 | 77.919 |
| plain copy tok/s | 67.680 | 67.880 | 68.467 | 69.266 |
| strict tok/s | 100.028 | 100.267 | 101.063 | 101.024 |
| strict copy tok/s | 190.537 | 191.518 | 191.594 | 191.304 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 97.821 | 98.021 | 97.741 | 101.268 |
| fast copy tok/s | 190.737 | 191.064 | 191.515 | 190.491 |
| fast matching sequences | 9/10 | 10/10 | 10/10 | 10/10 |
| turbo tok/s | 99.601 | 99.479 | 98.886 | 99.097 |
| turbo copy tok/s | 191.969 | 191.154 | 190.552 | 190.556 |
| turbo matching sequences | 7/10 | 4/10 | 4/10 | 5/10 |
| 4K prefill ms | 4074.017 | 4097.046 | 4139.468 | 4089.399 |
| cold edit ms | 746.808 | 763.068 | 754.493 | 747.202 |
| warm edit ms | 263.527 | 240.737 | 254.649 | 259.867 |

A averaged 100.526 strict, 99.545 fast and 99.349 turbo. Fast lost
168 ms relative to strict across the A1 Rust pair. The B fast warm
edit pairs took 1,740 and 1,750 ms compared with 1,619 and 1,630 ms
strict. The narrower trees did not pay for themselves. Reject B.

A second experiment replaced the width change with earlier exact SAM
verification. It lowered the direct-copy threshold from eight matched
tokens to six in fast and four in turbo. It did not change strict or
skip verification. The two fresh processes recorded the following rates.

| Run | Strict tok/s | Fast tok/s | Turbo tok/s |
|---|---:|---:|---:|
| C1 | 98.70 | 98.70 | 98.43 |
| C2 | 100.25 | 99.78 | 99.57 |

Neither experiment established the requested ordering. Keep the original
MiniCPM5 policy, including opt-in routing changes. These comparisons
cannot isolate timing-dependent calibration from system load.

## Nanbeige 4.3 3B Q6_K and Q4_K_M DFlash2

The model uses resident prompt chunks and hybrid decode. A uses the
existing defaults. B limits live copy to 16 rows on macOS and limits
the next neural tree after an anchor-only commit to four rows in
the two capped-vocabulary modes.

Strict 320-token SHA-256 `553d924b21b2cc28e4b79bd768346f015ce6ce1d4b3fb5ad06ac845f5f058d3c`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 27.967 | 29.039 | 28.984 | 28.924 |
| plain copy tok/s | 22.664 | 23.677 | 25.564 | 24.529 |
| strict tok/s | 39.722 | 34.995 | 40.179 | 36.488 |
| strict copy tok/s | 68.308 | 65.912 | 72.294 | 59.762 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 37.490 | 33.876 | 40.153 | 35.203 |
| fast copy tok/s | 67.338 | 64.351 | 72.500 | 71.227 |
| fast matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| turbo tok/s | 36.008 | 38.173 | 36.511 | 31.047 |
| turbo copy tok/s | 52.702 | 72.395 | 62.514 | 61.106 |
| turbo matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| 4K prefill ms | 11240.172 | 11231.192 | 12341.099 | 11749.128 |
| cold edit ms | 2062.283 | 1984.848 | 2089.524 | 2117.566 |
| warm edit ms | 2057.438 | 1932.353 | 1925.604 | 1856.213 |

In A1 the 4K turbo copy used three calls per pass with up to 31
proposals, versus four calls with up to 15 in fast. The pair cost
2,429 ms versus 1,901 ms. The packed wide-copy kernel is Linux-only.
B increased mean turbo copy from 56.904 to 67.455 tok/s, but the
overall ordering still varied. Even strict, whose policy was unchanged,
ranged from 34.995 to 40.179 tok/s.

Two additional processes removed the neural-width change and kept the
16-row copy cap. These are follow-ups, outside the four-run comparison.

| Run | Strict tok/s | Fast tok/s | Turbo tok/s |
|---|---:|---:|---:|
| C1 | 37.21 | 33.06 | 33.83 |
| C2 | 38.00 | 33.40 | 36.81 |

Turbo exceeded fast in both, though fast remained slower than strict.
The C2 fast warm edit took 4,500 ms versus 2,788 ms strict. All modes
matched the reference on every Nanbeige case. The [final code](https://github.com/oxstack/oxe/tree/6669e4c1b474cdcf43a533836f916747f54fd7d2)
retains the cap only on the macOS arm64 turbo path. C capped the shared
copy window before this narrowing. Fast had no workspace scope in this
test and did not use that window. The final commit also removed redundant
CLI slot setup. The C executable included the separate MiniCPM5 experiment,
which never runs on Nanbeige. The combined build is measured separately below.

## Combined build

A fresh release build of 6669e4c1 ran the complete protocol once per
model with default settings. Rates are tok/s. Each row includes two
320-token strict passes against plain.

| Model | Plain | Strict | Fast | Turbo | Strict parity | Steady growth |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | 50.315 | 99.556 | 100.084 | 90.323 | 320/320 | 0 B |
| MiniCPM5 | 77.182 | 99.776 | 100.574 | 98.140 | 320/320 | 0 B |
| Nanbeige | 29.256 | 33.132 | 37.757 | 35.544 | 320/320 | 0 B |

None met the requested ordering in this final run. Both Qwen4 Rust
passes together took 2,157 ms in turbo and 1,251 ms in strict with 40
calls apiece. The cause of the delay is unresolved. The Nanbeige turbo
copy improvement did not ensure overall monotonicity.

## Allocation checks

Each process records 40 decode intervals. Nonzero changes on Qwen4 were
2,679,996,416 B for the first plain arm, 62,914,560 B for the first
speculative arm and 21,299,200 B for the first 4K arm. MiniCPM5 used
170,000,384 B and 250,806,272 B for the first plain and speculative arms.
Every other interval measured 0 B, including all Nanbeige intervals.

## Klein 1024² and VAE

Run the ignored release `resident_projection_trajectory` integration test
in `image-flow` with `metal-fixtures`. The full-size seeded synthetic
fixture includes four Euler steps and a resident synthetic VAE. Timings
exclude setup. All three runs matched both Round 7 FP32 digests with
0 B net Metal growth. One run met 29 s. The mean was 29.188 s.

| Seconds | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|
| DiT | 27.575 | 27.267 | 28.333 |
| VAE | 1.454 | 1.465 | 1.463 |
| Total | 29.032 | 28.735 | 29.798 |

- Latent `12b8cee19d16b36af5499b04a90bf80d17397116f343b5a72a7bacdf037445df`
- RGB `7f1ba0a8ebb42e3dc3e5acc876d8f8aa27f50cb137e4ebb676c69b7046ff08db`

## Integration

On the audit build, the release server ran MiniCPM5 with resident
DSpark on loopback at context 5,120. Strict, fast, turbo and strict
chat calls returned HTTP 200 with 32 tokens each at temperature zero.
The final strict message matched the first. Streaming reached DONE.
Health, slots and metrics returned HTTP 200. Shutdown exited 0.
This checks the inference server directly. The supervisor and GUI
were outside this live test. Arcade passed all 80 tests in the merged
tree. The physical Metal step suite passed, including the concurrent
budget scenario simulated with overlapping claims and a retry.

Rust 1.100.1 passed workspace formatting, locked all-target Clippy with
warnings denied, both environment documentation tests, all 25 startup
checks and the CLI runtime environment scrubbing test. The repository
scan found no SDK material or secrets. Optional Vulkan shader warnings
were outside the tested Metal path.
