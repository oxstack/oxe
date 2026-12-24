# Year-1 persistent Metal experiments

Apple M4 Pro, 48 GiB unified RAM, macOS arm64. This is a development
qualification. The changes start at Wave 10 `581aec8b` with main
`ebd55f02` merged. No new path is selected automatically. No measured
result here qualifies a new default. SME2 was not isolated.

## Execution and lifetime

- MiniCPM5 uses the existing full-vocabulary winner records. With
  `OXE_METAL_GPU_CHAIN=on`, a single GPU thread follows children of
  the current matched path by comparing ancestor masks and winning IDs.
  Its result feeds an indirect 64-group embedding dispatch into the first
  DSpark input row. This is the first operation of the next draft. The
  CPU still decides how much KV to retain and gathers committed hidden
  taps. The prediction is disposable. A table-offset or token mismatch
  requires the ordinary embedding and cannot change acceptance. Packed
  slots and continuation chunks are excluded. The producer and consumer
  each wait for their own command buffer. No new unwaited buffer or
  speculative KV writer is introduced. The experiment does not eliminate
  the entire host gap or implement autonomous rollback.
- The Qwen4 baseline already has tracked concurrent dispatch with explicit
  buffer barriers, a journal, and double-buffered history. In
  `OXE_METAL_CONC=off` the dispatch type alone changes. Auto and on keep
  the existing concurrent schedule. Serial diagnostics take precedence.
  No resource is marked untracked.
- `OXE_METAL_GDN_CONV_FUSE=on` computes four taps from immutable path
  positions and preserves the original four-channel SIMD normalization
  order. Each group reconstructs the Q and K components for its two
  recurrence rows. Only one group publishes each journal key. Forks
  recompute ancestor keys locally to avoid reading another group's
  unfinished journal. The existing history update writes a separate bank.
  Gates can run alongside the projections. This removes one dispatch and
  one buffer barrier per recurrent layer on the concurrent schedule.
  The cost is duplicate convolution work across groups. There is no
  claim that all Q/V scratch allocations disappear.
- `OXE_METAL_RESIDENT_KV=on` extends the existing Qwen4 queue set to
  its attention cache views. MiniCPM5 attaches weights and the angle table
  once and replaces the active KV allocation on rebind. Unbind removes it
  before the owner may release the mapping. Packed peer views remain
  burst-local. The sets require a macOS 15 SDK, macOS 15 at runtime and
  at least 36 GiB physical RAM. These measurements cover only the 48 GiB
  system. `OXE_METAL_ACTIVITY=on` holds a user-initiated activity for
  generation, active prefill and decode slices, and the mode benchmark.
  A dropped guard ends the activity, including on early return.
- Qwen4 Q4_K and IQ4_XS already use row panels. MiniCPM5 Q4_K and Q6_K
  already select register widths including dedicated 5, 6 and 7 kernels.
  `OXE_METAL_DENSE8=on` covers Qwen4 Q6_K and Q8_0 at 5–8 rows and
  Fq3p5 full projections at 2, 3, 5, 6 and 7. Fq3p5 greedy vocabulary
  reduction remains a separate kernel. The M=4 packed integer path
  and M=8 and 16 matrix paths retain Wave 10 arithmetic.
- The early stop compares log probabilities of the leading two MTP
  candidates before adding a node. Their common softmax denominator
  cancels. The greedy Metal calibration path alone uses the thresholds.
  DFlash2, sampled rejection and target verification are unchanged.
  `OXE_MTP_EARLY_STOP=on` selects the middle pair. Auto remains off.
- The resident Klein projection is named `klein_gemm` in this checkout.
  With `OXE_METAL_KLEIN64=on`, four SIMD groups share 8 KiB of panels
  and accumulate four 32 by 32 quadrants in FP32. The K order, embedding
  correction terms and final projection type are unchanged. The VAE
  already contains Winograd input, product and inverse kernels. No new
  VAE fusion or cross-step synchronization removal was qualified.

## Scratch audit

The GPU chain uses one DSpark scratch allocation for twelve disjoint
regions. The first region is also the indirect embedding destination.
The capacities follow the Rust admission checks of at most seven input
IDs and nine pending taps. Eight rows are reserved for draft panels and
sixteen for the combined K/V projection. The offset for pending norm
rows includes the norm region's base. There is no length-indexed map.
The original scratch path remains the control.

The resident MiniCPM5 RoPE table contains 128 floats per context position.
The flash attention workspace uses a fixed maximum of 16 rows and a
linear number of context tiles. The Qwen4 step encoder retains a fixed
set of buffers for up to 25 rows, including its 25 by 26 ancestor table.
Klein stores one fixed position table for 512 text and 4096 image rows.
This audit does not establish zero lifetime growth across every backend.
In particular, borrowed tap and peer views, screening buffers, state
advance and prompt staging have different allocation lifetimes. They
were not combined into one global arena.

## Reproduction

Use `CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`.
Build release library tests with `--locked -p fitq -p server -p oxe-metal
-p qwen4exp --features flash --lib --no-run`. Run each ignored filter
in a fresh process with `--ignored --nocapture`. Keep raw logs local.
Set `OXE_METAL=auto`, `OXE_PREWARM=1` and `OXE_FORBID_FALLBACK=1`.
For language tests set `OXE_TEST_MODEL` and `OXE_TEST_DRAFT` to the
target and draft, and set `OXE_MODEL_QWEN4` to the first target shard
only for Qwen4. For native MTP unset the draft.

The mode test restores a strict snapshot before each arm. It runs plain,
strict speculative, fast, turbo, turbo, fast, strict speculative and
plain in that order for each of five prompts. Each arm retains 64 tokens
per prompt. Timings include work beyond the final truncated burst.
Each process reports 640 retained tokens per mode divided by total decode
time. The two strict passes compare every token to plain. The digest
concatenates the first plain pass for the five prompts. Fast and turbo
agreement is descriptive. Warm edit measures the suffix after restoring a
512-token anchor. Cold edit includes the whole edited prompt. The 4K
measurement covers all 4096 input rows. Copy rates use only the two
64-token continuations of that repeated-source prompt per mode. They
measure the model continuing code, with no forced token substitution.

Run `python3 -I tools/lab/m4-night/year1_abba.py A1 B1 B2 A2` on four
complete `native_metal_modes_abba` logs. Use `wave10_abba.py` in the same
directory for four projection logs, or one mode log for its two passes.

## Physical correctness and allocation checks

Run `bash crates/qwen4exp/tests/metal_step.sh`. The fused path matched
the original convolution plus recurrence bit for bit for keys, output
and deltas at widths 1–8, 16 and 25. The three-row case forks. The
existing 25-width GDN replay suite also passed. Qwen4
`native_metal_window_rejection_replays_full_logits` passed with fusion,
dense panels and KV residency enabled.

For the two swarm tests set `OXE_QWEN4_MULTI_BATCH=1`,
`OXE_QWEN4_METAL_SWARM=1`, `OXE_HTTP_BATCH=on` and
`OXE_BATCH_MAX_SEQS=8`. The queue test uses eight distinct prompts,
a common prefix, private continuations and 16 greedy output tokens.
It measures peak admission, compares each sequence to its solo run,
rejects four consecutive copies of any period of one through four
tokens, and calls the actual GET /health service handler while jobs
are running. This is an in-process route test. It excludes sockets.
Builds were active during correctness checks, so queue rates are omitted.

| Active slots | Control health successes | Fusion and dense panels health successes |
|---:|---:|---:|
| 1 | 52 | 53 |
| 4 | 159 | 146 |
| 8 | 333 | 314 |
| 4 after reuse | 155 | 144 |

All queued outputs matched, and no tested loop pattern occurred.
The separate `metal_swarm_greedy` reference test passed through eight
slots. Memory admission skipped 16. Unset the batch overrides before
running the single-session cases.

- With the draft also supplied in `OXE_DFLASH2_MODEL`,
  `native_metal_dflash2_edit_parity` passed and measured 0 B device
  allocation change over 64 extra speculative ticks after warmup.
- With MiniCPM5 chaining, KV residency and `OXE_METAL_RESIDENT_PROFILE=wall`,
  `metal_spec_320` recorded 9,576,906,752 allocated bytes on the first
  DSpark sample and 9,747,038,208 for all 95 subsequent samples.
  This includes lazy target allocation. The separate
  `draft_views_release_on_either_drop_and_partial_failure` ownership
  test passed. Neither measurement proves zero leaks for every model.
- The Fq3p5 irregular panel test passed with dense panels enabled.
  It compares finite full projections against CPU bits and separately
  checks top-two results at K=N=2048 for M=2, 3, 5, 6 and 7.
- An exploratory M=4 probe packing two activation rows instead of two
  weight columns took approximately 850, 847, 880 and 944 microseconds
  with loop unroll factors 1, 2, 4 and 8. The unchanged control was
  about 797 microseconds. Compilation was active during this screening
  run. The slower variants were discarded.

## Full projection ABBA

K=2048, N=65536, synthetic per-format weights. Each cell is median GPU
/ wall microseconds. Each timed trial averages 18 projections. The first
three trials warm up. Each A log pools ten trials per control format from
`linear_bandwidth`, each B log uses five Fq3p5 trials from
`metal_fitq_35`. The control rows share B logs. The repeated GPU outputs
and CPU comparisons passed. This checks each format against its own
weights. It does not compare the quality of different quantizations.

| M | A control | A1 | B1 Fq3p5 | B2 Fq3p5 | A2 |
|---:|---|---:|---:|---:|---:|
| 1 | Q4_K | 418.816 / 428.687 | 333.993 / 344.241 | 333.944 / 344.148 | 419.143 / 428.764 |
| 1 | Q6_K | 444.471 / 454.992 | 333.993 / 344.241 | 333.944 / 344.148 | 444.316 / 454.279 |
| 4 | Q4_K | 660.354 / 670.037 | 799.924 / 812.347 | 799.785 / 810.738 | 660.160 / 669.554 |
| 4 | Q6_K | 750.558 / 760.235 | 799.924 / 812.347 | 799.785 / 810.738 | 750.413 / 759.736 |
| 8 | Q4_K | 1208.941 / 1218.866 | 1050.243 / 1064.081 | 1049.333 / 1062.773 | 1209.805 / 1219.560 |
| 8 | Q6_K | 1604.789 / 1614.358 | 1050.243 / 1064.081 | 1049.333 / 1062.773 | 1604.912 / 1614.449 |
| 16 | Q4_K | 2210.337 / 2220.233 | 1494.167 / 1507.389 | 1496.653 / 1512.079 | 2211.354 / 2220.753 |
| 16 | Q6_K | 1977.846 / 1987.322 | 1494.167 / 1507.389 | 1496.653 / 1512.079 | 1977.334 / 1987.044 |

Fq3p5 led both controls at widths 1, 8 and 16. At four rows it missed
650 microseconds and trailed both controls. The table uses the final isolated sweep
after build cache cleanup. An earlier sweep had the same ordering.

## MiniCPM5-15B-A2.5B Q4_K_M with DSpark

The control uses the resident target and DSpark. B adds
`OXE_METAL_GPU_CHAIN=on` and `OXE_METAL_RESIDENT_KV=on`.
Both use the activity guard. Cold edit has 591 rows and warm edit
has 79 rows. The combined strict mean rose from 97.661 to 98.408 tok/s
(+0.76%). This does not isolate the two switches, clear the 3% gate or
establish a consistent gain in the other modes.

Strict 320-token SHA-256 `828db09cd0f279b5cb60b5f63d326a212c1cb1c766817c275008824797e6cb95`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 76.196 | 77.525 | 77.599 | 76.979 |
| plain copy tok/s | 67.569 | 66.277 | 67.272 | 67.154 |
| strict tok/s | 97.948 | 97.568 | 99.248 | 97.374 |
| strict copy tok/s | 190.416 | 191.467 | 190.540 | 190.493 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 99.845 | 97.645 | 100.906 | 97.642 |
| fast copy tok/s | 190.452 | 191.378 | 190.979 | 190.704 |
| fast matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| turbo tok/s | 96.925 | 97.660 | 97.963 | 99.808 |
| turbo copy tok/s | 190.330 | 191.171 | 190.721 | 191.120 |
| turbo matching sequences | 4/10 | 5/10 | 4/10 | 4/10 |
| 4K prefill ms | 4067.080 | 4068.926 | 4278.929 | 4180.105 |
| cold edit ms | 737.795 | 737.816 | 742.559 | 748.674 |
| warm edit ms | 246.627 | 271.574 | 296.576 | 286.111 |

## Qwen4-35B-A3B UD-Q4_K_S with BF16 DFlash2

A uses the resident baseline. B enables the concurrent encoder,
GDN register fusion, eight-row dense panels and KV residency.
Both use the activity guard. Cold edit has 730 rows and warm edit
has 218 rows. The control already uses concurrent dispatch. The
combined arm regressed from 79.562 to 64.576 strict tok/s (−18.84%).
It stays disabled.

Strict 320-token SHA-256 `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 50.325 | 45.050 | 45.857 | 49.930 |
| plain copy tok/s | 46.250 | 41.836 | 42.719 | 47.119 |
| strict tok/s | 81.103 | 61.650 | 67.501 | 78.020 |
| strict copy tok/s | 161.229 | 107.421 | 108.649 | 160.385 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 80.196 | 60.366 | 63.668 | 74.630 |
| fast copy tok/s | 161.774 | 99.009 | 94.188 | 160.225 |
| fast matching sequences | 6/10 | 6/10 | 6/10 | 6/10 |
| turbo tok/s | 88.524 | 62.593 | 66.105 | 83.122 |
| turbo copy tok/s | 161.827 | 99.994 | 95.011 | 160.306 |
| turbo matching sequences | 6/10 | 6/10 | 6/10 | 6/10 |
| 4K prefill ms | 5308.174 | 5960.264 | 5421.631 | 5273.382 |
| cold edit ms | 1185.826 | 1284.773 | 1181.972 | 1175.275 |
| warm edit ms | 919.394 | 901.876 | 873.418 | 869.754 |

## Nanbeige 4.3 3B Q6_K with Q4_K_M DFlash2

A disables the activity guard and B enables it. The logs identify resident
Metal prompt processing. The model uses its existing hybrid decode path.
The Qwen4 and MiniCPM5 shader switches do not apply. Cold edit has 763
rows and warm edit has 251 rows. Strict averages were 31.684 and 34.952
tok/s. The variation in turbo, copy and edit measurements rules out a
general speedup claim.

Strict 320-token SHA-256 `553d924b21b2cc28e4b79bd768346f015ce6ce1d4b3fb5ad06ac845f5f058d3c`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 29.977 | 28.987 | 27.768 | 26.410 |
| plain copy tok/s | 25.209 | 21.894 | 26.387 | 19.154 |
| strict tok/s | 30.040 | 33.775 | 36.129 | 33.327 |
| strict copy tok/s | 66.070 | 54.760 | 69.423 | 66.730 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 35.689 | 37.168 | 40.605 | 34.983 |
| fast copy tok/s | 68.705 | 68.811 | 71.039 | 62.035 |
| fast matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| turbo tok/s | 30.764 | 28.504 | 37.517 | 34.793 |
| turbo copy tok/s | 36.575 | 34.189 | 53.588 | 55.027 |
| turbo matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| 4K prefill ms | 12573.296 | 11685.955 | 12040.894 | 11559.994 |
| cold edit ms | 2233.750 | 2414.374 | 2186.598 | 2171.018 |
| warm edit ms | 1898.500 | 1880.747 | 2113.087 | 1749.481 |

## Seeded Klein 1024² and VAE

Build the `image-flow` test `metal_klein` with `--features metal-fixtures`.
Run `resident_projection_trajectory` in four isolated processes with
`OXE_METAL_KLEIN64` off, on, on, off. This is the seeded full-size
fixture with five double and twenty single blocks. Timing excludes
weight construction and hashing. The total includes latent conversion.
The same resident Winograd VAE decodes all four results.

| Seconds | A1 32×32 | B1 64×64 | B2 64×64 | A2 32×32 |
|---|---:|---:|---:|---:|
| Four DiT steps | 29.018664 | 27.734279 | 27.279399 | 30.694575 |
| VAE | 1.472105 | 1.461898 | 1.517380 | 1.464287 |
| Total | 30.493430 | 29.198574 | 28.799538 | 32.161299 |
| Metal growth in bytes | 0 | 0 | 0 | 0 |

Mean total latency fell 7.43% from 31.327 to 28.999 seconds. The
approximately seven-second figure refers to **one** DiT step.
The VAE itself did not improve consistently. Every process checked
finite values and unchanged device allocations after each step and
after decode. All four processes produced identical FP32 digests.

- Latent SHA-256 `12b8cee19d16b36af5499b04a90bf80d17397116f343b5a72a7bacdf037445df`
- RGB SHA-256 `7f1ba0a8ebb42e3dc3e5acc876d8f8aa27f50cb137e4ebb676c69b7046ff08db`

A separate `resident_full_abba` check compared the tiled resident
four-step trajectory with the nonresident Metal model and measured
**62.727 dB** latent PSNR. Both repeated trajectories matched their
own controls exactly. This check ran during compilation and is excluded
from the timing table. RGB identity above compares resident tile sizes,
not an independent RGB reference. No checkpoint was downloaded.

## Native MTP margin sweep

Run `metal_spec_320` on Qwen4 without a DFlash2 model and with the
activity guard. Use the order off, low, medium, high, high, medium,
low, off. Each row shares the outer control pair. Each cell reports
retained tokens per second / total decode calls across the five prompts.
Each individual process produced the Qwen4 plain digest above.
Thresholds are root / continuation. Low uses 0.6 / 1.4, medium uses
1.0 / 2.2 and high uses 1.4 / 2.8.

| Model | B setting | A1 | B1 | B2 | A2 | Mean change |
|---|---|---:|---:|---:|---:|---:|
| qwen | low | 94.554 / 87 | 95.272 / 96 | 96.674 / 96 | 90.469 / 88 | +3.74% |
| qwen | medium | 94.554 / 87 | 95.328 / 98 | 96.517 / 98 | 90.469 / 88 | +3.69% |
| qwen | high | 94.554 / 87 | 90.813 / 107 | 89.389 / 107 | 90.469 / 88 | -2.61% |

The lower two pairs produced a small mean gain with more calls. The
control drift and shared controls limit the interpretation. There is
no evidence here for a portable or regression-free threshold.

## Single-switch strict sweeps

Use `metal_spec_320` with the same target and external draft as the
mode test. Each row shares its model's two baseline measurements.
For Qwen4 the process order is baseline, fuse, dense, kv, serial,
then the reverse. For MiniCPM5 it is baseline, chain, kv, then the
reverse. All runs enable the activity guard. The measurements use the
same units as the MTP table. Each digest is compared with the earlier
plain run rather than a self-comparison inside the speculative process.

- Fuse selects GDN convolution in registers.
- Dense selects eight-row Q6_K and Q8_0 panels.
- Kv selects queue residency for the active model.
- Serial sets `OXE_METAL_CONC=off` against the existing concurrent control.
- Chain predicts and prepares the first DSpark embedding.

| Model | B setting | A1 | B1 | B2 | A2 | Mean change |
|---|---|---:|---:|---:|---:|---:|
| qwen | fuse | 65.947 / 121 | 65.915 / 118 | 63.187 / 121 | 70.413 / 121 | -5.32% |
| qwen | dense | 65.947 / 121 | 69.696 / 120 | 72.725 / 119 | 70.413 / 121 | +4.44% |
| qwen | kv | 65.947 / 121 | 73.601 / 119 | 68.281 / 122 | 70.413 / 121 | +4.05% |
| qwen | serial | 65.947 / 121 | 71.374 / 121 | 70.760 / 119 | 70.413 / 121 | +4.23% |
| mini | chain | 83.648 / 201 | 91.807 / 148 | 87.656 / 167 | 91.629 / 146 | +2.39% |
| mini | kv | 83.648 / 201 | 84.796 / 181 | 93.089 / 146 | 91.629 / 146 | +1.49% |

All 16 processes matched their target's plain 320-token digest. The
two MiniCPM5 controls used 201 and 146 calls. The chain-only change of
+2.39% is below the promotion gate even before accounting for that
variation. The Qwen4 register-fusion result is negative in isolation.
The other small individual gains do not predict combined throughput.
No arm establishes a general zero-regression guarantee.

## Build and review status

Release tests used Rust 1.99. The initial Clippy attempt on 1.99 reported
six existing lint differences in Qwen4. The full requested Clippy command
passed on the repository CI toolchain, Rust 1.100.1, without changing those
lints. Formatting, both GGUF environment documentation checks, startup
key uniqueness, CLI environment scrubbing and the SDK tree scan passed.
The 12 full language processes completed with fallback prohibition
enabled and no fallback diagnostic in their logs. That observation does
not instrument every fallback in the engine. No sustained system-wide
power or clock measurements were made.
