# Wave 10 on Apple M4 Pro

Development measurements on Apple M4 Pro, 48 GiB unified memory, macOS arm64,
Metal. This is a partial qualification. Keep the new paths opt-in. Builds used
`CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`.
The measured engine is `d628ce61`, based on `0ffe6b57`, `57fae663`,
`6b95d86e` and `d949dea0`. No isolated SME2 claim.

## Dense Fq3p5 projection

At M=4 a lane packs two centered columns into one unsigned 32-bit
multiply-add, reusing the weights across four rows. Eight products sum
to at most 21,504 in absolute value. Adding 32,768 before extracting the
low half cancels any borrow into the upper half. Each half widens before
the final sum. Scale order and inverse FWHT are unchanged.

Run the ignored release library tests `linear_bandwidth` (A, oxe-metal)
and `metal_fitq_35` (B, qwen4exp) in ABBA order. Feed four logs in order
to `python3 -I tools/lab/m4-night/wave10_abba.py`. K=2048, N=65536.
Each cell reports median GPU / wall microseconds for 18 dispatches per
trial, dropping three warmups and retaining five trials. Controls pool
two runs per format per arm. The two control rows share the same B arms.
Each format has its own synthetic weights. Fq3p5 matched its CPU
projection bit for bit at all four widths, with finite output and separate
top-two checks. This test says nothing about cross-format model quality.

| M | Control | A1 | B1 | B2 | A2 |
|---:|---|---:|---:|---:|---:|
| 1 | Q4_K | 417.315 / 436.260 | 336.389 / 350.611 | 333.514 / 343.648 | 419.344 / 429.290 |
| 1 | Q6_K | 482.649 / 498.957 | 336.389 / 350.611 | 333.514 / 343.648 | 444.287 / 454.235 |
| 4 | Q4_K | 660.513 / 671.966 | 799.403 / 864.157 | 800.058 / 812.759 | 660.519 / 669.911 |
| 4 | Q6_K | 756.961 / 770.274 | 799.403 / 864.157 | 800.058 / 812.759 | 750.510 / 760.138 |
| 8 | Q4_K | 1211.342 / 1223.397 | 1049.257 / 1069.801 | 1051.153 / 1065.167 | 1210.423 / 1219.818 |
| 8 | Q6_K | 1601.249 / 1615.009 | 1049.257 / 1069.801 | 1051.153 / 1065.167 | 1605.023 / 1614.993 |
| 16 | Q4_K | 2214.508 / 2226.399 | 1496.370 / 1517.060 | 1496.257 / 1511.875 | 2211.682 / 2221.459 |
| 16 | Q6_K | 1990.197 / 2002.628 | 1496.370 / 1517.060 | 1496.257 / 1511.875 | 1978.034 / 1987.951 |

M=4 improved from the Wave 9 894.12–896.03 µs GPU range, but missed
630 µs and both controls. Fq3p5 won both pairs at M=1, 8 and 16.
The earlier trial during compilation was excluded. No image or language
benchmark ran concurrently with this final projection sweep.

## Qwen4 bounded Metal experts

Each confirmed miss schedules a background copy into its own pinned slot.
The GPU can process the shared FFN while the host encodes the next commands.
The producer group drains before the first consumer submission and on
early exit. The exact router still has to finish before admission. The
overflow path remains synchronous. No route prediction or speculative KV
writes are involved.

Run the ignored server release library test `metal_plain_320` with
`flash`, `OXE_METAL=auto`, `OXE_PREWARM=1`, `OXE_FORBID_FALLBACK=1`,
both `OXE_TEST_MODEL` and `OXE_MODEL_QWEN4` set to the first Qwen4 shard
and no draft. A uses `OXE_METAL_SLRU_MB=0`, B uses 8192. Each process
starts fresh. File caches were not flushed. The cap covers Metal expert
buffers per context. The R4 mapping, dense weights, KV and scratch are
separate. This comparison measures the cost of bounded residency, not
the isolated effect of asynchronous copies.

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Decode ms | 6269.933 | 15393.031 | 9354.152 | 6645.148 |
| Retained tok/s | 51.037 | 20.789 | 34.209 | 48.155 |
| Hits / 102400 | full | 89194 | 89194 | full |
| 4096-row prefill ms | 5446.204 | 5469.819 | 5319.580 | 5347.123 |

Both B arms used 8,062,500,864 decode slab bytes, had zero spills and
retained zero tracked expert buffers after drop. All four arms matched
the Qwen4 strict digest. Only B2 exceeded 30 tok/s.

In the separate 8192 MiB `metal_warm_replay` process, both 320-token
passes reproduced the digest. Decode took 14943.329 and 8681.627 ms
(21.414 and 36.859 tok/s). At entries 321–640 the first, maximum and
last Metal allocation samples were all 11,908,120,576 B. This establishes
0 B sampled growth after warmup. Transient peaks inside commands are
outside this measurement.

## Checkpoint admission

`oxe pack-fitq2 MODEL --out DIR` rejected both local Nanbeige Q6_K and
MiniCPM5 Q4_K_M inputs with `quantized matrix exceeds conversion budget`.
The converter bounds dequantization at 2^26 values per matrix. The
guard remains intact. The writer may promote low-SQNR matrices to other
formats and emits input rotation without the output rotation required
by this Metal path. The macOS server currently admits resident Qwen4
FITQ with CPU prefill. The local GGUFs do not supply that checkpoint.

`OXE_FITQ2=off` remains the default. For admitted resident Qwen4 FITQ,
`on` requires a compatible Metal output head and 512 MiB spare admission
budget. `auto` logs CPU fallback unless forbidden. This switch does not
change GGUF targets. No whole-model Fq3p5 throughput, RAM, KL or
coherence result is available. Scratch conversions were removed.

## Real GGUF targets

Use the same server build and controls as above with SLRU off and
`native_metal_modes_abba`. Set `OXE_TEST_MODEL` to the target,
`OXE_TEST_DRAFT` to the matching sidecar and set `OXE_MODEL_QWEN4` only
for Qwen4. Run the Wave 10 analysis script with one log per invocation.
The five prompts cover prose, Rust, a restored edit, a 4096-token code
continuation and JSON. Each arm restores a strict prompt snapshot. Read
the first four columns left to right and the second pass right to left
for execution order. Each rate divides 320 retained post-seed tokens by
total decode time, including the last call even if it produced excess
tokens. Fast and turbo are request modes subject to engine controls.
Each match count compares ten complete 64-token sequences to plain strict.
These comparisons test speculation within a checkpoint.

| Target and draft | Plain 1 / 2 | Strict 1 / 2 | Fast 1 / 2 | Turbo 1 / 2 | Fast matches | Turbo matches |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 15B Q4_K_M + DSpark | 73.462 / 80.683 | 100.839 / 98.080 | 97.776 / 100.212 | 95.341 / 98.010 | 10/10 | 5/10 |
| Qwen4 35B UD-Q4_K_S + DFlash2 BF16 | 48.160 / 50.811 | 75.657 / 76.791 | 71.637 / 73.859 | 72.995 / 68.141 | 6/10 | 6/10 |
| Nanbeige 4.3 3B Q6_K + DFlash2 Q4_K_M | 29.823 / 31.608 | 41.565 / 40.577 | 41.503 / 35.169 | 24.617 / 34.816 | 10/10 | 10/10 |
| MiniCPM5 with Fq3p5 DSpark attention output | 71.397 / 80.697 | 85.233 / 91.903 | 93.021 / 85.840 | 93.095 / 94.821 | 8/10 | 4/10 |

Both speculative strict passes matched plain on 320/320 IDs for each
row. SHA-256 covers the first plain pass as little-endian u32 IDs.

- MiniCPM5 15B Q4_K_M + DSpark `828db09cd0f279b5cb60b5f63d326a212c1cb1c766817c275008824797e6cb95`
- Qwen4 35B UD-Q4_K_S + DFlash2 BF16 `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`
- Nanbeige 4.3 3B Q6_K + DFlash2 Q4_K_M `553d924b21b2cc28e4b79bd768346f015ce6ce1d4b3fb5ad06ac845f5f058d3c`
- MiniCPM5 with Fq3p5 DSpark attention output `828db09cd0f279b5cb60b5f63d326a212c1cb1c766817c275008824797e6cb95`

Cold edit starts at position zero on a loaded engine. Warm edit measures
only the suffix after restoring a 512-token anchor. Timers exclude restore
and model loading. Copy rates are case 4 speculative strict. Process
peak comes from the macOS time utility and excludes any claim about
total physical residency of shared mappings.

| Target and draft | Cold edit rows / ms | Warm rows / ms | 4096 ms | Prefill tok/s | Copy tok/s 1 / 2 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 15B Q4_K_M + DSpark | 591 / 754.647 | 79 / 253.425 | 4111.170 | 996.310 | 190.485 / 190.274 | 11.241 |
| Qwen4 35B UD-Q4_K_S + DFlash2 BF16 | 730 / 1218.221 | 218 / 880.683 | 5458.885 | 750.336 | 161.133 / 149.115 | 13.722 |
| Nanbeige 4.3 3B Q6_K + DFlash2 Q4_K_M | 763 / 2025.059 | 251 / 1858.193 | 11109.626 | 368.689 | 71.619 / 59.865 | 5.816 |
| MiniCPM5 with Fq3p5 DSpark attention output | 591 / 770.548 | 79 / 255.780 | 4113.819 | 995.669 | 191.844 / 191.240 | 11.351 |

The last row sets `OXE_DRAFT_QUANT=fq3p5`. Five 4096 × 2048 draft
projections bound successfully with fallback forbidden. The verified target
remained Q4_K_M. Both strict passes were slower than standard DSpark.
Nanbeige confirmed resident Metal prompt execution only. No global
fallback count or cross-backend quality guarantee follows from these tests.

## Image measurements

Run `resident_full_abba` from the release `image-flow` integration test
`metal_klein` with `metal-fixtures`. The synthetic Klein 1024² trajectory
covers four steps, excluding VAE and prompt encoding. A uses the baseline
Metal path and B the existing resident plan.

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Step 1 ms | 29187.111 | 7502.487 | 7228.820 | 28901.865 |
| Step 2 ms | 29404.946 | 7230.189 | 7231.193 | 28871.431 |
| Step 3 ms | 28468.581 | 7240.213 | 7277.752 | 28895.736 |
| Step 4 ms | 29000.539 | 7227.337 | 7348.921 | 28519.580 |
| Total seconds | 116.06286 | 29.20179 | 29.08831 | 115.19026 |
| Allocation growth B | 0 | 0 | 0 | 0 |

Each path reproduced its own output on replay. Trajectory PSNR between
paths was 62.727 dB. The resident plan already encodes the entire step
in one command buffer. The host stages inputs, positional data and
modulations, then waits once before checking status and reading output.

Run `OXE_METAL=on cargo run --release -p oxe-gpu --features image --example ideogram_metal`.
This synthetic Ideogram 4.6 width probe uses 4096 rows and K=N=4608.
A splits into four 1024-row calls, B uses the existing single projection.
Each call copies inputs and weights, waits on completion and copies
the result. Report median wall time over five repetitions after a
reference dispatch. Every output matched the finite reference bitwise.

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Projection ms | 191.743 | 175.251 | 176.136 | 192.341 |

No full Ideogram checkpoint was located. Image SSIM, end-to-end Ideogram
latency and release-wide regression clearance remain unverified. No
production image kernel changed. App Nap and GDN fusion remain deferred.
The Qwen4 residency set requires macOS 15 and at least 36 GiB physical
memory in addition to the working-set checks.

## Verification

Rust 1.100.1 for formatting and Clippy, including all targets for
oxe-metal, qwen4exp, fitq, oxez and server with flash. The release
tests used the host Rust 1.99 toolchain. Environment documentation,
startup key uniqueness, child environment scrubbing, six packer tests
and the source tree scan passed. The final timing passes followed
compilation. The machine was not reserved exclusively.
