# Apple M4 Pro resident verification and tuning

Apple M4 Pro, 48 GiB unified RAM, macOS arm64, Metal. Development
measurements at `d5fc6fc2117e06488cfe5b63218ef99fb8d1f476`
in the local branch. The integrated base includes main `cc95167a`,
Year 1 `c0a58880` and Year 2 `2d72bdcc`. No new default qualified.
The kernel experiment below was removed after measurement.

## Language results

Each process ran `native_metal_modes_abba` in a fresh release test binary.
Five prompts each contributed 64 retained tokens per pass, including a
4096-token copy prompt. Within each prompt the order was plain, strict,
fast, turbo, turbo, fast, strict, plain, restoring the strict prompt
snapshot between arms. Rates divide 640 retained tokens by summed decode
time, including any work beyond the last retained token. Copy uses 128.
All eight processes matched the plain tokens on both strict passes.
The relaxed modes can change output. Neither model met the required
mode ordering on every run.

A used the default switches. B enabled `OXE_METAL_DENSE8=on`,
`OXE_METAL_RESIDENT_KV=on` and `OXE_METAL_ACTIVITY=on`.
Qwen4 B used `OXE_METAL_CONC=off` and `OXE_MTP_EARLY_STOP=low`
(0.6 and 1.4). MiniCPM5 B used `OXE_METAL_GPU_CHAIN=on`. The latter
still waits for the host to decide the accepted KV prefix and gather taps.
Both arms used `OXE_METAL=auto`, `OXE_PREWARM=1` and
`OXE_FORBID_FALLBACK=1`. Fused GDN was disabled in both arms.
The measurements isolate the combined settings only.

### Qwen4-35B-A3B UD-Q4_K_S with native MTP

Strict 320-token SHA-256 `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 51.164 | 49.026 | 48.464 | 50.217 |
| plain copy tok/s | 47.399 | 44.060 | 45.854 | 46.739 |
| strict tok/s | 100.375 | 87.194 | 93.530 | 93.874 |
| strict copy tok/s | 149.529 | 137.745 | 142.523 | 136.822 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 90.636 | 91.480 | 86.148 | 92.402 |
| fast copy tok/s | 165.173 | 153.779 | 162.350 | 150.149 |
| fast matching sequences | 8/10 | 6/10 | 6/10 | 8/10 |
| turbo tok/s | 87.687 | 97.571 | 98.092 | 100.406 |
| turbo copy tok/s | 165.752 | 154.043 | 163.160 | 150.323 |
| turbo matching sequences | 6/10 | 6/10 | 6/10 | 6/10 |
| 4K prefill ms | 5337.018 | 5413.389 | 5271.933 | 5282.233 |
| cold edit ms | 1159.368 | 1169.492 | 1167.207 | 1155.126 |
| warm edit ms | 882.767 | 918.169 | 1087.873 | 878.889 |

Mean strict throughput fell from 97.12 to 90.36 tok/s. Removing the
repeated Q/K and value computation and preserving the six-row Q6_K
kernel did not make the remaining switches additive. In a separate
`OXE_METAL_STEP_PROFILE=host` probe during compilation, the 91 live
records had medians of 0.326 ms encoding, 0.012 ms commit, 24.954 ms
GPU and 25.683 ms wall time. Synchronization overlapped GPU work.
The median buffer count was two. These diagnostics cannot attribute the
entire earlier regression to one kernel.

Metal allocations increased by 2,679,996,416 B on first plain decode,
62,914,560 B on first speculation and 21,299,200 B on the first 4K
decode in each process. All other measured decode arms grew by 0 B.
Full-logit rejection replay passed. DFlash2 edit parity measured 0 B
growth over 64 additional ticks. Greedy parity passed at 1, 2, 4 and
8 slots with 0 B growth. Memory admission skipped 16. Queued runs
at 1, 4, 8 and 4 slots matched solo outputs with 55, 155, 322 and 149
successful in-process health checks respectively.

### Draft choice on Qwen4

A second ABBA kept all B switches fixed. A used BF16 DFlash2 at
depth seven and B used built-in MTP at depth three. The strict digest
above matched every run. Each call count sums both 320-token passes.

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Strict tok/s | 66.079 | 94.897 | 95.077 | 76.277 |
| Strict copy tok/s | 151.220 | 142.338 | 144.138 | 156.904 |
| Fast tok/s | 64.481 | 91.593 | 88.216 | 75.017 |
| Turbo tok/s | 76.479 | 97.682 | 98.632 | 81.981 |
| Strict calls | 187 | 203 | 203 | 185 |
| Strict ms per call | 51.79 | 33.22 | 33.16 | 45.35 |

DFlash2 needed fewer calls but each took longer. These times include
drafting and verification together. Native MTP led on aggregate strict
throughput and DFlash2 led on strict copy. Explicit draft selection
remains unchanged.

### MiniCPM5-15B-A2.5B Q4_K_M with DSpark

Strict 320-token SHA-256 `828db09cd0f279b5cb60b5f63d326a212c1cb1c766817c275008824797e6cb95`

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| plain tok/s | 74.677 | 71.510 | 72.245 | 74.244 |
| plain copy tok/s | 61.525 | 58.435 | 61.943 | 65.322 |
| strict tok/s | 94.727 | 89.718 | 92.490 | 96.615 |
| strict copy tok/s | 169.963 | 169.819 | 159.689 | 183.855 |
| strict matching sequences | 10/10 | 10/10 | 10/10 | 10/10 |
| fast tok/s | 95.027 | 90.789 | 91.938 | 96.166 |
| fast copy tok/s | 167.905 | 172.343 | 146.779 | 181.467 |
| fast matching sequences | 9/10 | 10/10 | 10/10 | 10/10 |
| turbo tok/s | 92.083 | 91.704 | 90.095 | 93.817 |
| turbo copy tok/s | 164.927 | 177.544 | 139.502 | 181.334 |
| turbo matching sequences | 4/10 | 5/10 | 6/10 | 6/10 |
| 4K prefill ms | 4667.981 | 4735.961 | 4824.903 | 4678.859 |
| cold edit ms | 765.901 | 763.277 | 806.913 | 855.273 |
| warm edit ms | 264.746 | 251.491 | 327.642 | 633.454 |

Mean strict throughput fell from 95.67 to 91.10 tok/s. The first
plain and speculative arms allocated 170,000,384 and 250,806,272 B in
A and 172,048,384 and 248,741,888 B in B. All later decode arms had
0 B growth. These counters exclude prefill and snapshot restoration.
The DSpark ownership, top-64, wide-draft and packed-panel tests passed.

### Nanbeige 4.3 3B Q6_K with Q4_K_M DFlash2

Run the release `metal_graph` example with target, draft and
`resident-320`. The prompt contains 406 code tokens. This is a
standalone target graph with CPU drafting. The graph makes two passes
over 22 physical blocks and verifies eight rows per command. The
five draft taps are contiguous when full hidden-state audit is off.
Suffix search overlaps the GPU. Each run took 50 rounds with 20 suffix
copies. A used ordinary tracked buffers. B attached weights, rotary
coefficients and KV to the command queue residency set.

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Plain tok/s | 13.05 | 13.05 | 13.06 | 13.06 |
| Speculative tok/s | 32.11 | 32.64 | 32.53 | 32.56 |
| Verify growth after first command, B | 0 | 0 | 0 | 0 |

Every run rebuilt the prompt and matched all 320 subsequent tokens
against single-row Metal replay. SHA-256 including the initial winner
was `b23cf0cac1da1da6d74d4fde0966bf94151d8fb1c09f687b494d9c6d4fa8b705`.
Compilation was active during this series. The result covers one
trajectory and does not establish general numerical quality, a server
speedup or fast and turbo behavior. Server decode remains unchanged.

## Fq3p5 full projection

K=2048, N=65536. Median GPU microseconds from five timed trials of
18 dispatches each in `metal_fitq_35`. A is the existing paired kernel.
B streamed two columns to four simultaneous token accumulators. The
separate Q4_K control is the median of ten `linear_bandwidth` trials
during compilation.

| M | Q4_K | A1 | B1 | B2 | A2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 416.741 | 346.472 | 342.243 | 333.486 | 331.431 |
| 4 | 658.435 | 795.972 | 1218.194 | 1217.646 | 793.572 |
| 8 | 1207.262 | 1048.199 | 1050.157 | 1048.225 | 1050.076 |
| 16 | 2207.869 | 1496.414 | 1495.525 | 1495.889 | 1495.664 |

Full outputs matched CPU bits. Irregular widths 2, 3, 5, 6 and 7
passed at K=N=2048 with dense panels on. No fallback diagnostic
appeared. The new M=4 schedule regressed and was rejected.
No packed target checkpoint was available for end-to-end Fq3p5
speed, memory or quality measurements.

## Klein 1024²

The seeded `resident_projection_trajectory` fixture ran four DiT steps
and the Winograd VAE in each fresh process. A used 32×32 projections
and B used 64×64. Total includes latent conversion.

| Seconds | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| DiT | 31.334 | 30.173 | 30.237 | 31.299 |
| VAE | 1.517 | 1.497 | 1.736 | 1.861 |
| Total | 32.854 | 31.672 | 31.977 | 33.163 |

All four processes measured zero Metal allocation growth and identical
latent and RGB hashes. Mean total latency fell by 3.59%. VAE timing
varied and B2 exceeded A1. The larger projection remains opt-in.

- Latent SHA-256 `12b8cee19d16b36af5499b04a90bf80d17397116f343b5a72a7bacdf037445df`
- RGB SHA-256 `7f1ba0a8ebb42e3dc3e5acc876d8f8aa27f50cb137e4ebb676c69b7046ff08db`

## Year 2 qualification

The MiniCPM5 CPU tuning result is pinned to
`6d3dfb0b452451ab8081e17bd7284996c69792c3`. The first run at
`d5fc6fc2` rejected all candidate teams. The Darwin four-row
calibration now uses the existing expert GEMM with GEMV accumulation
order. The finite, bitwise witness still rejects a one-ULP difference.
The Darwin profile key changed to invalidate stale profiles.

Both fresh and cached `oxe tune` runs on the Q4_K_M target reported
six decode cores, six prefill cores, verification width eight and Q4_K
Forge enabled. This is a microbenchmark selection for the CPU teams.
It does not tune Metal dispatch or demonstrate a global optimum.

In `metal_shadow_and_spec_cost`, MiniCPM5 with DSpark and
`OXE_EV_DEPTH=1` matched 64/64 strict plain tokens but took 883.594 ms
versus 728.021 ms. The short greedy probe with `OXE_SHADOW_STRICT=on`
reported four matching rows, mean KL zero and zero fallbacks. This was
a single request during compilation. No production policy changed.

## Reproduction and limits

Use Rust 1.100.1 with `CARGO_INCREMENTAL=0`,
`CARGO_PROFILE_RELEASE_LTO=off` and
`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`. The test binaries are built
with `cargo test --release --locked -p server -p qwen4exp -p oxe-metal
--features flash --lib --no-run`. Use the Year 1 model bindings and
`tools/lab/m4-night/year1_abba.py` in A1, B1, B2, A2 order. For Klein
build the `image-flow` integration test `metal_klein` with
`--features metal-fixtures`. The standalone GDN suite uses
`bash crates/qwen4exp/tests/metal_step.sh` and compares forked and
linear paths at zero and two committed rows.

During initial qualification an isolated weight cache repack briefly
reduced free space to 6.1 GiB, below the required 10 GiB floor.
The scratch copy was removed. Subsequent runs used copy-on-write
clones of existing caches. A file-size cap interrupted an early ABBA
attempt. Its incomplete logs were excluded. The complete model and
Klein repeats used a disk monitor with a 13 GiB stop threshold.

The later merge of main `65b6d464` at
`d301b52ccc8440455973fbb894ae908c88b2566c` includes strict-mode and
cache changes. The performance tables describe the pinned builds above.
They do not qualify the later merge for default changes or publication.

Post-merge checks passed on Rust 1.100.1, including formatting,
all-target Clippy with warnings denied, both environment checks, 25
startup checks, the flash-feature test build check and the default server
library suite (651 passed, 51 ignored). The HTTP tests required local
socket access. The Cargo package name is `server` and the binary is
`oxe-server`.
