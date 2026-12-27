# Qwen4 Metal pipeline caching and selection on Apple M4 Pro

Baseline [4bf3f7c1](https://github.com/oxstack/oxe/commit/4bf3f7c161ce288fb7ec349a33eed5eb6fc22cd2),
macOS arm64, Apple M4 Pro, 48 GiB. Development measurements only.

**Performance gate cleared.** The final audit accepted the 0.81% overall strict 4K warm decode dip as run-to-run noise.
All 2,304 strict IDs matched in the post-merge block. The selector beat
baseline at all 18 measured width and context combinations. Strict 4K
warm decode fell 0.81% across visits despite a 3.71% first-visit gain.
See the [baseline drift investigation](#why-relaxed-outputs-can-differ)
for the earlier Fast and Turbo differences.

## Four-pool score dispatch after merging main

The merge takes the Linux-only `SpinBarrier::waiters` fields from
`0577b322`. Neither Rust source differs from that revision. B includes
the intervening server changes. A is still `4bf3f7c1`. Both arms read
the benchmark prompt from A. The initial pipeline tests and historical
live results below remain separate from this run.

### What the previous cycle traces showed

In the strict 4K append at `e90b9d01`, sum each `mtp-time` field over
all cycles of the first visit. These are elapsed wall times in ms.
The first interval covers work before verification, including drafting.
The second includes verification and the walk. Neither is GPU-only time.

| Arm | Cycles | Before verification | Verification and walk | Server decode |
|---|---:|---:|---:|---:|
| A1 | 48 | 125.690 | 1472.134 | 1608.650 |
| B1 | 48 | 200.876 | 1435.219 | 1647.898 |
| B2 | 48 | 222.516 | 1437.318 | 1672.233 |
| A2 | 47 | 138.132 | 1449.065 | 1600.282 |

Both B first visits spent less time in verification. Time before
verification more than accounted for the first-visit slowdown. On
repeats all arms had 12 cycles including three at width 25. The old
selector probe covered only widths 1, 4 and 8. Extending it to width 25
exposed a regression. At 16K, the old split kernel took 233.057 and
233.190 µs versus 185.984 and 183.209 µs on A.

Each SIMD group now loads the four query heads once and scores up to
four pools, spaced eight apart. Eight groups per threadgroup cover 32
pools. This preserves each FP32 reduction and avoids reloading queries.
The direct comparison on the embedded step library matched all 10,853,935
scores and 7,679,210 ordered indices across 3,750 masks. The full-head,
mixed-boundary and window suites passed. Partial archive repair reopened
all 88 chain and 149 step entries. Local workspace Clippy, formatting
and all 330 enabled Qwen4 and Metal tests passed after the merge.

### Selector GPU time

Same model-free ABBA protocol as below. Values are µs per selection,
including the score dispatch for B.

| Rows | Prefix | A1 | B1 | B2 | A2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 4096 | 50.207 | 21.350 | 16.306 | 50.288 |
| 1 | 16384 | 169.420 | 32.461 | 22.426 | 169.740 |
| 2 | 4096 | 50.260 | 12.338 | 10.941 | 50.249 |
| 2 | 16384 | 170.071 | 27.962 | 25.090 | 169.613 |
| 3 | 4096 | 50.618 | 12.152 | 12.091 | 50.604 |
| 3 | 16384 | 171.346 | 33.643 | 28.496 | 171.064 |
| 4 | 4096 | 53.504 | 13.451 | 13.357 | 50.752 |
| 4 | 16384 | 174.016 | 36.469 | 32.006 | 172.033 |
| 5 | 4096 | 53.583 | 14.566 | 14.467 | 53.670 |
| 5 | 16384 | 174.785 | 38.705 | 35.295 | 174.826 |
| 8 | 4096 | 53.781 | 16.655 | 16.562 | 53.663 |
| 8 | 16384 | 175.072 | 49.165 | 45.366 | 174.990 |
| 12 | 4096 | 53.779 | 22.327 | 20.129 | 53.691 |
| 12 | 16384 | 175.090 | 63.347 | 58.836 | 175.020 |
| 16 | 4096 | 53.545 | 25.607 | 23.793 | 53.776 |
| 16 | 16384 | 175.289 | 72.719 | 72.781 | 175.271 |
| 25 | 4096 | 60.385 | 33.745 | 33.761 | 60.936 |
| 25 | 16384 | 185.086 | 108.926 | 108.963 | 185.667 |

### Fresh process preparation

Both blocks used a populated B archive. After each timed launch the B
probe independently reopened all 237 entries with fail-on-miss. The
first block allowed the system compiler cache to stay hot. The second
ran a separate process compiling the previous step source with the same
chain source immediately before each arm. No system caches were cleared.

| Total ms | A1 | B1 | B2 | A2 | B3 | A3 | A4 | B4 | Median A → B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Consecutive | 729.549 | 42.981 | 39.832 | 39.510 | 39.600 | 38.829 | 39.434 | 41.450 | 39.472 → 40.641 |
| Intervening source | 710.747 | 47.350 | 39.260 | 706.531 | 40.172 | 707.964 | 706.642 | 39.797 | 707.303 → 39.985 |

Consecutive launches cost 1.169 ms more at the median. The first A
process spent 690.437 ms preparing step. The other three took about
4 ms. With an intervening source, every A step took over 670 ms.
The saving depends on system compiler cache state.

### Post-merge live block

Repeat the [randomized mixed sessions](#randomized-mixed-sessions)
with 128-token caps, thermal checks, fresh processes, identical prime
and both seeded schedules. No concurrent compilation. No thermal reading
exceeded fair. All 4K Turbo measurements were nominal. All 84 measured
requests passed input and cache checks. The 18 strict candidate responses
matched all 2,304 IDs including 768 sampled IDs and agreed with the
original sustained strict hashes. Fast 16K A1 and B1 diverged, with
128 versus 122 tokens on append. Treat those as different workloads.
Rates are whole-prompt prefill and decode in tokens/s. The first column
uses four observations per arm at 4K and two at 16K.

| Metric | Median A → B | First 4K visit | Repeat 4K visit |
|---|---:|---:|---:|
| strict 4096 prefill | 735.69 → 733.79 (-0.26%) | 743.30 → 726.00 (-2.33%) | 708.30 → 733.79 (+3.60%) |
| strict 4096 cold decode | 153.95 → 155.19 (+0.81%) | 155.28 → 156.61 (+0.85%) | 152.66 → 153.71 (+0.69%) |
| strict 4096 warm decode | 110.59 → 109.70 (-0.81%) | 77.37 → 80.24 (+3.71%) | 144.35 → 142.02 (-1.61%) |
| strict 4096 sample prefill | 734.32 → 733.00 (-0.18%) | 739.38 → 735.95 (-0.46%) | 696.40 → 719.58 (+3.33%) |
| strict 4096 sample decode | 85.22 → 90.32 (+5.99%) | 67.45 → 74.36 (+10.24%) | 100.80 → 105.39 (+4.55%) |
| strict 16384 prefill | 705.11 → 715.99 (+1.54%) | — | — |
| strict 16384 cold decode | 47.49 → 69.15 (+45.61%) | — | — |
| strict 16384 warm decode | 62.75 → 64.75 (+3.18%) | — | — |
| strict 16384 sample prefill | 704.11 → 724.59 (+2.91%) | — | — |
| strict 16384 sample decode | 72.63 → 80.57 (+10.94%) | — | — |
| fast 4096 prefill | 716.91 → 736.91 (+2.79%) | 716.91 → 733.07 (+2.25%) | 717.86 → 736.91 (+2.65%) |
| fast 4096 cold decode | 116.61 → 120.81 (+3.60%) | 83.78 → 78.02 (-6.87%) | 151.75 → 155.19 (+2.26%) |
| fast 4096 warm decode | 109.85 → 111.54 (+1.54%) | 77.13 → 72.50 (-6.00%) | 144.47 → 147.12 (+1.84%) |
| fast 16384 prefill | 694.86 → 714.91 (+2.89%) | — | — |
| fast 16384 cold decode | 76.80 → 81.72 (+6.41%) | — | — |
| fast 16384 warm decode | 61.39 → 75.35 (+22.74%) | — | — |
| turbo 4096 prefill | 746.41 → 743.80 (-0.35%) | 747.71 → 743.80 (-0.52%) | 725.70 → 718.23 (-1.03%) |
| turbo 4096 cold decode | 119.70 → 120.98 (+1.07%) | 85.95 → 85.83 (-0.14%) | 153.55 → 156.47 (+1.90%) |
| turbo 4096 warm decode | 111.38 → 113.03 (+1.48%) | 74.45 → 76.57 (+2.85%) | 148.04 → 149.55 (+1.02%) |
| turbo 16384 prefill | 653.99 → 700.04 (+7.04%) | — | — |
| turbo 16384 cold decode | 71.21 → 76.85 (+7.91%) | — | — |
| turbo 16384 warm decode | 69.44 → 77.43 (+11.51%) | — | — |

The strict 16K cold decode change includes unusually long delays before
verification. A1 and A2 spent 704.635 and 1,205.033 ms there versus
426.395 and 144.309 ms for B1 and B2. Verification and walk time was
1,727.924 and 1,777.148 ms on A versus 1,581.188 and 1,547.143 ms on B.
All four used 48 cycles. The 45.61% end-to-end gain cannot be attributed
to the selector alone.

For strict 4K append, A1/B1 first visits spent 215.195/113.665 ms before
verification and A2/B2 spent 146.866/133.047 ms. This reverses the
direction observed earlier. Repeat visits all used 12 cycles. A1/B1
spent 878.216/902.670 ms in verification and walk, A2/B2 spent
848.150/844.829 ms. The faster isolated selector does not establish
an end-to-end win for every workload.

## Historical measurements

### Earlier results at `55012fb8`

The original 32-token
comparison matched all 768 strict candidate IDs. Median strict 16K warm
decode rose 7.11% and 16K sampled decode rose 9.47%. Median strict 4K
cold decode fell 8.76%. All nine isolated QSA comparisons improved. No
32-token live metric lost in every adjacent pair. See the raw observations below
for the variation, including a divergent relaxed turbo output.

This revision distributes score computation across threadgroups and
compacts the mask in eight ordered ranges. The [first revision and its
archive isolation experiment](https://github.com/oxstack/oxe/blob/04a6d7c02875b76cd0f3b5be3079335328352518/docs/lab-notes/V0110-W1-METAL-PSO-BITONIC-1.md)
used a single group for scoring and one SIMD group for compaction. Its
live results are separate. A always denotes the original baseline.

## What changed

The standalone QSA path retains one PSO under the existing scratch lock.
It checks device identity before submission and can retry a failed compile.
The resident chain and step libraries each get an archive in
`$XDG_CACHE_HOME/oxe/metal` or `~/Library/Caches/oxe/metal`. The key covers
source, device, architecture, OS build, language and math settings, sorted
shader macros and the host switches that select step functions. Publication
uses a unique temporary file and rename after the complete pipeline set
succeeds. The cache contains shader binaries only. A missing or unreadable
archive is rebuilt. A missing entry is repaired when possible, with normal compilation as fallback.

For sparse QSA, one SIMD group per complete pool computes scores in
the original lane and head order. The encoder orders score writes before
the selector reads them. Each path checks its own depth, including in
batches crossing 2,052 positions. Eight SIMD groups narrow the 512th
score with five-bit histograms. At most 32 candidates enter the final bitonic sort. A dense
tie can instead terminate at the exact score after seven histogram passes.
Each group counts winners and ties in a contiguous range. Counts from earlier ranges determine the starting
offset and remaining tie budget. Only the first 512 winners in score
order survive, with lower pool index breaking ties. The kernel emits them in
source order and maps through the physical path before appending the tail.

For sampled logits, each lane offers its own next winner. A bitonic network
merges up to 32 offers into the best 32 or 64 entries. The next round can
stop when all lane winners lose to the current kth pair. Comparisons use
the existing FP32 rank, then lower token ID. Nonfinite sentinels still
force exhaustive fallback.

## Kernel measurements

Median GPU time in µs over 11 command buffers of 64 repetitions each,
divided by 64. Both score and selection dispatches are timed for B.
The probe uses deterministic positive query and key values and no model
traffic. QSA rows are independent and use the indicated context length.

| Rows | Operation | A1 | B1 | B2 | A2 |
|---:|---|---:|---:|---:|---:|
| 1 | QSA 4096 | 53.333 | 22.521 | 17.186 | 53.408 |
| 1 | QSA 16384 | 172.333 | 28.996 | 29.029 | 171.900 |
| 1 | QSA 65536 | 708.624 | 88.374 | 89.080 | 709.204 |
| 4 | QSA 4096 | 53.689 | 17.531 | 17.730 | 51.005 |
| 4 | QSA 16384 | 172.932 | 58.171 | 56.125 | 171.654 |
| 4 | QSA 65536 | 763.975 | 201.798 | 200.535 | 761.942 |
| 8 | QSA 4096 | 53.590 | 29.016 | 29.453 | 54.233 |
| 8 | QSA 16384 | 175.501 | 87.139 | 88.127 | 175.486 |
| 8 | QSA 65536 | 820.484 | 325.359 | 324.990 | 820.570 |

For a separate comparison, load both production shader sources on one
device. Use 25 rows with linear and binary-tree parent paths, 15 bases
from 2,027 through 65,511, and zero, repeated, random and constant-key
inputs. Compare each complete sparse score row bitwise and all ordered
mask entries including tails. All 10,853,935 scores and 7,679,210 indices
across 3,750 masks matched the baseline.

The top-k kernels and standalone QSA PSO are unchanged from the first
revision. These eight-row measurements include both top-k dispatches over
248,320 logits. A slower 256-thread experiment took 239.503 to 241.102 µs
and was discarded.

| Operation | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Top 8 | 43.645 | 39.721 | 39.672 | 43.555 |
| Top 16 | 67.929 | 42.736 | 42.697 | 67.958 |
| Top 32 | 121.944 | 45.997 | 46.005 | 121.895 |
| Top 64 | 229.937 | 65.404 | 65.454 | 229.749 |

## Cold process startup and standalone QSA

A process-local timer starts before `fg_metal_chain_prepare()` and stops
after `stepPipelines().ready`. It includes device setup, source-library
creation and pipeline preparation, excludes model loading and does not
clear system caches. With the server's macOS 15 deployment target, each
B process had a populated archive. Times in ms, ABBA then BAAB.

| Phase | A1 | B1 | B2 | A2 | B3 | A3 | A4 | B4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chain | 408.255 | 351.649 | 34.502 | 303.171 | 302.262 | 303.861 | 40.457 | 303.060 |
| Step | 664.924 | 670.214 | 5.909 | 654.559 | 660.159 | 670.585 | 4.082 | 673.070 |
| Total | 1073.179 | 1021.862 | 40.411 | 957.730 | 962.421 | 974.446 | 44.539 | 976.130 |

Median 966.088 → 969.275 ms. The immediate repeat for each arm was much
faster. The independent archive test measured 1,517.552 ms with no
existing archive and 40.486 ms on immediate restart. Source libraries
are still built on startup. The archive hits establish PSO reuse. They
do not establish a multi-second end-to-end saving.

For standalone `fg_metal_qsa`, use 128 queries and 128 keys, an all-visible
mask, zero Q8 data and owned scratch. After one warm-up take the median
wall time of 101 calls per process. The isolated ABBA BAAB sequence in µs
was 865.917, 542.959, 482.375, 484.333, 473.666, 477.708, 496.084, 478.959.
Median 490.209 → 480.667 µs. An earlier run during compilation measured
858.167, 854.916, 880.292, 848.625 in ABBA order. The standalone fallback
is separate from the resident chain used in the server measurements.

### Archive verification

Build the test after the release build. Use the generated headers for that
build and an empty temporary cache. Run twice, corrupt only the two temporary
archives and rerun, then repeat with `OXE_METAL_DENSE8=on`. All 88 chain and
149 default step descriptors reopened with fail-on-miss, including after
corruption recovery. Dense-eight kept the chain file and added a distinct
152-entry step archive. An unavailable cache still prepared both graphs.

```sh
out=$(dirname "$(find target/release/build -path '*/qwen4exp-*/out/step_source.h' -print -quit)")
tmp=$(mktemp -d)
clang++ -std=c++17 -mmacosx-version-min=15.0 -O3 -fobjc-arc -Wl,-dead_strip \
    -framework Foundation -framework Metal -framework Accelerate \
    -I"$out" -I"$OXF_GGML_PROD/include" \
    crates/qwen4exp/tests/metal_archive.mm -o "$tmp/check"
XDG_CACHE_HOME="$tmp" "$tmp/check"
XDG_CACHE_HOME="$tmp" "$tmp/check"
OXE_METAL_DENSE8=on XDG_CACHE_HOME="$tmp" "$tmp/check"
XDG_CACHE_HOME=/dev/null "$tmp/check" --no-cache
```

## Live protocol

Built both servers with Rust 1.99.0, release LTO off, eight codegen units
and debug info off. Use `cargo build --release --locked -p server --bin oxe-server --features flash`.
The target is Qwen4-35B-A3B UD-Q4_K_S with the resident 18.06 GiB R4 sidecar,
256/256 experts and native MTP depth 3. Use context 18,432, ubatch 2,048,
eight flash threads and eight batch threads, idle reprefill off,
`OXE_METAL=auto OXE_METAL_TOPK=1 OMP_NUM_THREADS=8 KMP_BLOCKTIME=0 OXE_BATCH_MAX_SEQS=1`.
Wait for health and all 40 layers to prewarm. The sampled top-k switch
is opt-in. Server logs confirm k=32.

Use the first 80,000 characters of the baseline `crates/server/src/service.rs`
between the following two lines with a newline at each join.

```text
Edit this Rust server. Return the revised function and explain the changes.
Add a check for empty input to the parser. Show the complete function.
```

Apply the user message template with thinking disabled, then take the first
N−64 and final 64 token IDs. Use `/completion` with seed 42, top-k 32,
32 output tokens, temperature zero for greedy and 0.6 for sampled. Cold
requests disable prompt reuse. For the warm edit, append token 16 to the
original prompt and enable reuse in the same session. Require exactly N
cached tokens and one new input. An initial probe changing a token inside
the 4K prompt reused zero tokens and was excluded from warm measurements.
Use independent sessions by mode and length and a separate cold session
for each sampled request. Compare SHA-256 of little-endian u32 IDs.

## Live results

Eight independent server launches in ABBA BAAB order, with a populated
archive for B. Rates are median server-reported tokens/s over four
observations per arm. Prefill measures the whole cold prompt. Warm decode
follows the single-token append. Percentages use unrounded observations.

All 112 requests returned 32 IDs. All input hashes and 24 strict A/B
comparisons matched, including fixed-seed sampling. The four greedy cases
also matched the plain reference. The sampled comparison tests one seed
and cannot establish distributional equality on its own. B2 produced
`c1babf485d77` instead of `06f5d47b1915` on the 16K turbo warm edit. Its
mean accepted length was 1.17 versus 1.07 on A1 and A2. The review follow-up below tests baseline drift.
This run did not capture token-level traces. The table shows the baseline hash.

| Mode | Prefix | Request | Prefill A → B | Decode A → B | Output SHA-256 prefix |
|---|---:|---|---:|---:|---|
| strict | 4096 | cold | 623.37 → 641.74 (+2.95%) | 57.76 → 52.70 (-8.76%) | 65256cbb5e4c |
| strict | 4096 | warm | — | 69.83 → 70.10 (+0.39%) | 9e6227415ceb |
| strict | 4096 | sample | 700.28 → 688.55 (-1.67%) | 57.63 → 57.11 (-0.90%) | 24dbe79ebf6f |
| strict | 16384 | cold | 646.75 → 639.07 (-1.19%) | 55.37 → 55.04 (-0.59%) | ee8b88689014 |
| strict | 16384 | warm | — | 68.50 → 73.38 (+7.11%) | 7122b007d784 |
| strict | 16384 | sample | 673.16 → 660.35 (-1.90%) | 46.57 → 50.98 (+9.47%) | 46bef9eff84e |
| fast | 4096 | cold | 705.55 → 695.69 (-1.40%) | 61.53 → 62.80 (+2.07%) | 65256cbb5e4c |
| fast | 4096 | warm | — | 74.23 → 76.36 (+2.87%) | 9e6227415ceb |
| fast | 16384 | cold | 644.02 → 647.74 (+0.58%) | 56.68 → 57.82 (+2.02%) | ee8b88689014 |
| fast | 16384 | warm | — | 63.28 → 68.67 (+8.51%) | 78f48cf3cc64 |
| turbo | 4096 | cold | 699.48 → 699.79 (+0.04%) | 63.73 → 59.61 (-6.47%) | 65256cbb5e4c |
| turbo | 4096 | warm | — | 76.45 → 71.66 (-6.27%) | 9e6227415ceb |
| turbo | 16384 | cold | 659.52 → 636.74 (-3.45%) | 56.14 → 58.98 (+5.05%) | ee8b88689014 |
| turbo | 16384 | warm | — | 62.68 → 66.92 (+6.77%) | 06f5d47b1915 |

### Individual rates

| Case | A1 | B1 | B2 | A2 | B3 | A3 | A4 | B4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| strict 4096 cold prefill | 699.88 | 681.49 | 606.67 | 612.74 | 657.58 | 574.43 | 634.00 | 625.90 |
| strict 4096 cold decode | 61.65 | 66.02 | 25.20 | 53.87 | 42.01 | 47.78 | 63.46 | 63.38 |
| strict 4096 warm decode | 69.42 | 76.41 | 65.64 | 70.24 | 63.74 | 58.98 | 75.83 | 74.56 |
| strict 4096 sample prefill | 748.38 | 696.31 | 680.80 | 613.78 | 729.84 | 728.01 | 672.55 | 662.61 |
| strict 4096 sample decode | 61.08 | 55.87 | 47.99 | 51.60 | 60.25 | 59.83 | 55.44 | 58.36 |
| strict 16384 cold prefill | 701.50 | 632.82 | 617.17 | 639.96 | 645.32 | 653.54 | 637.06 | 651.98 |
| strict 16384 cold decode | 55.27 | 55.33 | 54.76 | 55.71 | 49.46 | 49.53 | 55.48 | 55.46 |
| strict 16384 warm decode | 68.06 | 73.10 | 75.46 | 68.95 | 73.65 | 67.17 | 69.38 | 63.36 |
| strict 16384 sample prefill | 686.66 | 652.67 | 668.03 | 651.70 | 689.27 | 687.54 | 659.67 | 620.87 |
| strict 16384 sample decode | 45.18 | 50.49 | 51.47 | 47.96 | 52.31 | 49.63 | 29.82 | 50.32 |
| fast 4096 cold prefill | 714.26 | 716.16 | 650.58 | 673.30 | 739.16 | 710.31 | 700.79 | 675.22 |
| fast 4096 cold decode | 61.06 | 65.18 | 63.51 | 61.99 | 60.33 | 53.61 | 62.72 | 62.10 |
| fast 4096 warm decode | 73.05 | 77.51 | 77.63 | 76.37 | 56.95 | 41.43 | 75.41 | 75.20 |
| fast 16384 cold prefill | 706.94 | 631.15 | 617.49 | 654.20 | 683.52 | 625.11 | 633.83 | 664.34 |
| fast 16384 cold decode | 59.78 | 55.10 | 32.47 | 57.51 | 61.07 | 36.30 | 55.85 | 60.55 |
| fast 16384 warm decode | 63.32 | 68.74 | 68.60 | 63.25 | 68.46 | 54.12 | 65.65 | 70.85 |
| turbo 4096 cold prefill | 716.08 | 676.23 | 723.36 | 682.88 | 732.36 | 716.55 | 671.46 | 622.84 |
| turbo 4096 cold decode | 64.56 | 63.97 | 58.79 | 64.40 | 40.46 | 63.06 | 59.93 | 60.43 |
| turbo 4096 warm decode | 76.55 | 67.98 | 73.17 | 76.55 | 70.15 | 76.36 | 75.46 | 76.96 |
| turbo 16384 cold prefill | 663.70 | 629.18 | 644.30 | 655.33 | 672.14 | 669.57 | 639.32 | 620.68 |
| turbo 16384 cold decode | 54.90 | 58.73 | 37.34 | 57.39 | 60.38 | 58.64 | 54.82 | 59.23 |
| turbo 16384 warm decode | 50.34 | 66.86 | 60.39 | 62.46 | 67.10 | 63.40 | 62.90 | 66.98 |

## Sustained generation

A separate BAAB block raised the output cap to 128. The two observations
per arm below are arithmetic means in tokens/s. Same input IDs, seed and
cache checks as the short run. Results include all slow observations.
The two strict candidate runs matched all 1,536 output IDs against the
baseline, including 512 sampled IDs. The greedy cases also matched the
plain 128-token reference from the first revision's baseline.

At 16K, fast and turbo each diverged from baseline on one of two runs for
both cold and warm generation. Fast B1 produced 128 warm tokens versus 122
on both A runs and B2. Treat these as different workloads. At 4K the hash
of every mode matched within the case. Warm strict 16K decode improved
on both pairs, while 4K turbo cold and warm decode lost both pairs.
The 4K turbo cold decode loss also appeared in three of four short pairs.
Both arms used the same relaxation settings, configured speculation depth and sampling policy.

| Mode | Prefix | Request | Prefill A → B | Decode A → B | Output tokens |
|---|---:|---|---:|---:|---:|
| strict | 4096 | cold | 677.06 → 644.55 (-4.80%) | 83.70 → 82.75 (-1.13%) | 128 |
| strict | 4096 | warm | — | 74.22 → 74.26 (+0.06%) | 128 |
| strict | 4096 | sample | 727.13 → 707.52 (-2.70%) | 69.82 → 60.55 (-13.28%) | 128 |
| strict | 16384 | cold | 640.85 → 672.13 (+4.88%) | 68.40 → 66.75 (-2.40%) | 128 |
| strict | 16384 | warm | — | 61.73 → 66.86 (+8.31%) | 128 |
| strict | 16384 | sample | 640.48 → 676.65 (+5.65%) | 73.43 → 75.79 (+3.21%) | 128 |
| fast | 4096 | cold | 654.75 → 723.39 (+10.48%) | 78.93 → 67.61 (-14.34%) | 128 |
| fast | 4096 | warm | — | 76.03 → 78.26 (+2.94%) | 128 |
| fast | 16384 | cold | 633.74 → 691.35 (+9.09%) | 71.54 → 80.38 (+12.37%) | 128 |
| fast | 16384 | warm | — | 71.15 → 73.13 (+2.79%) | 122,128 |
| turbo | 4096 | cold | 610.69 → 694.37 (+13.70%) | 79.63 → 65.72 (-17.47%) | 128 |
| turbo | 4096 | warm | — | 76.40 → 74.49 (-2.49%) | 128 |
| turbo | 16384 | cold | 634.57 → 659.16 (+3.88%) | 72.13 → 71.97 (-0.22%) | 128 |
| turbo | 16384 | warm | — | 71.09 → 83.12 (+16.92%) | 128 |

### Individual sustained rates

| Case | B1 | A1 | A2 | B2 |
|---|---:|---:|---:|---:|
| strict 4096 cold prefill | 681.32 | 647.64 | 706.47 | 607.77 |
| strict 4096 cold decode | 81.41 | 83.73 | 83.67 | 84.10 |
| strict 4096 warm decode | 76.18 | 69.35 | 79.09 | 72.35 |
| strict 4096 sample prefill | 755.53 | 703.46 | 750.80 | 659.52 |
| strict 4096 sample decode | 76.85 | 75.32 | 64.32 | 44.25 |
| strict 16384 cold prefill | 704.61 | 653.46 | 628.25 | 639.66 |
| strict 16384 cold decode | 62.09 | 69.69 | 67.10 | 71.41 |
| strict 16384 warm decode | 66.37 | 61.87 | 61.60 | 67.36 |
| strict 16384 sample prefill | 716.75 | 671.30 | 609.66 | 636.55 |
| strict 16384 sample decode | 78.24 | 75.01 | 71.85 | 73.34 |
| fast 4096 cold prefill | 742.79 | 665.38 | 644.12 | 703.98 |
| fast 4096 cold decode | 85.10 | 80.24 | 77.62 | 50.12 |
| fast 4096 warm decode | 78.36 | 75.22 | 76.84 | 78.16 |
| fast 16384 cold prefill | 728.25 | 642.58 | 624.89 | 654.45 |
| fast 16384 cold decode | 78.16 | 78.05 | 65.03 | 82.60 |
| fast 16384 warm decode | 70.68 | 70.68 | 71.61 | 75.59 |
| turbo 4096 cold prefill | 740.66 | 670.93 | 550.45 | 648.07 |
| turbo 4096 cold decode | 58.16 | 84.52 | 74.74 | 73.28 |
| turbo 4096 warm decode | 78.32 | 78.64 | 74.15 | 70.66 |
| turbo 16384 cold prefill | 700.81 | 629.86 | 639.28 | 617.52 |
| turbo 16384 cold decode | 78.96 | 72.25 | 72.01 | 64.97 |
| turbo 16384 warm decode | 78.55 | 69.50 | 72.69 | 87.70 |

## Isolated 4K turbo follow-up

To test whether the mixed-session 4K loss persists without earlier
requests, run only the 128-token turbo cold and append cases in each
fresh process. Order A B C C B A B A C C A B. C is the first PR commit
`04a6d7c0`. All 24 output hashes matched within their case and all edits
reused 4,096 tokens. Rates are tokens/s. Observation numbers follow
chronological order within each arm.

| Arm and metric | 1 | 2 | 3 | 4 | Median |
|---|---:|---:|---:|---:|---:|
| A prefill | 694.14 | 703.58 | 702.92 | 737.16 | 703.25 |
| A decode | 83.57 | 81.06 | 84.10 | 84.76 | 83.83 |
| A warm | 71.61 | 76.41 | 79.04 | 77.23 | 76.82 |
| B prefill | 733.04 | 726.66 | 736.66 | 665.25 | 729.85 |
| B decode | 84.69 | 86.12 | 84.30 | 86.77 | 85.41 |
| B warm | 79.02 | 77.59 | 77.89 | 74.60 | 77.74 |
| C prefill | 652.02 | 742.53 | 680.43 | 734.76 | 707.60 |
| C decode | 82.95 | 75.31 | 84.96 | 56.17 | 79.13 |
| C warm | 74.76 | 79.24 | 69.60 | 78.82 | 76.79 |

B improved all three isolated medians against both A and C. The
mixed-session turbo loss did not reproduce here. This does not prove
the loss is absent for the original request order. Keep the original
observations and avoid a blanket speedup or zero-regression claim.

## Review follow-up at `e90b9d01`

### Startup and hardening

The release build tries to compile the default step library with the
optional Metal toolchain (Metal 3.2, safe math and precise FP32 functions).
The embedded library digest also enters the archive key. Custom macro
sets, unavailable tools and library load failures retain runtime compilation.
The prefill library keeps the original runtime source. Both libraries use
the pipeline archive. Missing descriptors in a readable archive are added
and the file is replaced atomically. A failed queue allocation can retry
under the QSA lock. The step encoder rejects sample widths above 64 before
allocating lists and bitonic padding uses the last possible ID.

For the archive test above add `-DQWEN_EMBED_STEP` when the build produced
`step_binary.h`. First run `XDG_CACHE_HOME="$tmp" "$tmp/check" --partial`
in an empty temporary directory. This seeds just one function per file.
The normal check repaired the pair in 633.784 ms and reopened 88 + 149
PSOs independently with fail-on-miss. A second launch took 43.322 ms.
`OXE_METAL_STEP_TILES=auto` exercised the source fallback. The unavailable
cache check also passed.

In the dual-library experiment, loading both offline libraries from files
took 0.323–0.364 ms combined on repeats. This excludes device setup and
PSOs. First archive population took 4,605.772 ms in the file probe and
5,000.871 ms with embedding. A new empty directory after driver warm-up
took 583.474 ms. The two-library experiment is excluded from the final
build. All 12 decode medians improved in that mixed-session run, but
pooled prefill medians fell from 742.20 to 739.67 at 4K and 719.81 to
718.45 at 16K. Only step precompilation was retained for further testing.

A new empty directory with the final step-only build took 873.093 ms,
then 41.879 ms on immediate restart. System caches were never cleared.
The final process startup block ran after compilation stopped, with a
populated archive and the same timer boundaries as above. The median
fell 55.44%. The remaining variability is mostly in chain source loading.

| ms | A1 | B1 | B2 | A2 | B3 | A3 | A4 | B4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Total | 734.141 | 316.532 | 40.800 | 708.081 | 314.742 | 708.583 | 40.260 | 323.659 |

Each B process independently reopened all 237 entries after timing. Step
preparation took 5.129, 4.889, 4.619 and 5.056 ms. The earlier sub-0.4 ms
number applies only to loading files in the dual-library probe.

### Why relaxed outputs can differ

Two fresh launches of **the same unmodified baseline** used the same
prompt hashes, model, seed, modes, thermal category and request order.
After one strict 4K cold prime, run Turbo 4K, strict 4K including sampling,
Fast 16K and Turbo 16K. Use cold then append in each case, 128 outputs
except for Turbo 16K with 32. Both runs used resident Metal prefill
confirmed by 40-layer dispatch logs. The second run overlapped compilation
during the long prompts. This diagnostic tests timing sensitivity and
contributes no throughput observations.

| Baseline vs baseline | Output hash 1 | Output hash 2 | First differing offset (zero-based) | Token IDs 1 / 2 |
|---|---|---|---:|---|
| Fast 16K cold | d0c971ca8901 | 97a8331e7ae1 | 48 | 2423 / 8790 |
| Fast 16K append | 0962d401dc90 | e76dabdd4249 | 12 | 421 / 314 |
| Turbo 16K cold | ee8b88689014 | ee8b88689014 | — | — |
| Turbo 16K append | 06f5d47b1915 | ebcae102993f | 8 | 7374 / 1716 |

The same baseline produced both 122 and 128 Fast append tokens, including
the exact hash pair in the original sustained comparison. In the first
randomized block it also produced both earlier 128-token Turbo pairs
(cold `0fb67be89b74` and `d31f406507ce`, append `9031b2990833` and
`410b8a4b93ca`).

In addition, the two A1 launches from the dual-library and step-only
blocks used the same baseline executable and request sequence, with
nominal thermal state during both Fast 16K requests. Cold output switched
from `d0c971ca8901` to `9d972929a065` and append switched from
`0962d401dc90` to `e76dabdd4249`. These are both original sustained
Fast hash pairs. The first differing offsets and IDs matched the table.

The mechanism is visible with `OXE_MTP_TREE_TRACE=1`. In
`crates/server/src/qwen4_engine.rs`, measured draft and verify costs feed
`marginal_verify_ms` and the cumulative survival cutoff during MTP tree
construction. The request-level adaptive drafter reported off. The
internal width decision still uses time. The configured relaxation margin
stays fixed. A tree can only relax into a proposed child. At a leaf
`walk_verified_tree_path_relaxed_v2` emits the target winner. An accepted
child consumes a draft token and can continue the walk.

For the Fast append, the traces agree through offset 8. The next
`mtp-tree` width/commit counts are 4/4 and 3/3. In the first run offset 12
is the terminal target token. In the second, a new 4/4 cycle starts at
11 and offset 12 is its first accepted draft. The Fast cold offset 48
is inside a 4/4 cycle rooted at 45 versus the terminal token of a 3/1
cycle rooted at 47. For Turbo append the cycles rooted at 6 are 2/2 and
3/3. Offset 8 is respectively the terminal target and an accepted draft.
Thus the same binary can change relaxed output at the draft boundary.
This also explains why identical strict outputs can have different
draft counts. These traces do not log each rejected logit. The earlier
32-token `c1babf485d77` observation preserved only a digest, so its
exact branch cannot be recovered. Timing can change which path is taken
on either build. No inference of identical relaxed distributions follows.

### Randomized mixed sessions

Use the live protocol above, 128-token cap and tree tracing. Start each
process at nominal macOS thermal state, wait for all experts, prime once
with strict 4K cold and omit that prime. Check thermal state before and
after each request, pausing before a group if above fair. Require the
resident chain log for each cold prompt, zero cold cache reuse and
exactly N reused tokens on append. An exploratory baseline launch
starting directly at Fast 16K lacked the resident prefill log and was
excluded. No measured sequence ran concurrently with a build.

Python `random.Random(799)` samples both orders from `["AB","BA"]`,
then shuffles the product of (strict, fast, turbo) and (4K, 16K, 4K)
once per pair. Preserve order within pairs, append after each cold
request and run the separate seeded sample after each strict append.

- A1/B1 ran T4 S4 F16 T4 F4 S16 F4 S4 T16.
- B2/A2 ran F16 T4 T4 S16 S4 T16 F4 F4 S4.

The second 4K visit can use longer copy proposals even with cold prompt
reuse disabled. Keep first visits and repeats separate when comparing
to an isolated run. Rates below are tokens/s. All prefill values cover
the entire prompt. Warm denotes decode after the one-token append.

All 84 measured requests passed the cache and input checks. The 18
strict candidate responses matched all 2,304 baseline IDs including 768
sampled IDs and matched the earlier sustained strict reference. Thermal
state transitioned from nominal to fair in all four processes, never
higher. All 4K Turbo visits were nominal. A1 crossed during strict 16K
append and B1 during the following sample. B2 crossed during the first
strict 4K sample and A2 during the preceding append. These are coarse
thermal categories. They cannot guarantee fixed GPU clocks.

| Final step-only build | Median A → B | First 4K visit | Repeat 4K visit |
|---|---:|---:|---:|
| strict 4096 prefill | 738.56 → 731.05 (-1.02%) | 744.03 → 731.05 (-1.74%) | 736.98 → 730.38 (-0.89%) |
| strict 4096 cold decode | 155.04 → 154.60 (-0.28%) | 155.30 → 155.52 (+0.14%) | 155.04 → 152.67 (-1.53%) |
| strict 4096 warm decode | 113.27 → 108.97 (-3.80%) | 79.78 → 77.11 (-3.34%) | 146.82 → 143.59 (-2.20%) |
| strict 4096 sample prefill | 741.02 → 743.06 (+0.28%) | 745.35 → 747.08 (+0.23%) | 732.08 → 713.82 (-2.49%) |
| strict 4096 sample decode | 88.92 → 90.43 (+1.70%) | 75.92 → 76.14 (+0.30%) | 102.00 → 104.09 (+2.05%) |
| strict 16384 prefill | 704.16 → 727.30 (+3.29%) | — | — |
| strict 16384 cold decode | 68.49 → 74.02 (+8.09%) | — | — |
| strict 16384 warm decode | 62.31 → 65.63 (+5.33%) | — | — |
| strict 16384 sample prefill | 718.33 → 724.66 (+0.88%) | — | — |
| strict 16384 sample decode | 74.83 → 73.63 (-1.60%) | — | — |
| fast 4096 prefill | 729.45 → 731.81 (+0.32%) | 729.45 → 722.71 (-0.92%) | 729.62 → 731.81 (+0.30%) |
| fast 4096 cold decode | 119.30 → 120.07 (+0.64%) | 85.50 → 85.43 (-0.09%) | 153.22 → 154.82 (+1.04%) |
| fast 4096 warm decode | 110.09 → 113.16 (+2.79%) | 67.31 → 79.28 (+17.79%) | 145.54 → 147.30 (+1.21%) |
| fast 16384 prefill | 695.10 → 717.70 (+3.25%) | — | — |
| fast 16384 cold decode | 74.67 → 82.39 (+10.33%) | — | — |
| fast 16384 warm decode | 66.61 → 77.98 (+17.06%) | — | — |
| turbo 4096 prefill | 746.41 → 743.00 (-0.46%) | 750.65 → 707.80 (-5.71%) | 736.90 → 747.02 (+1.37%) |
| turbo 4096 cold decode | 120.33 → 121.36 (+0.86%) | 85.01 → 84.61 (-0.47%) | 155.38 → 156.59 (+0.78%) |
| turbo 4096 warm decode | 112.50 → 112.80 (+0.27%) | 78.93 → 79.10 (+0.22%) | 145.91 → 146.88 (+0.66%) |
| turbo 16384 prefill | 694.79 → 712.88 (+2.60%) | — | — |
| turbo 16384 cold decode | 73.10 → 75.04 (+2.66%) | — | — |
| turbo 16384 warm decode | 70.51 → 73.46 (+4.18%) | — | — |

Four 4K observations per build and two 16K observations per build. The
4K first and repeat columns each have two observations per build. The
median over both visits mixes normal generation with copy-heavy runs.
For Turbo 4K, first-visit cold decode was 85.54 → 86.53 and 84.48 → 82.69.
Repeat decode was 155.62 → 156.19 and 155.13 → 156.99. The first-visit
prefill loss includes a B2 prompt taking 6,065.565 ms with 5,216.040 ms
in the GPU chain. A2 took 5,484.021 ms with 5,204.685 ms on GPU. Most of
this difference was outside the chain. The isolated three-way win did
not consistently repeat.

All final Turbo 16K output hashes matched. Fast A1/B1 took opposite
paths from the original divergent pair. Fast A2/B2 cold matched, then
append diverged at offset 72 (2468 versus 1067, 122 versus 128 tokens).
These relaxed throughput rows measure different continuations.

The two experiments embedded byte-identical step libraries (1,729,796
bytes, SHA-256 `4450c9aa685c49695b1c6857b9753373409952775142790bd538b06a26f3b3a4`).
The step library passed the same 3,750-mask comparison against baseline,
including every score and ordered index. The final build keeps the step
startup improvement. The mixed-session measurements do not establish
zero regression or attribute the 4K losses to a specific kernel.

## Checks

- `cargo fmt --all -- --check` passed.
- `cargo +1.100.1 clippy --locked --workspace --all-targets -- -D warnings`
  passed after merging the Linux-only field definitions. The default Rust 1.99
  toolchain has pre-existing unfulfilled Clippy expectations.
- `cargo +1.100.1 check --locked --workspace --all-targets` in
  `apps/oxe-arcade` passed.
- `cargo +1.100.1 test --locked -p qwen4exp -p oxe-metal` passed 330
  tests with 28 ignored. Separate hardware runs passed five ignored
  Metal library tests and eight ignored Qwen4 Metal tests, including
  `metal_step.sh` and `metal_window.sh`. Also passed
  `metal_step.sh --full-head` with all four shader configurations.
