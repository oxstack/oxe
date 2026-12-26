# Qwen4 Metal pipeline caching and selection on Apple M4 Pro

Baseline [4bf3f7c1](https://github.com/oxstack/oxe/commit/4bf3f7c161ce288fb7ec349a33eed5eb6fc22cd2),
macOS arm64, Apple M4 Pro, 48 GiB. Development measurements only.

**The live no-regression gate is unresolved.** The final 32-token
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
archive is rebuilt. An unavailable entry falls back to normal compilation.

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
mean accepted length was 1.17 versus 1.07 on A1 and A2. The cause of this
relaxed-mode difference is unresolved. The table shows the baseline hash.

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

## Checks

- `cargo fmt --all -- --check` passed.
- `cargo +1.100.1 clippy --locked --workspace --all-targets -- -D warnings`
  passed with the two macOS field annotations. The default Rust 1.99
  toolchain has pre-existing unfulfilled Clippy expectations.
- `cargo +1.100.1 check --locked --workspace --all-targets` in
  `apps/oxe-arcade` passed.
- `cargo +1.100.1 test --locked -p qwen4exp -p oxe-metal` passed 330
  tests with 28 ignored. Separate hardware runs passed five ignored
  Metal library tests and eight ignored Qwen4 Metal tests, including
  `metal_step.sh` and `metal_window.sh`. Also passed
  `metal_step.sh --full-head` with all four shader configurations.
