# Qwen4 Metal pipeline caching and selection on Apple M4 Pro

Baseline [4bf3f7c1](https://github.com/oxstack/oxe/commit/4bf3f7c161ce288fb7ec349a33eed5eb6fc22cd2),
macOS arm64, Apple M4 Pro, 48 GiB. Development measurements only.

**Live no-regression gate remains open.** All strict IDs matched. Median
strict 16K greedy decode rose 6.91% while strict 4K warm decode fell
5.47%. The isolated selectors improved at each measured width. The
archive isolation run did not reproduce the one loss seen in all four
live pairs. The measurements do not identify a consistently regressing
sub-change or establish zero regressions across workloads. Keep this
change under review.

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

For sparse QSA, eight SIMD groups narrow the 512th score with five-bit
histograms. At most 32 candidates enter the final bitonic sort. A dense
tie can instead terminate at the exact score after seven histogram passes.
The original ordered mask walk still resolves ties, physical paths and tails.
For sampled logits, each lane offers its own next winner. A bitonic network
merges up to 32 offers into the best 32 or 64 entries. The next round can
stop when all lane winners lose to the current kth pair. Comparisons use
the existing FP32 rank, then lower token ID. Nonfinite sentinels still
force exhaustive fallback.

## Kernel measurements

Eight rows per dispatch. Each observation is the median GPU time of 11
command buffers, each containing 64 repetitions, divided by 64. Two
observations per arm in ABBA order, in microseconds. The top-k times
include both stripe and merge over 248,320 logits. The first 256-thread
top-k experiment took 239.503 to 241.102 µs and was discarded.

| Operation | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| QSA 4,096 | 51.126 | 41.316 | 41.271 | 51.042 |
| QSA 16,384 | 173.079 | 151.314 | 151.564 | 173.217 |
| QSA 65,536 | 821.343 | 763.063 | 750.913 | 820.900 |
| Top 8 | 43.645 | 39.721 | 39.672 | 43.555 |
| Top 16 | 67.929 | 42.736 | 42.697 | 67.958 |
| Top 32 | 121.944 | 45.997 | 46.005 | 121.895 |
| Top 64 | 229.937 | 65.404 | 65.454 | 229.749 |

The same probe with one and four rows covers plain decode and shorter
verification batches. Times in µs, with the server deployment target.

| Rows | Operation | A1 | B1 | B2 | A2 |
|---:|---|---:|---:|---:|---:|
| 1 | QSA 4096 | 52.232 | 43.702 | 40.570 | 50.253 |
| 1 | QSA 16384 | 169.334 | 148.335 | 148.505 | 169.389 |
| 1 | QSA 65536 | 708.476 | 640.684 | 639.344 | 708.166 |
| 1 | Top 8 | 12.031 | 10.459 | 10.631 | 12.027 |
| 1 | Top 16 | 19.408 | 11.383 | 11.622 | 19.683 |
| 1 | Top 32 | 29.074 | 11.734 | 11.893 | 29.617 |
| 1 | Top 64 | 53.704 | 16.143 | 16.350 | 53.908 |
| 4 | QSA 4096 | 53.768 | 44.297 | 41.169 | 53.895 |
| 4 | QSA 16384 | 172.146 | 152.738 | 150.289 | 174.399 |
| 4 | QSA 65536 | 763.738 | 692.919 | 692.023 | 763.342 |
| 4 | Top 8 | 22.394 | 19.896 | 23.700 | 24.193 |
| 4 | Top 16 | 37.020 | 22.422 | 25.997 | 38.206 |
| 4 | Top 32 | 68.438 | 24.824 | 28.111 | 66.573 |
| 4 | Top 64 | 128.910 | 36.996 | 40.177 | 125.814 |

## Cold process startup and standalone QSA

A process-local timer starts before `fg_metal_chain_prepare()` and stops
after `stepPipelines().ready`. It includes device setup, source-library
creation and pipeline preparation, excludes model loading and does not
clear system caches. With the server's macOS 15 deployment target, each
B process had a populated archive. Times in ms, ABBA then BAAB.

| Phase | A1 | B1 | B2 | A2 | B3 | A3 | A4 | B4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chain | 333.678 | 50.940 | 37.440 | 52.594 | 34.667 | 34.659 | 34.738 | 33.856 |
| Step | 668.157 | 702.702 | 6.372 | 716.968 | 683.208 | 689.741 | 4.040 | 693.191 |
| Total | 1001.835 | 753.641 | 43.812 | 769.561 | 717.875 | 724.400 | 38.778 | 727.047 |

Median 746.981 → 722.461 ms. Both arms are much faster on an immediate
repeat of the same shader. The first exploratory baseline launch took
2,332.908 ms. The archive test measured 1,562.428 ms to prepare without
an existing archive and 40.382 ms on immediate restart. These individual runs
have different system cache histories. They cannot establish a multi-second
saving attributable to the archive. Metal still constructs both source
libraries on startup.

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
148 default step descriptors reopened with fail-on-miss, including after
corruption recovery. Dense-eight kept the chain file and added a distinct
151-entry step archive. An unavailable cache still prepared both graphs.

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

Eight independent server launches in ABBA BAAB order. A is the baseline
and B the candidate. B1 populated the server's cache and later B launches
used those files. Rates are median server-reported tokens/s over four
observations per arm. Prefill measures the whole cold prompt. Warm decode
follows the single-token append. Percentages use unrounded observations.

All 112 requests returned 32 IDs. Full input and output hashes matched
across all eight runs within each case, including 24 strict A/B comparisons
(768 candidate IDs). Both greedy lengths and both append edits also matched
a baseline process with speculation disabled. The sampled comparison
checks one fixed seed against baseline. It cannot by itself establish
distributional equality. The non-strict rows compare each mode to itself.

| Mode | Prefix | Request | Prefill A → B | Decode A → B | Output SHA-256 prefix |
|---|---:|---|---:|---:|---|
| strict | 4096 | cold | 660.47 → 650.03 (-1.58%) | 62.71 → 60.34 (-3.78%) | 65256cbb5e4c |
| strict | 4096 | warm | — | 75.39 → 71.27 (-5.47%) | 9e6227415ceb |
| strict | 4096 | sample | 733.92 → 708.54 (-3.46%) | 59.30 → 59.09 (-0.36%) | 24dbe79ebf6f |
| strict | 16384 | cold | 683.84 → 694.81 (+1.60%) | 53.59 → 57.29 (+6.91%) | ee8b88689014 |
| strict | 16384 | warm | — | 68.95 → 69.60 (+0.93%) | 7122b007d784 |
| strict | 16384 | sample | 663.99 → 694.40 (+4.58%) | 48.88 → 47.90 (-2.02%) | 46bef9eff84e |
| fast | 4096 | cold | 723.09 → 686.74 (-5.03%) | 64.16 → 63.34 (-1.26%) | 65256cbb5e4c |
| fast | 4096 | warm | — | 75.86 → 75.60 (-0.35%) | 9e6227415ceb |
| fast | 16384 | cold | 679.52 → 689.35 (+1.45%) | 57.94 → 58.41 (+0.81%) | ee8b88689014 |
| fast | 16384 | warm | — | 62.79 → 63.36 (+0.91%) | 78f48cf3cc64 |
| turbo | 4096 | cold | 706.50 → 709.37 (+0.41%) | 63.30 → 61.29 (-3.17%) | 65256cbb5e4c |
| turbo | 4096 | warm | — | 74.50 → 74.04 (-0.61%) | 9e6227415ceb |
| turbo | 16384 | cold | 652.31 → 683.42 (+4.77%) | 57.61 → 54.97 (-4.58%) | ee8b88689014 |
| turbo | 16384 | warm | — | 62.76 → 60.75 (-3.21%) | 06f5d47b1915 |

### Individual rates

| Case | A1 | B1 | B2 | A2 | B3 | A3 | A4 | B4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| strict 4096 cold prefill | 640.77 | 659.83 | 655.10 | 659.43 | 644.97 | 661.50 | 674.28 | 608.51 |
| strict 4096 cold decode | 58.16 | 61.84 | 55.14 | 64.96 | 62.21 | 62.58 | 62.85 | 58.84 |
| strict 4096 warm decode | 67.70 | 69.39 | 69.21 | 78.39 | 75.94 | 75.48 | 75.30 | 73.14 |
| strict 4096 sample prefill | 744.73 | 719.36 | 697.72 | 723.10 | 724.21 | 752.50 | 720.47 | 645.64 |
| strict 4096 sample decode | 57.48 | 59.55 | 58.63 | 58.92 | 61.32 | 60.68 | 59.69 | 53.93 |
| strict 16384 cold prefill | 706.91 | 709.63 | 680.00 | 660.77 | 718.58 | 709.34 | 627.42 | 619.73 |
| strict 16384 cold decode | 56.91 | 58.54 | 56.04 | 55.07 | 58.66 | 49.61 | 52.10 | 45.57 |
| strict 16384 warm decode | 69.71 | 69.46 | 70.85 | 67.38 | 69.73 | 68.80 | 69.10 | 55.74 |
| strict 16384 sample prefill | 713.50 | 708.61 | 649.35 | 653.00 | 722.44 | 673.98 | 654.00 | 680.19 |
| strict 16384 sample decode | 48.88 | 49.55 | 46.92 | 47.29 | 46.56 | 50.21 | 48.89 | 48.87 |
| fast 4096 cold prefill | 737.97 | 710.30 | 663.18 | 745.03 | 740.92 | 708.21 | 708.08 | 659.40 |
| fast 4096 cold decode | 64.81 | 40.30 | 62.82 | 63.99 | 63.87 | 63.15 | 64.32 | 66.70 |
| fast 4096 warm decode | 73.89 | 71.25 | 75.21 | 76.27 | 75.98 | 75.44 | 76.68 | 78.02 |
| fast 16384 cold prefill | 712.11 | 697.06 | 681.63 | 677.00 | 730.97 | 682.04 | 653.18 | 649.61 |
| fast 16384 cold decode | 58.34 | 58.95 | 57.87 | 56.58 | 60.07 | 58.71 | 57.54 | 55.39 |
| fast 16384 warm decode | 62.84 | 63.14 | 63.71 | 62.80 | 63.57 | 62.78 | 62.71 | 62.67 |
| turbo 4096 cold prefill | 738.48 | 741.74 | 678.93 | 708.81 | 739.82 | 704.19 | 666.03 | 662.68 |
| turbo 4096 cold decode | 64.51 | 65.12 | 64.50 | 65.14 | 45.24 | 61.65 | 62.08 | 58.08 |
| turbo 4096 warm decode | 75.99 | 59.74 | 76.75 | 75.45 | 74.88 | 61.35 | 73.55 | 73.20 |
| turbo 16384 cold prefill | 712.37 | 693.45 | 649.32 | 655.15 | 724.78 | 647.56 | 649.48 | 673.39 |
| turbo 16384 cold decode | 57.72 | 60.50 | 57.06 | 57.50 | 52.87 | 59.53 | 55.90 | 37.07 |
| turbo 16384 warm decode | 62.65 | 64.02 | 62.04 | 62.88 | 36.25 | 64.51 | 61.59 | 59.47 |

## 4K archive isolation

Only sampled 4K prefill lost in all four adjacent pairs above. The resident
prefill graph does not run either modified selection kernel. To isolate
pipeline loading, run A B C C B A, three repetitions per process of the
strict 4K cold, append and sample sequence. C is the same executable as B
with a regular file in place of the temporary archive directory. All 54
responses and cache counts matched their respective references. Medians
in tokens/s across six observations per arm follow.

| 4K workload | A baseline | B archive | C unavailable |
|---|---:|---:|---:|
| Greedy prefill | 711.18 | 687.68 | 706.12 |
| Greedy decode | 113.39 | 129.54 | 136.62 |
| Warm edit decode | 101.98 | 105.25 | 105.71 |
| Sampled prefill | 701.43 | 736.95 | 726.50 |
| Sampled decode | 98.98 | 91.78 | 92.10 |

The sampled prefill loss did not reproduce. Greedy prefill was lower
on B. The two process medians were 681.92 and 710.75 on B versus 701.88
and 710.37 on C. Repeated prompts affect speculative reuse even with
prompt KV reuse disabled. Sampled mean accepted length was 1.07 on the
first request, then 2.10 or 2.88. Keep the repeat rates separate from
the fresh sessions.

## Plain decode control

Disable speculation with `--spec-type none` and raise generation to 128
tokens on the strict greedy cold and append requests. All 1,024 candidate
IDs matched the two baseline runs. Rates in tokens/s. At 4K the two cold
decode rates were slightly lower on B while the warm mean was higher.
At 16K both decode means were higher on B.

| Case | A1 | B1 | B2 | A2 | Output SHA-256 prefix |
|---|---:|---:|---:|---:|---|
| 4096 cold prefill | 767.80 | 733.95 | 754.31 | 726.29 | e9be90630f32 |
| 4096 cold decode | 49.04 | 47.53 | 47.56 | 47.70 | e9be90630f32 |
| 4096 warm decode | 48.97 | 49.36 | 48.24 | 48.39 | aaac8ec4e325 |
| 16384 cold prefill | 745.21 | 744.35 | 746.32 | 745.38 | ac86b1c1b6f2 |
| 16384 cold decode | 44.99 | 44.53 | 44.40 | 43.35 | ac86b1c1b6f2 |
| 16384 warm decode | 44.26 | 44.21 | 45.18 | 44.22 | 8cd6906afd34 |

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
