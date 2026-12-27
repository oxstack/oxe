# W4.3 · Sustained 4K prefill on Apple M2 Linux

**Preview, fanless Apple M2, 16 GiB.** Median strict cold 4K throughput including thermal pauses improved by **2.24% on Nanbeige** and **8.06% on MiniCPM5**. All 4,128 generated IDs across 144 strict requests matched separate plain controls. Peak sampled temperature in the qualified series was 86.218 °C. There were zero thermal terminations, zero swap bytes and zero OOM kills.

These gains apply to the measured CPU configurations below. Nanbeige used a process CPU quota for 4K only. The warm edit was close on both builds. MiniCPM5 four-turn decode was 3.05% slower on the candidate. Neither model showed a convincing sustained decode gain.

## Strict matrix

A is the baseline and B is the candidate. Rates are medians of four process observations per build in tok/s. Each row preserves both ABBA blocks. Deltas use unrounded rates. The 4K compute column in the next table helps separate kernel performance from time spent cooling.

| Model and workload | A₁ | B₁ | B₂ | A₂ | A₃ | B₃ | B₄ | A₄ | Median A | Median B | Change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nanbeige 4K wall | 39.237 | 40.461 | 39.217 | 38.622 | 38.558 | 39.346 | 39.565 | 37.894 | 38.590 | 39.455 | +2.24% |
| MiniCPM5 4K wall | 106.036 | 116.394 | 115.214 | 102.652 | 107.560 | 113.003 | 115.599 | 109.260 | 106.798 | 115.406 | +8.06% |
| Nanbeige warm edit | 44.798 | 44.818 | 44.734 | 44.768 | 36.438 | 44.768 | 44.845 | 44.871 | 44.783 | 44.793 | +0.02% |
| MiniCPM5 warm edit | 83.479 | 84.284 | 84.198 | 84.036 | 82.344 | 80.767 | 82.925 | 80.971 | 82.911 | 83.561 | +0.78% |
| Nanbeige four-turn decode | 9.851 | 10.468 | 10.214 | 10.942 | 10.393 | 10.092 | 10.853 | 10.215 | 10.304 | 10.341 | +0.36% |
| MiniCPM5 four-turn decode | 19.690 | 25.506 | 21.463 | 24.140 | 26.650 | 22.921 | 20.938 | 21.638 | 22.889 | 22.192 | −3.05% |

| 4K metric | Nanbeige A | Nanbeige B | MiniCPM5 A | MiniCPM5 B |
|---|---:|---:|---:|---:|
| Median compute tok/s | 46.011 | 48.209 | 114.188 | 123.163 |
| Median pacing seconds | 17.095 | 18.753 | 2.114 | 2.265 |
| Median HTTP seconds | 106.358 | 104.057 | 38.601 | 35.689 |

Each candidate 4K compute observation exceeded all four corresponding baseline observations. Nanbeige spent more of the gain on cooling. Its full-request four-turn throughput fell from 6.613 to 6.281 tok/s, with median prompt pauses of 4.783 and 5.891 seconds per conversation. MiniCPM5 recorded 19.036 and 18.367 tok/s including prompts, with no pacing waits during the four turns. The small sample and variable file cache limit conclusions about decode.

### Resource use

Each row covers all four strict observations of the named workload on each build. The short series includes prose, code, cold and warm edits and all four turns. RSS and temperature are maxima. Faults and storage reads are sums.

| Series | Peak RSS GiB A / B | Peak °C A / B | Major faults A / B | Reads MiB A / B | Swap bytes A / B |
|---|---:|---:|---:|---:|---:|
| Nanbeige 4K | 5.659 / 5.658 | 85.835 / 85.634 | 1 / 0 | 0.13 / 0 | 0 / 0 |
| Nanbeige short | 5.008 / 5.008 | 82.939 / 82.290 | 200 / 3 | 21.50 / 0.41 | 0 / 0 |
| MiniCPM5 4K | 8.469 / 8.423 | 84.673 / 86.218 | 706 / 13,517 | 3726.31 / 3873.96 | 0 / 0 |
| MiniCPM5 short | 9.123 / 9.098 | 79.104 / 77.240 | 161,236 / 158,372 | 2760.18 / 2719.16 | 0 / 0 |

File-backed pages were reclaimable. MiniCPM5 incurred 4,488 and 8,673 major faults on its last two candidate 4K calls. Storage reads and fault counts need not scale together because readahead and cache residency vary. All four candidate 4K wall rates still exceeded all four baseline rates on MiniCPM5. Every warm edit on both models had zero major faults. MiniCPM5 recorded 31,625 / 28,622 faults during the four-turn sequences alone. These runs cannot establish a fully resident decode speed.

## Workloads and controls

A is [main at 0577b322](https://github.com/oxstack/oxe/commit/0577b32283f01ba51d39d8bd8f4c6205f18ef350). B is [the measured kernel change](https://github.com/oxstack/oxe/commit/b2d69a119182e0af1aead5504d6ca9f11bf873b7). Each series ran a separate A process with speculation disabled, followed by two ABBA blocks. Every arm used a fresh checkout server on an ephemeral loopback port. The [receipt](V011-W4-M2-LINUX-PREFILL-1.json) retains the server executable hashes, process peaks, individual timings, memory and I/O counters and returned token IDs. Prime responses and instrumented runs are outside the rate estimates.

* **4K** uses the [archived completion inputs](V091-APPLE-M2-LINUX-FINAL.json), token IDs 1024 through 5119, with cache reuse disabled and two generated tokens. Cold describes prompt KV. Mapped weight files were read before the prime and their OS cache residency could vary. Wall tok/s divides 4,096 by server prompt seconds including thermal pauses. Compute excludes measured pacing waits. The receipt also includes the full HTTP duration through both output tokens.
* **Warm edit** replays the archived Python rename request immediately after its uncached version, with the full prompt reused. Both generate 32 tokens. Warm tok/s divides 32 by the server prediction time in seconds. The short series also includes the archived prose and code requests.
* **Sustained decode** uses four consecutive 32-token completions on seed germination, water, leaves and transplanting. Each new question follows the exact prior prompt and returned IDs. The first request starts cold. The other three reuse KV. Within a conversation there is no harness cooldown. Decode divides 128 by the sum of the four server prediction times in seconds. HTTP divides 128 by the sum of the four request durations, including suffix prefill and server pacing. These are short multi-turn sessions.
* All requests use greedy sampling. The completion fixtures request fixed output lengths even across EOS. Only the separate plain controls disable speculation. Compare the returned IDs position by position against the corresponding plain request. This measures strict greedy parity for these fixtures. It does not measure answer quality or sampled decoding.

## Thermal and memory conditions

The fanless Apple M2 ran Linux aarch64 on AC power with 16 GiB of unified memory, four performance cores for decode and all eight cores for prefill. Both binaries used the CPU engine, one sequence, file-backed weights, 4,352 context positions and automatic thermal pacing. Each server ran with a verified zero swap limit and no system swap. No changes to service configuration, frequency policy or thermal thresholds.

Nanbeige4.3-3B Q6_K used DFlash2 Q4_K_M at depth seven. Its 256-token microbatch gives eight 512-token intervals for the server to check temperature during 4K prefill. MiniCPM5-15B-A2.5B Q4_K_M used 1,024-token microbatches, SAM-15 for 4K and DSpark at depth seven for short requests. These are explicit qualification settings. Larger bursts on Nanbeige and continuously repeated hot 4K submissions fall outside this envelope.

Admit processes at or below 58.5 °C and 4K requests at or below 55 °C. Other requests start at or below 68.5 °C except for turns two through four. Admission waits precede HTTP timing. Sample the maximum thermal-zone reading every 100 ms over process life and about every 250 ms during requests. An independent guard suspends a process at 88.5 °C and invalidates the run. The reported temperatures are sampled maxima. RSS uses the process high-water mark including file-backed mappings, and faults are changes in the process major-fault count during timed requests.

In an uncapped preliminary plain Nanbeige control following the short runs, the independent guard observed 88.552 °C and suspended the process until it cooled. It resumed and completed without a thermal termination. Its timing is excluded. We then set a scope-local quota of 640 ms of CPU time per 100 ms period across the eight workers for **all** Nanbeige 4K controls and ABBA observations. This limits average use to 6.4 cores without changing placement. MiniCPM5 and both short series used no CPU quota. No qualified arm required external cooling during execution. A separate compilation reached 97.748 °C outside the inference runs. Subsequent builds used the efficiency cores.

The earlier [M2 results](https://github.com/oxstack/oxe/blob/0577b32283f01ba51d39d8bd8f4c6205f18ef350/docs/lab-notes/V011-APPLE-M2-LINUX-FINAL.md) used different batching and cooling conditions and reached 94.7 °C on Nanbeige. Use the matched A/B rates here for the effect of the kernel changes. These experiments leave the installed service and product defaults unchanged.

## Where CPU time went

Separate baseline diagnostics sampled the server program counter with a 2 ms process CPU timer and grouped 32-byte buckets by executable symbol. The long profiles include startup, a prime and one 4K completion without a CPU quota. Samples can coalesce across workers. The percentages describe sampled CPU activity, excluding time asleep. They are approximate and do not apportion wall time.

* Nanbeige had 107,104 samples. The dense Q6_K inner loop accounted for 49.94%, Q8 value multiplication and its driver for 23.48%, and the eight-query Q8 key kernel for 6.19%. The new path unpacks 32 value channels once across six eight-column tiles for dense 48-column chunks. It reuses existing FP32 scratch. The scale times the signed byte is exact in FP32, and each output accumulates positions in order. Sparse chunks and incomplete four-position groups retain the original path.
* MiniCPM5 had 56,813 samples. Routed Q4_K tiles accounted for 33.17%, the FP32 packed attention kernel for 28.31% and dense Q4_K tiles for 15.95%. The new 128-dimensional, 16-head group path consumes the original half panels with widening FMA for both scores and values. It preserves the FP32 accumulator and reduction order. The alternate panel packing remains an independent reference.

In separate baseline runs, histogram differences across three warm edits isolated the replay work. Of 2,481 Nanbeige samples, 38.90% landed in the 16-lane Q6_K kernel, 36.60% in its 15-lane counterpart and 11.21% in the eight-lane Q8_0 kernel. MiniCPM5 recorded 1,262 samples, including 21.55% in the eight-lane Q4_K kernel, 12.68% in its small-width driver and 9.11% in the 16-lane Q6_K kernel. Short verification remains dominated by quantized projections. No proposal, acceptance, KV lifetime or scheduler policies changed.

## Reproduction

Use Rust 1.100.1. At each revision, build a separate executable and keep it outside any installed binary directory. The explicit Rust target selects the Apple Linux native build. Both optimized paths also check the M2 CPU part at runtime. The Oryon and Darwin builds exclude them.

```bash
export RUSTFLAGS="-C target-cpu=apple-m1"
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_RELEASE_DEBUG=0
cargo build --release --locked -p server --bin oxe-server
```

Set `A` and `B` to the two executables, `model` to `nano` or `mini`, and `target` and `draft` to local GGUF files. Keep the MiniCPM5 companion discoverable beside its target. Run the [guarded replay harness](https://github.com/oxstack/oxe/blob/3c8eb0b032266b217b96a9ab05ec8abb716ca01d/tools/lab/m2/isolated_modes.py) with `phase=short` for decode and `phase=long` for prefill. Order here was nano short, nano long, mini long, mini short. Keep each run isolated from compilation. Store the raw logs privately. They can include model paths and generated text.

```bash
set -e
logs=$(mktemp -d)
scope=(systemd-run --user --scope --quiet -p MemorySwapMax=0)
batch=256
if [[ "$model" == mini ]]; then batch=1024; fi
if [[ "$phase" == short ]]; then
    cases=(--short --turns)
else
    cases=(--long)
    if [[ "$model" == nano ]]; then
        scope+=(-p CPUQuota=640% -p CPUQuotaPeriodSec=100ms)
    fi
fi
bench=(python3 -I tools/lab/m2/isolated_modes.py "$model" "$target" "$draft"
       --ubatch "$batch" --auto-pools --archive --residency --sensors --thermal-guard)
"${scope[@]}" "${bench[@]}" "${cases[@]}" --server "$A" --arms plain \
    >"$logs/plain.jsonl" 2>"$logs/plain.log"
if [[ "$model" == mini && "$phase" == long ]]; then cases+=(--sam); fi
i=0
for binary in "$A" "$B" "$B" "$A" "$A" "$B" "$B" "$A"; do
    i=$((i+1))
    "${scope[@]}" "${bench[@]}" "${cases[@]}" --server "$binary" --arms strict \
        >"$logs/$i.jsonl" 2>"$logs/$i.log"
done
```

The harness enforces request admission and checks swap, OOM counters, CPU pools, draft selection, fallback counters, strict mode, prompt length and generation length. For the measured series a separate process monitor enforced admission, CPU quota, swap limit and the 88.5 °C ceiling. The replay option `--thermal-guard` integrates those checks. It reports the peak in millidegrees on stderr and fails the arm if cooling was necessary. Compare the `tokens` arrays in each numbered file with the corresponding cases in `plain.jsonl`, excluding the prime.

## Verification

The [build with the original non-Apple dispatch restored](https://github.com/oxstack/oxe/commit/316f708bf3fb2cca8cce55c06e9f3dbf56a71073) produced a server byte-identical to B. Subsequent changes cover tests, the replay harness and documentation. The measured server SHA-256 is recorded in the receipt.

* On Apple M2, Q8 dense, sparse and tail tests and the MiniCPM5 packed FP32 test passed separately on a performance core and an efficiency core. The mixed Q8 test also passed with teams of four, six and eight. These tests compare bits.
* The Linux dotprod build key `2d93d70e8e53ccee` was missing from two epoch 2 state tests. A separate pristine baseline build produced the same regular and deep hashes as the candidate, `14e529514cc0ba4c` and `dd6faf757a18be29`. Both tests now pin those values for this key. The runtime epoch is unchanged.
* For the two affected translation units, Linux AArch64 object code and disassembly including relocations matched A with GCC targeting Oryon, Clang targeting Apple with the dotprod header, and Clang targeting Armv8.6-A with I8MM. These checks cover the builds with the Apple Linux switch off. Physical Snapdragon and macOS performance was not measured.
* `cargo test --release --locked --workspace --lib --no-fail-fast` passed 2,883 tests with 199 ignored. `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --locked -p gguf --test env_documented` and `python3 -I tools/ci/scan_tree.py` passed.
* `python3 -IB -m unittest discover -s tools/lab/m2` passed five guard tests. In a separate post-test Nanbeige short replay the integrated guard sampled a peak of 79.648 °C and all 256 output IDs matched the archived plain control. This additional run is excluded from the two ABBA blocks.
