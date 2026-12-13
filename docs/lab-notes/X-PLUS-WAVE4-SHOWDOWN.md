# Wave 4 showdown on Snapdragon X Plus 8c (X1P42100)

**178 of 180 cases beat baseline at zero ULP.** All six strict
prompts matched for tokens and full logits. The complete stack slowed
MiniCPM5 on these short prompts. Qwen4 improved on fresh code but
lost throughput on prose and warm edits in the fully resident pair.
These are preview measurements.

## Native kernel measurements

[All kernel timings and ratios](X-PLUS-WAVE4-KERNELS.csv) use elapsed
time off divided by time on. A ratio above one favors assembly. Column
precision follows the harness output. Differences close to one can
change sign on a repeat.

| Suite | Cases faster | Min | Max | Max ULP |
| --- | ---: | ---: | ---: | ---: |
| 4A | 11/11 | 1.010780× | 2.720050× | 0 |
| 4B | 123/125 | 0.951396× | 3.986963× | 0 |
| 4C | 44/44 | 1.024974× | 16.000817× | 0 |

The following cases still fell short after tuning. The all-win target remains open.

* type=80 lanes=1 rows=8192 K=2048 at 0.985336×
* Q8_0 V hd=256 at 0.951396×

All three suites ran on CPU 2. Wave 4A used 20,000 iterations in off/on
order. Wave 4B used three off/on/on/off rounds, 100 repetitions per case
and 1,000 for attention. Each side reports the median of its six times.
Types 4, 6 and 80 denote Q4_K, Q6_K and Q8_0. V expansion covers the
original misaligned single row and the graph’s 16-row aligned buffer.
Wave 4C reports the median of five runs per side.

The off/on transcripts were byte-identical across 6,040,576 bytes for
4A, 7,626,960 bytes for 4B and 56,008,492 bytes for 4C. The timed 4B
shapes also matched across 14,906,688 bytes. Graph QK scores and V
tiles have in-process comparisons. Zero ULP applies to tested outputs.

## Strict HTTP inference

[All 24 timed requests](X-PLUS-WAVE4-HTTP.csv) include unrounded rates,
milliseconds, peak KiB and GiB, idle counters and full SHA-256 hashes.
Each pair used a fresh release server per build, off/on then on/off.
The table gives the mean of both runs per build. Each request generated
65 greedy tokens, ignoring EOS, with a 1,024-token context and eight CPU
threads. The models were MiniCPM5-15B-A2.5B Q4_K_M with DSpark and
Qwen4-35B-A3B UD-Q4_K_S with DFlash2 BF16, both at draft depth seven.
The off build disabled the plane head. The on build used automatic
selection. These figures compare the complete configurations.

Prefill counts newly processed tokens. The warm edit reuses the preceding
code request. HTTP measures 65 tokens divided by the client’s elapsed
time, including prefill. Overhead is elapsed time less server queue,
prompt and prediction times. It includes client and server work outside
those counters.

| Model | ASM | Prompt | New / reused | Prefill tok/s | Decode tok/s | HTTP tok/s | Overhead ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5 | off | prose | 23 / 0 | 178.269 | 56.058 | 50.397 | 1.003 |
| MiniCPM5 | off | fresh | 306 / 0 | 325.300 | 87.630 | 38.573 | 2.541 |
| MiniCPM5 | off | warm | 2 / 304 | 64.969 | 92.428 | 88.335 | 1.731 |
| MiniCPM5 | on | prose | 23 / 0 | 158.625 | 30.565 | 28.574 | 1.046 |
| MiniCPM5 | on | fresh | 306 / 0 | 323.752 | 62.213 | 32.627 | 2.164 |
| MiniCPM5 | on | warm | 2 / 304 | 45.721 | 80.196 | 75.367 | 2.236 |
| Qwen4 | off | prose | 24 / 0 | 64.121 | 18.420 | 16.298 | 1.269 |
| Qwen4 | off | fresh | 356 / 0 | 157.599 | 39.837 | 16.643 | 1.693 |
| Qwen4 | off | warm | 15 / 356 | 69.026 | 66.107 | 53.816 | 1.689 |
| Qwen4 | on | prose | 24 / 0 | 65.655 | 15.357 | 13.878 | 1.104 |
| Qwen4 | on | fresh | 356 / 0 | 210.899 | 51.357 | 21.963 | 2.259 |
| Qwen4 | on | warm | 15 / 356 | 72.521 | 62.284 | 51.897 | 2.085 |

MiniCPM5 lost HTTP throughput on all three prompts. On prose it drafted
42 tokens in each on run versus 7 and 10 off. The first eligible head
call can also pay conversion costs. These timings cannot separate those
effects from per-kernel changes.

Qwen4 waited for expert prewarm. The first off run held 252 of 256
experts per layer. All other timed runs held 256. In the fully resident
reverse pair, HTTP tok/s went from 22.323 to 12.667 on prose, 21.013 to
21.817 on fresh code and 61.230 to 31.605 on the edit (off to on).
The on edit varied from 72.19 to 31.60 tok/s across runs. Two passes
give little precision here. An earlier timed series overlapped a separate
build and was discarded in full. The separate audit used 247 and 256
resident experts per layer for off and on.

All timed token hashes matched both audit builds. SHA-256 covered the
65 little-endian uint32 token IDs per request. Separate untimed audit
runs also matched the hash of all 65 logit rows per prompt across the
two builds, with vocabularies of 130,560 and 248,320 respectively.

Peak `VmHWM` is the larger of the two timed server peaks, sampled after
the requests. Each idle sample began after one second of settling and
counted user plus system ticks over five seconds at 100 Hz.

| Model | Off GiB | On GiB | Off idle ticks | On idle ticks |
| --- | ---: | ---: | ---: | ---: |
| MiniCPM5 | 10.250107 | 10.243927 | 0, 0 | 0, 0 |
| Qwen4 | 21.855267 | 22.139435 | 1, 2 | 1, 1 |

MiniCPM5 measured 0.000% idle CPU. Loaded Qwen4 measured 0.200–0.400%
of one core. The installed, unloaded service was measured separately.
Its health check returned OK with no model loaded. Over ten seconds,
the service CPU counter stayed at 204,246,000 ns, or **0.000% CPU**.

## Measurement notes

13 December 2026 · Snapdragon X Plus 8c (X1P42100) · 32 GiB · Linux
7.3.6 aarch64 · schedutil, boost off · GCC 16.1.1 · Rust 1.100.1.
Preview based on `92a1c61` with the changes in this commit. CPU only.
Every benchmark ran in a user systemd scope with `MemorySwapMax=0`.
The installed service stayed on port 8090. Test servers used port 18371.

### What changed on Oryon

* The original Q8_0 decode read two panels in parallel and took about
  437 µs against 325 µs off. The new loop streams one panel at a time,
  sharing a bounded broadcast buffer across rows up to K=4096. At five
  to eight lanes, six or eight integer sums stay independent. Fixed
  activation offsets remove a chain of dependent pointer updates.
* The fused gates track signed extrema. Only opposite-sign ties need
  the first-winner scan. Both orders are tested. The single-row packer
  extracts the low bytes of the biased rounding result when its scale
  is normal. Exceptional scales retain saturating conversion.
* FP16 scores use a two-row, two-head tile for complete pairs. Padded
  tails retain the signed-zero correction when the reduction yields
  negative zero. Q8 scores transpose before contiguous stores. Dense PV
  avoids building an unused position list and widens four scales together.
* The ordered inverse CDF can skip 64 additions only when their exact
  rounded increments are independent of the running sum’s low bit.
  It probes even and odd significands, rejects ties and checks that the
  exponent stays fixed and the target is not crossed. Other groups use
  the ordered scan. The suite checks prefix boundaries and exclusions
  against a scalar oracle. An additional 100,000 randomized scans
  matched, including negative values and arbitrary FP32 bit patterns.

### Reproduce

From the repository root with the production ggml archive installed
and both model directories under `/mnt/data/models`, run the following
in a shell started with `systemd-run --user --scope -p MemorySwapMax=0 bash`.

```bash
set -e
out=$(mktemp -d)
tests=crates/kernels-sys/tests
taskset -c 2 bash "$tests/asm_wave4_fused.sh" 20000
for round in 1 2 3; do
    CPU=2 REPS=100 ATTN_REPS=1000 bash "$tests/asm_wave4_oryon.sh" native
done
bash "$tests/asm_wave4_kv_quant.sh" 2
for mode in off on; do
    OXE_ASM_KERNELS=$mode cargo build --release --locked -p oxe-cli -p server --features server/flash
    mkdir "$out/$mode"
    cp target/release/{oxe,oxe-server} "$out/$mode/"
done
for model in mini qwen; do
    python3 tools/lab/wave3_showdown.py "$model" "$out/results" --compare-builds "$out"
done
```
