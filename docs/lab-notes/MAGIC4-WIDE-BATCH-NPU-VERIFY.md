# Packed CPU and Hexagon batch verification

## Scope

Snapdragon X Plus 8c, 32 GiB, Linux aarch64. The reference is
[`d0176f0`](https://github.com/oxstack/oxe/commit/d0176f0869975060e245dbba4fbf3cfd3a4aef13).
This experiment measures local HTTP serving. A prompt row in a prefill benchmark
and an emitted token in a speculative decoder have different costs. Rejected
rows consume compute, and each independent sequence has its own attention,
sampling and stopping state.

The baseline allocated 32 lanes for both neural drafters with two-block
speculation enabled. Its 16-row scheduler limit applied independently of
that allocation. At two slots, auto already allowed three DSpark proposals
per slot, so raising the global ceiling alone cannot fix a two-slot slowdown.
With DFlash2, the scheduler required a forkable draft cache and ran queued
requests serially. The new path admits independent target KV and uses
per-slot suffix matches for packed speculation. Solo decoding retains
DFlash2. The packed path does not batch the DFlash2 network itself.

## Implementation and precision

* Total packed capacity is bounded by 128 rows and 32 sequences. Each chain
  stays within the existing 32-position mask. Attention uses each sequence's
  local position and arena. The full head above 32 rows has no tree mask.
* The Q4_K, Q5_K, Q6_K and Q8_0 dispatchers traverse output panels of about
  128 KiB with up to eight 16-row tiles. Each tile traverses the complete K
  dimension in its original order. Weight reuse between tiles relies on cache
  residency. No DRAM counter measurement establishes a single physical read.
  The fused MoE scheduler groups assignments over the packed rows and keeps
  each expert together above 16 rows.
* The HMX backend uses prefill precision. Greedy agreement cannot establish
  floating-point equality. Strict and mixed batches stay on CPU even under
  `OXE_BATCH_NPU=on`. On allows relaxed batches of at least 32 rows to use
  resident projections, with CPU fallback for missing placements. The
  attention KV write uses the owning slot's offset. Routed MoE experts and
  the shared expert remain on CPU. Auto has no promoted HMX shape.
* All four widened formats passed bit comparisons to single-row GEMV for
  every width 1 through 128. A separate miniature MiniCPM5 test compared
  argmax, logit bits and hidden tap bits at 32 sequences × 4 rows against
  isolated chains with F16, KV8 and K8V4 caches.

## Protocol

Release builds with the repository's Oryon flags. The reference used the
default server features and the candidate included `server/npu-device`.
Both used `--ctx-size 512 --oxe-cpus 0-7 --no-idle-reprefill --echo off`,
`OXE_HTTP_BATCH=on`, `OXE_BATCH_MAX_SEQS=32`, `OXE_WORKSPACE_SAM=0`,
automatic batch speculation, default CPU KV and a systemd user scope with
`MemorySwapMax=0`. The resident service was stopped. The models were
MiniCPM5-15B-A2.5B Q4_K_M with DSpark and Nanbeige4.3-3B Q6_K with
DFlash2 Q4_K_M. The draft maximum was seven. The device arms also used
`--oxe-npu-prefill device` and `OXE_BATCH_NPU=on`.

One local client thread per slot started behind a barrier. Each arm used one
fresh server with ascending widths, no explicit KV flush between widths,
and temperature zero. The raw completions prompt for zero-based slot i was

```text
Task {i}. Write a Python function to compute the sum of squares of a list of integers.

def sum_squares(numbers):
```

There was a final newline. Each request asked for 32 tokens. Throughput
uses completion usage divided by client wall time including prompt processing,
queueing and streaming. Per-slot rate is aggregate divided by B. The last
column counts exact SHA-256 matches of concatenated UTF-8 completion text
against separate serial baseline requests for the corresponding slot.
The HTTP stream can coalesce speculative tokens, so the latency columns
measure gaps between nonempty SSE text events in milliseconds. They are
client-visible latency proxies, not individual token timestamps. VmHWM is
the cumulative process high-water mark at the end of that width.

The arms are `base` (reference strict), `wide` (candidate strict CPU),
`fast` and `turbo` (candidate relaxed aliases). The candidate ran with
`OXE_BATCH_PROFILE=1`. Device runs used the installed v73 skeleton with
`OXN_ATTENDED=1`, `OXE_NPU_STRICT=1` and the default transport. No forced
doorbell comparison was made. The backend reported native quantized weights,
`w8a8=false` and 58 prepared projections on MiniCPM5, 132 on Nanbeige.
Small batches in the device arms may have zero packed HMX calls.
The aliases also change CPU policy, so their hash differences and speeds
cannot be attributed solely to HMX.

## Findings

The candidate matched all 126 strict comparisons. Throughput increased
at every width in these two strict sweeps. B=2 gained 4.6% over candidate
B=1 on MiniCPM5 and 15.7% on Nanbeige. The original MiniCPM5 dip did
not reproduce on this prompt. Its same-width B=2 baseline was faster than
the candidate. These are single sweeps with different instrumentation.
The candidate's B=1 rates were 0.5% and 3.1% below the respective references.
Zero regression and a 4–6× aggregate improvement are unproven.

Nanbeige benefits most from removing serialization. At B=32 the CPU result
rose from 20.89 to 55.29 tok/s (2.65× at the same width), with VmHWM up
416 MiB. MiniCPM5 declined from 117.15 to 114.45 tok/s. The largest strict
calls held 88 and 38 rows respectively. Most MoE steps had few proposals,
leaving little opportunity to reuse a weight unpack across a large number
of rows routed to the same expert. The 128-row test validates capacity and
exactness, not sustained HTTP utilization.

At B=32 fast HMX verification, Nanbeige spent about 76% of measured
worker ticks waiting. The synchronous implementation uses worker zero to
submit and publish accelerator results. The other workers wait for those
results before attention or the next projection. MiniCPM5's shared expert
lives in the MoE placement, outside the resident dense projection API.
The measured B=32 device arms do not justify automatic selection.

## MiniCPM5-15B-A2.5B Q4_K_M + DSpark

| Arm | B | tok/s | tok/s per slot | vs serial base | SSE p50 | SSE p95 | VmHWM MiB | Swap KiB | SHA matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 1 | 68.51 | 68.51 | 1.00× | 35.22 | 57.0 | 10495 | 0 | 1/1 |
| base | 2 | 79.46 | 39.73 | 1.16× | 0.02 | 67.07 | 10495 | 0 | 2/2 |
| base | 4 | 90.38 | 22.59 | 1.32× | 27.17 | 49.71 | 10495 | 0 | 4/4 |
| base | 8 | 102.12 | 12.77 | 1.49× | 39.37 | 75.82 | 10495 | 0 | 8/8 |
| base | 16 | 114.19 | 7.14 | 1.67× | 69.58 | 100.9 | 10495 | 0 | 16/16 |
| base | 32 | 117.15 | 3.66 | 1.71× | 133.16 | 200.0 | 10495 | 0 | 32/32 |
| wide | 1 | 68.16 | 68.16 | 0.99× | 34.42 | 54.48 | 10472 | 0 | 1/1 |
| wide | 2 | 71.28 | 35.64 | 1.04× | 0.03 | 125.71 | 10472 | 0 | 2/2 |
| wide | 4 | 86.09 | 21.52 | 1.26× | 26.8 | 111.28 | 10472 | 0 | 4/4 |
| wide | 8 | 102.84 | 12.86 | 1.50× | 38.1 | 137.84 | 10472 | 0 | 8/8 |
| wide | 16 | 111.85 | 6.99 | 1.63× | 68.43 | 124.68 | 10472 | 0 | 16/16 |
| wide | 32 | 114.45 | 3.58 | 1.67× | 131.6 | 184.1 | 10472 | 0 | 32/32 |
| fast | 1 | 62.14 | 62.14 | 0.91× | 38.04 | 69.86 | 10479 | 0 | 1/1 |
| fast | 2 | 77.42 | 38.71 | 1.13× | 0.05 | 60.33 | 10479 | 0 | 1/2 |
| fast | 4 | 90.14 | 22.54 | 1.32× | 24.22 | 109.6 | 10479 | 0 | 3/4 |
| fast | 8 | 92.32 | 11.54 | 1.35× | 36.08 | 280.43 | 10479 | 0 | 7/8 |
| fast | 16 | 116.20 | 7.26 | 1.70× | 63.93 | 116.04 | 10479 | 0 | 11/16 |
| fast | 32 | 107.43 | 3.36 | 1.57× | 155.5 | 183.9 | 10479 | 0 | 26/32 |
| turbo | 1 | 56.10 | 56.10 | 0.82× | 27.23 | 62.03 | 10491 | 0 | 0/1 |
| turbo | 2 | 89.85 | 44.92 | 1.31× | 0.02 | 53.48 | 10491 | 0 | 0/2 |
| turbo | 4 | 90.14 | 22.54 | 1.32× | 22.56 | 98.04 | 10491 | 0 | 0/4 |
| turbo | 8 | 109.67 | 13.71 | 1.60× | 33.48 | 88.61 | 10491 | 0 | 1/8 |
| turbo | 16 | 105.80 | 6.61 | 1.54× | 56.93 | 109.01 | 10491 | 0 | 4/16 |
| turbo | 32 | 109.42 | 3.42 | 1.60× | 142.3 | 321.7 | 10491 | 0 | 13/32 |

## Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M

| Arm | B | tok/s | tok/s per slot | vs serial base | SSE p50 | SSE p95 | VmHWM MiB | Swap KiB | SHA matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 1 | 22.63 | 22.63 | 1.00× | 113.74 | 169.54 | 5033 | 0 | 1/1 |
| base | 2 | 22.15 | 11.07 | 0.98× | 114.55 | 207.75 | 5035 | 0 | 2/2 |
| base | 4 | 22.24 | 5.56 | 0.98× | 116.31 | 165.73 | 5037 | 0 | 4/4 |
| base | 8 | 23.29 | 2.91 | 1.03× | 121.41 | 193.31 | 5059 | 0 | 8/8 |
| base | 16 | 22.22 | 1.39 | 0.98× | 116.73 | 164.09 | 5115 | 0 | 16/16 |
| base | 32 | 20.89 | 0.65 | 0.92× | 116.83 | 165.55 | 5147 | 0 | 32/32 |
| wide | 1 | 21.92 | 21.92 | 0.97× | 121.19 | 165.45 | 5265 | 0 | 1/1 |
| wide | 2 | 25.36 | 12.68 | 1.12× | 68.08 | 120.56 | 5271 | 0 | 2/2 |
| wide | 4 | 37.53 | 9.38 | 1.66× | 72.99 | 129.91 | 5271 | 0 | 4/4 |
| wide | 8 | 46.67 | 5.83 | 2.06× | 91.93 | 261.56 | 5285 | 0 | 8/8 |
| wide | 16 | 52.69 | 3.29 | 2.33× | 132.11 | 578.3 | 5388 | 0 | 16/16 |
| wide | 32 | 55.29 | 1.73 | 2.44× | 315.14 | 829.87 | 5563 | 0 | 32/32 |
| fast | 1 | 17.05 | 17.05 | 0.75× | 101.8 | 152.75 | 5272 | 0 | 0/1 |
| fast | 2 | 23.62 | 11.81 | 1.04× | 68.63 | 122.52 | 5280 | 0 | 2/2 |
| fast | 4 | 36.19 | 9.05 | 1.60× | 73.67 | 135.1 | 5280 | 0 | 4/4 |
| fast | 8 | 46.60 | 5.83 | 2.06× | 93.69 | 268.07 | 5296 | 0 | 8/8 |
| fast | 16 | 48.02 | 3.00 | 2.12× | 135.24 | 607.46 | 5407 | 0 | 8/16 |
| fast | 32 | 41.31 | 1.29 | 1.83× | 490.57 | 785.17 | 5598 | 0 | 20/32 |
| turbo | 1 | 17.16 | 17.16 | 0.76× | 101.33 | 151.98 | 5272 | 0 | 0/1 |
| turbo | 2 | 20.12 | 10.06 | 0.89× | 70.32 | 243.56 | 5282 | 0 | 2/2 |
| turbo | 4 | 38.00 | 9.50 | 1.68× | 74.14 | 134.94 | 5298 | 0 | 4/4 |
| turbo | 8 | 42.72 | 5.34 | 1.89× | 93.49 | 443.79 | 5331 | 0 | 8/8 |
| turbo | 16 | 48.48 | 3.03 | 2.14× | 136.1 | 615.83 | 5407 | 0 | 8/16 |
| turbo | 32 | 33.06 | 1.03 | 1.46× | 325.54 | 911.8 | 5612 | 0 | 29/32 |

## Target phase profile

Percent of summed worker ticks per drained strict cohort. QKV and O are
combined. FFN includes the shared router work and fused expert tasks for
MiniCPM5. Wait includes synchronization within phases. These counters
exclude neural draft computation and HTTP handling. Peak rows counts
packed calls only, so a solo run has zero. The device columns give
cumulative verify calls differenced between consecutive widths. They can
include a solo tail after other slots retire.

| Model | B | Peak rows | QKV + O | Attention | FFN | Head | Wait | Fast HMX calls | Turbo HMX calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mini | 1 | 0 | 20.2% | 5.4% | 63.0% | 7.4% | 4.1% | 0 | 0 |
| mini | 2 | 22 | 19.3% | 6.2% | 54.9% | 6.4% | 13.3% | 0 | 0 |
| mini | 4 | 26 | 21.4% | 8.2% | 56.8% | 8.4% | 5.1% | 0 | 0 |
| mini | 8 | 30 | 24.0% | 10.1% | 51.7% | 7.1% | 7.1% | 0 | 0 |
| mini | 16 | 30 | 24.9% | 11.8% | 51.4% | 6.4% | 5.3% | 0 | 0 |
| mini | 32 | 38 | 26.5% | 12.7% | 48.9% | 6.8% | 5.0% | 1740 | 1740 |
| nan | 1 | 0 | 26.7% | 3.2% | 51.4% | 9.0% | 9.7% | 0 | 0 |
| nan | 2 | 13 | 26.1% | 1.9% | 50.8% | 12.6% | 8.5% | 0 | 0 |
| nan | 4 | 18 | 26.1% | 2.1% | 50.7% | 11.3% | 9.8% | 0 | 0 |
| nan | 8 | 30 | 26.0% | 3.0% | 53.3% | 7.8% | 9.8% | 0 | 0 |
| nan | 16 | 58 | 26.3% | 3.5% | 54.8% | 7.2% | 8.2% | 352 | 352 |
| nan | 32 | 88 | 25.6% | 3.7% | 56.6% | 5.6% | 8.4% | 4400 | 0 |

## Linux CMA

System-wide CmaFree in KiB before launch, minimum sampled at request
boundaries, and immediately after process exit. The value includes
unrelated movable pages. Each process received SIGTERM and exited cleanly.

| Model | Arm | Before | Minimum | After | Change |
|---|---|---:|---:|---:|---:|
| mini | base | 1959292 | 1408 | 1940864 | -18428 |
| mini | wide | 1758980 | 286136 | 1906108 | +147128 |
| mini | fast | 1906116 | 193920 | 1883520 | -22596 |
| mini | turbo | 1936768 | 1408 | 1949056 | +12288 |
| nan | base | 1947008 | 1947008 | 1957248 | +10240 |
| nan | wide | 1953152 | 1953152 | 1953152 | +0 |
| nan | fast | 1953152 | 1953152 | 1953152 | +0 |
| nan | turbo | 1953152 | 1953152 | 1953152 | +0 |

At the two-second post-exit check the candidate MiniCPM5 arms had
1,906,116, 1,936,768 and 1,953,152 KiB free respectively, all at or
above their starting values. All three Nanbeige candidate arms returned
to 1,953,152 KiB. The MiniCPM5 reference was below its starting value
at exit. A later reading before the Nanbeige serial references was
1,959,296 KiB. These are system readings, not a per-allocation leak audit.

## Device fallback

The Nanbeige turbo B=32 sweep entry is a CPU fallback. The prefill
backend detected a nonfinite output, recomputed the affected projection
on CPU and disabled subsequent HMX dispatch. The verify counter stayed
at 352, unchanged from B=16. The reported 33.06 tok/s therefore cannot
serve as a device verification measurement.

A fresh Nanbeige turbo process at B=32 reached 92 rows, made 4,400
HMX verify calls, and completed at 35.90 tok/s aggregate (1.12 per slot,
1.59× serial base). SSE p50 and p95 were 488.34 and 1,097.01 ms.
VmHWM was 5,613 MiB with zero swap. CmaFree was 1,953,152 KiB before
and after. Twenty of 32 relaxed outputs matched strict. The prefill
failure did not recur in the retry. Its underlying cause is unresolved.

## Matched strict CPU rerun with lazy scratch

On the same Snapdragon X Plus 8c, both `d0176f0` and the fix used
`cargo build --release --locked -p server --bin oxe-server` with default
features, `OXE_BATCH_PROFILE` unset (`profile: false`) and zero swap.
Three pairs per model ran baseline then candidate, each in a fresh process
with the prompt, 32-token limit, streaming client and memory scope above.
Widths ran in order 1, 2, 32. Values are median aggregate tok/s and median
cumulative VmHWM in MiB. Ratios compare same-width medians. SHA-256 counts
compare each candidate completion with the same baseline slot and repeat.

| Model | B | Base tok/s | Lazy tok/s | Ratio | Base MiB | Lazy MiB | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 + DSpark | 1 | 57.52 | 64.61 | 1.12× | 10469.6 | 10472.2 | 3/3 |
| MiniCPM5 + DSpark | 2 | 67.97 | 66.91 | 0.98× | 10469.6 | 10472.2 | 6/6 |
| MiniCPM5 + DSpark | 32 | 108.53 | 101.28 | 0.93× | 10469.6 | 10472.2 | 96/96 |
| Nanbeige + DFlash2 | 1 | 22.65 | 22.15 | 0.98× | 5032.9 | 5031.6 | 3/3 |
| Nanbeige + DFlash2 | 2 | 23.13 | 28.02 | 1.21× | 5034.9 | 5039.5 | 6/6 |
| Nanbeige + DFlash2 | 32 | 21.81 | 55.06 | 2.52× | 5122.9 | 5521.0 | 96/96 |

Both drafters started with 32 lanes. The miniature MiniCPM5 test checks
equal arena bytes against a 32-lane engine at startup and after a solo
step, then grows to 128 rows and checks logit and tap bits. The shallow
Nanbeige test verifies four rows on three workers with two decode workers
and two or three base lanes. Every logit bit matched isolated steps.
Growth retains the largest requested scratch until engine teardown.

Nanbeige B=1 used 1.3 MiB less median VmHWM. Its throughput ranged from
20.75 to 23.29 tok/s on baseline and 21.00 to 22.69 on the candidate.
The median fell 2.2%. At B=32 the gain was 2.52× with 398 MiB more peak
memory. MiniCPM5 B=32 fell 6.7%. These runs establish output parity
but do not establish identical process peaks or zero throughput regression.

A separate Nanbeige B=1 check raised the limit to 64 tokens and alternated
launch order across seven fresh-process pairs, candidate first in pair one.
Median throughput rose from 23.56 to 24.19 tok/s (+2.7%) and median VmHWM
fell from 5027.5 to 5026.4 MiB. All seven hashes matched. The direction
of the solo throughput difference changed with the measurement window.
