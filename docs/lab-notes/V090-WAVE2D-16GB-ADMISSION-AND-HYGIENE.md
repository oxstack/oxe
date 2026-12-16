# Wave 2D on 16 GiB Linux

On an eight-core Apple M2, MiniCPM5-15B-A2.5B Q4_K_M returned identical
strict greedy token IDs with and without DSpark across three prompts
(96/96 tokens). All three server processes recorded 0 B peak benchmark
swap and 0.00% idle CPU over ten seconds each.

**Scope.** The model volume had 16,652,271,616 bytes free (15.51 GiB),
below the 22 GiB download threshold. The largest cached model was MiniCPM5.
No Q3_K_XXS download or live Qwen4-35B run took place. Qwen4 admission and
mixed layouts were exercised separately with synthetic inputs. The root
and temporary filesystems started below 4 GiB free. Removing unused build
outputs and archives restored headroom before fetching or compiling.
Cargo used a private temporary filesystem.

## Live measurements

Each row used a fresh release server with four decode threads, eight
prefill threads, file-backed packed weights, 512 positions, zero
checkpoints and a separate cgroup with an 11 GiB limit and swap disabled.
The desktop already used swap. Swap figures cover only the benchmark
scope. After a two-second settle, idle CPU was measured by the change
in process user and system ticks at 100 Hz.

| Run in order | Draft cache at ready (MiB) | RSS at ready (MiB) | Peak RSS (MiB) | MemAvailable at ready (MiB) | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| bb3ad8e7 DSpark | 822.25 | 1098.80 | 6636.25 | 6030.67 | 2.48 |
| Wave 2D DSpark | 5.41 | 868.81 | 6506.11 | 5367.14 | 3.02 |
| Wave 2D plain | 0 | 378.00 | 6360.70 | 6454.98 | 2.25 |

The [measurement record](V090-WAVE2D-16GB-ADMISSION-AND-HYGIENE.json)
contains the prompts, per-request timings, token-array SHA-256 digests,
and memory snapshots. Memory fields ending in `_kib` are system
MemAvailable. VmRSS, VmHWM and VmSwap are in KiB. Draft and cgroup swap
counters are bytes. Each completion requested 32 tokens at temperature
zero, returned token IDs and used zero cached prompt tokens. Prompt sizes
were 6, 13 and 7 tokens. Decode rate divides all 96 tokens by summed
server prediction time. Both DSpark runs used the Q8_0 runtime draft
at depth seven.

The draft file started with zero resident pages in each run. Linux
`fincore` reported 99.34% fewer cached draft bytes at readiness with
the patch. By the end, both runs had reclaimed all draft source pages.
Host MemAvailable fluctuated and was lower at patched readiness.
The packed target cache was reused and OS cache state was uncontrolled.
Aggregate decode held up, though the last prompt fell from 4.27 to
3.89 tok/s. One sequential comparison with different draft counts cannot
establish a causal throughput gain or guarantee regression-free performance.

## Memory policy and checks

The Linux loader uses the runtime page size (16 KiB here) and advises
only complete pages inside finished copies in chunks up to 64 MiB.
DSpark releases its source after repacking. Qwen4 sidecar construction
and dense reads advise copied source ranges. Active mapped weights,
DFlash2 views and the direct-I/O expert pool receive no new eviction hints.

At Qwen4 startup the smaller of MemAvailable, physical RAM minus process
RSS and remaining finite cgroup limits bounds new spending. Resident
model and initialized recurrent state already contribute to RSS and cgroup
usage. The budget reserves the lazy state tail, separate pager cache and
DMA, verification scratch and OS headroom. No swap credit is used.
Predictions share expert slots. The synthetic 16 GiB case lowers the
per-layer staging cap from six to three to zero as the pool falls from
54 to 51 to 48 slots. Demand can use every slot. Below 32 slots per
layer admission fails.

The partial-residency shutdown counters measure routed lookup bytes,
including repeated demands, and speculative bytes issued. First ready
use counts once. Pending hits count as late. Failed, displaced or
unclaimed predictions count as waste. A three-record test separates
64 useful, 64 late and 64 wasted bytes across 192 bytes of demand.
These counters measure slot traffic, not physical device reads.
The mixed-layout test compares grouped verification with single-token
execution for Q2_K, Q2_0, Q3_K and other gate/down combinations.
