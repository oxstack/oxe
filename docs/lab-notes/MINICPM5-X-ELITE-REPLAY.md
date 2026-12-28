# MiniCPM5 scheduling and memory on Snapdragon X Elite

**All 201 updated-server requests succeeded.** Sustained strict
decode improved from 19.08 to 29.37 tok/s over 768 tokens. The
original zero-regression gate remains open. The 64K strict and plain visits
matched on all 356 tokens and all six receipts. Mean warm-edit time
improved at normal CPU weight, but the strict maximum and 4K prefill
rate regressed in the last 8K comparison. The 64-token 21K decode checks exceeded
30 tok/s in both modes at 32K and 64K. The 20.1K rates remained sensitive to CPU load.

This follow-up to the [restore investigation](MINICPM5-X-ELITE-WARM.md)
uses Linux, Snapdragon X Elite, 32 GiB, Hexagon v73 HMX,
MiniCPM5-15B-A2.5B Q4_K_M and DSpark. The installed v0.11.0 binary,
[initial preview](https://github.com/oxstack/oxe/commit/086ffd58637fca9cb140609bf5f8b0c5a704e448)
and [updated preview](https://github.com/oxstack/oxe/commit/f741939fbdcfd2416aeecbb0b6de62a829eb04e3)
used the same device runtime. Both previews used the [local replay
build settings](MINICPM5-SNAPDRAGON-LONG.md#replay). See the
[per-request CSV](MINICPM5-X-ELITE-REPLAY.csv) for raw timings,
scheduler counters and token digests. All long runs used FP16 KV,
native weights in strict and plain modes, W4A8 in fast mode and
seven draft tokens when speculation was enabled. All prompt processing
remained strict.

## Initial preview at 8K

### Native expert weights at 8K

This is the [separate short benchmark](MINICPM5-SNAPDRAGON-LONG.md#separate-short-context-check).
It uses the native expert layout in both request modes.
Each process runs four cycles. Each cycle sends prose, code, the cold
edit, the warm edit and 4,096 tokens of source. Every request generates
32 tokens. The warm input is 330 cached plus 14 new tokens. The first
revision in each process has less copy history. All four revisions
count toward the timings.

Run each mode in two blocks. Each block uses release, preview, preview,
release order. The first block ran fast then strict, the second strict
then fast. The first block used a separate timing observer. The second
used the checked-in scheduler profiler.

```sh
for server in "$BASE_SERVER" "$NEW_SERVER" "$NEW_SERVER" "$BASE_SERVER"; do
    bash tools/bench/snapdragon_scope.sh python3 tools/bench/snapdragon_visit.py \
        --server "$server" --model "$MODEL" --draft "$DRAFT" --mode "$MODE" \
        --cycles 4 --profile-scheduler
done
```

The rows below pair the installed v0.11.0 server with the preview.
The 4K column uses total input tokens divided by total prompt time.
Warm time includes prompt and generation. The last column is the
slowest revision per arm.

| Mode and block | 4K tok/s | Mean warm prompt ms | Median warm ms | Mean warm ms | Max warm ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict 1 | 809.39 → 822.16 | 211.47 → 110.08 | 374.98 → 293.48 | 485.29 → 409.54 | 1054.15 → 811.05 |
| Strict 2 | 794.63 → 819.79 | 228.48 → 87.94 | 422.99 → 242.24 | 461.45 → 384.90 | 730.16 → 817.15 |
| Strict pooled | 801.94 → 820.97 | 219.97 → 99.01 | 413.06 → 249.42 | 473.37 → 397.22 | 1054.15 → 817.15 |
| Fast 1 | 813.51 → 815.04 | 218.84 → 85.20 | 359.13 → 231.03 | 581.38 → 359.33 | 1792.26 → 991.60 |
| Fast 2 | 829.60 → 821.65 | 269.98 → 162.50 | 445.78 → 367.97 | 642.60 → 471.82 | 1879.19 → 969.08 |
| Fast pooled | 821.47 → 818.33 | 244.41 → 123.85 | 422.94 → 239.00 | 611.99 → 415.58 | 1879.19 → 991.60 |

Warm mean and median improved in both blocks and modes. The slowest
strict revision in block 2 took 817.15 ms versus 730.16 ms on the
release. Its threads spent a combined 1,901 ms runnable but waiting.
Across 16 revisions per arm, maximum latency fell in both modes.
Fast 4K throughput across the two blocks fell 0.38%.

### Repeated 80-token edits at 8K

Using the original 412-token prefix and nine-token revision, run the
short 8K replay with `--warm-runs 10 --profile-scheduler`. Each arm
has 20 revised requests across two visits per mode. The fast server
uses W4A8 in this comparison. The candidate runs between the two
baseline visits.

| Mode and block | 4K tok/s | Mean warm prompt ms | Median warm ms | Mean warm ms | Max warm ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict | 761.27 → 782.27 | 250.83 → 100.45 | 552.32 → 454.49 | 911.61 → 523.03 | 2223.74 → 1166.97 |
| Fast | 946.77 → 908.98 | 183.52 → 83.50 | 639.55 → 519.69 | 749.05 → 588.67 | 1947.16 → 1222.01 |

In the fast experiment, two extra preview visits between the paired
visits tested `OXE_SPIN_CAP=16384`. This shortened the active wait
before workers sleep at a barrier. The median revision took 619.94 ms
and the mean was 713.81 ms. The two visits had different CPU loads
and the experiment did not justify changing the scheduler defaults.

## Six-request 64K comparison

The client used the default context and one edit pair. Each long cell
gives prompt time in ms followed by decode in tok/s. The complete
request counters include both prompt and generation.

| Visit | Build | Mode | 18K | 20.1K | 21K | Device attention calls |
| --- | --- | --- | ---: | ---: | ---: | --- |
| ls1 | v0.11.0 | Strict | 60409.83 / 23.56 | 18236.17 / 24.64 | 8110.19 / 28.88 | 252 → 252 → 252 |
| ls2 | Initial | Strict | 58817.10 / 8.24 | 13149.92 / 30.17 | 6291.26 / 27.89 | 308 → 392 → 448 |
| lp2 | Initial | Plain | 58149.50 / 33.81 | 13208.95 / 33.09 | 6248.14 / 31.65 | 308 → 392 → 448 |
| zs2 | Updated | Strict | 58571.18 / 20.70 | 13439.88 / 14.27 | 6304.36 / 30.52 | 308 → 392 → 448 |
| zp2 | Updated | Plain | 58028.81 / 35.25 | 13412.78 / 32.31 | 6173.07 / 32.73 | 308 → 392 → 448 |
| lf1 | v0.11.0 | Fast | 59922.41 / 14.44 | 17965.90 / 17.68 | 7994.20 / 30.31 | 308 → 308 → 308 |
| lf2 | Initial | Fast | 57897.25 / 33.47 | 13552.77 / 22.43 | 6215.63 / 31.64 | 364 → 448 → 504 |
| zf2 | Updated | Fast | 57636.62 / 33.49 | 13888.62 / 13.23 | 6185.00 / 31.08 | 364 → 448 → 504 |

In the initial preview visit ls2 the native loader admitted three sessions with 161 hot slots
per layer and 9,248 MiB reserved DMA. The 18K request took 17,272
major faults and the server read 105.1 MiB from storage. Its threads
also accumulated 21,367 ms of runnable delay across prefill and decode.
Decode reached only 8.24 tok/s with three drafts. The plain control
lp2 admitted two sessions with 94 slots and 6,880 MiB DMA. It incurred
four major faults at 18K. Its prefill took 58.15 s versus 58.82 s
for ls2. These observations implicate memory pressure as well as CPU
contention. They cannot apportion the historical slowdown between them.

The ls2 and lp2 layouts differ. Only the first three token-array hashes
and two receipts matched. A comparison across those layouts does not
test lossless speculation on a common backend. The replay now checks
layout before comparing all token and FP32 hashes. The initial matched
two-session results above stand.

The fast warm edit in lf2 had zero major faults and no storage reads.
The 2,958.52 ms request recorded 6,446 ms of aggregate runnable delay across
threads. Capping the native layout alone cannot address that case.

## Revised native admission

[Revision f741939f](https://github.com/oxstack/oxe/commit/f741939fbdcfd2416aeecbb0b6de62a829eb04e3)
caps automatic native MiniCPM5 prefill at two sessions for contexts
above 16,384 on Snapdragon X Elite. The loader can still fall back to
one under pressure. Explicit full-hot and triple-MoE choices retain
their previous behavior. The 8K and W4A8 policies are unchanged.

At 64K, zs2 and zp2 both kept two sessions, 94 hot slots per layer
and 6,880 MiB of reserved DMA across all six requests. All 356 token
IDs and all six FP32 receipts matched. zs2 had 5, 1 and 1 major
faults in the three long requests. On the 18K request it read 5.16 MiB
from storage. Relative to ls2 this saved 2,368 MiB of DMA. Under
different background loads, these samples cannot establish how much
of the improvement came from reduced paging alone.

On the successful 64K release baseline, strict prompt plus decode
took 94.29 s for the three coding requests. The updated server took
87.99 s. At 20.1K, strict decode alone fell from 24.64 to 14.27 tok/s
with 8,504 ms of aggregate runnable delay on the updated server.
Faster prefill reduced the whole turn from 20.83 to 17.93 s.

With W4A8, the three long turns took 96.05 s on v0.11.0 and 86.52 s
on the new preview at 64K. The 20.1K request had 11,051 ms of summed
runnable delay and no major faults. Its decode rate fell from 17.68
to 13.23 tok/s. The next request reached 31.08 tok/s.

| 64K visit | Build | Warm edit ms | RSS after 21K MiB | Anonymous MiB | File MiB | Reserved DMA MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ls1 strict | v0.11.0 | 577.89 | 13207.7 | 4513.6 | 8694.1 | 6880.0 |
| zs2 strict | Updated | 436.62 | 11587.1 | 2619.0 | 8968.1 | 6880.0 |
| lf1 fast | v0.11.0 | 1807.70 | 12536.1 | 3843.2 | 8692.9 | 7902.4 |
| zf2 fast | Updated | 699.93 | 11452.5 | 2458.6 | 8993.9 | 8094.4 |

### Additional 32K runs on the updated build

The 32K strict follow-up used two sessions and 95 hot slots. It had
zero major faults at 21K and reached 31.54 tok/s. These runs use the
same six-request sequence as the 64K visits.

The same 32K fast sequence reached 32.50 tok/s at 21K. Its short
warm edit took 2,259.99 ms, including 4,646 ms of runnable delay
summed across threads and no major faults.

| Visit | Build | Mode | 18K | 20.1K | 21K | Device attention calls |
| --- | --- | --- | ---: | ---: | ---: | --- |
| zt2 | Updated | Strict | 58058.64 / 33.12 | 13143.43 / 27.77 | 6196.39 / 31.54 | 308 → 392 → 448 |
| zx2 | Updated | Fast | 57586.55 / 14.29 | 13080.70 / 22.68 | 6174.62 / 32.50 | 364 → 448 → 504 |

### CPU-share control

On the revised build a separate 8K comparison assigned both servers
`CPUWeight=1000` in their temporary user scopes. We checked the value
inside each scope and made no persistent changes. Both modes used ten
revisions per visit in release, preview, preview, release order.
The setting adjusts relative CPU shares when tasks contend. It cannot
isolate cores. These visits have the prefixes `wf` and `ws` in the CSV.

To repeat one of these diagnostic visits, set `MODE` to strict or fast
and point `SERVER`, `MODEL` and `DRAFT` at the local inputs.

```sh
systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 -p CPUWeight=1000 \
    env OXN_ATTENDED=1 bash tools/bench/snapdragon_scope.sh --inside \
    python3 tools/bench/minicpm_long.py --server "$SERVER" --mode "$MODE" \
    --model "$MODEL" --draft "$DRAFT" --short --context 8192 --warm-runs 10 \
    --profile-scheduler
```

| Mode and block | 4K tok/s | Mean warm prompt ms | Median warm ms | Mean warm ms | Max warm ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict | 755.56 → 810.44 | 268.12 → 173.70 | 630.21 → 486.61 | 649.31 → 612.10 | 898.73 → 899.78 |
| Fast | 947.18 → 967.69 | 214.22 → 152.60 | 605.37 → 593.92 | 685.81 → 694.81 | 982.45 → 1194.40 |

Raising the weight did not consistently reduce latency. Mean fast
latency rose 9.00 ms even with identical CPU weight on both arms.
The preview averaged 322 ms of runnable delay per fast revision and
the release averaged 133 ms. The service defaults are unchanged.

### Final 8K comparison at normal CPU weight

These visits repeat the same 80-token edits with the regular
`snapdragon_scope.sh` settings. Both arms had two visits per mode,
ten revisions per visit. Each visit started with a fresh 4K prompt.

| Mode and block | 4K tok/s | Mean warm prompt ms | Median warm ms | Mean warm ms | Max warm ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict | 736.78 → 726.35 | 226.62 → 104.77 | 548.72 → 452.26 | 644.94 → 514.39 | 1149.04 → 1237.76 |
| Fast | 875.86 → 959.87 | 250.52 → 96.96 | 635.90 → 520.77 | 844.32 → 673.80 | 2193.90 → 1877.43 |

The updated server reduced mean latency by 20.2% in both modes. The
strict maximum rose by 88.72 ms. The slowest preview strict revision
recorded 2,478 ms of runnable delay against 1,617 ms for the slowest
release strict revision. Strict 4K prefill fell 1.42%. There were only
two 4K prompts per arm and their scheduler exposure differed. This
does not establish a change of that size in compute cost. It also
does not demonstrate zero regression.

### Sustained generation at 64K

For the additional strict comparison, start a fresh process at 18K with
`--warm-runs 0 --long-output 256 --profile-scheduler`. This changes
the amount of generated history before the next request. The three
prompt texts are still fixed independently of the model output.
Each cell reports prefill ms and decode tok/s as in the 64-token
comparison. Visits beginning with `zu` are in this series.

| Visit | Build | Mode | 18K | 20.1K | 21K | Device attention calls |
| --- | --- | --- | ---: | ---: | ---: | --- |
| zus1 | v0.11.0 | Strict | 62321.48 / 24.60 | 18102.59 / 18.16 | 8121.46 / 16.27 | 196 → 196 → 196 |
| zus2 | Updated | Strict | 58445.33 / 35.45 | 13126.36 / 26.34 | 6267.57 / 27.80 | 252 → 336 → 392 |

Across the three strict requests, 768 generated tokens took 40.24 s
of decode time on v0.11.0 and 26.15 s on the update. Pooled decode
rose from **19.08 to 29.37 tok/s**. Total prefill plus decode fell
from **128.79 to 103.99 s**. Proposals at 18K, 20.1K and 21K changed
from 85, 378 and 332 to 90, 94 and 21. Accepted drafts changed from
32, 91 and 186 to 77, 44 and 11. The 21K request also accumulated
less runnable delay, 2,419 versus 22,813 ms. Both visits had zero
major faults on the two warm turns. This is a single strict pair.
The 356-token exactness comparison uses the six shorter requests.

### Reproduction and counter scope

- In the CSV, `sf` and `ss` are the first native fast and strict block.
  The corresponding second block uses `nf` and `ns`. The numbers are
  visit order within each block. `rs` covers strict 80-token revisions,
  and `pilot` covers fast revisions in release, preview, two spin
  experiments, preview, release order. `ls`, `lp` and `lf` cover the
  six-request strict, plain and fast runs on the release and the
  initial preview. The updated preview uses `zs2`, `zp2` and `zf2` at
  64K and `zt2` and `zx2` at 32K. The final short visits use `zf8` and
  `zs8`.
- Add `--profile-scheduler` to either replay to sample execution and
  runnable delay before and after each completion. The checked-in
  profiler sums differences across server threads present in both
  samples. The first native block and the fast pilot used an external
  observer with cgroup CPU time and aggregate thread delay. These
  measurements cover the whole request. The earlier CSV instead
  samples the interval following the prefill log.
- All figures use unmodified server timings. The scheduler data help
  diagnose outliers. No delay has been subtracted from a duration
  and no slow revision has been discarded.
- Major fault and read counts are changes during the request. Memory
  figures come from process status after the response. Blanks denote
  unavailable fields. The first row of a visit records the before and
  after CMA page counts and the scope's peak swap bytes.

These 54 visits used temporary loopback ports and separate user
systemd scopes with `MemoryMax=26G` and `MemorySwapMax=0`. All
932 completion requests succeeded, including all 201 on the updated
build. Every scope recorded 0 B peak swap, 506,640 available reserved
CMA pages before launch and after SIGTERM and exit, and zero deltas
in allocation, release and failure counters. The [earlier
reproductions](MINICPM5-X-ELITE-WARM.md) include the HTTP failures
on main and the installed release.
