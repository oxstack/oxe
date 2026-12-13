# Triple-silicon execution on Snapdragon X Plus

**Keep strict verification on Oryon.** Two full Qwen4 head projections
and a 16K attention job took 21.82 ms together versus 57.21 ms summed
across separate devices (2.62×). The individual accelerator results
differed from CPU arithmetic. Using both devices as lookahead drafters
preserved every audited target logit. CPU-only last-match lookup was
faster on these short repetitive fixtures.

[Raw release-build output](TRIPLE-SILICON-EXECUTION.txt) includes device
statistics, timing masks, accepted output IDs and parity counts.

Measured 2026-12-13 on a Lenovo IdeaCentre Mini 01Q8X10, X1P42100,
eight Oryon cores with i8mm and dotprod, Hexagon v73 with 8 MiB VTCM,
Adreno via Mesa Turnip 26.3.1, Linux aarch64 7.3.6-47-omarchy,
30.7 GiB usable RAM. Base `9a8b5b94aecc7b45c6287114101ba17957dec300`.
The systemd user service stayed up. Each lab process ran in its own
MemorySwapMax=0 scope on the live desktop.

## Reproduce

Use an idle machine with the two named GGUFs, both Qwen4 shards, the
corresponding experts-r4 sidecar, and the usual MiniCPM weight cache.
The Qwen adapter reserves another 4 GiB when sizing the expert cache
and refuses a quota below 16 verify lanes. Check available memory and
service activity before running. The shell below uses a private DSP
build directory outside the checkout. No SDK files belong in git.

```bash
set -eu
systemctl --user status oxe --no-pager
free -h
d=$(mktemp -d)
bash npu/oxn/dsp/build.sh --sdk "$HOME/.local/opt/qualcomm/Hexagon_SDK/6.7.0.0" --out "$d"
export FASTRPC_INC=/usr/include/fastrpc
manifest=crates/triple/Cargo.toml
cargo build --release --locked --manifest-path "$manifest"
cargo test --release --locked --manifest-path "$manifest"
export FASTRPC_LIB=/usr/lib/libcdsprpc.so
export OXN_ATTENDED=1 DSP_LIBRARY_PATH="$d;/usr/lib/dsp"
export OXE_TRIPLE_SILICON=1 OXE_VK_ATTN=0 OXE_VK_VERIFY=0 OXE_VK_ZEROCOPY=0
export OXE_VK_QSA=0 OXE_PREWARM=0
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/freedreno_icd.json
mini=/mnt/data/models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
qwen=/mnt/data/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf
bin=crates/triple/target/release/triple
scope=(systemd-run --user --scope -p MemorySwapMax=0)
"${scope[@]}" "$bin" "$mini" "$qwen" >"$d/tiles.log"
"${scope[@]}" "$bin" decode "$mini" >"$d/decode.log"
"${scope[@]}" "$bin" conflict "$mini" >"$d/conflict.log"
"${scope[@]}" "$bin" qwen "$qwen" >"$d/qwen.log"
cat "$d"/{tiles,decode,conflict,qwen}.log
```

The v73 skeleton built here had SHA-256
`00bb669eae16b94428b0671f5fb9da8d9442bb76ae834ba961d6b22bfc7566f5`.
The lab is an independent Cargo workspace to keep the device build and
FastRPC headers out of regular builds. Only its executable reads
`OXE_TRIPLE_SILICON=1`. Missing devices or failed dispatches fail the run.
Leave the service running and let the process close its own sessions.

## Independent work on shared memory

The sweep uses three independent jobs with no cross-job data dependency.
C runs the repository's ARM64 activation quantizer and tiled GEMM on cores
0–5. N runs a second projection from the same real tensor, placed once
as single-pass W8A8 with K blocks of 1024 and no FWHT. It includes packing
activations, FastRPC, HMX and reading results. G runs causal attention
through a synchronous Vulkan submission and wait. The two persistent
submission threads run on cores 6 and 7. In the initial eight-worker
configuration the submitters inherited the caller affinity and all eight
query cases had zero median three-way host overlap. Changing CPU team
size and affinity together removed that bottleneck.

Mini uses MiniCPM5-15B-A2.5B Q4_K_M, Q4_K query 2048 × 4096,
Q6_K output 2048 × 130560, F16 K and transposed V, 32/2 heads at D128.
Qwen uses Qwen4-35B-A3B UD-Q4_K_S, Q8_0 query 2048 × 8192 including
the gate, Q6_K output 2048 × 248320, Q8_0 K/V and the dense causal
case of the Vulkan QSA interface, 16/2 heads at D256. The tensors are
`blk.3.attn_q.weight` and `output.weight`. Activations and attention
inputs use the lab LCG seeded at 42. M=32 represents a prefill tile and
M=8/16 verify widths. The last M positions attend over the indicated
total KV length. The 16K tests exercise attention directly. They do
not include building a 16K model prefix.

The table gives median wall µs over 21 rounds after four warmups.
Each round rotates the starting mask. C=1, N=2, G=4. Log columns after
the mask give wall, CPU, NPU, GPU and common host interval in µs.
Wall includes worker wakeup and joins. Common time is the intersection
of the synchronous call intervals, clipped at zero. It includes driver
and staging time and cannot locate individual GPU waves or HMX cycles.
Gain divides C + N + G by CNG. The jobs deliberately include two
projections for the contention experiment. This ratio measures the
cost of scheduling those three jobs together.

| Job | M | KV | C | N | G | CN | CG | NG | CNG | Common | Gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mini Q | 32 | 1024 | 507.65 | 485.78 | 1534.69 | 490.83 | 1486.67 | 1510.57 | 1471.30 | 442.03 | 1.72× |
| Mini Q | 8 | 4096 | 451.25 | 506.09 | 3180.93 | 407.92 | 3107.03 | 3131.09 | 3066.97 | 372.13 | 1.35× |
| Mini Q | 16 | 4096 | 626.09 | 450.15 | 3050.31 | 425.78 | 3070.15 | 3055.36 | 3081.30 | 368.85 | 1.34× |
| Mini Q | 16 | 16384 | 602.19 | 562.19 | 12614.20 | 444.84 | 12611.39 | 12695.92 | 12712.64 | 505.68 | 1.08× |
| Mini head | 16 | 16384 | 7395.20 | 11172.75 | 12516.81 | 11269.78 | 12418.01 | 12234.67 | 12510.56 | 8478.85 | 2.48× |
| Qwen Q | 32 | 1024 | 857.19 | 803.75 | 2054.53 | 825.78 | 2072.86 | 2042.29 | 2045.21 | 695.47 | 1.82× |
| Qwen Q | 8 | 4096 | 552.66 | 684.95 | 2762.18 | 654.74 | 2845.15 | 2778.90 | 2849.68 | 165.31 | 1.40× |
| Qwen Q | 16 | 4096 | 671.93 | 737.81 | 5170.93 | 700.42 | 5429.37 | 5249.99 | 5380.93 | 394.90 | 1.22× |
| Qwen Q | 16 | 16384 | 643.96 | 813.44 | 21322.16 | 706.61 | 21517.94 | 21497.94 | 21852.27 | 734.79 | 1.04× |
| Qwen head | 16 | 16384 | 13303.94 | 22228.73 | 21676.17 | 21894.66 | 21451.07 | 22733.10 | 21817.37 | 14613.37 | 2.62× |

### Contention and synchronization

Median FastRPC INFO took 62.08 µs over 501 capability checks
after four warmups. The earlier [dual lab](https://github.com/oxstack/oxe/blob/fa4127f52961658fe16413d4d8ac443e895eead0/docs/lab-notes/DUAL-SILICON-DECODE.md)
used ECHO (61.88 µs). The commands differ. The next table gives
standalone → three-way median intervals in µs for each host call.
The last column sums DSP-reported µs over all 100 NPU jobs per shape
including warmups and all masks containing N.

| Job | M | KV | C | N | G | DSP total |
| --- | --- | --- | --- | --- | --- | --- |
| Mini Q | 32 | 1024 | 508 → 635 | 432 → 442 | 1491 → 1457 | 26479 |
| Mini Q | 8 | 4096 | 451 → 415 | 376 → 389 | 3052 → 3039 | 26453 |
| Mini Q | 16 | 4096 | 626 → 634 | 398 → 398 | 3008 → 3047 | 26447 |
| Mini Q | 16 | 16384 | 601 → 788 | 462 → 558 | 12415 → 12473 | 26516 |
| Mini head | 16 | 16384 | 7394 → 8521 | 11027 → 11178 | 12315 → 12403 | 743426 |
| Qwen Q | 32 | 1024 | 857 → 916 | 752 → 786 | 2027 → 2030 | 49531 |
| Qwen Q | 8 | 4096 | 552 → 536 | 629 → 616 | 2740 → 2826 | 49480 |
| Qwen Q | 16 | 4096 | 672 → 702 | 682 → 691 | 5067 → 5297 | 49524 |
| Qwen Q | 16 | 16384 | 643 → 949 | 738 → 1018 | 21079 → 21541 | 49520 |
| Qwen head | 16 | 16384 | 13303 → 14675 | 21972 → 21604 | 21415 → 20482 | 1413510 |

The two large heads expose shared-memory pressure. Each CPU pass
has a 219,340,800 or 417,177,600 byte Q6_K payload (210 bytes per
256 weights). From solo to three-way, Mini CPU time rose 15.2% and
Qwen CPU time rose 10.3%. Effective payload rates fell from 29.66 to
25.74 and 31.36 to 28.43 GB/s respectively. Those rates divide one
matrix by call time. They do not count DRAM transactions. Shared
LPDDR5X, cache residency, driver scheduling, clock changes and desktop
activity all affect these measurements. Some concurrent medians
even beat solo times. No memory-controller counters were available
in this run to separate those effects.

The Mini and Qwen head placements occupied 269,475,840 and 512,532,480
bytes of W8A8 weights respectively. Across 100 calls, the DSP reported
685,993,505 and 1,304,756,826 HMX cycles. The Qwen head had 14.61 ms of
common call time in 21.82 ms. The small Qwen query at the same 16K length
hid just 0.73 ms and gained 1.04× because attention dominated.
The largest total DMA allocation reported by the NPU context was
692,064,256 bytes. It used one session and 96 MiB maximum blobs.

### Numerical boundary

For HMX the reference is the corresponding native CPU quantized GEMM.
For Mini Vulkan it is the grouped CPU prefill kernel with F16 queries.
For Qwen Vulkan it is a separate scalar FP64 softmax over dequantized
Q8_0 rows, rounded to f32. That last comparison measures error against
a dense mathematical reference. The Qwen CPU Strict logit test below
uses the actual graph. Each entry shows bit matches / elements, maximum
ULP distance, maximum absolute error and matching first maxima / rows.
A GPU row is one attention head. A projection row is one lane.
ULP counts use monotone f32 bit keys (complement negatives, flip sign
bit for positives). Opposite signs close to zero can give enormous
counts. The absolute error is useful there.

| Job | M | KV | HMX vs CPU | Vulkan vs reference |
| --- | --- | --- | --- | --- |
| Mini Q | 32 | 1024 | 0/131072, 2023984161, 0.0558, 30/32 | 16/131072, 1814285244, 1.92e-05, 1024/1024 |
| Mini Q | 8 | 4096 | 0/32768, 2023984161, 0.0392, 8/8 | 7/32768, 1808997825, 8.26e-06, 256/256 |
| Mini Q | 16 | 4096 | 0/65536, 2023984161, 0.0558, 16/16 | 4/65536, 1807758377, 9.32e-06, 512/512 |
| Mini Q | 16 | 16384 | 0/65536, 2023984161, 0.0558, 16/16 | 6/65536, 1786966439, 4.75e-06, 512/512 |
| Mini head | 16 | 16384 | 6/2088960, 2012945377, 0.0201, 16/16 | 6/65536, 1786966439, 4.75e-06, 512/512 |
| Qwen Q | 32 | 1024 | 0/262144, 2047820530, 0.109, 30/32 | 3/131072, 1848544711, 0.00019, 512/512 |
| Qwen Q | 8 | 4096 | 0/65536, 2047820530, 0.104, 8/8 | 3/32768, 1816750228, 7.05e-05, 128/128 |
| Qwen Q | 16 | 4096 | 0/131072, 2047820530, 0.109, 15/16 | 7/65536, 1840694084, 8.32e-05, 256/256 |
| Qwen Q | 16 | 16384 | 0/131072, 2047820530, 0.109, 15/16 | 2/65536, 1797433774, 3.09e-05, 255/256 |
| Qwen head | 16 | 16384 | 13/3973120, 2024845599, 0.0509, 15/16 | 2/65536, 1797433774, 3.09e-05, 255/256 |

## Strict greedy lookahead

The scheduler uses the accelerators for **proposals only**. CPU prefill
runs once. Both indices are immutable and derived solely from that prompt.
Each record contains an eight-token suffix followed by 16 tokens.

* Hexagon scores suffixes by a 1024-component bipolar fingerprint
  projection. It returns the continuation of the best matching row.
  K blocks of 256 worked for strongly correlated inputs. With 1024
  the first live Mini run needed 64 verify calls for 64 outputs.
* Adreno uses eight D128 query heads with suffix lengths one through
  eight. Transposed V stores bits of prompt indices for the second
  eight future tokens. Summed votes select those indices, so even
  mixtures of conflicting continuations produce valid prompt IDs.
* Oryon overwrites lane zero with the known target winner and verifies
  the block. While it runs, both workers retrieve the next block using
  the tentative tail. Only the contiguous prefix whose subsequent inputs
  equal preceding CPU winners is committed. A mismatch discards the
  future block and resumes at the CPU correction. EOG stops emission.
  No accelerator writes target logits, recurrent state, KV or disk state.
  Sampling and relaxed acceptance are outside this greedy experiment.

Both engines used six CPU threads, 512 context slots, 256 prompt tokens,
64 generated tokens and an initially empty KV cache. Mini used the
model engine and Qwen the production graph with Q8 KV, R4 expert callback
and no MTP or DFlash2. The fixture repeats the tokenization of
`" red green blue yellow orange purple black white"` 32 times with no
special tokens. Conflict replaces token at zero-based index 16 with the
second color. It tests whether a stale continuation at the earliest
match can be outvoted. This is deliberately favorable to prompt lookup.

Step uses single-token CPU decode. First and Last are CPU exact suffix
lookup with earliest and latest ties, each verifying 16 lanes. N8 and N16
use CPU+NPU with the indicated widths. Triple uses the NPU first half
and GPU second half. Reject additionally replaces lane 3 of the first
proposal with token zero, forcing short commit and stale-work discard.
Each mode restores the same post-prefill snapshot before timing.
Medians cover five timed decodes in rotating order after one full-logit
audit per mode. Timings include retrieval, verification and commits.
Model load, placement, prefix restore and diagnostic logit copies are
excluded. The devices remain resident even for the CPU controls.

Median decode ms for 64 outputs. Common is the median **sum** of
three-way host intersections per decode in **µs**, excluding the
initial proposal when the CPU is waiting for both devices.

| Fixture | Step | First | Last | N8 | N16 | Triple | Reject | Common |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mini | 1224.27 | 384.50 | 384.39 | 445.69 | 386.41 | 393.22 | 492.32 | 486.35 |
| Mini conflict | 1224.09 | 746.23 | 383.76 | 445.82 | 748.92 | 392.70 | 570.29 | 1381.93 |
| Qwen | 2201.73 | 534.19 | 535.57 | 622.83 | 533.75 | 543.61 | 673.39 | 454.48 |

Speed relative to each baseline (baseline time divided by Triple).

| Fixture | Step | First | Last | N8 | N16 |
| --- | --- | --- | --- | --- | --- |
| Mini | 3.113× | 0.978× | 0.978× | 1.133× | 0.983× |
| Mini conflict | 3.117× | 1.900× | 0.977× | 1.135× | 1.907× |
| Qwen | 4.050× | 0.983× | 0.985× | 1.146× | 0.982× |

Time budget in ms. Prefill and device index setup are single observations.
The last column adds them to the measured Triple median to estimate
the cost without warmed indices. It excludes model loading.

| Fixture | CPU prefill | Setup | Estimated total |
| --- | --- | --- | --- |
| Mini | 1050.03 | 68.89 | 1512.14 |
| Mini conflict | 1010.71 | 66.46 | 1469.87 |
| Qwen | 2592.95 | 66.83 | 3203.39 |

Each speculative mode matched all 64 tokens in every run. In each
audit, all 8,355,840 Mini or 15,892,480 Qwen logits matched the bits of
the single-step CPU target (maximum 0 ULP, 64/64 next-token maxima).
This includes the continuation after the forced error. Four full
verifies sufficed for Triple, while Reject required at least five.
The test fails on any differing captured logit, including signed zero,
or any differing token. It checks committed rows and subsequent
generation, without asserting byte equality of discarded KV.

The production Qwen graph used a 15.59 GiB expert cache
(minimum 221/256 per layer, 86% resident capacity at startup). The
Qwen run used six graph threads, which the OS schedules separately
from Mini's pinned pool. The 64-token result on each model continued
the eight-color pattern. Identical tokens across runs do not by
themselves establish identical logits, hence the separate bit audit.

On clean repetitions, CPU lookup and N16 already supplied complete
blocks. Triple beat Step and N8, but verifying twice as many lanes
per call explains much of that difference. On Mini conflict, N16
committed eight tokens per block because its first match was stale.
The Adreno vote recovered all 16, for 1.91× over N16. Simply taking
the latest exact match on CPU was still cheaper. This is evidence for
a tie-breaking strategy. It gives no reason to require GPU dispatch for
a 256-token search.

## Release guidance

For v0.5.19 retain CPU Strict verification, keep the lab opt-in and
prefer inexpensive CPU prompt lookup for this workload. Keep rounded
HMX projections and GPU attention out of the exact target path.
The evidence covers greedy runs on the stated fixtures only. It does
not establish sampling parity, a general language-model throughput
gain, or a release benchmark suitable for the website.

For v0.6.0 test separate requests with enough queued work to balance
the devices. Reserve submission capacity and measure CPU opportunity
cost against all eight cores. Compare against a CPU consensus lookup
and evaluate real edit traces before integrating a drafter. Use device
timestamps and memory-controller counters to attribute stalls, and
include setup time, tail latency and acceptance rate in admission decisions.
