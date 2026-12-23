# Experiment 3 — Hexagon v73 queue dispatch

**Keep BATCH.** On a physical Snapdragon X Plus running Linux, a 64-ECHO ring turn took 150.62 µs at p50 versus 135.78 µs for BATCH (+10.9%). Both used one RPC. At eight ECHOs the ring saved 1.10 µs at p50, with mixed tail results. This prototype stays opt-in. Continuous polling remains a no-go pending evidence of cross-device coherence, a sustained latency win and lower energy per useful operation including idle time. No reliable energy measurement was available.

## Live scoreboard

Each cell gives p50 / p99 in µs per complete turn. The summary takes the median of the three run percentiles separately. Idle rows measure the first call after 5 ms asleep, excluding the sleep. The observed p50 wake penalty over warm N=1 was 139.48 µs for sync, 159.84 µs for BATCH and 144.48 µs for the ring. This includes host scheduling and transport.

| ECHOs | Path | RPCs | Median | Run 1 | Run 2 | Run 3 |
|---|---|---:|---:|---:|---:|---:|
| 1 | Sync | 1 | 98.12 / 372.81 | 101.15 / 530.99 | 90.10 / 223.28 | 98.12 / 372.81 |
| 1 | BATCH | 1 | 104.69 / 423.44 | 106.72 / 606.88 | 95.31 / 245.52 | 104.69 / 423.44 |
| 1 | Ring | 1 | 101.51 / 399.53 | 104.27 / 538.59 | 92.45 / 179.53 | 101.51 / 399.53 |
| 8 | Sync | 8 | 807.66 / 3414.74 | 792.97 / 2310.83 | 807.66 / 3414.74 | 811.82 / 3437.81 |
| 8 | BATCH | 1 | 106.72 / 393.91 | 105.83 / 335.94 | 108.86 / 393.91 | 106.72 / 410.16 |
| 8 | Ring | 1 | 105.62 / 382.50 | 104.53 / 382.50 | 105.62 / 370.31 | 105.68 / 412.71 |
| 64 | Sync | 64 | 6548.39 / 10559.79 | 6724.22 / 11132.45 | 6548.39 / 10314.06 | 6479.17 / 10559.79 |
| 64 | BATCH | 1 | 135.78 / 350.99 | 137.34 / 360.47 | 135.78 / 350.99 | 133.80 / 247.81 |
| 64 | Ring | 1 | 150.62 / 599.53 | 151.67 / 599.53 | 150.62 / 325.31 | 141.88 / 1029.48 |
| 1 idle | Sync | 1 | 237.60 / 470.62 | 237.60 / 470.62 | 268.12 / 570.31 | 132.50 / 323.44 |
| 1 idle | BATCH | 1 | 264.53 / 552.24 | 264.53 / 552.24 | 271.51 / 579.74 | 135.68 / 389.06 |
| 1 idle | Ring | 1 | 245.99 / 581.72 | 245.99 / 620.62 | 275.62 / 581.72 | 132.34 / 348.96 |

One held session, burst profile, streaming and FastRPC polling disabled. Each run rotated the three paths, discarded 20 turns per path and shape, then timed 1,000 warm turns or 200 idle turns per path with CLOCK_MONOTONIC_RAW and nearest-rank percentiles. Host counters checked every RPC count. The workload echoes integers 0 through N−1. Timing includes verification. Sync and ring return every result. BATCH returns aggregate steps and the last value. BATCH reuses an immutable mapped list and stages it by UDMA each turn. Ring timing includes filling the submitted entries, cache maintenance and completion checks. These are dispatch measurements only. They cannot predict GEMM throughput or a polling speedup.

## Protocol and recovery

- CAP_INFO ABI 1 returns two 32-byte pages through the existing response. The 64-byte record reported capability words 0xffffffff, 7, 0, 0, 8 MiB VTCM, four HVX units, HMX present, 32 slots with one command reservation, 65535-byte DMA stride and a 3584 MiB conservative VA budget. The budget is a planning limit. Free space varies at runtime. The installed older skeleton rejected the opcode, then returned INFO and passed ECHO with ABI zero.
- A single producer submits one bounded ECHO turn per synchronous doorbell. The 256 entries occupy 16 KiB plus two isolated 128-byte counter regions. SQ storage becomes CQ storage in place. The DSP validates all descriptors before execution, snapshots values without descriptor DMA, drains UDMA before writing completions and publishes the consumer last. Advance the epoch and restart at sequence zero after remapping or before sequence overflow.
- Each run consumed 75,193 entries over 293 wraps including 255 cancelled entries and a full-depth turn. Cancellation applies to a submitted turn before execution. Stale descriptors, wrong epoch, forbidden opcode, count 257 and replay failed without poisoning the session.
- All 31 data mappings retained unique DMA-readable values and the final command mapping remained usable after each power change. The three burst → quiet → burst round trips took 430.21 / 733.59 / 1551.72 µs, 404.53 / 1041.41 / 1311.88 µs and 559.43 / 723.75 / 1904.84 µs. Quiet missed the 100 µs goal. DCVS returned zero throughout. HMX clock votes returned −3 throughout, so actual clock changes and power savings remain unverified.
- An early signal-handler trial encountered a rejected replay during an interrupted RPC. The harness now blocks SIGTERM before opening FastRPC and checks pending termination between turns. All 20 SIGTERM runs under alternating ring and BATCH traffic closed successfully. After 100 ms each of 35 dma-bufs per run had exactly one reference, the harness witness fd, which was then closed. Zero extra references across 700 checks. This measures the process buffers only. System-wide CMA accounting was unavailable.
- The linked audit follows direct calls and jumps by instruction address and checks every classified driver copy. Named direct calls into existing lock-owning or serial fallback workers form explicit boundaries. Indirect control flow and runtime lock ownership still require source review.

## Reproduction

Use an attended device with the open FastRPC development headers and open Hexagon LLVM. Run each probe in its own process from the repository root.

```sh
mkdir -p target
out=$(mktemp -d)
bash npu/oxn/dsp/build-open-llvm.sh --out "$out"
python3 npu/oxn/dsp/open_abi/test_audit.py
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
export ADSP_LIBRARY_PATH="$out;/usr/share/qcom/hexagon/v73"
export DSP_LIBRARY_PATH="$ADSP_LIBRARY_PATH"
export OXN_ATTENDED=1 OXN_POLL_MODE=0 OXN_DOORBELL=off
cc -O2 -I"$FASTRPC_INC" -Inpu/oxn/common npu/oxn/host/queue_shootout.c \
  npu/oxn/host/oxn_host.c -ldl -pthread -o target/queue_shootout
for run in 1 2 3; do target/queue_shootout || exit 1; done
cargo test --locked -p oxn --features device --test queue -- --ignored
cargo test --locked -p oxn --features device --test fitq_hmx live_fitq_batch -- --ignored
```

For teardown run `target/queue_shootout term`, send SIGTERM after `ready` and wait for `closed`. The reference check requires Linux dma-buf fdinfo. For fallback run `target/queue_shootout legacy` with both library search paths pointing to an older installation.
