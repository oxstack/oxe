# v0.8.0 preview · Pipeline prefill and hand off exact KV

**On one Snapdragon X Elite, the 8,192-token MiniCPM5 run took 66.15 s with 1 GbE emulation, versus 74.36 s for the median unsharded prefill.** The two-machine estimate is 40.25 s. All measurements used one machine. The estimate needs a physical two-host run to confirm it.

| Emulated link and KV | First measured win on shared cores | First projected two-host win | Projected speedup at 8K |
|---|---:|---:|---:|
| 150 Mbps raw | 8,192 | 384 | 1.58× |
| 300 Mbps zstd | 1,024 | 256 | 1.76× |
| 1,000 Mbps zstd | 512 | 256 | 1.85× |

These are the first wins on the tested grid. The measured runs also lost at some longer lengths. At 300 Mbps the shared machine lost at 2K and 4K. At 1,000 Mbps it lost at 1K and 2K. All three won at 8K. In the projection the 150 Mbps result at 256 tokens missed by only 1.9 ms, within ordinary timing variation. The 128-token case has just one chunk and no overlap.

The 24 pipeline runs matched **768 out of 768 decoded IDs**. Each run also matched the initial prompt prediction. That gives 792 rows and **103,403,520 finite FP32 logits at 0 ULP** across repeated configurations. The eight serial calibrations and one direct two-process smoke test passed the same checks and are counted separately. Peak process VmHWM across the sweep was 13.64 GiB. Swap usage in the benchmark scope was zero.

Over 1K–8K, median decode was 46.95 tok/s after handoff and 44.05 tok/s in the local reference. The endpoint was closed before decode. Variation in local throughput remains possible even with zero network requests.

## Measured loopback and projected two-host times

All timings are milliseconds. The measured columns split the shared 12 cores. The projected columns assume two independent eight-core teams. Pipeline includes activation traffic and final logits. Fetch includes KV transfer. The totals also include import and CANCEL. The measured payload was raw at 150 Mbps and byte-shuffled zstd at 300 and 1,000 Mbps. Changing both codec and link speed prevents attributing their difference to bandwidth alone.

| Tokens | Mbps | Local median | Pipeline | Fetch | Measured total | Projected compute | Projected total | Projected speedup | Local tok/s | After tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 150 | 593.0 | 859.3 | 99.4 | 960.3 | 589.7 | 774.4 | 0.77× | 52.8 | 58.5 |
| 128 | 300 | 593.0 | 1,729.2 | 43.7 | 1,775.3 | 589.7 | 677.7 | 0.88× | 57.9 | 57.6 |
| 128 | 1000 | 593.0 | 770.9 | 13.2 | 784.9 | 589.7 | 616.2 | 0.96× | 57.8 | 54.5 |
| 256 | 150 | 1,238.6 | 1,513.4 | 197.1 | 1,713.4 | 938.1 | 1,240.5 | 1.00× | 57.3 | 55.3 |
| 256 | 300 | 1,238.6 | 1,393.2 | 85.5 | 1,481.9 | 938.1 | 1,068.8 | 1.16× | 57.0 | 55.2 |
| 256 | 1000 | 1,238.6 | 1,328.3 | 27.5 | 1,358.5 | 938.1 | 980.9 | 1.26× | 55.5 | 57.9 |
| 384 | 150 | 1,910.7 | 3,813.9 | 294.6 | 4,110.0 | 1,325.6 | 1,735.9 | 1.10× | 55.6 | 53.7 |
| 384 | 300 | 1,910.7 | 2,640.7 | 126.6 | 2,770.3 | 1,325.6 | 1,497.2 | 1.28× | 46.0 | 56.0 |
| 384 | 1000 | 1,910.7 | 2,147.2 | 37.5 | 2,187.2 | 1,325.6 | 1,378.2 | 1.39× | 56.3 | 53.7 |
| 512 | 150 | 2,760.3 | 3,229.7 | 391.8 | 3,623.9 | 1,780.3 | 2,339.0 | 1.18× | 54.6 | 53.7 |
| 512 | 300 | 2,760.3 | 2,624.0 | 165.9 | 2,792.8 | 1,780.3 | 2,018.4 | 1.37× | 54.9 | 53.9 |
| 512 | 1000 | 2,760.3 | 2,527.5 | 50.1 | 2,579.3 | 1,780.3 | 1,852.4 | 1.49× | 54.7 | 51.8 |
| 1024 | 150 | 5,505.7 | 5,448.1 | 784.5 | 6,236.8 | 3,301.3 | 4,331.3 | 1.27× | 41.0 | 52.2 |
| 1024 | 300 | 5,505.7 | 5,124.1 | 330.6 | 5,458.4 | 3,301.3 | 3,709.0 | 1.48× | 52.1 | 50.7 |
| 1024 | 1000 | 5,505.7 | 5,909.0 | 99.4 | 6,011.5 | 3,301.3 | 3,424.7 | 1.61× | 51.7 | 52.1 |
| 2048 | 150 | 11,915.7 | 11,638.0 | 1,566.8 | 13,209.8 | 6,568.7 | 8,607.9 | 1.38× | 43.6 | 46.5 |
| 2048 | 300 | 11,915.7 | 12,562.5 | 655.3 | 13,223.9 | 6,568.7 | 7,335.2 | 1.62× | 44.5 | 43.8 |
| 2048 | 1000 | 11,915.7 | 26,976.8 | 198.1 | 27,181.2 | 6,568.7 | 6,802.5 | 1.75× | 41.6 | 47.4 |
| 4096 | 150 | 28,770.7 | 28,451.6 | 3,132.9 | 31,593.2 | 15,540.5 | 19,451.9 | 1.48× | 47.8 | 48.5 |
| 4096 | 300 | 28,770.7 | 27,657.3 | 1,303.6 | 28,969.1 | 15,540.5 | 16,971.9 | 1.70× | 47.0 | 49.2 |
| 4096 | 1000 | 28,770.7 | 25,782.2 | 391.9 | 26,183.3 | 15,540.5 | 15,972.6 | 1.80× | 46.2 | 45.4 |
| 8192 | 150 | 74,361.8 | 66,589.3 | 6,266.0 | 72,870.5 | 39,426.1 | 47,154.4 | 1.58× | 39.5 | 41.1 |
| 8192 | 300 | 74,361.8 | 65,085.9 | 2,596.9 | 67,697.3 | 39,426.1 | 42,142.1 | 1.76× | 40.0 | 36.1 |
| 8192 | 1000 | 74,361.8 | 65,352.2 | 780.0 | 66,146.6 | 39,426.1 | 40,249.8 | 1.85× | 39.4 | 37.8 |

The 2,048-token 1,000 Mbps run spent 26.98 s in the shared pipeline. Worker tiles took 1.37–1.92 s each. The slow run is included. Its transfer took 0.20 s. The projections use independently timed stages.

## Exact KV sizes and codec cost

Bytes exclude framing. Codec times in milliseconds come from the 300 Mbps run, including the byte shuffle and its inverse. The 1,000 Mbps runs produced the same number of compressed bytes.

| Tokens | Raw bytes | Zstd bytes | Raw / zstd | Compress ms | Decompress ms |
|---:|---:|---:|---:|---:|---:|
| 128 | 1,835,008 | 1,580,925 | 1.1607× | 4.4 | 0.8 |
| 256 | 3,670,016 | 3,143,691 | 1.1674× | 2.8 | 1.6 |
| 384 | 5,505,024 | 4,676,239 | 1.1772× | 5.2 | 2.3 |
| 512 | 7,340,032 | 6,189,044 | 1.1860× | 5.8 | 2.9 |
| 1024 | 14,680,064 | 12,329,055 | 1.1907× | 12.9 | 6.7 |
| 2048 | 29,360,128 | 24,542,224 | 1.1963× | 27.1 | 12.5 |
| 4096 | 58,720,256 | 48,836,909 | 1.2024× | 53.1 | 23.7 |
| 8192 | 117,440,512 | 97,300,525 | 1.2070× | 105.2 | 46.3 |

## What ran

The [preview build](https://github.com/oxstack/oxe/commit/1201dfa798aaad0e6a3fe39bdf7a476699dc3474) ran on 16 December 2026 on one Lenovo Yoga Slim 7x with Snapdragon X Elite X1E-80-100, 12 Oryon cores, 32 GiB RAM, Linux 7.3.6-47-omarchy and Rust 1.100.1. The [JSON receipt](V080-MESH-PREFILL-HANDOFF.json) includes the checkpoint SHA-256, token IDs, per-chunk times, framed bytes and process memory readings. The benchmark scope enforced `MemoryMax=22G` and `MemorySwapMax=0`. The host had swap enabled outside that scope.

The target was MiniCPM5-15B-A2.5B Q4_K_M. The full model stayed on the driver. The helper loaded only blocks 14 through 27 and the readout. Each process invocation started with empty F16 KV and a verified packed weight cache. Prompt ID number `i`, starting at zero, was `(7919*i + 37) % 130560`. The synthetic sequence exercises long positions and gives repeatable KV bytes. Compression can vary with prompt content.

The reference and pipeline both use strict CPU inference with 16-row engine calls and readout on the final tile. These timings describe the shard harness, which has a different prompt schedule from optimized server prefill. The driver ran blocks 0 through 13 of chunk i+1 concurrently with the helper processing chunk i. Each 128-token FP32 activation took 1 MiB. Only the final vocabulary row came back during prefill. Both endpoints required X25519MLKEM768 with iroh 1.7.0, ALPN `oxe/mesh/1`, pinned peer IDs and no relay.

The helper exported F16 K in head, position, channel order and F16 V in head, channel, position order without padding. The driver checked the assigned range, layout, exact dimensions, positions, frame sequence and whole-payload checksum before importing. It sent CANCEL and waited for acknowledgment. The CLI closed the endpoint before 32 greedy single-token engine calls. Every row had to be finite and bit-identical to the unsharded run, including signed zero. The 33 IDs in each receipt comprise the first prediction from the prompt and the winner after each of 32 decode calls. The decode rate times those 32 calls. Model loading, connection setup and endpoint teardown are outside the timers.

A separate direct driver and worker test used two processes, loopback, 257 tokens, chunk 256, zstd and 300 Mbps. This checks a multi-frame activation and a one-token tail. Other work was running during this smoke test, so its timing is excluded from the tables.

### Timing model

The local pipeline shared memory bandwidth and split the 12 cores into eight driver cores and four helper cores. Serial calibration used eight cores on each stage in turn. For each length, the reference column uses the median of the four eight-core unsharded prefill times. A single run at each setting gives a sample, with no confidence interval.

The emulator sets a lower bound of `8 × framed bytes / Mbps` microseconds per transfer, with zero added RTT. Chunk RPCs add the worker compute duration. KV pacing uses cumulative framed bytes so transfer and codec work can overlap. Frame counts include application headers and exclude QUIC/IP overhead. Fetch time includes export, checksum, framing, codec, loopback and pacing. Total handoff time includes import and cancellation too.

For the two-host estimate, let A and B be the serial calibration times per chunk. Start with A[0]. For each chunk i add `max(A[i+1], B[i] + 0.008 × framed_bytes[i] / Mbps)` in milliseconds. The compute-only column sets the transfer term to zero. Use zero for A past the end. Add the measured time from FETCH_KV through CANCEL for that length, rate and codec. This assumes two comparable eight-core teams, warm weights, no extra RTT, and no other network traffic. The estimate excludes connection setup, scheduling jitter and transport overhead beyond the measured handoff and modeled chunk bytes. A crossover is the first tested length faster than the median reference. These samples cannot resolve an exact intervening token or establish a physical LAN crossover.

## Reproduce

Set `MODEL` to the local GGUF. Build from the linked commit and run in a swap-disabled scope. The release profile used parallel code generation with LTO disabled.

```sh
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build -j6 --release -p oxe-mesh --example shard_run
run=target/release/examples/shard_run
for n in 1024 2048 4096 8192 128 256 384 512; do
  for pair in raw/150 zstd/300 zstd/1000 raw/0; do
    serial=
    if [ "$pair" = raw/0 ]; then serial=--serial; fi
    systemd-run --user --scope -p MemorySwapMax=0 -p MemoryMax=22G \
      "$run" prefill-handoff --model "$MODEL" --prompt-tokens "$n" \
      --chunk 128 --mid 14 --kv-codec "${pair%/*}" --mbps "${pair#*/}" $serial
  done
done
```

The original run used one scope for 1K–8K and a second scope for 128–512. The scope peaks are cumulative within each sweep and may exclude shared file pages charged elsewhere. The per-process high-water mark is VmHWM in KiB. For a direct LAN run, start the driver first. Use the displayed driver ID on the helper, then enter the trusted helper ID at the driver prompt. Set the address variables to reachable IP and port pairs. Use the same checkpoint and prompt length on both hosts. Omit bandwidth emulation on a real link.

```sh
"$run" prefill-handoff --role driver --model "$MODEL" --prompt-tokens 4096 \
  --bind "$DRIVER_ADDR" --peer-addr "$WORKER_ADDR" --kv-codec zstd
"$run" prefill-handoff --role worker --model "$MODEL" --prompt-tokens 4096 \
  --bind "$WORKER_ADDR" --driver "$DRIVER_ID"
```

The preview accepts single-pass, attention-only GGUF stages with strict F16 KV, 1–8192 prompt tokens, 64, 128 or 256 tokens per pipeline chunk and up to 1 GiB per staged KV payload. The Nanbeige4.3-3B Q6_K checkpoint was present. Its two passes require separate KV histories and an intermediate return to the driver, so this preview rejects it.
