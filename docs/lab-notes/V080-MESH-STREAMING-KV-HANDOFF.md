# v0.8.0 preview · Streaming KV return on Yoga

At 2K–8K, streaming reduced exposed KV fetch by **92.87%–98.42%** on one Snapdragon X Elite with emulated links. The driver received all but the final 128 tokens during prefill. Each measurement used two iroh endpoints sharing one CPU and memory bus. These timings do not establish physical two-host speedup.

## Measured handoff

| Prompt | Mbps | Batch fetch ms | Stream fetch ms | Reduction | Batch total s | Stream total s | Stream decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 150 | 784.24 | 99.02 | 87.37% | 8.91 | 7.51 | 50.11 |
| 1,024 | 300 | 329.95 | 44.97 | 86.37% | 8.84 | 5.35 | 48.81 |
| 1,024 | 1,000 | 99.60 | 14.66 | 85.28% | 11.26 | 15.07 | 48.10 |
| 2,048 | 150 | 1,567.47 | 99.67 | 93.64% | 16.17 | 11.35 | 45.76 |
| 2,048 | 300 | 656.64 | 43.52 | 93.37% | 14.55 | 11.90 | 43.33 |
| 2,048 | 1,000 | 197.08 | 14.05 | 92.87% | 10.98 | 12.47 | 44.10 |
| 4,096 | 150 | 3,133.55 | 100.31 | 96.80% | 37.89 | 26.22 | 42.33 |
| 4,096 | 300 | 1,304.04 | 43.71 | 96.65% | 36.54 | 25.66 | 45.68 |
| 4,096 | 1,000 | 431.65 | 13.55 | 96.86% | 60.96 | 37.37 | 44.04 |
| 8,192 | 150 | 6,265.99 | 99.30 | 98.42% | 133.09 | 66.97 | 37.19 |
| 8,192 | 300 | 2,596.02 | 44.59 | 98.28% | 75.16 | 65.53 | 36.41 |
| 8,192 | 1,000 | 779.93 | 13.88 | 98.22% | 64.87 | 97.18 | 39.43 |

Streaming shortened fetch in all 12 cases and reduced total time in nine. At 1,000 Mbps the 1K, 2K and 8K totals regressed. In the 8K pair, helper tile compute summed to 93.21 s streaming versus 62.43 s batch. The fetch saving of 0.77 s could not offset that difference. The 8K 150 Mbps batch run shared cores with package tests, so its total also needs caution.

Fetch starts once the final logits arrive and ends when the remaining KV payload is decoded. The last import and CANCEL acknowledgment are included in total time. Total starts after PREPARE and excludes model loading, endpoint setup and teardown, and local decode. The [JSON receipts](V080-MESH-STREAMING-KV-HANDOFF.json) include the full post-pipeline interval, wire bytes, codec times, local references and token traces. Import time sums all imports, including those hidden by compute.

The 12 batch and 12 streaming runs each matched the strict unsharded reference on the prompt prediction and 32 local decode calls. That covers **103,403,520 finite FP32 logits at 0 ULP**, 768 decoded IDs and 24 prompt predictions. Each row contains 130,560 logits. Comparison used identical float bits, including signed zero. Counts include repeated prompts. Median local decode after streaming was 44.07 tok/s across 12 runs, versus 45.08 tok/s across four unsharded references. The CLI closed the endpoint before decode.

## Helper loss

The helper closed its QUIC connection after three 128-token chunks on a 1,024-token prompt. The owner had imported all three. It rewound the partial epoch to position zero, cleared V padding and replayed the prompt locally in the same 16-token tiles. Recovery including the initial attempt took 8.93 s after endpoint setup. The recovered response matched another **4,308,480 logits at 0 ULP**, one prompt prediction and all 32 decoded IDs. This check is separate from the 24 measurements.

## Method and limits

* Yoga, Snapdragon X Elite, 12 cores. Eight driver cores and four helper cores. Linux systemd scopes used MemoryMax=22G and MemorySwapMax=0. Scope peak swap was 0 B. Host-wide swap was already in use. Peak process VmHWM was 13.61 GiB.
* MiniCPM5-15B-A2.5B Q4_K_M, prompt ID `(7919*i + 37) % 130560`, cold strict F16 KV, warm packed weights. Blocks 0–13 ran on the driver, 14–27 on the helper. Both used the same CPU arithmetic and readout schedule. The shard harness has a different prompt schedule from server prefill.
* iroh 1.7.0 used pinned endpoints on loopback. Application pacing used framed bytes at the specified decimal Mbps and 0 ms added RTT. As in [the batch study](V080-MESH-PREFILL-HANDOFF.md), KV used raw F16 at 150 Mbps and byte-shuffled zstd at 300 and 1,000 Mbps. Compare within rows. Codec and link speed both vary across rows.
* Each completed chunk uses a unidirectional stream on the authenticated connection. Its sequence is the starting position. The owner checks the epoch, layer range, dimensions, codec, frame offsets and checksum, then imports only contiguous rows. One pending receive and one sender bound the application queue. A slow return can apply backpressure during prefill. The remaining wait depends on bandwidth and chunk size.
* One sample per configuration. Batch measurements ran during implementation, with some builds and tests sharing the machine. The 2K 1,000 Mbps batch point was repeated in isolation because the first attempt shared CPU cores with a disconnect run. Streaming reused one unsharded reference per length and started new stages for each link. Total times include CPU scheduling noise. The primary comparison is exposed fetch.

## Reproduce

Set `MODEL` to the checkpoint matching the SHA-256 in the receipts.

```sh
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build -j6 --release -p oxe-mesh --example shard_run
run=target/release/examples/shard_run
for n in 1024 2048 4096 8192; do
  for mode in '' --streaming-kv; do
    systemd-run --user --scope -p MemorySwapMax=0 -p MemoryMax=22G \
      "$run" prefill-handoff --model "$MODEL" --prompt-tokens "$n" \
      --mid 14 --chunk 128 --sweep-links $mode
  done
done
systemd-run --user --scope -p MemorySwapMax=0 -p MemoryMax=22G \
  "$run" prefill-handoff --model "$MODEL" --prompt-tokens 1024 \
  --mid 14 --chunk 128 --mbps 150 --streaming-kv --disconnect-after 3
```

For one link, replace `--sweep-links` with `--mbps 300 --kv-codec zstd`. The sweep is a loopback convenience. For physical hosts use the [direct driver and worker setup](V080-MESH-PREFILL-HANDOFF.md), add `--streaming-kv` on the driver, and omit emulation. Use `--mid 0` on both hosts for whole-prompt remote prefill.

## Controller

Save this **illustrative** input as `measurements.json` and run `shard_run prefill-plan --input measurements.json` for JSON or append `--text`. The example selects whole-prompt remote prefill at 150 Mbps and diagonal prefill at 300 Mbps. Changing either host speed can move that crossover.

```json
{
  "prompt_tokens": 8192, "local_prefix_hit_tokens": 0,
  "local_tps": 100, "free_bytes": 1073741824,
  "identity": "example/strict-f16", "layers": 28,
  "kv_bytes_per_token": 28672, "activation_bytes_per_token": 8192,
  "recurrent_bytes": 0,
  "helpers": [{
    "id": "example", "identity": "example/strict-f16", "online": true,
    "idle": true, "prefill_tps": 500, "free_bytes": 1073741824,
    "mbps": 150, "rtt_ms": 1, "p95_factor": 1.1
  }]
}
```

Supply cached measurements for every eligible helper and an identity covering the model, arithmetic and KV layout. RAM is available capacity after weights and reserves. The controller makes no network calls. It stays local for fewer than 1,024 uncached tokens or a hit of at least 90%. Local cost uses only the missing suffix. Remote candidates pay for the full prompt. Busy, offline, incompatible and memory-constrained candidates are skipped. Estimated remote p95 TTFT must be strictly below 85% of expected local TTFT.

The model assumes uniform layer cost, full-duplex transfer, complete final chunks and three setup round trips. It overlaps owner compute, helper compute plus activation traffic, and KV traffic. It charges a constant recurrent snapshot once, then multiplies the predicted time by the supplied p95/mean factor. This is a planning estimate. It does not independently calibrate codec, readout or scheduler costs. `Decision::handoff` supplies the selected helper and streaming configuration. The runnable GGUF transport supports single-pass attention-only models up to 8,192 tokens. Hybrid GDN/QSA state is modeled by the controller only.
