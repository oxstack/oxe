# v0.8.0 preview · Mesh milestone 1B · GGUF CPU shards

On 16 December 2026, two real GGUF checkpoints matched unsharded greedy decoding across two and three authenticated iroh stages. **All 418,043,904 finite FP32 logit comparisons were bit-identical (0 ULP)**. All 1,012 generated ID comparisons matched. The totals count four configurations per checkpoint, including repeated rows. The largest warm MiniCPM5 worker used 4,703 MiB RSS in the two-stage run and 3,440 MiB in the three-stage run, compared with 8,935 MiB for the full engine.

These are [preview build measurements](https://github.com/oxstack/oxe/commit/c2d10ab014f48dec2e2932fb40eea1d9f5ebbb04) on one Apple M4 Pro with 48 GiB, 12 cores and macOS 27.2.1. The [JSON receipt](V080-MESH-GGUF-SHARDING.json) includes checkpoint SHA-256 values, exact prompts, token IDs, drafts and prefix lengths, raw timings, stage fingerprints and memory counters. All checkpoints were already present locally.

## Strict verification

The release build used Rust 1.99.0, the repository apple-m1 target, eight CPU threads per stage, 512 positions, F16 K and transposed F16 V, and FP32 activations. Separate iroh 1.7.0 endpoints used authenticated loopback QUIC, relays disabled, ALPN `oxe/mesh/1` and the `tls-ring-ml-kem` build feature. This records the TLS build configuration. The test did not inspect the negotiated key exchange.

The unsharded reference used the full engine's ordinary verify path. Five raw completions cover arithmetic, prose, code, copy and copy-edit. Each GGUF tokenizer supplied its own special-token policy. Prefill used chunks of up to 16 tokens. Each case ran eight SAM transactions, with one anchor and a proposal limit increasing from one to eight. The reference rewound and recomputed committed rows one token at a time. Each mesh checked every returned logit for finiteness and exact bits, including rejected suffixes, independently reconstructed the greedy IDs and committed only the verified prefix. It rolled back and replayed the fourth transaction of every case and rewound to zero between cases.

| GGUF | Stages | Codec | Rows | Logits | IDs | First boundary bytes | Raw / encoded |
|---|---:|---|---:|---:|---:|---:|---:|
| Nanbeige4.3-3B Q6_K | 2 | Fp32Raw | 354 | 58,814,976 | 107 | 8,699,904 | 1.000× |
| Nanbeige4.3-3B Q6_K | 2 | Fp32ByteShuffleZstd | 354 | 58,814,976 | 107 | 7,926,311 | 1.098× |
| Nanbeige4.3-3B Q6_K | 3 | Fp32Raw | 354 | 58,814,976 | 107 | 8,699,904 | 1.000× |
| Nanbeige4.3-3B Q6_K | 3 | Fp32ByteShuffleZstd | 354 | 58,814,976 | 107 | 7,911,909 | 1.100× |
| MiniCPM5-15B-A2.5B Q4_K_M | 2 | Fp32Raw | 350 | 45,696,000 | 146 | 2,867,200 | 1.000× |
| MiniCPM5-15B-A2.5B Q4_K_M | 2 | Fp32ByteShuffleZstd | 350 | 45,696,000 | 146 | 2,647,051 | 1.083× |
| MiniCPM5-15B-A2.5B Q4_K_M | 3 | Fp32Raw | 350 | 45,696,000 | 146 | 2,867,200 | 1.000× |
| MiniCPM5-15B-A2.5B Q4_K_M | 3 | Fp32ByteShuffleZstd | 350 | 45,696,000 | 146 | 2,655,217 | 1.080× |

Per configuration, Nanbeige rejected 28 bursts, including four after accepting at least one proposal. MiniCPM5 rejected 21, including six after accepting at least one proposal. Each model had five full rollbacks. Nanbeige has 166,144 logits per row and MiniCPM5 has 130,560. Byte counts include prefill, verification and replay on the first forward boundary, excluding framing, replies and other boundaries.

## Physical blocks and memory

Ranges are half-open physical block indices. Nanbeige runs 22 blocks twice. The coordinator sends each batch through the same workers for both passes. The last stage applies the inter-loop norm before returning the first pass to stage zero. Only the final pass produces logits. Each block has two independent KV histories and one weight allocation. Each Nanbeige row crosses the first boundary twice at 3,072 floats per visit. MiniCPM5 has 28 blocks, runs once and sends 2,048 floats per row.

Each process reads the GGUF header and validates geometry. On first use the loader can stream the whole file for its cached SHA-256. It repacks the selected blocks and required endpoint tensors into a range-specific disk cache and drops the source mapping. PREPARE binds the raw header including tokenizer arrays, model identity, assigned range and packed tensor bytes. A failed session discards its engine. Rewind clears rejected V positions that padded attention can read and masks K until overwritten.

Each row below comes from a fresh process with a warm packed cache, full weight verification and a one-row probe followed by rewind. RSS includes process overhead and resident mapped pages. KV is allocated capacity including stride padding. Weights and KV each sum exactly to the unsharded byte count for both partitions. The embedding and output projections make end stages larger, particularly for Nanbeige. Layer counts alone do not predict equal RSS.

| Model | Blocks | Weights MiB | KV MiB | Warm RSS MiB |
|---|---|---:|---:|---:|
| Nanbeige | 0..22 full | 3,546.59 | 90.75 | 3,743.12 |
| Nanbeige | 0..11 | 1,797.45 | 45.38 | 1,902.66 |
| Nanbeige | 11..22 | 1,749.14 | 45.38 | 1,868.03 |
| Nanbeige | 0..7 | 1,337.84 | 28.88 | 1,412.09 |
| Nanbeige | 7..14 | 795.60 | 28.88 | 873.98 |
| Nanbeige | 14..22 | 1,413.15 | 33.00 | 1,505.47 |
| MiniCPM5 | 0..28 full | 8,688.67 | 14.44 | 8,935.44 |
| MiniCPM5 | 0..14 | 4,128.16 | 7.22 | 4,268.36 |
| MiniCPM5 | 14..28 | 4,560.51 | 7.22 | 4,703.23 |
| MiniCPM5 | 0..9 | 2,651.45 | 4.64 | 2,753.20 |
| MiniCPM5 | 9..18 | 2,708.06 | 4.64 | 2,809.03 |
| MiniCPM5 | 18..28 | 3,329.17 | 5.16 | 3,440.23 |

**Allow extra memory for initial repacking.** The earlier probes had mixed cache states. Source and destination pages can coexist during cache construction. MiniCPM5 14..28 reached 9,134 MiB high water and Nanbeige 11..22 reached 3,510 MiB. Warm RSS is unsuitable as a cold-start limit. Each machine also needs the original GGUF and disk space for its packed range.

## Two-stage decode

Each row compares one K=1 run with one adaptive SAM run after the package tests finished, with no competing model run. Both use standalone bench invocations. The JSON retains the suite timings separately because the Nanbeige suite overlapped integration tests. Each used a fresh two-stage mesh, warm packed weights, Fp32ByteShuffleZstd and greedy replies. Timing starts after prefill and the first token and covers 32 additional IDs. Both methods matched the plain reference throughout.

| Model | RTT ms | Mbps | K=1 tok/s | SAM tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| Nanbeige | 0 | unlimited | 33.09 | 94.43 | 2.85× |
| Nanbeige | 5 | 300 | 16.65 | 82.83 | 4.97× |
| Nanbeige | 15 | 150 | 11.69 | 58.09 | 4.97× |
| MiniCPM5 | 0 | unlimited | 112.17 | 236.47 | 2.11× |
| MiniCPM5 | 5 | 300 | 41.99 | 177.62 | 4.23× |
| MiniCPM5 | 15 | 150 | 18.41 | 117.58 | 6.39× |

The repeated-color copy prompt has unusually high draft acceptance. Nanbeige used 48 input tokens and MiniCPM5 used 47. The rates describe this prompt on one machine and do not establish a typical chat speedup.

The link emulator sets a minimum elapsed time per RPC using the configured RTT, serialized bytes at decimal Mbps and reported worker compute. Each burst includes a commit RPC. Nanbeige also needs its second traversal. These are loopback measurements with synthetic delays, without radio interference or packet loss. A separate direct loopback check launched the actual driver and worker commands in three processes for Nanbeige and two for MiniCPM5. Both reproduced the first token and eight subsequent copy IDs.

## Reproduction

Use an immutable local GGUF matching the receipt. Set `MODEL` to its filename and run from the checkout. For each model, repeat the memory command in a new process for every table range after building the packed caches.

```sh
cargo build --locked --release -p oxe-mesh --example shard_run
run=target/release/examples/shard_run
sha256sum "$MODEL"
"$run" suite --model "$MODEL" > suite.json
"$run" bench --model "$MODEL" > bench.json
"$run" memory --model "$MODEL" --layers 0..11
"$run" local --model "$MODEL" --stages 3 --codec raw --tokens 8
"$run" local --model "$MODEL" --stages 2 --codec zstd --rtt-ms 15 --mbps 150 --naive
```

For the direct Nanbeige run, compute expected fingerprints against a trusted copy. Start the driver, then start the two workers in separate terminals using its printed ID. Enter their authenticated IDs at the driver in range order. Use reachable bind and peer addresses for separate machines.

```sh
mid=$("$run" fingerprint --model "$MODEL" --layers 7..14)
end=$("$run" fingerprint --model "$MODEL" --layers 14..22)
"$run" driver --model "$MODEL" --layers 0..7 --split 14 --tokens 8 \
  --bind 127.0.0.1:47400 --peer-addr 127.0.0.1:47401 --peer-addr 127.0.0.1:47402 \
  --fingerprint "$mid" --fingerprint "$end"
"$run" worker --model "$MODEL" --layers 7..14 --bind 127.0.0.1:47401 --driver "$DRIVER"
"$run" worker --model "$MODEL" --layers 14..22 --bind 127.0.0.1:47402 --driver "$DRIVER"
```

For MiniCPM5 use 0..14 and 14..28, one peer address, one trusted fingerprint and no `--split`. Further workers use additional ordered split points. The existing 10-second RPC and stream read timeouts still apply.

The preview covers strict CPU greedy inference on attention-only GGUF models supported by the engine. Hybrid recurrent state, sampled speculation, cross-backend accuracy, physical Wi-Fi and 70B-scale performance remain unverified. The mesh limits each GGUF worker to 32 GiB of tensor payload plus KV and checks available host memory separately.
