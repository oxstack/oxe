# v0.8.0 Mesh Milestone 1 · Contiguous MLX shards on Apple M4 Pro

On 16 December 2026, both splits of Qwen2.5-3B-Instruct-4bit matched plain greedy decoding on **98/98 token IDs** apiece with each lossless codec. Each configuration compared **58,799,232 finite FP32 logits at 0 ULP**. These are preview measurements from one 48 GiB M4 Pro on macOS 27.2.1. All inference used the strict MLX CPU path with FP32 KV. The [JSON receipt](V080-MESH-REAL-MODEL-SHARDING.json) includes exact prompts, token IDs, proposals, committed counts, per-stage bytes and benchmark timings.

## Repeat the run

Use [mlx-community/Qwen2.5-3B-Instruct-4bit at revision 4f83f8f](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit/tree/4f83f8f146fdf28b512a06562b671d7af4fab457). Set `MODEL` to its immutable local directory containing config, safetensors, index and tokenizer files. The weight SHA-256 is `f212cf6fb9923281a09c135e05d43a052ee5ef7121f5b1dc0b0fb2de80f97cfd`. The checkpoint uses MLX affine 4-bit groups of 64, 36 layers, hidden width 2,048 and vocabulary size 151,936.

```sh
shasum -a 256 "$MODEL/model.safetensors"
cargo build --locked --release -p oxe-mesh --example shard_run
run=target/release/examples/shard_run
export OXE_METAL=off
"$run" suite --model "$MODEL" > suite.json
"$run" bench --model "$MODEL" > benchmark.json
"$run" local --model "$MODEL" --stages 3 --codec raw --tokens 8 --prompt 'What is 17 + 25?'
"$run" local --model "$MODEL" --stages 2 --codec zstd --rtt-ms 15 --mbps 150 --naive
```

The release build used Rust 1.99.0 and the repository apple-m1 target. The suite includes the benchmark. The standalone bench command repeats just the timing runs. The example uses a fixed token budget for measurement, including tokens after an end marker. It reports the first token separately from timed decode IDs. Local SAM is the default. An optional `--draft-model` directory selects an independent MLX draft with the same tokenizer and vocabulary, adding its weights and KV to the coordinator. The parity and benchmark runs use SAM. A separate smoke test used a second instance of the same checkpoint as the edge model and reproduced the first token and eight subsequent IDs from the copy run. This checks the optional path only. It makes no speed claim for a smaller draft.

```sh
"$run" local --model "$MODEL" --draft-model "$MODEL" --stages 3 --codec raw --tokens 8
```

This milestone covers MLX CPU, greedy decoding and a 512-token context. GGUF, sampled speculation and distributed Metal graphs are outside this result.

## Verification

Each run starts from a fresh mesh of local iroh 1.7.0 QUIC endpoints with relays disabled and the workspace's `tls-ring-ml-kem` feature. The coordinator runs the first layers and routes middle-stage outputs to the next worker. Each authenticated connection owns one stream and KV history. PREPARE checks the assigned range, selected tensor and config fingerprint, tokenizer hash, context, backend, layout, codec and limits. A failed RPC invalidates the session. The 10-second per-RPC and worker read deadlines limit slow peers and long pauses between steps. Full vocabulary responses use row-aligned frames under the existing 1 MiB cap.

The reference opens the unsharded model. Five ChatML prompts cover math, prose, code, repetitive copy and copy-edit. Prefill uses at most 16 rows per chunk. Each prompt runs eight transactions with K = 1 through 8 SAM proposals plus one anchor. The reference computes every row with unsharded verify, rewinds and checks committed rows again with single-token forward. The sharded run uses the same inputs and checks each FP32 bit pattern, including rejected suffixes. It independently reconstructs greedy IDs and commits only the anchor and accepted prefix. The fourth transaction rolls back and replays in every case. A rewind to zero between prompts tests reuse of the same session.

| Stages | Codec | Rows | IDs | Max ULP | First boundary bytes | Raw / encoded |
|---|---|---:|---:|---:|---:|---:|
| 2 | Fp32Raw | 387 | 98 | 0 | 3,170,304 | 1.0000× |
| 2 | Fp32ByteShuffleZstd | 387 | 98 | 0 | 2,940,122 | 1.0783× |
| 3 | Fp32Raw | 387 | 98 | 0 | 3,170,304 | 1.0000× |
| 3 | Fp32ByteShuffleZstd | 387 | 98 | 0 | 2,932,850 | 1.0810× |

Each configuration includes 9 mid-burst rejections after at least one accepted proposal, 31 total rejected bursts and five full rollbacks. The byte counts measure only the first hidden boundary, including prefill, verification and replay. Each raw row is 8,192 bytes. The three-stage first boundary follows layer index 11, and the two-stage first boundary follows index 17. Ratios divide raw by encoded bytes. The tests establish same-backend parity on these workloads. They do not assess numerical accuracy against another backend.

## Worker memory

The loader reads checkpoint metadata and copies only the assigned tensors. It refreshes the read-only source mappings after each 64 MiB copied and drops them before inference. Each process needs access to the checkpoint files. Each cache owns only the assigned layers. Positions rewind logically and later writes truncate stale rows. KV allocation below is the retained capacity of both FP32 vectors after the parity workload. It includes growth headroom. The full 36-layer cache needs 72 KiB per token.

| Layers | Layer MiB | Total weight MiB | KV KiB/token | KV allocated MiB | Load peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| `0..18` | 744.42 | 911.338 | 36 | 4.5 | 971.6 |
| `18..36` | 744.42 | 911.342 | 36 | 4.5 | 971.5 |
| `0..12` | 496.28 | 663.199 | 24 | 3.0 | 714.6 |
| `12..24` | 496.28 | 496.277 | 24 | 3.0 | 554.6 |
| `24..36` | 496.28 | 663.203 | 24 | 3.0 | 714.9 |

Both end stages need the tied 166.92 MiB embedding matrix. The last stage uses it as the output projection and also owns the final 4 KiB RMSNorm. The middle stage has neither. Before the 64 MiB refresh, the loader briefly held all copied source pages alongside the owned tensors, with a measured maximum RSS of about 1,834 MiB per half. The per-shard SHA-256 fingerprints stayed unchanged after windowing. Layer weights split exactly in half or thirds. The two end stages each hold about 55% of the full tensor payload because of the tied matrix.

Load peak RSS is macOS `/usr/bin/time -l` maximum resident set size for an isolated fingerprint command, including temporary source pages. It excludes inference. Separate driver and worker processes sampled during the direct loopback run peaked at 986.6 and 964.9 MiB RSS respectively over 52 samples. Samples used `ps -o pid=,rss=` every approximately 50 ms from worker ID submission through completion. These include runtime overhead and can miss brief peaks.

```sh
for range in 0..18 18..36 0..12 12..24 24..36
do
  /usr/bin/time -l "$run" fingerprint --model "$MODEL" --layers "$range"
done
```

## Decode timing

Two stages, byte-shuffle zstd and a greedy ID per row. Each timed run starts after prefill of the 54-token repetitive copy prompt, with a fresh session and warm checkpoint files. The timer covers 32 subsequent output tokens, including drafting, inference, encoding, transport, verification and commit acknowledgments. All six outputs match plain decoding. Burst pairs in JSON give input rows including the anchor and committed rows. The adaptive planner tracks acceptance and compute time and favors 4- or 8-row NEON tiles at high acceptance.

| Added RTT / bandwidth | K=1 tok/s | Adaptive SAM tok/s | Speedup | SAM bursts |
|---|---:|---:|---:|---:|
| 0 ms / uncapped | 9.85 | 31.33 | 3.18× | 5 |
| 5 ms / 300 Mbps | 8.86 | 27.92 | 3.15× | 5 |
| 15 ms / 150 Mbps | 7.60 | 27.33 | 3.60× | 5 |

The link simulator imposes a per-RPC minimum of worker compute plus the specified RTT and serialized request and response bytes at decimal Mbps. Each burst includes a separate commit round trip. Zero means no extra delay or bandwidth cap. The local QUIC stack and CPU scheduling remain in the timings. These are single short runs on a high-reuse prompt with emulated links. They do not measure physical Wi-Fi or predict general prose throughput.

## Two processes or two machines

Generate the expected worker fingerprint offline on a trusted copy of the checkpoint. Start the driver, give its printed ID to the worker, then enter the trusted worker ID at the driver prompt. For direct LAN use, substitute reachable addresses for the loopback addresses below. This form disables relays.

```sh
fp=$("$run" fingerprint --model "$MODEL" --layers 18..36)
"$run" driver --model "$MODEL" --layers 0..18 --fingerprint "$fp" \
  --bind 127.0.0.1:0 --peer-addr 127.0.0.1:7777 --tokens 32
```

```sh
"$run" worker --model "$MODEL" --layers 18..36 --driver "$DRIVER_ID" \
  --bind 127.0.0.1:7777
```

For iroh discovery, omit both bind flags and the peer address. Optionally supply the same `--relay-url` HTTPS URL on each side. The live two-process check used direct loopback with an ephemeral worker port. No second physical host or relay was tested.
