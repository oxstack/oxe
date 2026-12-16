# v0.8.0 shared inference MVP on Snapdragon X Elite

The high-acceptance workload benefits most from batching. A 4–12× gain is **not universal**. Even a free draft with independent acceptance 0.50 yields under two expected tokens per verification. See the [machine-readable measurements](V080-CREATIVE-SHARED-INFERENCE-MVP.json) for the individual widths, acceptance counts, latencies, token IDs and codec measurements.

## Reproduction

Measured 2026-12-16 on a Yoga Slim 7x, Snapdragon X Elite X1E80100 with 12 cores, Linux aarch64 and rustc 1.100.1. The crate branches from `576b69cf`. Run from the workspace root.

```sh
cargo fmt --check
cargo clippy --package oxe-mesh --all-targets -- -D warnings
cargo test --package oxe-mesh
cargo run --release --package oxe-mesh --example slow_link_bench
python3 -I tools/ci/scan_tree.py
```

The example writes JSON to stdout. The checked-in file adds a lab metadata object. The harness uses six Tokio threads and real iroh 1.7.0 QUIC connections between independent in-process endpoint identities. Local mode binds IPv4 loopback with Minimal and no relay. The ALPN is `oxe/mesh/1`. Endpoint IDs authenticate both directions. The tls-ring-ml-kem feature prefers X25519MLKEM768. This run did not independently inspect the negotiated group.

For a separate cross-network smoke test, run `cargo run --release -p oxe-mesh --example remote -- driver`, then run the same command with `worker DRIVER_ID` on the other device. Exchange the printed public IDs over a trusted channel and enter the worker ID at the driver. Both roles default to N0 and accept a trailing `--relay-url https://…`. Discovery may publish reachable addresses. A custom relay allows direct paths too. The benchmark also accepts `--n0` and `--relay-url` but still starts every endpoint locally. No physical Wi-Fi or external relay was measured.

## Decode

Two stages execute three full layers each. Times cover 48 generated tokens after a 32-token prompt, including verification, wire encoding, target checking, rewind and acknowledged commit. Setup, prefill and final cancellation are excluded. Each transactional baseline step sends one seed row and generates one token. The speculative case adds K guesses to the seed, giving up to K+1 verified positions. Each burst uses one verification RPC per remote stage followed by a separate commit acknowledgment round. Baseline and burst share the same commit barrier.

The wrapper floors each RPC duration at RTT plus request and response frame bytes divided by bandwidth plus measured worker compute. Tokio timer granularity and scheduling can increase wall time. The cap applies per stream at the application layer. It omits packet overhead, jitter, loss and shared-radio contention. Zero bandwidth in the JSON means uncapped.

Controlled trials corrupt precomputed greedy guesses using a deterministic Bernoulli stream through the first rejection. The α labels are probabilities intended to model prose, code and edit behavior. These trials exclude realistic draft-model cost. Each row is a single short run. The last column shows realized adaptive hits per tested guess. All timed outputs were checked against the same unsharded reference.

| RTT ms / Mbps | α | Baseline tok/s | K4 × | K8 × | K16 × | Adaptive × | Adaptive tok/s | Hits/tried |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 / ∞ | 0.50 | 11245.23 | 0.917 | 0.514 | 0.365 | 1.200 | 13493.10 | 19/35 |
| 0 / ∞ | 0.75 | 11245.23 | 1.096 | 0.906 | 0.683 | 1.371 | 15418.97 | 31/39 |
| 0 / ∞ | 0.95 | 11245.23 | 1.257 | 1.502 | 1.603 | 1.714 | 19275.73 | 37/40 |
| 5 / 300 | 0.50 | 77.26 | 1.793 | 1.845 | 1.935 | 1.906 | 147.23 | 22/46 |
| 5 / 300 | 0.75 | 77.26 | 3.404 | 3.773 | 4.147 | 3.936 | 304.07 | 36/46 |
| 5 / 300 | 0.95 | 77.26 | 3.881 | 5.751 | 7.718 | 7.762 | 599.66 | 42/46 |
| 15 / 150 | 0.50 | 30.18 | 1.839 | 1.872 | 1.915 | 1.827 | 55.13 | 22/46 |
| 15 / 150 | 0.75 | 30.18 | 3.184 | 3.630 | 4.304 | 4.266 | 128.76 | 37/47 |
| 15 / 150 | 0.95 | 30.18 | 3.996 | 5.866 | 7.839 | 7.863 | 237.31 | 42/46 |
| 40 / 50 | 0.50 | 12.02 | 1.839 | 1.905 | 1.904 | 1.911 | 22.97 | 23/47 |
| 40 / 50 | 0.75 | 12.02 | 3.187 | 3.666 | 4.282 | 4.284 | 51.49 | 37/47 |
| 40 / 50 | 0.95 | 12.02 | 3.995 | 5.968 | 7.882 | 7.774 | 93.43 | 42/46 |

The separate SAM run includes actual local suffix-automaton drafting with a token transition fallback. Its α field is unused. The seeded target often repeats short patterns, so these results do not predict production acceptance. The EWMA planner searches K=1…32 using the geometric sum of acceptance probabilities plus the target winner, divided by estimated draft, compute, serialization and round-trip time. The overlap helper can run a speculative job while verification is in flight and discard it on a position or epoch mismatch. It was tested separately and disabled in timing runs.

| RTT ms | SAM tok/s | Speedup × | Hits/tried |
|---:|---:|---:|---:|
| 0 | 17387.21 | 1.546 | 29/38 |
| 5 | 220.87 | 2.859 | 32/47 |
| 15 | 89.26 | 2.958 | 32/47 |
| 40 | 38.09 | 3.169 | 33/47 |

## Pipelined prefill

Three stages with two layers each, 768 tokens, raw FP32, unimpaired loopback. Diagonal scheduling overlaps local compute and remote RPCs with one credit per stage. Each diagonal waits for its slowest stage. All five trials per size compared every output bit with the full model.

| Chunk | Median ms | tok/s | Speedup × |
|---:|---:|---:|---:|
| 768 | 53.500 | 14355.2 | 1.000 |
| 64 | 22.790 | 33699.2 | 2.348 |
| 128 | 27.099 | 28340.2 | 1.974 |
| 256 | 35.198 | 21819.2 | 1.520 |

## Wire codecs

Each 16-row tensor stacks actual width-32 residual activations after layer three, with different row offsets and seeded per-channel gains. This is a synthetic wide proxy. Large pretrained models may compress differently. Reported times are the pair at the median of 21 combined times after warmup. Break-even Mbps equals eight times saved bytes divided by total encode and decode microseconds. The strict selector compares positive savings across lossless options only. BF16 truncates low bits and Q8 uses one FP32 scale per 32 values. Both are draft-only.

| D | Codec | Raw / wire | Encode µs | Decode µs | Break-even Mbps | Max abs | Cosine |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2048 | Fp32Raw | 1.0000 | 13.59 | 2.66 | 0.0 | 0 | 1.000000000 |
| 2048 | Fp32ByteShuffleZstd | 1.0773 | 105.63 | 121.88 | 330.6 | 0 | 1.000000000 |
| 2048 | Fp32XorDeltaZstd | 1.0637 | 138.44 | 126.35 | 237.2 | 0 | 1.000000000 |
| 2048 | Bf16Raw | 2.0000 | 15.63 | 2.03 | 29692.9 | 0.01154542 | 0.999998472 |
| 2048 | Q8Block | 3.5556 | 8.75 | 2.97 | 64311.3 | 0.0105471 | 0.999982883 |
| 4096 | Fp32Raw | 1.0000 | 27.19 | 31.20 | 0.0 | 0 | 1.000000000 |
| 4096 | Fp32ByteShuffleZstd | 1.1307 | 213.91 | 237.55 | 536.9 | 0 | 1.000000000 |
| 4096 | Fp32XorDeltaZstd | 1.1067 | 273.75 | 245.78 | 389.1 | 0 | 1.000000000 |
| 4096 | Bf16Raw | 2.0000 | 31.25 | 27.86 | 17737.6 | 0.01546884 | 0.999998476 |
| 4096 | Q8Block | 3.5556 | 17.40 | 29.90 | 31872.8 | 0.01170783 | 0.999982626 |
| 8192 | Fp32Raw | 1.0000 | 54.32 | 10.31 | 0.0 | 0 | 1.000000000 |
| 8192 | Fp32ByteShuffleZstd | 1.2162 | 451.62 | 279.27 | 1020.2 | 0 | 1.000000000 |
| 8192 | Fp32XorDeltaZstd | 1.1823 | 564.38 | 305.31 | 743.8 | 0 | 1.000000000 |
| 8192 | Bf16Raw | 2.0000 | 62.45 | 7.81 | 29848.0 | 0.01546884 | 0.999998463 |
| 8192 | Q8Block | 3.5556 | 34.95 | 11.46 | 64962.6 | 0.01170783 | 0.999982596 |

## Exactness and recovery

The seeded scalar FP32 decoder has six RoPE, RMSNorm, GQA and SwiGLU layers, four query heads, two KV heads, width 32, vocabulary 64 and 2,048 positions. Tests compare one unsharded decoder against two and three stages over raw FP32, shuffled zstd and XOR-delta shuffled zstd. Each combination prefills 37 tokens in chunks of seven and runs K=1…16 with first rejection, midpoint rejection and full acceptance. The matrix covers **288 bursts, 1,488 identical generated IDs and 109,440 finite logit comparisons at 0 ULP** including prompt logits. Additional tests exercise cancellation, fresh context isolation, oversized frames, plan mismatch, stale epochs, special float bit patterns and lookahead invalidation.

Each stream owns an ephemeral epoch. PREPARE checks parameter and tokenizer digests, exact layer interval, context, backend, layout, dtype, strictness, codec, 8 MiB compute budget and 1 MiB frame payload cap against the fixed local plan. The coordinator releases outputs after every peer acknowledges the same position. A failure discards the epoch, including any peer-local commit that might already have succeeded. Recovery requires replay from verified IDs. There is no durable distributed transaction log.

After prefill the harness closed the last QUIC connection before verification. Stage 1 processed the burst before Stage 2 failed. Detection and cleanup took **0.174 ms**. Stage 1 acknowledged rollback to the prompt boundary, Stage 0 rewound and cleared its KV, and the epoch advanced from 21 to 22. The next request reconnected, replayed the prompt and matched eight full logit rows. This measures a connection drop. A silent sleeping peer instead incurs the 10-second RPC deadline.

This is an isolated greedy inference lab. It leaves the serving engine unchanged. It does not establish throughput on a large GGUF, sampled decoding correctness, durable recovery, or service-level memory and latency behavior.
