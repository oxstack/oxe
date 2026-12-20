# Nano Metal on M4 Pro, Wave N1

**Keep the CPU default.** A single raw MXFP4 decode step was slower on this GPU. The BF16 head reached 201.07 GB/s for one token and ran 1.45× faster than CPU for four. Raw cache-layout MoE reached 1.10× CPU speed at M = 32. Treat this as an opt-in experiment with synthetic data. Only synthetic weights and miniature checkpoints were used. No models were downloaded.

## Machine and method

Measured on 2026-12-20 at [the benchmark commit](https://github.com/oxstack/oxe/commit/27c64a7c187b44ea7bba333bd0edc6f3e584f366), based on `f7b4c4d0`. Local hardware receipts from `system_profiler SPDisplaysDataType`, `sysctl` and `sw_vers` gave Apple M4 Pro, **16 GPU cores**, Metal 4, 8 performance plus 4 efficiency CPU cores, 51,539,607,552 bytes of shared memory and macOS 27.3 (26C62). The 273 GB/s headline is a nominal comparison point. No physical DRAM counters were sampled.

Rust 1.99.0 release profile, repository Apple target flags, 12 Rayon threads, Darwin scheduling. Each timing is the median of seven synchronous wall-clock calls after one warmup. The same ten experts are selected by every token. Data generation, packing, encoding, pipeline compilation and first dense registration are outside the timing. Dispatch, per-call buffer setup, completion and returning outputs are included. The CPU uses the NEON grouped MXFP4 evaluator with FP32 inputs. Both paths apply the Nano positive tanh cap before squaring and accumulate in router order.

GB/s means **one unique weight image per batch** divided by elapsed time, in decimal units. It does not multiply the numerator by M. Cache hits and repeated reads make this different from measured DRAM traffic. The MoE-only estimate is `1000 × M / (28 × ms)` positions per second. At M > 1 this assumes every position is useful. It excludes routing, latent projections, shared FFNs, attention, LM head, sampling and I/O. No full-model throughput or residency claim follows.

## Routed experts

Each row covers ten 768 → 4096 → 768 experts, 33,423,360 raw bytes total. The uniform fixture uses seeded independent nibble bytes and exponents 119–123. “Cache” reads the engine's existing scales-first W2. “Direct” reads both matrices as 17-byte GGML blocks with no host rearrangement. Both use the same logical weights. Speedup is CPU time divided by GPU time.

| M | Path | ms/layer | GB/s | % of 273 | Speedup | 28-layer positions/s |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CPU | 0.540375 | 61.85 | 22.7% | 1.00× | 66.09 |
| 1 | Metal cache | 1.566875 | 21.33 | 7.8% | 0.34× | 22.79 |
| 1 | Metal direct | 2.520167 | 13.26 | 4.9% | 0.21× | 14.17 |
| 4 | CPU | 1.734625 | 19.27 | 7.1% | 1.00× | 82.36 |
| 4 | Metal cache | 1.744250 | 19.16 | 7.0% | 0.99× | 81.90 |
| 4 | Metal direct | 3.321792 | 10.06 | 3.7% | 0.52× | 43.01 |
| 8 | CPU | 2.618542 | 12.76 | 4.7% | 1.00× | 109.11 |
| 8 | Metal cache | 2.648542 | 12.62 | 4.6% | 0.99× | 107.88 |
| 8 | Metal direct | 5.314042 | 6.29 | 2.3% | 0.49× | 53.77 |
| 16 | CPU | 4.982833 | 6.71 | 2.5% | 1.00× | 114.68 |
| 16 | Metal cache | 4.614291 | 7.24 | 2.7% | 1.08× | 123.84 |
| 16 | Metal direct | 9.962500 | 3.35 | 1.2% | 0.50× | 57.36 |
| 32 | CPU | 9.339833 | 3.58 | 1.3% | 1.00× | 122.36 |
| 32 | Metal cache | 8.487417 | 3.94 | 1.4% | 1.10× | 134.65 |
| 32 | Metal direct | 19.311834 | 1.73 | 0.6% | 0.48× | 59.18 |

### Compressible control

The second fixture uses the repository’s center-weighted codec generator. It occupied 26,364,479 bytes including 131,072 bytes of row offsets per expert, a 21.12% reduction before page rounding. The offsets let threads enter the four variable-length streams independently. Compressed decoding remained slower. The separate Yoga observation on real weights was only about 0.10% compression with the static codec. That observation was supplied by the project and was not reproduced on this host. No inference about 48 GiB fit or zero SSD misses is warranted.

| M | Path | ms/layer | GB/s | % of 273 | Speedup | 28-layer positions/s |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CPU | 0.582250 | 57.40 | 21.0% | 1.00× | 61.34 |
| 1 | Metal cache | 1.465917 | 22.80 | 8.4% | 0.40× | 24.36 |
| 1 | OXMX4Z | 5.218917 | 5.05 | 1.9% | 0.11× | 6.84 |
| 4 | CPU | 1.709458 | 19.55 | 7.2% | 1.00× | 83.57 |
| 4 | Metal cache | 1.843083 | 18.13 | 6.6% | 0.93× | 77.51 |
| 4 | OXMX4Z | 8.438250 | 3.12 | 1.1% | 0.20× | 16.93 |
| 8 | CPU | 2.749458 | 12.16 | 4.5% | 1.00× | 103.92 |
| 8 | Metal cache | 2.640375 | 12.66 | 4.6% | 1.04× | 108.21 |
| 8 | OXMX4Z | 12.582083 | 2.10 | 0.8% | 0.22× | 22.71 |
| 16 | CPU | 4.860709 | 6.88 | 2.5% | 1.00× | 117.56 |
| 16 | Metal cache | 4.577792 | 7.30 | 2.7% | 1.06× | 124.83 |
| 16 | OXMX4Z | 22.075042 | 1.19 | 0.4% | 0.22× | 25.89 |
| 32 | CPU | 9.332917 | 3.58 | 1.3% | 1.00× | 122.45 |
| 32 | Metal cache | 8.563459 | 3.90 | 1.4% | 1.09× | 133.46 |
| 32 | OXMX4Z | 43.416917 | 0.61 | 0.2% | 0.21× | 26.32 |

## Full vocabulary

3072 input features and 262,144 outputs. Both sides return full logits and compute first-maximum IDs. BF16 uses 1,610,612,736 bytes. The Q8 four-row layout uses 855,638,016 bytes including BF16 peaks. Metal shares weight loads across four tokens and runs the argmax reduction in the same command buffer. The engine still exposes full logits for sampling. The benchmark checks the GPU winner against the CPU winner. The graph currently retains its existing token-selection logic.

| Format | M | CPU ms | CPU GB/s | Metal ms | Metal GB/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Q8 | 1 | 3.589916 | 238.34 | 7.430958 | 115.15 | 0.48× |
| Q8 | 4 | 3.823125 | 223.81 | 14.195750 | 60.27 | 0.27× |
| BF16 | 1 | 9.358208 | 172.11 | 8.010292 | 201.07 | 1.17× |
| BF16 | 4 | 12.536291 | 128.48 | 8.659125 | 186.00 | 1.45× |

## Exactness

GPU unpack matched the CPU decoder byte-for-byte for all ten compressible images, including canonicalization of signed zero. Raw GPU vs compressed GPU and cache vs direct GPU each had zero max absolute error, zero ULP and cosine 1 for every batch. Mixed raw and compressed routes also matched for all k from 1 to 10. FP16, BF16, Q4 and Q8 dense checks and both full heads had zero error and cosine 1. CPU vs GPU MoE differed slightly. FP32 accumulation and disabled contraction preserve evaluation order, but the CPU and Metal tanh implementations can round differently. ULP distance can grow near zero.

| CPU vs Metal | M | Max absolute error | Max ULP | Cosine |
|---|---:|---:|---:|---:|
| Uniform | 1 | 4.2915344e-6 | 752 | 0.999999999999980 |
| Uniform | 4 | 5.4836273e-6 | 2048 | 0.999999999999971 |
| Uniform | 8 | 6.67572e-6 | 73728 | 0.999999999999971 |
| Uniform | 16 | 6.67572e-6 | 73728 | 0.999999999999963 |
| Uniform | 32 | 6.67572e-6 | 73728 | 0.999999999999955 |
| Compressible | 1 | 5.9604645e-8 | 768 | 0.999999999999985 |
| Compressible | 4 | 5.9604645e-8 | 81920 | 0.999999999999983 |
| Compressible | 8 | 7.4505806e-8 | 81920 | 0.999999999999981 |
| Compressible | 16 | 7.4505806e-8 | 81920 | 0.999999999999976 |
| Compressible | 32 | 7.4505806e-8 | 81920 | 0.999999999999967 |
| Mini Greedy | 1 | 1.1641532e-9 | 90 | 1.000000000000000 |
| Mini Sampled | 1 | 1.1641532e-9 | 142 | 1.000000000000000 |

The cyclic miniature fixture ran in two fresh processes with prompt `[1, 2, 3, 4]`. Both produced the following eight IDs per run. Sampling used a full softmax at temperature 2.5 with matched fixed uniform draws. The test compared all 16 logits at each decision and counted 504 successful Metal MoE calls with the backend on and zero with it off. It does not prove distributional equivalence across backends.

- Greedy `[5, 6, 7, 8, 9, 10, 11, 12]`
- Sampled `[5, 8, 14, 0, 3, 4, 11, 2]`

## Scope and reproduction

`OXE_NEMO_METAL` defaults to `off`. The macOS path uses shared buffers, a persistent command queue, cached pipelines and one fused dispatch per resident expert batch. A completion counter per output lets the final writer sum partials in router order. Cache misses drain in groups of at most 80 routes. Compact-input MoE, remote execution, STQ, sigma pruning and unsupported shapes retain CPU or existing backend paths. The optional compressed kernel consumes indexed cold records with `OXE_NEMO_METAL_OXMX4Z=1` and `OXE_NEMO_MXFP4_ZIP=1`. Unaligned large weight views can fall back to CPU. The plan fingerprint separates Metal from CPU disk state and prefix keys.

```sh
export OXE_NEMO_METAL=on OXE_NEMO_METAL_OXMX4Z=1 RAYON_NUM_THREADS=12
cargo test --release --locked -p nemoexp --lib metal -- --ignored --nocapture --skip metal_sequence
cargo test --release --locked -p nemoexp --lib -- fused_verify_and_rewind_match_serial_state wide_verify_and_replay_match_plain_bits shared_sessions_isolate_sequences
```

The second command checks same-backend verification, rewind, replay and session isolation on miniature fixtures. The first command builds in-memory records directly, so it needs no disk expert cache.
