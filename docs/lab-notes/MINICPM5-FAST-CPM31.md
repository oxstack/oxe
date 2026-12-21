# MiniCPM5 fast decode on Snapdragon X Plus

Preview measurements from the development branch based on `309e37d7`.
The combined configuration slowed prose and Rust generation and made a factual error in prose. Keep these options disabled by default.

## Setup

Linux aarch64, Snapdragon X Plus, 32 GiB, CPU inference with `MemorySwapMax=0`. The server used MiniCPM5-15B-A2.5B Q4_K_M and its DSpark GGUF at depth 7, a 2,048-token context and greedy decoding. The build used release optimization with LTO disabled and eight codegen units. Decode and prefill used the same CPUs, either 0–6 or 0–5. Each configuration started a fresh server and ran a six-token warmup before the four measured requests. These are single trials.

* Strict used the native target and F16 KV.
* Budget used the fast preset and `OXE_MOE_UNION_BUDGET=20`.
* Combined added `OXE_KV_TYPE=tq4` and `OXE_CPM5_OXQ2H_PATH` pointing to the Cpm31 VQ archive, with the per-256 panel enabled.

The prose task asked how a moving bicycle balances (25 input, 48 output). The Rust task asked for the first even element's index (35 input, 48 output). The cold edit renamed a scale parameter in 20 assignments (358 input, 80 output). The warm edit added a request to omit comments (352 cached plus 8 new input, 80 output). The server kept both edits on the strict copy path in every configuration. Their rates measure copy reuse and cannot establish an expert or attention speedup.

## Results

Each cell gives server decode tok/s followed by accepted draft tokens per speculative pass. The latter uses differences in cumulative DSpark accepted and step counters. Plain steps are excluded. Long copy passes can accept more than seven tokens.

| Cores | Configuration | Prose | Rust | Cold edit | Warm edit |
| --- | --- | ---: | ---: | ---: | ---: |
| 7 | Strict | 46.28 / 0.48 | 66.16 / 2.43 | 64.07 / 5.23 | 118.30 / 12.50 |
| 7 | Budget | 47.52 / 0.40 | 56.44 / 1.09 | 73.96 / 5.23 | 116.49 / 12.50 |
| 7 | Combined | 17.57 / 0.54 | 23.38 / 1.23 | 75.31 / 5.23 | 118.78 / 12.50 |
| 6 | Strict | 45.54 / 0.75 | 72.53 / 2.50 | 67.71 / 5.23 | 108.85 / 12.50 |
| 6 | Budget | 42.78 / 0.38 | 38.62 / 0.88 | 60.69 / 5.23 | 102.88 / 12.50 |
| 6 | Combined | 15.54 / 0.83 | 19.24 / 1.19 | 67.24 / 5.23 | 102.00 / 12.50 |

All 80-token edit prefixes matched. Both combined Rust samples produced a reasonable loop, while the seven-core combined prose response incorrectly assumed that a bicycle's front wheel is larger. Strict prose replay after the combined run matched the fresh strict output byte for byte at both placements. This is a short output sanity check with no full-vocabulary KL measurement.

## Packing and kernels

The eight-thread Cpm31 VQ pack took 134.436 seconds for 4,320 experts and produced 3,963,893,768 bytes. The first layer matched byte for byte across four and eight workers. Loading validates record checksums and the model and slot fingerprints. The engine keeps the native model available for strict requests.

On the 2,048-wide native dot microbenchmark, the median speedup over per-16 SDOT was 1.15× for one lane and 1.77× for eight. The deterministic 2,048 × 512 SwiGLU test compared each kernel's output with dense FP32. The largest absolute SQNR difference across one through eight lanes was 0.0112 dB. These kernel results exclude routing and archive loading.

Two 34-byte blocks per K or V row give 7,616 bytes per token over 28 layers and two KV heads, versus 28,672 bytes for F16. This 3.765× ratio describes packed row bytes. The request-local cache keeps a packed view of the prompt alongside the strict F16 prompt and reserves the F16 arena. Committed suffix rows are unpacked on exit for fast reuse. Total engine RAM savings were not established.

A separate seven-core isolation check extended the prose prompt with part of the fast answer. The next strict request reused exactly the 25 prompt tokens. Its 24-token answer matched a strict-only control with the same prefix boundary, including on repeat. A cold strict run with no prefix reuse chose different wording. This comparison verifies isolation at a fixed prompt schedule, without establishing equivalence between different prefill schedules.
