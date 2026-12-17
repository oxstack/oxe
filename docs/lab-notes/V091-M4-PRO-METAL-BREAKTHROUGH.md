# M4 Pro Metal kernel trials for v0.9.1

**Keep the existing kernels.** The preview control won six of seven workloads against llama.cpp. No trial matched or beat v0.9.0 on every median. The fastest warm edit was 147.55 tok/s. No 16K arm reached 507 tok/s. This change expands the routed shader test to all widths from 1 through 25. It makes no change to runtime defaults.

[Individual passes, hashes, phase timings and checks](V091-M4-PRO-METAL-BREAKTHROUGH.json) · 17 December 2026 · Apple M4 Pro, 48 GiB, macOS 27.3, J2GDHHGP9T · Qwen4-35B-A3B UD-Q4_K_S, IQ4_NL n-grams

## Three interleaved passes

The first two columns measure complete prompt ingestion in tok/s. The rest measure sustained generation in tok/s. Each row is a separate configuration. The preview control used the experimental executable with all four changes disabled.

| Configuration | 4,096 | 16,320 | Prose | Code | Cold edit | Warm edit | Sampled |
|---|---:|---:|---:|---:|---:|---:|---:|
| v0.9.0 | 653.02 | 446.14 | 67.70 | 72.35 | 116.42 | 145.69 | 78.31 |
| v0.9.1 preview control | 644.82 | 452.17 | 68.43 | 72.28 | 117.22 | 145.79 | 78.67 |
| Direct expert stores | 654.87 | 457.46 | 68.94 | 71.80 | 117.04 | 145.74 | 78.19 |
| Dense block sharing | 657.95 | 456.79 | 68.08 | 72.17 | 118.58 | 146.88 | 78.47 |
| Routed block sharing | 653.35 | 457.55 | 68.34 | 71.72 | 112.61 | 139.87 | 79.08 |
| Four-output Q8 | 656.33 | 443.79 | 68.37 | 71.94 | 118.04 | 147.55 | 78.94 |
| llama.cpp v1.2.0 | 527.88 | 506.24 | 42.84 | 43.54 | 43.02 | 42.68 | 42.81 |

Dense sharing cleared six release medians and missed code by 0.18 tok/s. All four prototypes missed code. Those differences can fit within ordinary run variation. Three passes cannot establish a small speedup or rule out regressions. Step-only changes have no direct effect on the prefill kernels. Do not attribute their prompt variation to a faster attention kernel.

## Where 16K spends time

The scored 16K requests each logged a single 40-layer chain of 4,096 rows. The [fresh graph check](../../crates/qwen4exp/csrc/flash_graph.cpp) requires position zero, fresh state and 128–6,144 rows. The server breaks this long request into 4,096 + 4,096 + 4,096 + 4,032. Only the first chunk qualifies. Its v0.9.0 median GPU interval was 5.752 s. At the release median the whole prompt took 36.58 s, leaving about 30.83 s outside that interval, including host work. Reaching 550 tok/s requires cutting about 6.91 s.

A separate v0.9.0 run with `OXE_METAL_RESIDENT_PROFILE=0` retained normal graph selection and matched both prompt oracles. The dense and QSA loggers check for variable presence. They recorded 1,266 dense and 30 attention command buffers across the three continuation chunks, totaling 7.892 s and 1.594 s of GPU time respectively. Even removing all of this attention time would leave the prompt below 550 tok/s.

A separate 4K trace split the chain at pipeline changes, kept the shared events and reproduced the oracle. GPU intervals in ms included 2,164 for expanded dense panels, 350 for Q8 expansion, 52 for BF16 panels, 891 for Q4_K gate/up, 261 for R4 gate/up, 660 for Q5_K down, 451 for GDN WY, 13 for Gram, 334 for attention, 59 for selection and 196 for Q8 cache writes. Splitting changes overlap and includes waits in adjacent intervals. The unsplit chain normally submits one command buffer.

The built-in node profiler forces a different graph even on the first chunk. The two long responses changed, so these timings are diagnostic only. The following are wall ms from that profiled 16K call. The JSON includes the matching standalone 4K diagnostic, the other nodes and GPU timings.

| Chunk end | Expert batch | GDN x4 | QSA selection | QSA attention |
|---|---:|---:|---:|---:|
| 4,096 | 2,457 | 999 | 215 | 408 |
| 8,192 | 2,527 | 907 | 388 | 554 |
| 12,288 | 3,284 | 1,107 | 521 | 669 |
| 16,320 | 2,506 | 958 | 677 | 680 |

Each diagnostic chunk issued 422 dense, 40 grouped and 10 attention command buffers. Node times already include the corresponding GPU work. Selection and attention grow with context, but even eliminating both from all three continuation chunks in this trace would save only 3.49 s. Scratch allocation was not independently timed. The direct-store trial targeted the expert batch. It wrote FP32 Q5_K fragments in route order and retained the existing host copy for the two routes on each edge of the page-aligned mapping. Model-free outputs matched the old scatter byte-for-byte for widths 26–128 on both gate formats.

### Why the cold chain cannot simply continue

[Chain encoding](../../crates/qwen4exp/csrc/chain.mm) zeroes the recurrent banks, marks convolution history fresh and starts RoPE and KV writes at zero. The [PLE convolution](../../crates/qwen4exp/csrc/chain.metal) omits cross-boundary taps. The selector holds 1,536 pools. [Resident attention](../../crates/qwen4exp/csrc/qsa.metal) consumes FP16 projections before quantization. The continuation graph reads Q8 KV. A strict continuation needs the existing Q8 operands, pool ordering, reduction order, absolute offsets, previous histories and state, and rollback if a submission fails. Removing the admission guard can overwrite the prefix. This experiment did not implement or measure a fully resident continuation.

## Verification steps

Separate profiled requests gave the following median step wall times in ms. Each arm had 13 T25 observations. Stage timings can overlap.

| Arm | T4 | T25 | T25 key | T25 value | T25 gate/up | T25 down |
|---|---:|---:|---:|---:|---:|---:|
| Control | 32.42 | 163.50 | 2.54 | 2.36 | 39.53 | 21.38 |
| Dense | 32.51 | 161.62 | 0.60 | 0.61 | 39.40 | 21.32 |
| Routed | 32.70 | 168.46 | 2.92 | 2.13 | 44.40 | 22.59 |
| Four-output Q8 | 32.26 | 161.00 | 0.63 | 0.63 | 39.63 | 21.35 |

* Dense used one threadgroup per four outputs above eight rows. Lanes cooperatively unpacked up to 1,024 K values per output into half storage. Each SIMD group consumed four rows with the original K stride and SIMD reduction. Q8_0, Q5_K and Q4_K matched independent dispatches at widths 8–25. Current dense admission excludes Q4_K, so its coverage is synthetic. Q6 co-scheduling alone does not establish that the packed data reaches DRAM once per tile.
* Routed used four SIMD groups sharing unpacked weights when an expert had more than eight routes. Sparse experts kept the original dispatch. The extra barriers and serialized channel pairs did not pay off.
* The [PR #296](https://github.com/oxstack/oxe/pull/296) Q8 trial already applies only to steps. Replacing the small one-output pipeline with the four-output path improved warm edit by 1.28% over the release. Its code and 16K medians missed the gate.

## Correctness and reproduction

Build [v0.9.0](https://github.com/oxstack/oxe/commit/b1cfb3e87bd2bf68f46c5508694ddd1fd4309dd7) and the [preview base](https://github.com/oxstack/oxe/commit/3871ad10bdc530644a04837f981a9407957c3814) with Rust 1.99.0, pinned production ggml, OpenMP_ROOT unset and the locked release Flash server. Use separate target directories across checkouts. An initial shared Cargo build embedded the baseline sources and was discarded. Confirm the shader names in the executable. The rejected prototypes were local experiments and are not shipped. Build [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) in native Release mode with Metal enabled and CPU OpenMP disabled.

Follow the [release prompts](V090-APPLE-M4-PRO-FINAL.md#reproduction) with 64, 64, 128, 160, 192, 192 and 48 output IDs. Use fresh loopback servers, separate XDG caches and a six-second settle after health and props. Keep oxe defaults and use one llama.cpp slot with 99 GPU layers requested and context 16,384. Only warm edit enables prompt caching. It reused 985/985 IDs on oxe and 981/985 on llama.cpp. Sample at temperature 0.6 and seed 42 with each engine's own filters. Other calls are greedy. Filesystem cache and clocks were uncontrolled. The JSON records run order, rates and Darwin wait4 peak RSS in bytes.

All 126 scored oxe responses matched a fresh plain release server on prompt and output hashes, text, length, stop type and truncation. The 16K response reached the context limit after all 64 outputs. This includes 18 sampled comparisons at one seed. It does not establish distribution equivalence. The live rejection test passed on the control and each trial using singleton reference steps and widths 2–25, full logits, rewind and replay.

The [teacher-forced audit](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) used 5,548 IDs and 64 rows of 248,320 finite logits. All oxe Metal dumps matched the release byte-for-byte. Mean KL from independent FP32 was 0.00310809 nats for oxe and 0.00356808 for llama.cpp. For the separate 16,320-ID check, prefill the first three 4,096-row slices quietly, then the last 4,032 with logits and generate 64 greedy rows. The direct-store trial and preview control matched byte-for-byte across all 15,892,480 logits. Their continuation matched the plain release token hash. No independent 16K KL was measured.
