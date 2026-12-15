# Phase 6 · Apple M2 H14 on Linux

**Keep CPU as the default.** Streaming all dense projections through one H14 program lost to CPU on both prompts. Every strict draft route reproduced the plain CPU target logits, but reducing EXEC submissions did not beat CPU draft latency. The temporary switches were removed. The surviving change adds a full-logit digest to the strict comparison harness.

## Whole-prompt medians

Each row summarizes three processes. The combined column takes the median after adding the two times within each trial. The last column compares greedy positions to CPU. KL is in nats.

| Model | Route | Prefill ms | tok/s | Prefill + 16 decode ms | KL | IDs |
|---|---|---:|---:|---:|---:|---:|
| Nanbeige | CPU | 5027.148 | 50.924 | 7467.538 | 0 | 17/17 |
| | Vulkan first FFN | 4991.763 | 51.284 | 7193.593 | 0.007077 | 17/17 |
| | H14 first block | 4934.446 | 51.880 | 7092.340 | 0.014056 | 17/17 |
| | H14 first block + overlap | 4930.890 | 51.918 | 7093.138 | 0.014056 | 17/17 |
| | H14 all | 17014.300 | 15.046 | 19169.765 | 3.543191 | 2/17 |
| | H14 all + overlap | 16237.434 | 15.766 | 18522.792 | 3.543191 | 2/17 |
| MiniCPM5 | CPU | 4206.338 | 60.861 | 5202.458 | 0 | 17/17 |
| | Vulkan first FFN | 11985.820 | 21.359 | 14549.354 | 0.015544 | 17/17 |
| | H14 first block | 4428.848 | 57.803 | 7034.479 | 3.602061 | 0/17 |
| | H14 first block + overlap | 4950.159 | 51.716 | 7860.668 | 3.602061 | 0/17 |
| | H14 all | 5099.888 | 50.197 | 6879.812 | 3.392005 | 0/17 |
| | H14 all + overlap | 5250.042 | 48.762 | 7090.916 | 3.392005 | 0/17 |

The serial all-layer runs used 5,396 EXECs on Nanbeige and 936 on MiniCPM5. Median cumulative synchronous EXEC time was 2.639 s and 0.441 s respectively. Most elapsed time was outside EXEC. The profile does not separate weight conversion, repacking, memory pressure, CPU operators and synchronization. The large logit divergence also remains unexplained. In particular, MiniCPM5 already diverges on the first block. Treat these as failed numerical experiments.

## MiniCPM5 strict greedy decode

All 18 trials matched **65/65 IDs**, the decoded-byte SHA-256 and the SHA-256 over all 65 full-vocabulary target logit rows. That supports zero ULP difference for this prompt and schedule. It does not cover arbitrary prompts or sampling. The acceptance fraction counts accepted proposals over drafted tokens. Times and rates are three-pass medians.

| Receipt case | Route | EXEC total | EXEC ms/step | Draft ms/step | Accepted | Decode tok/s | VmHWM KiB |
|---|---|---:|---:|---:|---:|---:|---:|
| plain | CPU without draft | 0 | — | — | — | 12.829 | 7343296 |
| cpu | CPU DSpark | 0 | 0 | 25.411 | 51/68 | 3.793 | 7229568 |
| base | Phase 5 H14 | 1105 | 31.541 | 43.911 | 51/65 | 3.737 | 7976336 |
| qkv | H14 QKV | 140 | 4.129 | 24.836 | 51/68 | 4.565 | 7477360 |
| gu | H14 gate/up | 280 | 11.666 | 30.394 | 51/68 | 4.315 | 7720400 |
| 1 | H14 QKV and gate/up | 420 | 17.023 | 36.589 | 51/65 | 4.147 | 7824496 |

QKV reduced 85 EXECs per reported speculative step to 10.77. It used 10 per backbone evaluation. The combined route needed 30 per evaluation. Neither beat the historical CPU measurement of 21.419 ms per reported step. The QKV draft median was 0.575 ms faster than the CPU control in the same build. This small difference cannot explain the full decode gap. Plain CPU varied from 2.790 to 12.891 tok/s. The trials do not establish a stable application speedup.

Aurora samples every two seconds saw at most three resident programs out of eight and two for QKV alone. The generation remained 1, with no observed restart or quarantine. The BO counter began and ended at 2,667,626,496 bytes and peaked in samples at 2,667,921,408. These counters do not directly count program reloads. The JSON includes post-process snapshots and sampled maxima. Prefill process memory covers all routes in that process.
### Three-pass confirmation

The closest candidate warranted a second comparison. The cleaned QKV implementation preallocated scratch, validated the MiniCPM5 dimensions and added CPU fallback. The six `recheck` trials used a second fixed binary. Each pair alternated the order, starting with QKV. All six matched the original plain target's IDs, text digest and logit digest. All QKV trials executed 140 submissions.

| Route | Draft ms/step | EXEC ms/step | Decode tok/s | VmHWM KiB |
|---|---:|---:|---:|---:|
| CPU DSpark | 22.779 | 0 | 4.700 | 7811488 |
| H14 QKV | 27.289 | 4.180 | 4.340 | 7827904 |

The initial timing advantage reversed. The QKV hybrid lost on both draft time and end-to-end throughput in the confirmation run. No Phase 6 acceleration switch survived. In particular, the temporary `OXE_ANE_PREFILL_ALL_LAYERS`, `OXE_ANE_OVERLAP_PREFILL` and `OXE_ANE_FUSED_DRAFT_CHAINS` controls are absent from the shipped interface. The measurements describe the lab binaries. The retained example can reproduce the CPU and Phase 5 controls and their digest checks with matching local files.

```sh
cargo build --locked --release -p model --features llm-vulkan,ane-profile --example ane_decode
OXE_ANE=off target/release/examples/ane_decode "$TARGET"
OXE_ANE=off target/release/examples/ane_decode "$TARGET" "$DSPARK"
OXE_ANE=on target/release/examples/ane_decode "$TARGET" "$DSPARK"
```

## Scope and controls

The [raw trials](V072-M2-ANE-PHASE6.json) cover an Apple M2 T8112 on Linux with 16 GiB. The base was `42f22b8`. Rust 1.100.1 built both examples in release mode with LTO off, eight codegen units, and features `llm-vulkan,ane-profile`. After fixing the prototype's mapping from logical layers to physical GGUF blocks, the same two binaries ran all three passes. The receipt gives their SHA-256 values. Earlier diagnostic runs are excluded. Each pass ran Nanbeige, MiniCPM5 and then the six decoding cases sequentially. The model pool used cores 7, 6, 5 and 4. System load, clocks, swap and the filesystem cache were uncontrolled. No local FLUX.2 Klein or Ideogram model was found.

### Prefill experiment

Each route used a fresh private engine, a warm-up with generation, a logical KV reset and the same prompt IDs 1024 through 1279. This is one 256-token engine chunk, compared with four 64-token chunks in Phase 5. H14 still executes 64-row tiles. The timer covers the whole prompt, including weight conversion and device transfers in the streaming routes. It excludes model setup, warm-up, logit inspection, CPU decode and the separate verification probe. The first prediction and 16 subsequent CPU steps give the 17 IDs. The digest covers little-endian u32 IDs. KL is CPU to candidate over the finite final prompt logits. The raw maximum ULP field uses ordered binary32 bit distance, including sign crossings.

* `off` runs CPU. `on` runs the existing Honeykrisp Vulkan first-FFN comparison. All other operations use CPU in that baseline. This comparison does not measure full-model Vulkan.
* `serial` and `c` stream the first block's attention projections and dense FFN. The overlap switch prepares down weights on a scoped CPU thread while H14 processes fused gate/up panels. The CPU computes SwiGLU. No timing assumes that dependent attention and FFN arithmetic can run concurrently on the same rows.
* `a` and `ac` extend those two schedules to all blocks. Nanbeige4.3-3B Q6_K traverses 22 physical blocks twice. The final FFN handles only the output row. MiniCPM5-15B-A2.5B Q4_K_M uses Q, separate attention gate, K, V and O in all 28 blocks, plus the first dense FFN. The remaining 27 routed FFNs run on CPU.
* A single reusable Aurora program takes 2048 input and 3072 output channels. Tails are zero padded. The host dequantizes GGUF to FP16, packs the dynamic weight region in BAR5, and reduces K tiles in FP32. Reusing that buffer bounds device storage at the cost of repeated host work. Neither a fully resident model nor native W8 was measured.

These comparisons use an isolated approximate engine. Production prompt prefill stays strict for all request modes. The experiment does not qualify approximate KV for reuse, test relaxed sampling or measure a server request.

### Strict DSpark experiment

Each case used a fresh process with MiniCPM5 and the 25-token Fibonacci prompt in `ane_decode`. Plain CPU omitted the sidecar. The other routes used the BF16 DSpark sidecar with SAM, trees and two-block drafting disabled. Target verification and commitment stayed on CPU. The decode rate counts 64 tokens after the prompt prediction and charges the entire last block, including any surplus token. The example times each engine call and excludes the added digest computation. It checks finite logits and hashes every vocabulary entry as little-endian binary32 in committed lane order for the first 65 predictions. The separate text digest covers decoded bytes.

The `base` case enables the Phase 5 projections. The three hybrid cases use output panels sharing an input stage in H14 task lists. QKV splits into 3072 Q outputs followed by 1024 Q, 256 K and 256 V outputs in the next submission. Gate/up interleaves 2048 channels from each matrix in each of four submissions per layer. The hybrids leave context injection, O and down on CPU, as well as whichever projection group is disabled. This changes the offload boundary. There was no full-backbone chain across CPU RoPE, attention, normalization and SwiGLU.

The driver accumulates draft time even on an empty proposal that falls back to a plain step. Its published `draft_ms` divides by 13 speculative steps. The 14 backbone evaluations are visible in the hybrid counts of 140, 280 and 420 for five layers. Synchronous EXEC time includes device work and synchronization. It cannot be attributed entirely to syscall overhead.

The final example also matched IDs and both digests between CPU DFlash2 and plain Nanbeige on the same Fibonacci workload. The `harness_smoke` entries record that correctness check. Compilation overlapped it, so its timings are excluded from the comparisons.
