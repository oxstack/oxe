# v0.8.0 Track 4 · Packed resident Vulkan on Apple M2 Linux

**All 15 paired comparisons matched** on greedy IDs and every committed logit bit. The packed draft path accelerated both edit cases versus plain resident decode but lost on summary, prose and code. The 20 tok/s prose and 150–200 tok/s prompt goals remain open. Keep this configuration experimental.

[Raw measurements](V080-M2-VULKAN-RESIDENT-SPEC.json) from [the measured build](https://github.com/oxstack/oxe/commit/2ef652bab22516716caeaaf9671d9bf025ecfc75), based on [8f3a8b6](https://github.com/oxstack/oxe/commit/8f3a8b62027a07cf38b3f7e1625b935b73117cbd). The private example leaves CPU defaults, server routing, sampled decoding and persisted caches unchanged.

## Wave 5 medians

Nanbeige4.3-3B Q6_K, 44 target layers, packed 212-byte Q6_K blocks, FP32 prompt projections and FP16 KV. The draft uses DFlash2 Q4_K_M with a static hot vocabulary on four performance CPU cores and a request-local suffix automaton. All target verification runs on the GPU.

| Case | New / reused / out | Plain PP | Spec PP | Plain TG | Spec TG | Matched |
|---|---:|---:|---:|---:|---:|---:|
| prefill2k | 2414 / 0 / 64 | 73.99 | 72.53 | 6.06 | 5.71 | 3/3 |
| prose | 54 / 0 / 128 | 43.66 | 43.05 | 9.06 | 7.21 | 3/3 |
| code | 65 / 0 / 160 | 87.51 | 86.01 | 9.00 | 6.43 | 3/3 |
| edit_cold | 1066 / 0 / 192 | 86.37 | 84.60 | 7.41 | 10.35 | 3/3 |
| edit_warm | 0 / 1066 / 192 | — | — | 7.41 | 11.39 | 3/3 |

Rates are tok/s. Each column is the median of three runs in one process. Each pass runs the summary, prose, code and edit prompts, plain then speculative within each case. Each cold request starts at logical position zero. Warm edit rewinds to the 1,066-token prompt and reuses the first prediction. The SAM starts again from the prompt. No OS cache flush. Both variants capture taps. Speculative prefill includes draft feature ingestion. PP includes the first prediction. TG counts the remaining emitted predictions divided by elapsed decode time, including draft, GPU submissions, rejected work, tap updates, full-vocabulary readback, argmax and SHA-256. Prompt setup, model opening and the preliminary probe are outside these timers. First use of a new pipeline in a timed request counts.

The [v0.7.2 CPU server measurements](https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md) used 16,384 context and reported 52.58 PP for the summary, 12.52 TG for prose and 32.12 TG for warm edit. The same report's llama.cpp Honeykrisp Vulkan probe measured 63.46 PP and 9.48 TG on **54-token prose** with 128 output tokens. These historical comparisons have different timing boundaries, cache sizes and host conditions. The 63.46 figure does not describe a 2,414-token summary.

## What the gate covers

The input comes from the [Wave 5 prompt manifest](V070-APPLE-M4-PRO-VS-LLAMACPP.json) and the v0.5.18 source below. The example verifies all four user-content SHA-256 hashes and token counts, using Nanbeige single-user chat framing with thinking disabled. It partitions the prompt into batches of at most 512, preferring multiples of 64, then 8, then the final remainder. A short tail no longer forces hundreds of prompt rows through single-row dots.

Greedy steps and multi-row verification share the same K traversal, per-strip scaling, subgroup reduction and sequential per-key softmax. Packed projections share weight strips across four or two rows when divisible, otherwise use independent rows. Width eight dispatches two groups of four. The prompt-only cooperative and four-query attention paths stay out of greedy verification. The reduction tree still depends on the driver. Repeat the gate for a new driver or device.

The target consumes the pending anchor plus up to seven proposals. SAM gets the first attempt with minimum match six and minimum continuation two. DFlash2 supplies misses. The first mismatch emits the target correction. Only consumed inputs enter SAM and draft feature history. The target truncates at that same position. The next winner remains pending. A full match carries the bonus winner. The example rejects nonfinite logits and stops on EOG. The JSON histogram bins count blocks committing one through eight inputs and `sam` counts SAM hits.

The replay hashes all emitted token IDs as little-endian u32 and all committed full-vocabulary logits as little-endian binary32, including the first prediction and excluding rejected rows. It also compares every logit bit for forced widths 2–8 after the same 256-token prompt and perturbs the last input to test causality. The comparison is within one resident backend. It establishes neither cross-backend numerical quality nor sampled parity. No independent FP32 or llama.cpp full-logit reference was collected. These are audit timings with host-side winner selection. No ID-only performance claim.

## Memory and cooperative matrices

Apple M2 G14G B0, 16 GiB unified memory, Linux aarch64. `vulkaninfo` reported API 1.4.363, driver 26.2.99, Borealis, Mesa 26.3.0-devel (git-2ca4e495d9), derived from Honeykrisp. The CPU performance cluster used the performance governor. The desktop was active and host swap was already in use. No clock or thermal normalization.

The live Vulkan query qualified compute subgroup 32, non-saturating 8×8×8 FP32×FP32→FP32 and FP16×FP16→FP32 with shaderFloat16. The FP16 variant converts A and B cooperative fragments in registers after loading from FP32 storage. B still uses a shared staging tile. The driver owns the lane layout. Both variants keep FP32 accumulators.

On IDs 1024–1279 with a fresh logical prefix, the three-pass median was **104.11 tok/s** for FP32 operands and **91.75 tok/s** for FP16 operands. The [earlier FP32 KV experiment](https://github.com/oxstack/oxe/blob/33511fcffa9341e0fbccea7355b040adaeef5be0/docs/lab-notes/V072-M2-LINUX-HONEYKRISP-VULKAN.md) measured 104.89 tok/s. FP16 operands passed the forced-width tests and produced the same first ID (152369). Only the faster FP32 operand configuration ran the full Wave 5 suite. No claim of cross-format logit equivalence.

FP16 KV uses one aligned word per pair after rotating K, with V unrotated. At 2,560 tokens × 44 layers × 2 planes × 8 heads × 128 channels, this takes 440 MiB versus 880 MiB FP32. Logical GPU buffers total 4,439,117,700 bytes. These overlap process memory on unified RAM.

For the Wave 5 run the peak sampled process RSS was 6.23 GiB and the cgroup peak was 6.14 GiB. The process recorded 44,034 major faults. Both the Wave 5 and FP16 probe processes reported 0 B VmSwap. Both scopes recorded 0 B peak swap and zero OOM events with MemorySwapMax=0. The SoC die sensor reached at least 101.9 °C during spot checks. The observations describe sustained load on this host, without a controlled cold start.

## Reproduction

Use a local target and matching draft. Build with rustc 1.99.1 and run each measurement in its own no-swap scope. Capture stdout as JSON Lines. For memory receipts, sample process VmHWM, VmSwap and cumulative major faults every 100 ms and read the scope's memory.peak, memory.swap.peak and memory.events before it exits.

```sh
git show v0.5.18:crates/server/src/workspace_sam.rs > wave-source.rs
cargo build --locked --release -p model --features resident --example resident
bin=target/release/examples/resident
systemd-run --user --scope -p MemorySwapMax=0 "$bin" "$TARGET" packed-half "$DRAFT" wave-source.rs probe-only
systemd-run --user --scope -p MemorySwapMax=0 "$bin" "$TARGET" packed-spec "$DRAFT" wave-source.rs
```

## Validation

After the measured run, [55372b0](https://github.com/oxstack/oxe/commit/55372b09d64ef80438970e0c88cea7828eb7fff7) factored the draft embedding callback, used fixed-size slice iteration and added a half-KV guard and rollback test. The full-model `packed-spec` probe with `probe-only` on that build passed widths 2–8 under `VK_LAYER_KHRONOS_validation` with no validation errors, a 104.06 tok/s median on 256 IDs and 0 B peak scope swap. The memory preflight declined earlier attempts until the host had enough available RAM for the buffers plus the 1,536 MiB reserve. This additional probe is separate from the Wave 5 medians.

The package tests for `oxe-gpu` and `model` passed, as did the environment documentation checks. All ten GPU JIT tests passed with hardware tests included, covering SPIR-V validation, one-hot cooperative products, cache rewinds, last-pair addressing and guard bytes. Formatting and Clippy passed with the CI toolchain (Rust 1.100.1).
