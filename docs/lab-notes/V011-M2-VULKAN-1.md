# V011-M2-VULKAN-1 · Apple M2 Linux Vulkan audit

Keep the CPU default. The [V090 split](V090-APPLE-M2-LINUX-BENCH.md) reproduced on all four short GPU trials. Calling the faster backend strict would change the answer. The 4K experiment also hit a thermal stop. No new inference route, cache format or relaxed acceptance rule ships here.

## What changed at prediction 22

Base `0078c40b`, Nanbeige4.3-3B Q6_K (3,722,832,480 bytes), prompt IDs 1024 through 1087, no prefix reuse. The optimized CPU uses KV8 by default. The [resident graph](../../crates/gpu/src/resident.rs) uses packed weights, FP32 prompt operands and FP16 or FP32 KV. The CPU and GPU use different projection and attention arithmetic. The [V090 projection fixture](V090-HYPERION-VULKAN14-M2-LINUX.md) exercises a separate shader.

The [audit](../../crates/vulkan/audit.rs) feeds the CPU winner back to both targets even after a disagreement. Each comparison checks all 166,144 logits for finiteness and computes KL(CPU || GPU) in binary64. The margin is logit(152388) minus logit(297). Positive values favor the CPU winner. The CPU margin was +0.422300. The first row below also reproduced with layer taps disabled.

| GPU configuration | First split | GPU ID at 22 | GPU margin | KL at 22 | Peak KL through 22 |
|---|---:|---:|---:|---:|---:|
| FP16 KV | 22 | 297 | −0.263245 | 0.04787219 | 0.04787219 |
| FP32 KV | 22 | 297 | −0.237123 | 0.04372719 | 0.04372719 |
| FP32 KV + rounded projection inputs | 3 | 2070 | −0.636715 | 0.14649684 | 0.14649684 |
| FP32 KV + rounded attention inputs | 22 | 297 | −0.153095 | 0.03551647 | 0.03551647 |
| FP32 KV + both | 3 | 152388 | +0.250708 | 0.00509150 | 0.01527008 |

The last three rows use the existing diagnostic `round_inputs` shader. Its round-trip to float approximates block quantization. It does not reproduce the entire CPU integer dot product. Both input changes together flip the winner back under teacher forcing, but fail much earlier in the same sequence. FP16 KV alone cannot explain the split. Changing only CPU KV from KV8 to F16 also flips prediction 3 from 764 to 13. Its later free-running logits have a different history.

## Short ABBA runs

Apple M2, Linux ARM64, 16 GiB unified memory, Asahi Vulkan 1.4.363, subgroup 32. Rust 1.99.1 release with LTO disabled and 16 codegen units. A fresh process ran each leg. The CPU pool used cores 7–4 or 7–0 with a 50 µs spin. PP64 includes first forward and first-use pipelines. TG64 times 64 individual calls with the same input IDs, excluding the audit file, winner comparison and KL. The GPU returns a full logit vector. CPU timing stops before copying the row. These are direct backend timings with variable file residency. Neither clocks nor initial temperature were held fixed.

| Leg | Backend | Load s | PP tok/s | TG tok/s | Peak GPU °C | Peak die °C | Max CPU cooling state |
|---|---|---:|---:|---:|---:|---:|---:|
| A1 | CPU 4P | 0.184 | 22.18 | 6.96 | 66.6 | 75.8 | 0 |
| B1 | GPU | 8.764 | 99.81 | 9.12 | 76.8 | 77.8 | 0 |
| B2 | GPU | 7.802 | 99.55 | 9.10 | 77.7 | 77.7 | 0 |
| A2 | CPU 4P | 0.088 | 22.91 | 7.37 | 78.0 | 79.7 | 0 |
| A1 | CPU 8c | 0.013 | 76.34 | 6.98 | 70.7 | 81.0 | 2 |
| B1 | GPU | 10.822 | 97.34 | 9.06 | 81.1 | 81.7 | 0 |
| B2 | GPU | 10.046 | 94.89 | 9.15 | 79.5 | 79.5 | 0 |
| A2 | CPU 8c | 0.065 | 31.01 | 6.97 | 78.9 | 80.9 | 3 |

Both CPU repeats matched their respective first runs byte for byte. Each GPU run reached peak KL 0.05467565 over 65 predictions. The GPU issued 65 submissions and created 28 pipelines. One host fence and full-logit readback remain per step. Logical buffer size was 4,439,117,700 bytes (4.13 GiB). Peak scope charge across these eight legs was 6,075,056,128 bytes. Scope charge can include file pages and overlaps GPU memory.

## Long prompt and memory limits

A disposable build raised the fixed context from 2,560 to 4,096 and used a pipeline cache. CPU 4P took 125.326 s for 4,096 IDs with 64-row prefill batches (32.68 tok/s). Peak die temperature was 87.488 °C and CPU cooling reached state 5. The first GPU leg started at 71.152 °C GPU and 85.291 °C die. The monitor sent SIGTERM at 95.509 °C GPU, before completion, with peak scope charge 5,728,370,688 bytes. The next scope immediately stopped at 95.393 °C before doing useful work. Subsequent trials waited for cooldown. No 4K ABBA result or sustained GPU speed claim follows from these samples.

MiniCPM5-15B-A2.5B Q4_K_M alone is 9,115,883,936 bytes. The reported heap was 8,201,961,472 bytes. Available system memory at preflight was about 6.5 GiB before the 1,536 MiB reserve. Full residency failed admission on this host. Streaming would measure a different workload.

## Independent reference and localization

The original-GGUF FP32 engine also chose **297**. It used sequential one-row steps, dequantized source rows and shadow FP32 KV. Its first 21 winners matched the optimized CPU. At 22 the margin was −0.23691750 and KL(optimized CPU || FP32) was 0.04369634. GPU with FP32 KV matched all 22 reference winners and reached peak KL(FP32 || GPU) of about 1e−8. With FP16 KV all 22 winners still matched and peak KL was 0.00010088. These short comparisons cannot establish long-form parity. The original-weight run took 160.11 s for the prompt and 52.42 s for 21 steps. It shared the machine with build work and serves only as a numerical reference.

For the optimized CPU and FP16-KV GPU, three runs captured the residual after every unrolled layer on the last shared input. Selected maximum absolute differences were 0.058516 at layer 0, 0.356773 at 15, 2.179932 at 21, 0.801138 at 22, 0.439474 at 31, 2.249516 at 42 and 12.154541 at 43. Layer 21 precedes the inter-loop normalization. These are raw hidden values. The initial FP32 trace read an unused decode tap buffer and was discarded. The audit reads prefill taps for FP32 because its step delegates to one-row prefill. A fresh two-prediction check with ID 1024 and one feedback step matched both winners and had maximum absolute residual difference 0.00002289 over layers 0–15 against FP32-KV GPU.

A separate single-step probe at position zero (ID 1024) used CPU tracing and a disposable GPU scratch snapshot after the first attention output projection. At zero, RoPE is the identity. The Q, K and V tensors in block zero of this Q6_K file are **Q8_0**. Optimized and reference CPU normalization outputs matched exactly. The table shows maximum absolute differences from the FP32-KV GPU. A dash means no corresponding CPU trace.

| Layer 0 value | Optimized CPU | Original-weight FP32 |
|---|---:|---:|
| Embedding | 0 | — |
| Attention RMSNorm | 2.38e−7 | 2.38e−7 |
| Q | 0.0177938 | 1.91e−6 |
| K | — | 1.91e−6 |
| V | 0.0068852 | 4.77e−7 |
| Attention output before projection | 0.0095675 | — |
| Attention residual | 0.0312943 | 1.91e−6 |

The `projection` check holds the CPU RMSNorm result fixed and replays all 6,144 Q rows and 1,024 V rows from the original GGUF. Quantizing that input to Q8_0 and using the generic Q8_0 dot reproduced every optimized CPU value exactly. Dequantizing the same weights and multiplying by the unrounded input in binary64 gave maximum errors of 0.017794085 and 0.006885260 against optimized CPU. This identifies the first substantial source of drift as CPU activation quantization at Q projection, before RoPE or KV storage. The 22-step comparison and rounding ablations implicate accumulated quantization differences. They do not assign the entire final margin to one projection or establish a Vulkan driver defect. Forcing ID 152388 or patching one shader to chase that ID would contradict the FP32 reference.

## Cache and synchronization

A private build of the standalone control used one Vulkan pipeline cache for all compute pipelines, saved its data after the last fence and supplied it at the next process start on the same device. Both trials used the 4,096-position allocation, 64 prompt IDs, 21 teacher-forced steps and taps 0–15. The empty cache produced 589,214 bytes. The second process loaded 589,214 bytes and returned the same size. Both made 44 pipelines and 22 submissions, used 4,715,947,908 logical bytes and split at 22. Load / first forward were 11.583 / 0.693 s and 8.783 / 0.660 s. Peak GPU temperatures were 78.376 and 77.499 °C. This pair does not isolate driver compilation time or demonstrate a cache speedup. The backend creates pipelines lazily after loading the weights. The startup goal already fails before the first pipeline request.

The disposable changes to context size, tracing and pipeline creation were discarded. The resident device, command recording, scratch layout and emitter live in the GPU crate outside this change's file scope. The Vulkan qualification device builds separate fixture pipelines. Caching those would have no effect on model startup. No per-token synchronization or allocation reduction is claimed.

## DFlash2 and thermal stops

The disposable Wave 5 driver used the [resident example](../../crates/model/examples/resident.rs) prompt manifest and framing with the v0.5.18 source, static hot-vocabulary Q4_K_M draft, SAM minimum match six, up to seven proposals and a 128-token limit including the prompt winner. Prompt lengths were 54 for prose, 65 for code and 1,066 for edit. CPU used Engine verification, committed only consumed lanes and restored the prompt snapshot for warm edit. GPU used packed FP16 KV and the same greedy verifier for all widths, rewinding KV to the prompt for warm edit. The four-core draft ran alongside the GPU. CPU targets used the indicated team for both draft and verification. Timings include full-logit handling, committed-logit hashing and draft feature updates. Warm edit measures generation from the same prompt with a rewound draft, without a second prefill.

Initial runs used batches up to 512. CPU 4P reached 7.83 / 10.46 / 13.44 / 13.92 tok/s on prose, code, cold edit and warm edit. It peaked at 94.776 °C die with CPU cooling state 8. Unit tests ran during part of this first CPU leg. GPU reached 7.28 / 6.66 tok/s on prose and code, then tripped the 95 °C guard during edit prefill. The triggering sample was 97.264 °C and the exit sample 99.419 °C. CPU 8c reached 7.51 / 8.41 / 10.34 / 10.05 tok/s with peak die 95.107 °C and cooling state 7. GPU admission initially fell short by 32,837,508 bytes. After resources freed up, a retry with cooldown between cases reached 7.17 / 6.66 tok/s on prose and code. It tripped a lower 92 °C GPU stop in edit prefill at 94.166 °C, with 95.002 °C sampled on exit. Neither initial ABBA block completed. Both GPU trials produced a different prose ID digest and the same code ID digest as CPU. The code logit digests differed.

### Temperature-controlled comparison

For another comparison, both targets used prompt batches of at most 64 rows, then multiples of eight and the short remainder. The first GPU attempt in this schedule reached 7.28 / 6.67 / 8.48 tok/s, matching CPU cold edit IDs. The 92 °C stop fired at 92.025 °C in warm edit. The next two GPU legs added a two-second pause before a verification block whenever the die reading exceeded 83 °C. Both waited for die temperature at or below 69 °C before each case, after each 128 edit prompt rows and before warm edit. Within-prompt and within-decode waits count against throughput. These deliberately paced trials measure the cost of staying below the stop threshold on this host.

The six completed legs form two nested ABBA comparisons sharing the GPU pair. The interrupted GPU leg above occurred between the first CPU pair and the completed GPU pair. All output lengths were 128. The first three rates are whole-prompt prefill. The following four are decode over 127 new predictions. All rates are tok/s.

| Target | PP prose | PP code | PP edit | Prose | Code | Cold edit | Warm edit | GPU °C peak | Die °C peak | Cooling state |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4P A1 | 18.25 | 47.29 | 42.61 | 10.16 | 10.54 | 13.42 | 14.90 | 78.58 | 93.49 | 7 |
| 8c A1 | 57.25 | 66.35 | 63.43 | 8.00 | 7.53 | 11.40 | 12.50 | 78.50 | 93.66 | 7 |
| GPU B1 | 42.50 | 84.78 | 34.98 | 4.96 | 4.07 | 5.04 | 5.95 | 87.34 | 87.41 | 3 |
| GPU B2 | 42.36 | 84.78 | 30.86 | 4.56 | 4.07 | 5.50 | 5.85 | 86.21 | 86.21 | 3 |
| 8c A2 | 18.89 | 65.66 | 56.43 | 8.37 | 8.22 | 11.18 | 12.51 | 77.38 | 92.99 | 7 |
| 4P A2 | 40.61 | 44.16 | 43.55 | 10.14 | 9.94 | 13.62 | 14.92 | 79.50 | 94.69 | 7 |

The CPU repeats matched each other and the GPU repeats matched each other on both emitted IDs and committed logits. Across targets the prose ID digests differed (CPU `1cb1375971`, GPU `b236b0e331`). Code matched (`b2e1a23dee`), as did both edit cases (`9eff3c6e01`). These are SHA-256 prefixes over little-endian u32 IDs. All cross-target logit digests differed. No sustained thermal or strict speed gate passed.

## Reproduction

Use a private disk-backed directory for the build and row files. The audit refuses to overwrite an existing reference. It checks the source model digest, prompt length, decode count, tap window and exact file length on replay. CPU modes write the reference, GPU modes read it. The output reports differences for diagnosis. A successful exit alone does not certify parity.

```sh
export CARGO_TARGET_DIR="$LAB/build" TMPDIR="$LAB"
cargo build --locked --release -p model --example vulkan_llm \
  --features llm-vulkan,resident,f32-reference
bin="$CARGO_TARGET_DIR/release/examples/vulkan_llm"
trial() {
  systemd-run --quiet --user --scope -p MemorySwapMax=0 -p MemoryMax=7G \
    "$bin" audit "$NANBEIGE" "$@"
}
trial projection
trial cpu4 "$LAB/reference" 64 21 0
for mode in half full act attn both; do
  trial "$mode" "$LAB/reference" 64 21 0
done
trial fp32 "$LAB/original" 64 21 0
trial full "$LAB/original" 64 21 0
trial half "$LAB/original" 64 21 0
```

Use `cpu8` for eight cores and `cpu16` for the four-core F16 KV control. Tap start 0, 16 or 32 selects up to 16 consecutive post-FFN residuals at the last input. Use 44 to disable taps. For each short ABBA block use 64 steps, taps disabled and a different output file for the second CPU leg. The short timings used a standalone build of the same loop before adding the file header. No CPU and GPU weight arenas coexist. The diagnostic modes use isolated engines and do not load or save prefix state.

The measurement wrapper checked the scope's `memory.swap.max` before launch and sampled `memory.swap.current`, six GPU temperature sensors, SoC die and both CPU cooling states every 100 ms. It checked `memory.swap.peak` before leaving the scope. Host swap was disabled. All measured scopes recorded **0 B** peak swap. The scope commands above require separate thermal monitoring. Initial stops were 95 °C GPU or 99 °C die. Sensor updates can lag the polling interval. CPU cooling states do not establish GPU clock rates. Memory preflight rejected some attempts during build activity. Retried measurements retained the full system reserve.

## Checks

Rust 1.100.1 passed `cargo fmt --check` and `cargo clippy --locked -p model --all-targets --features resident,llm-vulkan,f32-reference -- -D warnings`. The older 1.99.1 Clippy reported existing range-loop and lint expectation differences. Model library tests passed 368 with 18 ignored. The audit example passed three tests and environment documentation passed two. The standalone build passed with its standard fresh release target. Its thin-LTO link requires bitcode, which the timing build omitted. The tracked-tree scan found no secrets or SDK material.
