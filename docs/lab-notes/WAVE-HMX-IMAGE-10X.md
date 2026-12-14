# Klein generation between two Qwen4 turns

14 December 2026 · Snapdragon X Plus 8c (X1P42100) · Linux aarch64 · 32 GiB · 2 GiB CMA · Hexagon v73

## Live HTTP handoff without compiler load

**The four-step request fell from 348.7998 s to 19.4799 s (17.91×).** The same chat process retained 39/39 positions and slept at 0.997 GiB, a 94.26% RSS drop. This is a comparison of individual runs under different background loads. The earlier results used different expert cache sizes and included compilation. The ratio measures observed wall times across the whole pipeline.

| Event | Earlier 4 steps | New 4 steps | Earlier 1 step | New 1 step |
|---|---:|---:|---:|---:|
| Turn one with startup (s) | 26.4114 | 11.1770 | 9.8638 | 9.4182 |
| Background warmup (s) | 12 | 35 | 35 | 35 |
| Initial expert quota out of 256 | 198 | 231 | 241 | 235 |
| Before sleep (GiB) | 14.90 | 17.369 | 18.44 | 17.968 |
| Hibernate (ms) | 1,389.24 | 1,435.01 | 552.05 | 1,143.77 |
| Sleeping RSS (GiB) | 3.44 | 0.997 | 3.88 | 1.110 |
| Image HTTP including hibernation (s) | 348.7998 | 19.4799 | 116.1991 | 13.3742 |
| Wake admission (ms) | — | 1,927.09 | — | 1,888.95 |
| Dense restore within wake (ms) | — | 1,073.74 | — | 1,044.12 |
| Turn two including wake (s) | 18.6312 | 8.1166 | 9.9028 | 5.9541 |
| Reused / live positions | 39/39 | 39/39 | 39/39 | 39/39 |
| Prior tokens recomputed | 0 | 0 | 0 | 0 |
| Benchmark swap (KiB) | 0 | 0 | 0 | 0 |

Turn one had 37 prompt tokens and three generated tokens. The last generated token had not entered the live cache. Both resumed requests reported `resume_src=live`, `cache_n=39`, `prompt_n=23`, and `resume_ms=0`. The latter measures KV resume. Reopening weights and devices is timed separately by the wake admission clock. Pauses for warmup and idle measurement are outside HTTP timings.

| Image components (s) | Four steps | One step |
|---|---:|---:|
| Encoder including placement and packing | 5.436 | 5.429 |
| Transformer load and packing | 3.668 | 3.711 |
| Denoising | 7.950 | 2.132 |
| VAE load | 0.177 | 0.206 |
| Packed decoder and RGB conversion | 0.483 | 0.433 |

Four-step denoising took 2.150, 1.861, 1.855 and 2.084 s. Encoder preparation took 2.425 s and HMX placement took 0.920 s within the respective totals. Both transformer runs placed 28 W8A8 projections. Other costs include process startup, teardown, latent conversions, PNG serialization and HTTP transfer. The four-step PNG matched the build-load run byte for byte.

The one-step request improved 8.69×. Its encoder preparation took 2.436 s and HMX placement took 0.887 s. PNG SHA-256 was `e620c84867d5d42668a1a1ef1ffefff6e9393ea00b158cf697e13f21f98f7b74`. Deep sleep cost 592 ms more than in the earlier one-step test.

## Device handoff and memory

| System CmaFree (KiB) | Earlier 4 steps | New 4 steps | Earlier 1 step | New 1 step |
|---|---:|---:|---:|---:|
| Before chat | 581,400 | 1,778,160 | 1,953,152 | 1,922,432 |
| Turn one complete | 1,408 | 0 | — | 152 |
| Before sleep | 0 | 1,408 | 3,456 | 1,408 |
| Image startup | — | 1,375,616 | — | 1,860,992 |
| Image exited | 544,000 | 1,402,240 | — | 1,867,136 |
| Just before wake | — | 1,402,240 | — | 1,867,136 |
| Turn two complete | 1,408 | 1,408 | — | 1,408 |
| Test shutdown | — | 1,922,432 | — | 1,930,624 |

Both new runs ended above their starting free CMA after chat shutdown. Immediately after the image exited, free CMA exceeded its image-start value but remained below the pre-chat value. The earlier one-step peak during generation was 1,820,032 KiB. Linux can also use CMA pages for movable memory. In both new runs the reserved CMA pool reported 490,336 available pages out of 524,288 throughout, even during active device use. Its allocation and release counters stayed at 42,322 and 8,370. These observations cannot establish complete per-client recovery or a fully free 2 GiB pool.

Peak sampled image RSS was 7,955,436 and 7,954,924 KiB for four and one steps. After wake the chat process used 9,370,456 and 8,689,220 KiB. Over five seconds asleep the chat worker recorded one tick (0.200% of one CPU) and zero ticks (0.000%), respectively. After all benchmarks the restored service returned HTTP 200 on port 8090 and systemd reported zero additional CPU nanoseconds over ten seconds.

## Standalone 512×512

The same seed, prompt and four steps took **22.5335 s** over HTTP on an already listening image server, excluding chat switching. The encoder took 3.205 s, transformer preparation 1.123 s, denoising 16.608 s, VAE load 0.066 s and decoding 1.476 s. The final step recorded 28 HMX calls and 155,083 µs of DSP time. VmHWM was 8,009,416 KiB with zero VmSwap. The decoded PNG showed a red fox framed by snowy trees. SHA-256 was `db1b996b7d7114c0aaa8ab22bb0fb33768cadb75aa77856cb9f6cc262d8173e2`. There was no matching 512×512 reference run.

## Baseline

The [earlier HTTP experiment](V070-CHAT-IMAGE-HIBERNATION.md) took 348.7998 s for four steps and 116.1991 s for one. Those numbers include the chat handoff. No timer breakdown exists for those exact requests.

I repeated the image job on the code at `25f49ec` with stage clocks added. The timer starts before `Job::run` and ends after extracting and writing the PNG. The direct probe bypasses the supervisor. It uses the same three [checkpoint hashes](V070-CHAT-IMAGE-HIBERNATION.md#files), the release profile with fat LTO, eight threads, 256×256, seed 7 and “A red fox in snowy pine trees, watercolor”. The manifest enabled `npu_encoder`. Hexagon handled 24 text projections and the CPU handled 165. The reference transformer ran on CPU. The direct f32 decoder used the default Vulkan auto setting. Compilation overlapped these runs, so the times include contention.

| Reference stage (s) | Four steps | One step |
|---|---:|---:|
| Text encoder including preparation | 21.020 | 43.661 |
| Transformer open and shape checks | 0.046 | 0.063 |
| Denoising including repeated block expansion | 291.604 | 78.272 |
| VAE load | 0.140 | 0.043 |
| VAE decode and RGB conversion | 3.393 | 3.201 |
| Total including teardown and PNG | 316.264 | 125.317 |

The four steps took 61.470, 72.457, 74.745 and 82.931 s. Encoder placement took 0.106 s and 0.141 s inside the respective encoder totals. The reproduced PNG measured 92.62 dB RGB PSNR against the saved four-step PNG. Its SHA-256 was `419d6e68eb001d87625b6839458f524f37d59a2ccc8cf8e96e9aeae6ef41ba46`.

## Execution path

- Strict keeps the reference arithmetic. The relaxed Klein aliases on I8MM pack Q8_0 text projections on CPU except for those already placed on the encoder device. Out-of-range accelerator inputs retain the f32 fallback.
- The encoder closes before the transformer opens. The transformer maps the original GGUF, packs disjoint CPU row groups in the inference pool and places a bounded subset on HMX. Multiple blobs use the existing oxn batch dispatch when supported. The worker drops the source mapping before sampling and reuses the packed weights for all steps. No derived checkpoint persists between requests.
- The VAE selects packed convolutions per decode. The same selection applies to accelerated Ideogram. Its existing HMX windows and SMMLA block path remain separate from Klein. No Ideogram checkpoint was present on the test machine.
- After the exclusive chat worker detaches device callbacks, it releases clean mappings and discards the anonymous dense arena on Linux. The virtual addresses remain valid. Wake checks the original shard identities, rereads the dense tensor ranges and runs the same repacking kernels at the same offsets before reattaching experts. The graph stays asleep if a read fails. KV, draft ring and pending taps remain live.

## First live W8A8 run under build load

Qwen4 ran with a 65,536-token context, 2,048-token ubatch, eight checkpoints, the UD-Q4_K_S model and BF16 DFlash2. Device prefill was on. The initial cache held 202/256 experts per layer. The test used a fresh prefix store with a 256-token minimum. The installed service was stopped with systemd and the test ran in its own `MemorySwapMax=0` scope.

Turn one took 24.6549 s. After 35 s of warmup the supervisor reported 16,219,869,184 → 1,133,051,904 bytes in 1,451.05 ms. Image HTTP took 29.8873 s including hibernation. The encoder took 9.113 s including 2.467 s of preparation. Transformer load and packing took 4.141 s. The four steps took 3.568, 3.271, 3.506 and 3.326 s. VAE load and decode took 0.137 and 1.016 s. Of 80 projections, 28 used W8A8 (805,109,760 bytes) and 52 used SMMLA. The final step recorded 28 device calls and 75,099 µs of DSP time. Peak sampled image RSS was 7,854,004 KiB.

Chat RSS was 1,116,536 KiB after image exit. Idle chat accrued zero ticks in five seconds. Turn two took 21.0618 s with `resume_src=live`, 39 cached positions and 23 suffix tokens. The chat PID survived. All 39 positions present at sleep were reused. The test saw zero swap in the benchmark cgroup and no simultaneous chat and image CDSP ownership. This statement excludes unrelated host processes, including the concurrent compilers.

## Image comparison

The comparison uses decoded 8-bit RGB values for all 196,608 channels at 256×256. PSNR is `10 log10(255² / MSE)`. The CPU-only reference used the strict image alias with `OXE_IMAGE_VULKAN=off`, the same prompt, four steps and seed 7. The first reference run allowed automatic Vulkan decoding. Repeating with Vulkan disabled measured 93.29 dB between the two reference PNGs. The CPU-only run took 401.875 s during workspace tests. It is used for the quality check only.

| Path | PSNR against CPU | PNG SHA-256 |
|---|---:|---|
| CPU strict | reference | `319614bbe1460569cbbbc3e0980e34999da281fe34fcaab4e25395055cf78458` |
| Strict with automatic decoder | 93.29 dB | `baf3ec3a1c3f81de329ba2d0847d46a764accbf6782152e424f1ac4cd50a8428` |
| W8 and SMMLA, packed VAE | 17.55 dB | `4df9e891f823f4a1042e026c445c7cddbcd6f0fbfa1aaedc63327a104302c34a` |
| W8A8 and SMMLA, packed VAE | 16.79 dB | `75ff94eca1159e309d4793eed29fab2669bf63a1cb2120b0f775490b619b56d9` |

The W8 comparison was an image-only pilot with 23 HMX and 57 CPU projections, 18.332 s over HTTP. W8A8 ran 28 HMX and 52 CPU projections. Build contention and different placement prevent ranking those device formats from these timings. Both images retain a clearly outlined red fox and snow-covered pines. The pose, branches and watercolor textures shift. These are lossy aliases and the score covers one prompt.

## Build coverage

Linux aarch64 used the production ggml objects and public FastRPC headers. The default-feature CLI and server also cross-linked as arm64 Mach-O binaries on the Snapdragon using the local macOS SDK, Clang and Rust LLD. No macOS runtime test or Darwin Flash link was performed.

## Reproduction

Use the [Klein registration instructions](../IMAGES.md) with both `npu_encoder` and `npu_dit` true, the aliases `chat` and `klein`, and a dedicated config pointing at this build. The worker must be able to find the matching v73 DSP library and platform shell. Start with the normal service running and no other benchmark using the accelerator.

```sh
cargo build --release --locked -p server -p oxe-cli --features server/flash-npu-device,image-flow/npu-device --bin oxe --bin oxe-server
(
  set -e
  trap 'systemctl --user start oxe.service' EXIT
  systemctl --user stop oxe.service
  systemd-run --user --scope -p MemorySwapMax=0 \
    python3 -I tools/ci/test_chat_image_live.py --warmup 35 --idle 5 --size 256 --steps 4 \
    "$config" chat klein:fast /tmp/fox.png
)
curl --retry 8 --retry-connrefused -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8090/v1/models
```
