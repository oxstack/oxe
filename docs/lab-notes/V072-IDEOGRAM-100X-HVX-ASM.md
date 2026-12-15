# Ideogram 4.6 on Snapdragon X Elite

The six-step turbo job took **47.06 s** with legible outlined “OXE” lettering, down 12.8% from 53.97 s. The eight-step fast job took **67.02 s**, down 14.2% from 78.07 s. One case per mode cannot establish quality across prompts. These are preview measurements against a historical control.

**The speed threshold and the sharpness threshold diverged.** The three-step turbo preview took **19.94 s (107.52×)** and **20.18 s (106.26×)** in two runs, with identical PNGs. It kept only 416 of 1024 output patches after the first evaluation, plus the conditioning prefix. The first block still sees every patch. I could read OXE, but the O and E had displaced outlines. Use the six-step image as the lettering comparison. Reducing the step count and active patches accounts for most of the speedup. The sharpness gate remains open.

## Stage times in seconds

| Stage | Strict | v0.7.1 fast | v0.7.1 turbo | Fast | Turbo | 5 steps | 4 steps | 3 steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Steps | — | 8 | 6 | 8 | 6 | 5 | 4 | 3 |
| Text encoder | — | 2.710 | 2.780 | 2.737 | 2.684 | 2.698 | 2.838 | 2.718 |
| DiT total | — | 74.200 | 50.140 | 63.261 | 43.363 | 35.352 | 27.733 | 16.180 |
| ↳ Placement | — | 1.750 | 1.330 | 4.706 | 3.528 | 2.957 | 2.368 | 1.784 |
| ↳ Input staging | — | 1.600 | 1.070 | 0.719 | 0.487 | 0.412 | 0.327 | 0.204 |
| ↳ HMX | — | 38.060 | 25.320 | 39.360 | 26.475 | 21.456 | 17.025 | 9.479 |
| ↳ Attention | — | 21.920 | 13.920 | 12.205 | 8.325 | 6.520 | 4.951 | 2.628 |
| ↳ Remaining DiT | — | 10.870 | 8.500 | 6.271 | 4.548 | 4.007 | 3.062 | 2.086 |
| VAE | — | 1.150 | 1.060 | 1.017 | 1.010 | 1.007 | 1.056 | 1.038 |
| Total | 2144.000 | 78.070 | 53.970 | 67.019 | 47.061 | 39.061 | 31.630 | 19.940 |
| Speedup vs strict | 1.0000× | 27.4625× | 39.7258× | 31.9907× | 45.5582× | 54.8883× | 67.7836× | 107.5216× |
| Peak RSS GiB | — | 2.000 | 2.100 | 1.957 | 2.037 | 1.923 | 2.039 | 2.063 |
| Swap bytes | — | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Reading the images

The eight-step image shows three distinct black outlined letters on a white card. The six-step image has heavier distressed borders. The O has a clear counter, the X is separated from its neighbors and the E has three arms. The PNG hashes matched an earlier two-stage DSP experiment that still returned the SwiGLU output to the host. This check covers the two tested images and does not establish strict equivalence.

The energy cap experiment kept the 256 highest velocity-energy patches after each step, without the usual extra refreshes. Its 21.4368 s barely crossed 100× but the O was doubled and the diagonal strokes smeared. Selecting 224 patches by local contrast of the predicted endpoint and refreshing each step took 21.2932 s. It broke both outer letters. A rotating spatial grid and a one-per-2×2 energy mask also failed. These experimental masks are excluded from default routing.

The four- and five-step early RAS runs started pruning after the first step, retaining the top quarter plus all patches passing the existing change threshold. Both read OXE. The four-step letters were uneven, and the five-step image had stronger outlines. Reactivation limited pruning to 861 and 935 patches in total.

## What ran

Based on `bbdb118`, Linux aarch64 on Snapdragon X Elite with a locally built Open-LLVM v73 skeleton. No installed skeleton changes. The [previous measurements](V071-DENSE-W4A8.md) include the historical strict wall time. There is no corresponding strict stage trace. Each new column shows a single fresh-process image-flow job, with the packed cache warm, a 23 GiB memory limit and swap disabled. The prompt was “A letterpress card reading OXE”, 512×512, seed 7. The transformer used W4A8 group 128 and the encoder used group 64. No embedding or output reuse. Time starts immediately before the image job runner and ends when it returns. File export is outside this interval.

The arrow-marked rows divide DiT wall seconds. Placement includes waiting for prefetched records, cache validation, interleaving, mapping and starting the next prefetch. Input staging includes tile conversion. HMX includes host submission, DSP execution and synchronization. Remaining DiT is subtraction and includes readback, norms, rotary transforms and residual work. Setup, teardown and PNG response overhead explain small differences between stage sums and total. Peak RSS is process VmHWM and excludes a separate accounting of allocated CMA. The [machine-readable results](V072-IDEOGRAM-100X-HVX-ASM.json) include PNG and skeleton hashes.

## CPU attention and Adreno

Four adjacent queries share each key vector and each 16-channel value panel. Fixed-size Rust `mul_add` loops compiled to NEON vector FMLA on Oryon. The full head stays in bounded scratch, with 16 vector accumulators in the inner loop. The code retains the previous score reduction, scalar exponential, running maxima, f64 softmax mass and value update order. The original loop covers tails, uneven pruning decisions, grids over 8192 keys and strict mode.

The `shared_query_panels_match_single_rows` test uses 11 synthetic queries, 256 channels and 65, 1044, 8191, 8192 and 8193 keys, with an asymmetric skip. Seven overlapping rows matched the original single-row relaxed path bit for bit. Against the strict FP32 path the largest absolute error was 4.77e-7 and largest relative RMSE was 1.28e-7. At 1044 they were 2.98e-7 and 1.25e-7. These are attention checks only.

An experimental Vulkan FP32 shader used one 128-lane subgroup per four queries per head, two channels per lane, subgroupAdd and online softmax. At 1044 rows and 18 heads the first dispatch took 189.49 ms and three warm dispatches took 143.78, 142.23 and 147.76 ms including input copy and output readback. Three sampled head rows differed from a scalar reference by at most 1.79e-6. This exploratory run shared the machine with other work. It gave no reason to route to Adreno. The shader was only a local probe.

## DSP and scheduling

Command 18 already supports packed W4 and SwiGLU. Interleave gate and up records inside each K group and submit the paired projection and down projection in one batch. On the final group the HVX worker converts four rows of gate and up, applies Q15 sigmoid and both half-rounded multiplies before storing the output. The intermediate uses a private FP16 activation buffer. It still crosses DSP DDR at this size. The CPU no longer reads and repacks it. The Open-LLVM audit checked 100 T0 symbols with zero HVX violations. Emu compares the packed batch with separate projections, including a 33-row tail and multiple K groups.

At six steps with no accepted forecasts, 204 blocks need 612 host submissions instead of 1020. Of these, 204 are two-command batches. The next QKV cache read can overlap the current FFN. Attention in a block depends on the QKV result, and the next block depends on the projected residual. A split-query pipeline would need all keys and values first. The largest remaining cost is still HMX. Fewer host submissions alone did not reduce HMX wall time.

The encoder already uses W4A8. A repeated prompt could reuse the 53,248 floats per token, but at 2048 tokens one entry is 416 MiB. No prompt-derived cache was added. Reuse would require bounded private storage keyed by model, tokenizer, framing, backend and precision. Qwen4 and MiniCPM5 prefill require strict arithmetic. This symmetric image quantization and approximate sigmoid cannot qualify them, so there is no LLM dispatch change or measured LLM gain.

## Reproduce the comparison

Use a release build with the image-flow NPU device feature on Snapdragon X Elite. Build the v73 skeleton with the repository's Open-LLVM script into a separate temporary directory. Put it first in the test process's `DSP_LIBRARY_PATH` and retain the platform search directory. Enable attended execution, choose W4A8 in the image manifest, set `OXE_IDEOGRAM_CACHE` to a private directory and populate the cache before timing. Set `OXE_IDEOGRAM_SWIGLU=1`. Only use the accelerated result when the device advertises batch, dense W4 and SwiGLU and the packed gate, up and down records are available. Cold or invalid entries fall back to separate projections and may change the image.

For the standard columns request fast or turbo without a step override. For the short columns set `OXE_IDEOGRAM_EARLY_RAS=1` and explicitly request three, four or five turbo steps. Use the same 512×512 text-only input for every comparison. Both switches default off. Strict keeps its existing arithmetic and schedule.

The table uses temporary host timers around the encoder, denoiser, decoder, `online_rows`, weight placement, activation packing and synchronous device calls. Count projection timers only inside the denoiser. For the two-command FFN count the whole batch once. Timers include queue waits. Do not add stage timers to the end-to-end total.
