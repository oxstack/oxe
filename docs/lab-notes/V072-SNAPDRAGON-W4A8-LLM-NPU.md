# Snapdragon X Elite W4A8 experiments

Preview on Linux aarch64, Snapdragon X Elite 12-core, 32 GiB shared RAM, 2 GiB CMA, Hexagon v73. Based on `b83ddeb` with the image and HVX work from [65efe46](https://github.com/oxstack/oxe/commit/65efe46). [Raw three-pass receipts](V072-SNAPDRAGON-W4A8-LLM-NPU.json) include the exact model filenames, file sizes and skeleton SHA-256.

## Decision

Keep only the repeated-prompt embedding cache behind `OXE_IDEOGRAM_EMBEDDINGS=1`. With the original attention schedule, the median five-step image took 48.14 s with cached embeddings and 50.43 s without. No new default passed every gate. Cold file hashing adds work and the cache holds up to 26 MiB while idle.

We removed the W4A8 LLM experiments after the gates failed. Both dense W4 group sizes changed prompt logits. The target verifier preserved the greedy sequences in the draft experiments. That result covers these prompts, weights and greedy schedules only. It says nothing about sampled acceptance, different prompt lengths or cache replay.

## Prompt prefill

Three-pass medians in tokens per second. The last column counts final logits whose FP32 bits differ from CPU for each of the two group sizes.

| Target | CPU | W4 group 128 | W4 group 64 | Changed logits |
|---|---:|---:|---:|---:|
| MiniCPM5-15B-A2.5B Q4_K_M | 362.15 | 416.40 | 349.63 | 130,560 / 130,560 |
| Qwen4-35B-A3B UD-Q4_K_S | 265.75 | 345.56 | 291.02 | 248,320 / 248,320 |

Group 128 improved throughput by 15.0% and 30.0% respectively. Both fell short of the requested rates. MiniCPM5 returned ID 1 and Qwen4 returned ID 2708 on all passes. Neither result establishes greedy parity on other prompts or the rest of a generation.

The control is plain CPU prefill. Each pass resets the engine and processes 512 tokens with eight threads. MiniCPM5 repeats a fixed 32-ID sequence. Qwen4 repeats the framed prose prompt and takes the first 512 IDs. The repeated prompt favors a predictable continuation. Even identical winners on these probes provide weak evidence of general agreement. Hashes cover the entire final vocabulary as little-endian FP32 bits. A single different bit fails the zero-ULP gate.

MiniCPM5 occupied 450.56 MiB for group 128 and 500.62 MiB for group 64. The Qwen4 placement budget was 768 MiB. The two configurations placed 140 and 87 linears respectively, including the W8 projections needed for existing chains. Qwen4 used its 18.06 GiB CPU expert arena with all 40 layers warm and 256/256 expert quota. The first pass is included in every median. MiniCPM5's first CPU prefill took 3.46 s against 1.41 s for both later passes.

The test engines use one device session. Dense linears use symmetric scales per output channel and K group with INT8 activations. Routed MoE runs on CPU. Other existing accelerator operations, including attention where eligible, remain enabled. Unplaced projections fall back to CPU. This measures whole prompt schedules and cannot attribute every logit difference to weight quantization alone. No state or prefix store is opened. Production prompt selection stays unchanged in strict, fast and turbo modes. There is no automatic W4 routing.

A 32-output record at group 128 uses 2,048 nibble bytes and 256 metadata bytes. W8A8 with the same group uses 4,096 plus 256. The packed reduction is 47.1%, or 1.89 times as many such records per byte. At group 64 the ratio is 1.80. Actual placement depends on shape, slot limits, non-W4 weights and fragmentation. Occupied packed bytes are separate from allocated slabs, process RSS and total system memory.

## Verified drafting

Three-pass medians. Acceptance is the median of the three per-pass ratios. The draft time is the mean per step within each pass, using neural steps for Qwen4. Qwen4 resets the target between prompts and reuses the loaded drafter. MiniCPM5 creates a fresh drafter each time. Short repeated prompts and adaptive trees limit generalization.

| Target | Draft | Decode tok/s | Draft ms | Acceptance | Packed device MiB |
|---|---|---:|---:|---:|---:|
| MiniCPM5 | Plain CPU | 61.23 | — | — | — |
| MiniCPM5 | DSpark CPU | 131.34 | 4.03 | 96.49% | — |
| MiniCPM5 | DSpark W4A8 | 88.89 | 12.46 | 67.50% | 196.88 |
| Qwen4 | Plain CPU | 28.87 | — | — | — |
| Qwen4 | DFlash2 CPU | 74.46 | 9.02 | 73.33% | — |
| Qwen4 | DFlash2 W4A8 | 54.23 | 45.37 | 72.00% | 140.62 |

All 18 sequences per target were byte-identical across both memory settings. W4A8 missed the one-percentage-point acceptance goal on both. The Qwen4 synthetic-tap probe also lost, at 39.40 ms/block versus 3.27 on CPU. Neither drafter showed a latency advantage to pursue with overlap. We did not implement asynchronous drafting or on-device RMSNorm. With the VTCM flag on, cgroup peaks were 10.38 GiB for MiniCPM5 and 21.72 GiB for Qwen4 with zero swap.

The CPU control uses Q4_K drafts. The device variant keeps the five-layer backbone packed in a single session. QKV shares a projection. Attention, residuals and norms still run on Oryon. The output projection costs another submission. Gate and up tiles alternate within each K group, and HVX applies SwiGLU in the last group's combine. The down projection follows inside that batch. This leaves three submissions per layer, fifteen per block before any feature injection. The CPU dependencies between these stages prevent combining the whole layer with the current command set.

`OXN_WAVE18_FFN=1` requests a private VTCM intermediate on supported two-command batches. The descriptor must match the intermediate's slot, offset, shape and layout. The 32-row DSpark and DFlash2 edges need 512 and 384 KiB respectively. The graph still allocates staging space. The benchmark does not measure on-chip bandwidth. The first synthetic DFlash2 trial encountered non-finite FFN results and fell back 40 times in 20 blocks. Scaling only the linear up branch by 1/16 before packing and multiplying the result by 16 after down gives the FP16 product more headroom without scaling the sigmoid input. The final tests reject non-finite fallbacks.

Each decode starts with a CPU prompt and generates 64 IDs including the prompt winner. The timed interval covers the next 63 tokens. SHA-256 covers all 64 little-endian u32 IDs. The same CPU target checks both drafters. Acceptance uses the driver's accepted and drafted counters, including any last partially consumed step. Adaptive scheduling can change these counts. Separate Qwen4 synthetic-tap timings cover 20 blocks per pass after a 20-block warmup. They omit target verification.

### Memory placement control

We ran the same test executables again with `OXN_WAVE18_FFN=0`. The control below uses DDR. With the flag set to 1 above, the backend can request VTCM for eligible FFN batches. These are requested placements. The harness did not trace individual on-chip transactions.

| Target | Draft | Decode tok/s | Draft ms | Acceptance |
|---|---|---:|---:|---:|
| MiniCPM5 | Plain CPU | 58.09 | — | — |
| MiniCPM5 | DSpark CPU | 127.79 | 4.04 | 96.49% |
| MiniCPM5 | DSpark W4A8 | 76.61 | 12.40 | 67.07% |
| Qwen4 | Plain CPU | 29.10 | — | — |
| Qwen4 | DFlash2 CPU | 71.81 | 9.30 | 82.81% |
| Qwen4 | DFlash2 W4A8 | 52.42 | 45.45 | 72.00% |

The DDR controls reached 9.2 and 22.2 GiB with zero swap. Both CPU and W4 speculation show run-to-run variability in the number of proposed tokens. The throughput losses are large in both trials. Final prompt logit hashes repeated in both placements, including the failed W4 groups.

Each LLM test executable ran the CPU and W4 group or draft alternatives in a single process. Only the placement control changed between processes. We kept W4 prompt prefill out of strict decode combinations because it failed the first bitwise gate. No separate fast or turbo LLM, sampled or live Nanbeige runs were made. The host lacked Nanbeige weights.

## Ideogram 4.6

The 512×512 turbo job uses “A letterpress card reading OXE”, seed 7. The transformer uses group 128 and the Qwen3-VL-8B text encoder in the installed manifest uses group 64. The packed weight cache starts warm. Jobs alternate five steps with early region selection and six steps with the standard turbo schedule. The timer includes image job execution through PNG response creation. Saving the file is outside the interval.

The opt-in cache stores one finite embedding in process memory, at most 128 framed tokens × 53,248 FP32 values (26 MiB). It keys on the immutable GGUF's SHA-256 including tokenizer, framed token IDs, backend/precision version and thread count. It reuses the digest for the same device, inode, length and nanosecond change and modification times. The first call pays for hashing the file. No prompt or embedding is written to disk. The encoder probe compares every FP32 bit against the initial computation before timing image jobs.

The discarded prototype shares key and value reads among four queries and starts validated gate, up and down reads during the preceding attention output projection. At most three records are outstanding, about 91 MiB for this FFN. Four workers interleave the paired tiles. The next layer's QKV read can overlap the FFN. At full image size the intermediate exceeds the 2 MiB private-edge limit and the down projection has K = 12,288, above the 8,192 limit. The pair uses DSP DDR. The times do not isolate placement or demonstrate a VTCM-only image FFN.

Five steps took 49.34 s and six took 55.45 s at median, including all three runs of each. All six outputs matched the respective [reference hashes](https://github.com/oxstack/oxe/blob/65efe46/docs/lab-notes/V072-IDEOGRAM-100X-HVX-ASM.json). The five-step sample showed distinct outlined letters. The six-step card had heavier distressed edges. Neither reached 25 s and inspection of this one card cannot establish zero ghosting. The cgroup reached its 23 GiB cap including file cache. Reclaim may affect timings. The earlier 39.06 and 47.06 s results provide historical context only.

One cold encoder computation including the full model hash took 20.66 s. All 798,720 values were finite and bit-identical on three subsequent calls with a median of 66.53 ms. This is an encoder measurement. Reusing a prompt still incurs the transformer and VAE costs.

### Image screening matrix

One release binary ran three five-step jobs per row in a single process per configuration. The input, seed, packed records and 23 GiB swap-disabled cgroup were fixed. Cache-enabled processes first checked one cold encoder evaluation against three warm calls. PNG hashes cover the bytes returned by the API. The comparison uses the same turbo settings for both sides. Matching this hash does not establish equivalence with strict image generation.

| Enabled changes | Median seconds | PNG SHA-256 prefix |
|---|---:|---|
| Fixed 64-row tiles | 57.21 | 94b13efef7 |
| Embeddings | 52.16 | 94b13efef7 |
| Embeddings + shared queries and balanced tiles | 48.15 | 94b13efef7 |
| Embeddings + fused FFN | 51.94 | 24e678216b |
| Embeddings + fused FFN + prefetch | 50.72 | 24e678216b |
| Embeddings + early region selection | 54.70 | 1b431b4e9b |
| All five changes | 46.14 | 668710f607 |

The first screen accidentally coupled balanced query tiling to shared queries. Main already balanced queries. The 57.21 s control is therefore unsuitable as a main comparison. Prefetch only applies to the fused FFN. Its incremental change was 1.22 s with the same fused output. Removing fusion, prefetch and early region selection eliminated the paths with changed output. The lab switches for those rejected prototypes appear only in the raw receipts.

The additional shared-query run without embeddings took 50.56 s with the original hash. It also enabled balanced tiling, so we repeated the comparison with that variable fixed.

### Confirmation with balanced tiles

One new binary used the original balanced schedule for all four arms and the unmodified main DSP source. Open-LLVM checked 100 T0 symbols and found zero HVX violations on both skeleton builds. The first launch omitted the attended-device setting and reported CPU fallback. We stopped it with SIGTERM before any pass, enabled attended execution and made the runner reject fallback. All timings below come from the successful rerun.

| Shared queries | Cached embeddings | Median seconds |
|---|---|---:|
| Off | Off | 50.43 |
| On | Off | 50.67 |
| On | On | 47.89 |
| Off | On | 48.14 |

All 12 PNGs had SHA-256 `94b13efef7517eebcc3afffb76ae93b424267c04945b647948132f64ec92976d`. Sharing changed timing by less than 0.6% in opposite directions. We removed it. With sharing off, warm embedding reuse saved 2.30 s (4.6%). The cold encoder check took 13.67 s and subsequent calls took 66.3 ms at median. The final cgroup peaked at 9.1 GiB with zero swap. File cache charging can differ across units. The difference in cgroup peaks cannot be attributed to one code change.

### Reproduction

The branch retains the two cache arms with the original attention code. The JSON includes the broader screen in `image_matrix`, the isolated follow-up in `panels` and all four corrected arms in `confirm`. The removed LLM and fused experiments are historical measurements from the development builds. The earlier test binaries and DSP build have separate hashes in the receipts. The installed skeleton was untouched. All live runs used the worktree v73 skeleton at the front of `DSP_LIBRARY_PATH`. The lab used system Cargo and rustc 1.100.1 and the open FastRPC headers.

Run from the repository root with an idle CDSP, the same model files, and a warm packed weight cache in `target/w4cache`. The harness puts a temporary W4 manifest and the latest three PNGs in `target`. For a new cache, run once to populate it before collecting results.

```sh
bash npu/oxn/dsp/build-open-llvm.sh --out target/v73
export FASTRPC_INC=/usr/include/fastrpc
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --release --locked -p image-flow --features npu-device --example letterpress
mkdir -p target/w4cache
systemd-run --user --wait --pipe --collect --working-directory="$PWD" \
    -p MemoryMax=23G -p MemorySwapMax=0 -p SendSIGKILL=no \
    /usr/bin/python3 -B tools/lab/snapdragon/letterpress.py \
    /var/lib/local-ai-models/images/ideogram-46/manifest.json target/confirm.json
```

Peak bytes are cgroup memory peaks including charged file cache. The readings cannot establish process VmHWM, CMA occupancy or memory headroom. The tests were sequential and short. They do not control thermal drift or establish production throughput for other images or machines.
