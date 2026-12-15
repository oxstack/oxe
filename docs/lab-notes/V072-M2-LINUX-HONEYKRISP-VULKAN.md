# Apple M2 Linux Vulkan prefill and decode experiments

15 December 2026 · Linux aarch64 · Apple M2 · 16 GiB · [base bdd6a0a](https://github.com/oxstack/oxe/commit/bdd6a0abfd5d360908f6f6be49e6b9663e4aa1b0) · [raw measurements](V072-M2-LINUX-HONEYKRISP-VULKAN.json)

**Result.** The existing full Nanbeige graph reached 104.89 tok/s median prefill. No trial reached 200 tok/s. Both hybrid targets diverged from CPU on the longer greedy workload, so strict defaults remain unchanged.

## What the baseline measures

The [Phase 6 measurements](https://github.com/oxstack/oxe/blob/b4ec90d4527067a1a825bd68e2507fe7a08d6d45/docs/lab-notes/V072-M2-ANE-PHASE6.json) of 51.284 and 21.359 tok/s include CPU attention and all but one FFN. That branch limits Vulkan to the first FFN during prompt processing and disconnects it for measured decode. In its three MiniCPM5 passes, total reported queue time including warm-up stayed within 491–500 ms while whole-prompt rates ranged from 16.00 to 28.06 tok/s. Shader performance alone cannot explain that spread.

On the requested main branch, the private `llm-vulkan` example loads a prefix of complete FFNs within the smaller of 512 MiB and one eighth of available RAM. It leaves attention, later FFNs and token selection on CPU. Nanbeige admitted 495,710,208 weight bytes and MiniCPM5 admitted 359,006,208. With four 64-row batches, the measured prompt issued 24 and 8 submissions respectively. Decode issued six and two per token. The separate full-forward graph uses the `resident` feature.

## Release and device checks

The shell had no installed `oxe` on PATH. The [Linux aarch64 v0.7.1 archive](https://github.com/oxstack/oxe/releases/tag/v0.7.1) matched SHA256SUMS. GitHub CLI verified its attestation against oxstack/oxe and identified [the release workflow](https://github.com/oxstack/oxe/actions/runs/49594243223/attempts/1). Both the archive and checksum file digests appear in the signed subject list. A temporary extraction reported `oxe 0.7.1`. Doctor detected Vulkan, eight CPU cores, 15.3 GiB RAM, an inactive user service and unrestricted service swap. No installation, service change or boot change was made.

Vulkan 1.4.363 reported Apple M2 (G14G B0), Mesa 26.3.0-devel Borealis derived from Honeykrisp, fixed 32-lane subgroups, shaderFloat16, storageBuffer8BitAccess, cooperativeMatrix and 32 KiB workgroup shared memory. Both memory types on the single 8,201,961,472-byte heap are device-local, host-visible and coherent. Type 0 also has host caching. Whole-system RAM is larger than the Vulkan heap.

## Controls and changes under test

One temporary release binary contained CPU, current Vulkan, the individual controls and the combined variant. Rust 1.100.1, LTO off, eight codegen units, repository aarch64 flags, glslang 16.6.0. The prototype extended `model/examples/vulkan_llm.rs` and included the Phase 6 speculative driver with SAM enabled. Only private engines ran approximate math. No KV or prefix state was exported.

* **A** used the fenced output mapping directly in the CPU residual addition, eliminating the intermediate output copy in dense prefill. The current backend already writes coherent device-local mappings without Vulkan transfer commands. The one-time weight copy and normalized input copy remained.
* **B** requested 256 rows instead of 64. The existing command buffer already covers both indirect dispatches with a compute barrier, one submit and one fence. Larger batches combine more rows per FFN. CPU work between FFNs prevents simply concatenating those command buffers. This control also changes CPU batching.
* **C** widened the cooperative shader's inner tile from 8 to 32 values. Each lane loads one adjacent element per row into shared FP16 tiles. Four 8×8 multiplies reuse those tiles between barriers with FP32 accumulation. Both shaders use 32 lanes. The scalar-row path retains the existing packed dot products and subgroup reduction.
* **D** kept the Vulkan FFNs active for target decode and verification, as the main branch already does. The prefill-only control detaches the backend after timed prefill. The speculative comparison uses CPU drafts and a private target. Its Vulkan target is approximate even with greedy verification.

## FFN microbenchmark

One 2048 → 8192 → 2048 dense SwiGLU FFN, all three projections in the same format, repeated deterministic packed bytes, constant 0.01 inputs. One warm call then three timed dispatches per shape. The receipt includes M = 1, 2, 4, 8, 32, 64, 128 and 256. The table reports medians. Effective TFLOP/s counts six operations per input-channel and hidden-channel pair per row. Effective GB/s divides one packed weight set by submit-through-fence time at M = 1. These are useful-work rates including dequantization and synchronization. They do not measure physical DRAM traffic or peak hardware arithmetic.

| Format | Current M=1 GB/s | C M=1 GB/s | Current M=256 TFLOP/s | C M=256 TFLOP/s |
|---|---:|---:|---:|---:|
| Q4_K | 9.84 | 7.51 | 0.124 | 0.094 |
| Q6_K | 15.51 | 11.35 | 0.119 | 0.091 |
| Q8_0 | 9.91 | 6.47 | 0.153 | 0.106 |

Neither 70 GB/s nor 1.5 TFLOP/s passed. The wider tile lost on every format at M = 256. M = 1 uses the same math in both shaders, so the observed M = 1 difference cannot establish a change in the GEMV algorithm. The shader runs were sequential, with uncontrolled clocks.

## End-to-end protocol

Each process used cores 7, 6, 5 and 4. Warm-up ran the entire 256-ID prompt and 16 generated steps. After logical reset, prefill timed IDs 1024 through 1279, decode timed the following 16 steps, then a separate uncommitted probe verified eight repeated input IDs. The token digest covers the first prediction plus 16 generated IDs as little-endian u32. The second digest covers every finite final prompt logit as little-endian binary32. A matching token digest only establishes greedy parity on that sequence.

For each pass, Nanbeige4.3-3B Q6_K ran before MiniCPM5-15B-A2.5B Q4_K_M. Route order rotated from CPU / current / combined to current / combined / CPU to combined / CPU / current. Medians use independent per-run rates. Queue measurements cover host submit through fence wait. They exclude host mapping copies, packing, setup and all CPU layers. Host load, thermal state and file cache were uncontrolled. Each benchmark scope enforced MemorySwapMax=0. File-backed GGUF page faults remain possible under that limit. The receipt gives process high-water RSS and major faults over the entire process including warm-up.

### Three interleaved passes

| Model | Route | Prefill tok/s | Decode tok/s | Verify 8 ms | Prefill queue ms | Decode queue ms | Max RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Nanbeige | CPU | 51.86 | 7.24 | 230.30 | — | — | 3.05 |
| Nanbeige | Current | 37.49 | 5.76 | 415.90 | 2291.58 | 657.36 | 3.55 |
| Nanbeige | ABCD | 34.85 | 5.68 | 521.99 | 3058.97 | 837.81 | 3.60 |
| MiniCPM5 | CPU | 91.58 | 25.34 | 104.52 | — | — | 6.62 |
| MiniCPM5 | Current | 59.33 | 20.28 | 355.52 | 1088.59 | 150.23 | 6.65 |
| MiniCPM5 | ABCD | 40.98 | 12.53 | 206.15 | 1129.96 | 173.24 | 6.70 |

All 18 runs matched the CPU greedy digest for their model. Each Vulkan prompt-logit digest matched its combined counterpart and differed from CPU. The combined schedule reduced prefill submissions from 24 to 6 on Nanbeige and 8 to 4 on MiniCPM5. Both spent more time in the queue.

The current prefill queue occupied 32.1–33.7% of Nanbeige wall time and 10.7–30.8% of MiniCPM5 wall time. Even assigning zero cost to that interval and holding everything else fixed gives median rates of **56.43 and 79.37 tok/s**. This calculation uses 256 divided by each run's prefill seconds minus its queue seconds. Reaching 200 tok/s requires changing work outside these submissions. The remainder includes CPU work, copies and synchronization. The timers cannot split shader execution from the driver and fence wait.

MiniCPM5 saw 516–442,619 major faults per process. Its current route ranged from 25.16 to 72.36 tok/s while prefill queue time varied by less than 1 ms. This limits speed attribution, especially for verify and decode. Host swap was already in use outside the scopes.

### One-pass isolation

D is active in current Vulkan, AD, BD and CD. The last control retains the approximate prompt KV and uses CPU decode. Each cell shows whole-prompt tok/s, decode tok/s and prefill queue ms.

| Control | Nanbeige | MiniCPM5 |
|---|---:|---:|
| AD · direct residual | 37.66 / 5.91 / 2284 | 29.22 / 15.18 / 1091 |
| BD · larger batch | 39.59 / 6.14 / 2200 | 68.78 / 21.18 / 792 |
| CD · wider tile | 33.24 / 5.54 / 3161 | 63.10 / 21.07 / 1550 |
| Vulkan prefill only | 37.59 / 7.42 / 2304 | 68.86 / 11.23 / 1080 |

B had the shortest prefill queue interval on both models. Neither model beat its CPU median in this screen. On MiniCPM5, CPU decode from approximate prefill changed the greedy SHA-256 from `9130d682…` to `4255f0b2…`, despite the same final prompt logits as the current Vulkan route. This rules out treating the resulting KV as strict.

### Greedy speculation

The separate Fibonacci chat prompt uses the [Phase 6 text](https://github.com/oxstack/oxe/blob/b4ec90d4527067a1a825bd68e2507fe7a08d6d45/crates/model/examples/ane_decode.rs), 64 generated steps after the first prediction, SAM enabled, tree and two-block drafting disabled. Each process loads a fresh engine. The timer covers the complete final speculative block including any surplus. The hashes cover exactly 65 target IDs and 65 committed full-vocabulary logit rows. In the receipt, `spec` lines give prompt seconds, decode seconds and ID SHA-256. The separate logits hash precedes them.

| Model | Target | Plain tok/s | With draft + SAM tok/s | Plain ID SHA prefix | Speculative ID SHA prefix |
|---|---|---:|---:|---|---|
| Nanbeige | CPU | 6.43 | 15.73 | a68f8c0f | a68f8c0f |
| Nanbeige | Vulkan FFN prefix | 6.17 | 10.44 | 2094350f | 2094350f |
| MiniCPM5 | CPU | 3.73 | 5.29 | 6fbf7629 | 6fbf7629 |
| MiniCPM5 | Vulkan FFN prefix | 6.21 | 4.27 | 7c7266d8 | 36d0013a |

CPU DFlash2 and DSpark each matched plain CPU on both full digests. On Nanbeige the two Vulkan runs agreed on IDs but differed on full logits. On MiniCPM5 they differed on both. Neither Vulkan pair reproduced the CPU sequence. All four speculative runs recorded SAM activity. The MiniCPM5 runs accumulated 123,982 to 364,576 major faults. These single observations diagnose correctness and cannot rank sustained decode.

### Full-forward controls

A pre-existing `resident` example binary supplied an independent control. Its checkout's example, SPIR-V emitter and graph source matched the base at inspection. The receipt records its own executable hash. This graph has a separate KV cache and emits SPIR-V 1.6 directly. The hybrid prototype flags do not affect it.

Three additional paired Nanbeige runs each executed CPU followed by the full graph with lossless 212-byte Q6_K block packing. The CPU warmed one generation step here. These are separate from the rotated hybrid trials. The workload was the same 256 prompt IDs and 16 generated steps.

| Route | Median prefill tok/s | Median decode tok/s | Greedy IDs vs CPU | Verify 8 |
|---|---:|---:|---:|---:|
| CPU control | 51.76 | 7.02 | reference | — |
| Packed resident | 104.89 | 9.10 | 17/17 each run | 8/8 each run, 34.25 rows/s |

The packed graph used 4,900,491,140 bytes of GPU buffers, and the paired process peaked at 5.70 GiB RSS. The largest same-history logit difference was 2.763218 with minimum cosine 0.996088. A separate 32-ID prompt on the default resident layout produced identical 17-ID digests with plain generation and DFlash2 at 7.99 and 9.71 tok/s respectively. That check used the 32,768-entry draft vocabulary without SAM. These results do not qualify the full graph for strict inference.

MiniCPM5's full graph needed 9,484,337,924 bytes before alignment, exceeding even the physical Vulkan heap. Streaming the tail experts required 7,904,264,964 bytes against an available 6,417,661,952 after the host reserve. Both preflights correctly refused allocation. Full-graph DSpark and SAM were therefore unmeasured. The speculative MiniCPM5 numbers above refer only to the FFN prefix.

## Decision

Keep the existing CPU default and the private Vulkan boundary. The fastest observed prefill path was the existing full Nanbeige graph. No new variant qualified for promotion. The temporary controls and shaders were removed. No new environment variable survives. The raw receipt uses pass IDs 1–3 for the main rotation and 0 for additional controls in execution order. Each recorded scope had zero peak swap. The two MiniCPM5 budget refusals are retained with exit status 1.

To repeat the baseline checks with the two existing examples, use a no-swap scope and substitute the appropriate local GGUF in the shell variables below.

```sh
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo +1.100.1 build --locked --release -p model --features llm-vulkan,resident --example vulkan_llm --example resident
systemd-run --user --scope -p MemorySwapMax=0 target/release/examples/vulkan_llm "$MODEL" 256
systemd-run --user --scope -p MemorySwapMax=0 target/release/examples/resident "$NANBEIGE" 256 16 packed
systemd-run --user --scope -p MemorySwapMax=0 target/release/examples/resident "$MINICPM5" 256 16 stream
```

## Final validation

Rust 1.100.1 workspace Clippy across all targets with warnings denied, formatting, default GPU tests, GPU tests with image and JIT features, the model's hardware `packed_ffn_vs_dequantized` test, and both environment documentation checks passed. The repository scan found zero findings. All 72 paired microbenchmark output hashes matched between shader variants.
