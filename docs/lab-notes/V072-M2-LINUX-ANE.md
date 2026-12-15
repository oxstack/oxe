# H14 projections on Apple M2 under Linux

On 2026-12-15 the pure Rust H14 program ran through the in-tree
`ane_t6021` driver on an Apple M2 (t8112, 16 GiB, Linux 7.3.0-11-1-ARCH).
The firmware matched its pin, the device tree and driver were bound,
and both the H14 DRM and Vulkan probes passed. No ABI change was needed.
The hardware example opens the device explicitly and propagates failures.

## Phase 5 · Unified backend, 2026-12-15

**Leave automatic routing disabled.** On this M2, fused H14 prefill beat
Honeykrisp in median wall time and trailed CPU. Strict speculative decoding
matched plain greedy decoding, but accelerated drafts still cost more than
CPU drafts. The [raw trials](V072-M2-LINUX-ANE-PHASE5.json) include IDs,
hashes, timings, driver counters and peak process memory.

### 256-token Nanbeige4.3-3B Q6_K prompt

A private engine evaluated IDs 1024 through 1279 in four 64-token chunks.
Only the first dense FFN used the selected accelerator. The rest of the
model, including 16 subsequent decode steps, ran on CPU. Each process ran
CPU, H14 and Vulkan in order, each with its own warm-up, engine reset and
empty logical KV. The table shows medians of three processes. The last
timing column sums prefill and decode within each trial before taking
the median. Model preparation, warm-up, logits inspection and the separate
eight-lane verification probe are excluded.

| Route | Prefill ms | Prompt tok/s | Prefill + decode ms | KL from CPU, nats | Matching IDs |
|---|---:|---:|---:|---:|---:|
| CPU | 4936.381 | 51.860 | 7121.476 | 0 | 17/17 |
| H14 | 4951.488 | 51.702 | 7228.510 | 0.0054128440 | 17/17 |
| Honeykrisp Vulkan | 5267.409 | 48.601 | 7462.996 | 0.0070773036 | 17/17 |

The H14 median was 3.1% quicker than Vulkan and 1.5% slower than CPU for
prefill plus decode. Individual results overlapped. A cross-build on the
efficiency cores overlapped part of the second Vulkan trial. Background
load and clock changes were uncontrolled. The small CPU difference does
not establish a speed advantage. The first generated ID and 16 subsequent
IDs matched across routes. Full-vocabulary logits were finite and differed
from CPU, so this path cannot populate strict KV or serve requests.

Seven pairs of 1536 gate and 1536 up channels use one activation stage
per input tile. Each pair spans two K tiles, followed by six down tiles
per chunk. All three runs used 80 synchronous EXECs for the prompt. The
host performs SwiGLU between projections. The median cumulative EXEC
time was 32.54 ms, packing 1.79 ms and readback with reduction 16.80 ms.
On ENOMEM a 64-row input can reuse a larger draft BO with at most 4 MiB
of slack. This avoided the eight-row retry seen in Phase 4. Firmware sees
only the bound input span.

### Strict greedy draft profiling

The Phase 4 harness ran a 25-token prompt and collected 65 IDs per route.
For each model both speculative runs matched the plain target on all 65 IDs
and decoded-byte SHA-256. This checks greedy decoding on this prompt only.
CPU draft used `auto` for MiniCPM5 and `off` for Nanbeige. All 36 and 47
projections loaded with `on`, respectively. No fallback was logged.

| Model and route | Draft ms/block | Decode tok/s | VmHWM KiB |
|---|---:|---:|---:|
| MiniCPM5 Q4_K_M plain | — | 1.931 | 5780448 |
| CPU DSpark | 21.419 | 3.815 | 6863376 |
| H14 DSpark | 47.603 | 3.679 | 7607344 |
| Nanbeige Q6_K plain | — | 7.377 | 3183376 |
| CPU DFlash2 Q4_K_M | 47.197 | 16.302 | 4324736 |
| H14 DFlash2 Q4_K_M | 117.662 | 12.494 | 4823696 |

The earlier 52.808 ms was an aggregate. These fresh runs time every tile
between the end of prompt prefill and completion of decode, divided by
the draft step count. File-backed residency, CPU work and verification
vary between processes. These are single observations per configuration.

| H14 route | Steps | Total EXEC | Pack ms/step | Synchronous EXEC ms/step | Readback and reduction ms/step |
|---|---:|---:|---:|---:|---:|
| DSpark | 13 | 1105 | 0.252 | 34.133 | 1.378 |
| DFlash2 | 16 | 4186 | 0.574 | 81.480 | 4.908 |

DSpark required 85 submissions per block. The five layers each have a
4096-wide Q and two 256-wide K/V projections, with additional K/V work
for target features. QKV totals 4608 outputs and gate plus up totals
16384, both above the current 4096-output scratch limit. The single-tile
QKV test below uses different shapes. The draft keeps separate programs
and persistent weights. No weight conversion or weight copy occurs in
the measured projection loop. EXEC includes driver synchronization. Packing
accounts for less than 1% of draft time. Other draft work includes CPU
operators, barriers and token selection. The profile does not isolate each
of these costs.

### Buffer lifetime and reproduction

The driver showed three and seven resident programs during the two draft
runs. Both the three-run prefill series and the subsequent draft series
finished with zero live, held or cached programs and no firmware restart.
The system-wide BO counter stayed at 2,666,840,064 bytes across all three
prefill trials and MiniCPM5, then reached 2,667,626,496 after DFlash2.
Aurora retains published mappings in a kernel pool even after userspace
drops every mapping and closes its files. This is about 2.48 GiB of real
system cost outside process VmHWM. The userspace code reuses eligible
sizes and cannot reclaim that pool through the current ABI.

Use Rust 1.100.1 with release LTO disabled, eight codegen units and four
performance cores. Set TARGET and DRAFT to the matching local GGUF files.
For plain decoding omit DRAFT. The profiling feature adds timing counters
to the lab build only.

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --release --locked -p model --features llm-vulkan,ane-profile \
  --example ane_decode --example vulkan_llm
OXE_ANE=on target/release/examples/ane_decode "$TARGET" "$DRAFT"
OXE_ANE=on OXE_ANE_PREFILL=1 target/release/examples/vulkan_llm "$TARGET" 256
```

## Phase 4 · Firmware residency, 2026-12-15

The running Aurora driver reported **eight firmware slots** in debugfs
`fw_memory`. Its [program table and execution path](https://github.com/omacom/linux-aurora/blob/22cfb236476a9423e4e870f209616047c87b538f/drivers/accel/ane/ane_t6021_rtclient_main.c#L1462-L1480)
differ from the standalone omarchy-ane driver. Aurora keys a program by
its section bytes, privately copies those sections, and restores evicted
programs on EXEC. Rewriting the original section 2 BO cannot change those
weights. Phase 3 exceeded the slot limit even with every handle open.
A separate allocation failure can prevent a matrix from loading at all.

The Rust emitter now relocates each kernel DMA read to BAR 5, past the
aligned activation area. Each tile owns its input BO, with the packed
weights written once at setup. Only the activation prefix changes on
each call. A fixed section 2 placeholder keeps the firmware image
identical across matrices of the same geometry. Per-file setup still
issues PROG_LOAD for each tile. Aurora deduplicates these requests.
During inference only EXEC is needed. This uses the existing ABI and
leaves standalone drivers on the embedded-weight path.

### Strict greedy decode

| Target | Route | Matrices | Firmware loads | Reloads | Draft ms/block | Decode tok/s |
|---|---|---:|---:|---:|---:|---:|
| Nanbeige4.3-3B Q6_K | Plain CPU | — | — | — | — | 5.831 |
| Nanbeige4.3-3B Q6_K | CPU DFlash2 | — | — | — | 51.717 | 16.460 |
| Nanbeige4.3-3B Q6_K | H14 DFlash2 | 47 | 7 | 0 | 125.475 | 10.738 |
| MiniCPM5-15B-A2.5B Q4_K_M | Plain CPU | — | — | — | — | 2.760 |
| MiniCPM5-15B-A2.5B Q4_K_M | CPU DSpark | — | — | — | 25.670 | 5.283 |
| MiniCPM5-15B-A2.5B Q4_K_M | H14 DSpark | 36 | 3 | 0 | 52.808 | 2.227 |

The protocol matches the Phase 3 harness below, using Rust 1.100.1.
The byte hashes match those below and all 65 token IDs were also compared
directly. Each row is a fresh process. File-backed weight residency varied
substantially on this 16 GiB machine. Treat these as individual observations.
All draft matrices loaded on the final run, with no reported fallback.
Earlier tilings hit allocation failures. DSpark fell from 1,820.718 to
52.808 ms/block and DFlash2 from 2,536.848 to 125.475 ms/block against
the previous observations. Both remain slower than CPU drafting here.
CPU drafting remains the default.

System-wide perf kprobe counters covered `ane_t6021_prog_load_ioctl`,
`ane_rtclient_send_load` and `ane_t6021_prog_unload_op`. The last two
count firmware load requests and driver unload operations. The observed
load totals equaled the distinct resident program counts. Unloads occurred
at teardown. The firmware generation stayed unchanged. Sharing relies on
available slots and does not pin a program against another client's work.

Aurora parks published BOs by page count. About 2.48 GiB remained
accounted to the driver after the experiments, including earlier pooled
allocations. Process VmHWM excludes some of this cost. An allocation
retry can reuse a nearby larger draft BO or split a wide input tile.
Further failures retain CPU fallback. Do not infer available BO space
from the configured 12 GiB accounting ceiling.

### Fused QKV and DMA-BUF

One synthetic program per shape stages the activation once and writes
three projections with separate KDMA panel offsets. The first three rows
use 1024 outputs each for Q, K and V. The last uses 1024, 512 and 512.
The test alternates two sets of one-hot weights and verifies every output.
Projection means include surface conversion and EXEC over 20 calls after
two warm-ups. EXEC means time 20 additional synchronous calls on populated
BOs, excluding host copies, output poisoning and validation. Rates use
2MKN operations. Model decode above still uses separate projection calls.

| M×K×N | Projection ms | TFLOP/s | EXEC ms | EXEC TFLOP/s |
|---|---:|---:|---:|---:|
| 8×1024×3072 | 0.365 | 0.138 | 0.354 | 0.142 |
| 64×1024×3072 | 0.689 | 0.585 | 0.375 | 1.075 |
| 256×1024×3072 | 2.299 | 0.700 | 0.673 | 2.394 |
| 256×2048×2048 | 1.705 | 1.260 | 0.701 | 3.064 |

The separate rectangular sweep reached 2.376 TFLOP/s including copies
at 512×2048×2048. Timings vary with load. A QKV pass immediately after
model teardown took 22.654 ms at 256×1024×3072 despite zero reloads.
The table reports a separate pass. None of these results reaches 5 TFLOP/s.

The Vulkan backend exported a dedicated 16 KiB storage allocation via
`VK_KHR_external_memory_fd` with `DMA_BUF_EXT`. ANE PRIME import returned
`EINVAL`. The reverse probe on a real BO_INIT handle returned `ENOENT`
from PRIME_HANDLE_TO_FD. Aurora looks up EXEC buffers in a private per-file
list. A GEM handle would need driver support to participate in that lookup.
No tensor crossed the device boundary and no zero-copy path was enabled.

### Isolated 64-token prefill

Both first dense FFNs retried with 8-row programs after 64-row allocation
failures. CPU prompt chunks remained 64 tokens. One timed FFN invocation
ran per model after warm-up. These trials overlapped integration
tests. They use private state and approximate FP16
projections. They are unsuitable for strict target prefill.

| Target | CPU tok/s | H14 first FFN tok/s | KL from CPU, nats | Matching IDs |
|---|---:|---:|---:|---:|
| Nanbeige4.3-3B Q6_K | 50.730 | 50.452 | 0.0059214957 | 17/17 |
| MiniCPM5-15B-A2.5B Q4_K_M | 16.391 | 5.296 | 0.0186560479 | 5/17 |

Use the LLM commands below for both targets. For the hardware probes run

```sh
cargo test --release -p oxe-ane --lib fused_qkv -- --ignored --nocapture
cargo test --release -p oxe-ane --features bench-interop prime_probe -- --ignored --nocapture
```

## Phase 3 · Live LLM trials on M2 Linux, 2026-12-15

**Keep CPU drafting as the default.** Both ANE draft trials reproduced the
plain engine's first 65 greedy token IDs and the corresponding output bytes.
Neither improved decode speed. Approximate ANE prefill changed the generated
continuation on a 512-token prompt and remains isolated from the server.

### Strict greedy decode

| Target and drafter | Projection backend | Decode tok/s | Draft ms/block | Accepted | Peak RSS KiB |
|---|---|---:|---:|---:|---:|
| Nanbeige4.3-3B Q6_K | Plain CPU | 6.788 | — | — | 3,181,072 |
| + DFlash2 Q4_K_M | CPU | 12.424 | 54.236 | 48/106 (45.28%) | 4,322,208 |
| + DFlash2 Q4_K_M | H14 + CPU | 1.458 | 2,536.848 | 30/76 (39.47%) | 5,694,352 |
| MiniCPM5-15B-A2.5B Q4_K_M | Plain CPU | 12.592 | — | — | 7,180,016 |
| + DSpark BF16 source | CPU | 3.456 | 31.918 | 51/68 (75.00%) | 7,556,336 |
| + DSpark BF16 source | H14 | 1.198 | 1,820.718 | 51/65 (78.46%) | 6,595,792 |

The harness used the engine directly, four performance cores, context 512,
eight verify lanes and one 25-token Fibonacci prompt per fresh process.
SAM, tree drafting and two-block chaining were disabled. Prefill produced
the first token. Timing covers 64 further tokens including draft, target
verification, feature injection, any plain steps and work past the cutoff
in the last block. Draft latency divides driver draft time by speculative
steps. The [raw results](V072-M2-LINUX-ANE.json) include step counts,
fallback matrices and process VmHWM. These are single observations with
file-backed target weights, variable page residency and other host activity.
Parts of the run overlapped compilation or tests. RSS includes mapped
pages and does not measure total device memory.

SHA-256 over the first 65 decoded tokens including special-token bytes
matched across all three configurations for each target.

- Nanbeige `e25e94eb5f7f429d62d9bc246d3c980a06bdaacc0d121909a9c4b0ab26c5877e`
- MiniCPM5 `1ec2aa4c73178fde9d7e13afc0ef524956eb1ea7a40e91be7c0069523f91bfbe`

The FP16 route changes proposals only. CPU verification and target KV
handling are unchanged. These observations cover greedy decoding on this
prompt. They do not qualify sampled decoding or establish universal parity.

All 35 DSpark layer projections plus the feature projection loaded, with
no application-side reload or reported fallback. DFlash2 loaded 43 of 47
matrices in the tabulated trial. Earlier runs loaded 39, 44 and 42.
Allocation failures fell back to the existing CPU weights. The process
held program handles across calls, yet the kernel
wait channel showed `ane_t6021_unload_cmd` during inference. Holding
handles does not establish continuous firmware residency. The isolated
GEMM speed did not carry over to cycling a full draft network.

### Isolated prefill comparison

Each backend processed Nanbeige4.3-3B Q6_K IDs starting at 1024 in 64-row chunks after a warm
run and reset. Only the first dense FFN used the accelerator. The rest
of the target and all 16 subsequent decode steps ran on CPU. KL uses
the complete next-token logits in nats, in the direction CPU to candidate,
with stable FP64 normalization. Match counts include the prefill winner.
All three first-token winners agreed at both lengths.

| Nanbeige Q6_K prompt | CPU tok/s | ANE tok/s | Vulkan tok/s | ANE KL | Vulkan KL | ANE IDs | Vulkan IDs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 53.001 | 27.769 | 49.448 | 0.0059215 | 0.0062524 | 17/17 | 17/17 |
| 512 | 49.805 | 26.823 | 46.748 | 0.0035170 | 0.0026795 | 4/17 | 8/17 |

### Rectangular projection sweep

The H14 runner splits input channels into tiles up to 2048, accumulates
FP16 partials in FP32 and reuses the programs for consecutive row blocks.
For 512 rows, two 256-row blocks initially reached **2.300 TFLOP/s** at 2048×2048,
1.855 at 4096×8192 and 1.721 at 12288×4096. Each rate counts 2MKN over
ten warm calls including surface conversion and reduction. A one-hot
weight per output channel checks indexing against exact input values.
The final sweep measured 2.038, 1.639 and 1.670 TFLOP/s respectively.
These synthetic rates exclude program creation and weight preparation.

### Reproduce the LLM trials

Use Rust 1.100.1 and set `TARGET` and `DRAFT` to a matched GGUF pair.
The final comparison uses the Nanbeige target. Inspect load and fallback
messages alongside timings. No emulator participates in these paths.

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo run --release -p oxe-ane --example rect
cargo run --release -p model --example ane_decode -- "$TARGET"
cargo run --release -p model --example ane_decode -- "$TARGET" "$DRAFT"
OXE_ANE=1 cargo run --release -p model --example ane_decode -- "$TARGET" "$DRAFT"
for n in 64 512; do
  OXE_ANE=on OXE_ANE_PREFILL=1 cargo run --release -p model --features llm-vulkan \
    --example vulkan_llm -- "$TARGET" "$n"
done
```

## Native spatial GEMM, 2026-12-15

**256×2048×2048 reached 2.235 TFLOP/s** with dense FP16 weights in
one warm EXEC. The 256×1024×1024 mean fell from 1,173.924 ms to
0.4344 ms (0.4410 ms p95). The new program replaces 4,096 single-row
submissions and repeated program loads with one resident submission.
The [measurement file](V072-M2-LINUX-ANE.json) keeps the original
`rows` and adds `spatial.rows` for this run. All results are synthetic
projections on the hardware above. Model routing and strict mode are unchanged.

### Warm calls on Rust 1.100.1

M rows, K = N = D. Times are means in ms. Speedup divides the historical
ANE mean at `17d8a91` by the new mean. A dash means no prior measurement.
CPU and Vulkan were measured again. The first row uses small integers.
All other rows use the original random FP16 generator.

| M | D | Old ANE | Speedup | New ANE | ANE TFLOP/s | CPU | Vulkan | Max abs | Rel RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 int | 256 | 1.133 | 8.0× | 0.1423 | 0.0074 | 0.040 | 3.953 | 0 | 0 |
| 8 | 256 | 1.137 | 8.0× | 0.1427 | 0.0073 | 0.040 | 3.741 | 0.00390625 | 5.87e-05 |
| 32 | 256 | 4.527 | 31.7× | 0.1427 | 0.0294 | 0.173 | 3.718 | 0.0078125 | 7.11e-05 |
| 64 | 256 | 9.129 | 65.0× | 0.1405 | 0.0597 | 0.337 | 3.725 | 0.015625 | 7.86e-05 |
| 256 | 256 | 36.379 | 226.9× | 0.1603 | 0.2093 | 1.323 | 3.958 | 0.0078125 | 7.96e-05 |
| 8 | 512 | 92.086 | 655.6× | 0.1405 | 0.0299 | 0.159 | 4.095 | 0.0078125 | 7.18e-05 |
| 32 | 512 | 108.311 | 760.4× | 0.1424 | 0.1178 | 0.635 | 4.181 | 0.015625 | 6.97e-05 |
| 64 | 512 | 136.620 | 865.5× | 0.1578 | 0.2126 | 1.271 | 4.138 | 0.015625 | 7.38e-05 |
| 256 | 512 | 229.619 | 958.3× | 0.2396 | 0.5602 | 5.077 | 4.346 | 0.015625 | 7.79e-05 |
| 8 | 1024 | 472.529 | 2,668.2× | 0.1771 | 0.0947 | 0.626 | 5.953 | 0.015625 | 7.87e-05 |
| 32 | 1024 | 597.177 | 3,336.4× | 0.1790 | 0.3749 | 2.507 | 5.955 | 0.015625 | 7.77e-05 |
| 64 | 1024 | 649.403 | 3,247.6× | 0.2000 | 0.6712 | 5.027 | 5.946 | 0.03125 | 7.95e-05 |
| 256 | 1024 | 1173.924 | 2,702.5× | 0.4344 | 1.2360 | 20.312 | 6.022 | 0.03125 | 7.67e-05 |
| 7 | 2048 | 2104.378 | 5,264.7× | 0.3997 | 0.1469 | 2.360 | 9.558 | 0.03125 | 7.34e-05 |
| 8 | 2048 | — | — | 0.3911 | 0.1716 | 2.828 | 10.768 | 0.03125 | 8.16e-05 |
| 32 | 2048 | — | — | 0.3910 | 0.6865 | 10.958 | 10.898 | 0.03125 | 7.82e-05 |
| 64 | 2048 | — | — | 0.7196 | 0.7461 | 21.591 | 10.465 | 0.03125 | 7.78e-05 |
| 256 | 2048 | — | — | 0.9608 | 2.2351 | 83.766 | 10.469 | 0.03125 | 7.75e-05 |

Each program received one warm-up, then 100 timed GEMMs including input
copy, output clearing, synchronous EXEC, readback and a bitwise check
against the warm-up. All 1,800 calls reproduced their first result.
The original soak used FP16 value equality. The new check compares raw
bits, including signed zeros. Program load and packing are excluded.
Rates count 2MD² operations. A separate 100-call interval from packed
input through output clearing and EXEC to readable output averaged
317.81 µs for 256×1024×1024 and 729.52 µs for 256×2048×2048
(2.944 TFLOP/s). It excludes host copies and comparisons.

Errors compare all outputs against Emu, using ordered FP32 accumulation
and one FP16 rounding. The independent row-major CPU loop agreed with
Emu. All 2,048 integer outputs were exact. Random FP16 remained inexact,
so these results do not qualify strict inference. CPU and Vulkan each
ran five timed calls using the baseline APIs described below. Vulkan
still pads M to 256 and includes setup. Its rounded results matched the
reference on every shape. The seven-row ANE case runs exactly seven rows.

### Concurrent projections

| M × D × D | ANE calls + Vulkan calls | Serial ms | Concurrent ms | Speedup | Aggregate TFLOP/s |
|---|---:|---:|---:|---:|---:|
| 256 × 1024 × 1024 | 14 + 1 | 11.861 | 7.391 | 1.60× | 1.090 |
| 256 × 2048 × 2048 | 11 + 1 | 22.519 | 14.071 | 1.60× | 1.831 |

The benchmark rounds the ratio of standalone Vulkan and ANE means to
choose the ANE call count. Each mode runs ten trials, checking all
outputs. The concurrent mode includes spawning and joining the Vulkan
thread. Both workloads finish sooner together than in sequence. The
aggregate rate stays below standalone ANE throughput on both shapes.

### H14 layout and limits

The staging task transposes dense rows into on-chip storage. A 1×1
projection then uses the row count as spatial width. An early unsplit
256×1024×1024 attempt timed out and the driver recovered automatically.
For 256 rows the final emitter chains two 512-output tasks at D=1024
or eight 256-output tasks at D=2048. They share staged input and write
disjoint columns at the full row pitch. Every output reduces all K
channels on the ANE. No host summation or intermediate FP16 partials
are needed. The other measured shapes use one projection task.

The [H14 encoder report](https://github.com/joshuaswarren/omarchy-ane/blob/15ccaf35944a01727900356a06be29d94946258b/docs/t6021-ane-bringup-findings.md#24-the-whole-parakeet-encoder-as-one-h14-program-2026-10-01)
describes palettized constants in an Apple-compiled program. The reviewed
records did not establish a reproducible W8 layout and scaling contract
for this projection. All measured weights use two bytes per element.

## Historical single-row baseline at `17d8a91`

**The integer smoke passed. Random FP16 was not bit-exact.** The standalone
8×256×256 test averaged 1.134 ms over 100 warm calls (0.924 GFLOP/s).
The [measurement file](V072-M2-LINUX-ANE.json) records a second sweep.
All 2,048 integer results matched Emu. For random inputs of the same shape,
1,935 matched, with maximum absolute error 0.00390625 and relative RMSE
0.00005868. The CPU loop was faster than the ANE on every shape.
These results do not qualify the ANE for strict inference or change routing.

### Dispatch and overlap

- The second integer run averaged 1,132.90 µs per eight rows, with a
  1,147.04 µs p95 and 0.926 GFLOP/s (0.000926 TFLOP/s). Both eight-row
  256-wide cases repeated 100 times with the same outputs.
- Across 100 single-row calls, the interval from packed input to readable
  output averaged 137.73 µs (118.48 µs median). It includes output clearing,
  synchronous EXEC and device work. Pure ioctl overhead remains unisolated.
  A 16-repeat request returned Unsupported at the in-tree ABI guard.
  Every distinct row therefore uses its own dispatch.
- On 256×256×256 random inputs, one resident ANE projection and eight
  Vulkan projections took 67.51 ms serially and 48.52 ms concurrently
  (ten trials per mode, 1.39× speedup, both outputs checked). Separate
  threads used independent buffers. This measures overlapping end-to-end
  calls, including GPU setup. There was no device trace to establish
  simultaneous arithmetic or quantify kernel overlap.

### Shape sweep

M rows by D inputs by D outputs. The first row uses integers and all
subsequent rows use seeded random fractions. Times are arithmetic means.
Vulkan always computes 256 rows, including zero padding for smaller M.
The first three error columns compare ANE to tiled Emu. The last compares
ANE to one full FP32 accumulation rounded once to FP16.

| M | D | ANE ms | ANE GFLOP/s | CPU ms | Vulkan ms | Max abs | Rel RMSE | Exact bits | Full rel RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 256 | 1.133 | 0.926 | 0.040 | 3.923 | 0 | 0 | 100.00% | 0 |
| 8 | 256 | 1.137 | 0.923 | 0.041 | 3.869 | 0.00390625 | 5.87e-05 | 94.48% | 5.87e-05 |
| 32 | 256 | 4.527 | 0.926 | 0.169 | 4.333 | 0.0078125 | 7.11e-05 | 94.10% | 7.11e-05 |
| 64 | 256 | 9.129 | 0.919 | 0.332 | 3.803 | 0.015625 | 7.86e-05 | 93.69% | 7.86e-05 |
| 256 | 256 | 36.379 | 0.922 | 1.282 | 3.792 | 0.0078125 | 7.96e-05 | 93.82% | 7.96e-05 |
| 8 | 512 | 92.086 | 0.046 | 0.392 | 7.655 | 0.0078125 | 9.66e-05 | 96.00% | 0.000366 |
| 32 | 512 | 108.311 | 0.155 | 1.658 | 7.525 | 0.015625 | 9.59e-05 | 96.41% | 0.000362 |
| 64 | 512 | 136.620 | 0.246 | 3.096 | 7.195 | 0.015625 | 0.000103 | 96.00% | 0.000363 |
| 256 | 512 | 229.619 | 0.585 | 5.234 | 4.558 | 0.03125 | 0.0001 | 96.12% | 0.000361 |
| 8 | 1024 | 472.529 | 0.036 | 1.654 | 9.607 | 0.015625 | 0.00011 | 93.96% | 0.000332 |
| 32 | 1024 | 597.177 | 0.112 | 2.504 | 6.017 | 0.03125 | 0.000116 | 94.11% | 0.000336 |
| 64 | 1024 | 649.403 | 0.207 | 5.065 | 5.991 | 0.03125 | 0.000113 | 94.06% | 0.000335 |
| 256 | 1024 | 1173.924 | 0.457 | 20.238 | 6.080 | 0.03125 | 0.000114 | 94.19% | 0.000333 |
| 7 | 2048 | 2104.378 | 0.028 | 5.724 | 9.564 | 0.03125 | 0.000128 | 90.89% | 0.000326 |

The last case uses the block length and hidden width of MiniCPM5 DSpark
with synthetic square weights. It measures one projection only.

### Method

- Rust 1.99.1 release build with repository defaults. One warm-up per
  shape, then five trials except for the soaks and overlap runs above.
  Effective rates use 2MD² useful operations divided by mean time.
  Concurrent and serial rates count all nine projections. Timings include
  normal system activity without core pinning or clock control.
- The LCG restarts at 739 per case and fills inputs then weights.
  Integer values range from −1 to 2. Random values use the top 24 bits
  scaled to [−1, 1) before FP16 conversion. Relative RMSE is the L2 error
  divided by the reference L2 norm. Exact matches compare binary16 bits.
- Rust packs weights before timing. A 256-wide program stays resident.
  Larger projections stream (D/256)² programs through a single resident
  slot, including program replacement, buffer allocation, row copies and
  host reduction in the timing. Each tile processes M rows before eviction.
  Emu sums products in FP32 per tile. Both tiled paths return FP16 partials,
  add them on the CPU in FP32, then round to FP16. This intermediate
  rounding matters when comparing with the full reference.
- CPU uses a single-thread Rust loop over pre-widened FP32 operands.
  Asahi Vulkan uses the synchronous image projection helper, including
  pipeline setup, FP16 packing, submission and FP32 readback. Weights
  are transposed before timing. All GPU checks matched the full reference
  after rounding to FP16. Timings characterize these APIs and workloads,
  without estimating peak hardware throughput.

## Reproduce on a configured M2

```sh
omarchy-ane-check
cargo run --release -p oxe-cli --bin oxe -- doctor
cargo run --release -p oxe-ane --example projection -- h14
cargo run --release -p oxe-ane --features bench-vulkan --example h14_bench
```

The final command emits the new `spatial.rows` array. Run the same command
at `17d8a91` to reproduce the original single-row sweep.
