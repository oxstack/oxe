# Snapdragon X Plus decode tier experiments

[Request receipts and scorecard](V072-REAL-FAST-TURBO-TIERS.json) · [Base revision](https://github.com/oxstack/oxe/commit/fcf036417d7213cb569af40952ae2cf0880f6e1e)

## Decision

**No candidate cleared the speed and quality gates.** The existing tiers rose in order on 1/5 MiniCPM5 workloads, 0/5 Qwen4 workloads and 1/5 Nanbeige workloads. No tested variant gained 25% on all five. The MoE presets stay unchanged. Linux ARM64 standalone servers and new catalog entries omit automatic Nanbeige aliases. Explicit overrides and existing catalogs remain available. This result covers the tested dense architecture only.

All 60 main strict responses matched their separate plain controls in UTF-8 content, assistant message SHA-256, completion length and finish reason. Another 12/12 strict checks matched same-process speculation-off controls after removing generated tool-call IDs. The isolated Qwen4 experiment below failed parity for every pruned budget.

## What changed in the lab

The baseline already includes probability thresholds, layer protection, sparse attention and model-specific draft settings. MiniCPM5 already has a fixed budget of 12 routed experts in fast and 11 in turbo. Its first block is dense. The GGUF reports 16 active out of 160 routed experts and a shared expert. Qwen4 selects 8 of 256 with a separate 512-wide shared FFN. A cap of 6 therefore removes 62.5% of MiniCPM5's routed slots and 25% of Qwen4's on eligible layers. The same fractions do not apply to whole-model DRAM traffic. Verify lanes can share weights, and the shared FFN, attention, draft, vocabulary head and protected layers still cost time. Renormalization preserves total routing weight, but changing the experts can change both the winner and subsequent acceptance.

One temporary Linux ARM64 release executable used Rust 1.100.1, locked dependencies, package `server` and features `flash-npu-device,resident,hyperdrive`. The JSON identifies the binary. The lab selected variants per request on the same process. The temporary controls were removed after the experiment.

| Variant | Decode settings |
|---|---|
| plain | Separate server with no draft and speculation disabled |
| strict, fast, turbo | Existing presets with their ordinary draft settings |
| kN | Cap at N by descending router weight, renormalize before model scaling, exact greedy verification. Preserve the first three and last two layers in fast, first two and last one in turbo. Use turbo edges at N ≤ 8 on MiniCPM5 and N ≤ 4 on Qwen4. |
| ratio | Cap 12 on MiniCPM5 or 6 on Qwen4, also remove weights below 5% of the largest, retain at least one |
| mild | Same fixed cap as ratio, no ratio filter, acceptance margin 0.35 with existing token locks |
| sparse | Full router with one middle chunk in the Rust attention path or QSA top-256 on Qwen4 |
| combined | Ratio and sparse together |
| exact, depth3, depth5 | Nanbeige exact verification at draft depth 7, 3 or 5 with the shortcut settings disabled |
| narrow, wide | Nanbeige strict with conditional second-block drafting explicitly disabled or enabled. Default already allows a second block. |
| w4 | Separate process with the existing full-router W4A8 NPU prefill option requested |

For the experimental decode variants the lab disabled vocabulary capping, loop cascade, deferred loop head and NPU verification. The temporary controls selected the cap, ratio, exact acceptance, QSA top K and middle chunk count independently. The Rust control selected a chunk budget, not a literal stride. Ordinary exact-copy paths and the initial strict copy probe can bypass pruning. No experiment changed the production strict numerical path or pruned prompt tokens. W4A8 was an isolated backend comparison. Its results do not establish strict parity against the normal backend.

## Measurement

Snapdragon X Plus, eight cores, 32 GiB, Linux ARM64. MiniCPM5-15B-A2.5B Q4_K_M with DSpark, Qwen4-35B-A3B UD-Q4_K_S with BF16 DFlash2 and Nanbeige4.3-3B Q6_K with Q4_K_M DFlash2. Context 8,192, microbatch 2,048, draft depth 7 unless specified, device prefill, one active sequence, no idle reprefill. Requests used loopback nonstreaming chat, temperature zero and thinking disabled. Cross-turn WorkspaceSam and echo were disabled for the speculative measurements after a discarded pilot showed later variants copying the first answer. The MiniCPM5 plain control had no speculative decoder and used the original echo settings.

The speed rows are medians of three reported decode rates in tokens per second. The main process rotated variant order by one per pass, running the short tasks before the summary group. Plain was a single quality reference. Separate process settings ran in blocks. Each warm edit immediately followed the addition edit, reused its prefix and requested multiplication. Cold edits can retain a shared template prefix. Summary requests share the same long log, so the first in a group pays most of the prefill cost. Check cache counts and wall time in the receipts before comparing latency. Token counts vary with the output. This is a small workload screen, not a sustained throughput or DRAM counter measurement.

### MiniCPM5

| Variant | Prose | Rust | Cold edit | Warm edit | Summary |
|---|---:|---:|---:|---:|---:|
| strict | 49.4 | 67.3 | 118.1 | 128.0 | 36.8 |
| fast | 56.0 | 63.9 | 129.5 | 127.2 | 41.5 |
| turbo | 55.5 | 60.4 | 106.4 | 116.3 | 44.5 |
| k12 | 55.4 | 69.8 | 117.6 | 129.2 | 43.6 |
| k10 | 55.3 | 65.9 | 96.2 | 93.0 | 38.9 |
| k8 | 57.6 | 75.9 | 124.0 | 136.4 | 40.9 |
| k6 | 57.5 | 91.2 | 137.0 | 137.3 | 39.8 |
| k5 | 58.8 | 101.2 | 111.9 | 93.8 | 43.2 |
| k4 | 48.0 | 98.6 | 110.0 | 138.0 | 38.4 |
| k3 | 44.7 | 58.4 | 137.6 | 146.9 | 39.1 |
| ratio | 53.6 | 65.2 | 129.9 | 119.1 | 38.8 |
| mild | 55.7 | 72.8 | 124.9 | 128.1 | 30.6 |
| combined | 53.0 | 72.7 | 118.9 | 129.8 | 24.7 |
| sparse | 56.8 | — | — | — | 37.8 |

### Qwen4

| Variant | Prose | Rust | Cold edit | Warm edit | Summary |
|---|---:|---:|---:|---:|---:|
| strict | 45.1 | 38.8 | 48.7 | 41.5 | 45.8 |
| fast | 36.7 | 36.6 | 29.6 | 31.9 | 25.7 |
| turbo | 25.2 | 31.1 | 36.1 | 30.0 | 26.6 |
| k6 | 23.7 | 37.9 | 49.5 | 39.8 | 29.3 |
| k5 | 25.2 | 52.6 | 57.1 | 41.5 | 30.9 |
| k4 | 29.1 | 37.3 | 48.4 | 50.8 | 38.1 |
| k3 | 35.5 | 60.1 | 51.8 | 48.1 | 35.7 |
| ratio | 34.1 | 45.2 | 59.0 | 46.1 | 42.5 |
| mild | 37.4 | 59.5 | 54.6 | 49.4 | 48.4 |
| combined | 47.2 | 55.9 | 58.7 | 49.1 | 42.7 |
| sparse | 40.4 | — | — | — | 46.8 |

### Nanbeige

| Variant | Prose | Rust | Cold edit | Warm edit | Summary |
|---|---:|---:|---:|---:|---:|
| strict | 22.0 | 46.1 | 55.0 | 56.4 | 19.3 |
| fast | 27.0 | 48.6 | 57.3 | 37.7 | 5.6 |
| turbo | 22.1 | 51.4 | 49.7 | 56.3 | 5.5 |
| depth3 | 21.8 | 42.3 | 39.8 | 40.0 | 8.5 |
| depth5 | 22.7 | 45.2 | 52.7 | 52.8 | 12.9 |
| exact | 23.3 | 50.2 | 41.1 | 47.1 | 5.9 |
| wide | 21.0 | 49.3 | 52.2 | 49.8 | 21.8 |
| narrow | 22.5 | 49.6 | 56.4 | 57.3 | 24.8 |

The two-block control allowed 32 verify lanes versus 8 with chaining disabled. The narrow control beat the explicit wide setting on every Nanbeige median. Depth 3 and 5 also missed the gate. This tested the wider-verification alternative. It did not implement dense activation pruning.

### Why a zero margin did not guarantee parity

Qwen4 protects copy and hybrid verification by temporarily disabling pruning. To separate that behavior, a second process disabled SAM and hybrid trees, bypassed the prompt cache and rotated the caps over three passes on the first 64 tokens of the prose task. Each speculative request followed a speculation-off request at the same cap. The source of the divergent tokens remains unresolved. In particular, a zero margin alone does not demonstrate that both paths evaluated the same target.

| Routed experts | Plain tok/s | Speculative tok/s | Paired content hashes equal |
|---:|---:|---:|---:|
| 8 | 30.6 | 39.0 | 3/3 |
| 6 | 31.8 | 26.3 | 0/3 |
| 5 | 31.8 | 36.0 | 0/3 |
| 4 | 32.3 | 26.7 | 0/3 |
| 3 | 32.1 | 24.2 | 0/3 |

Each cap produced a stable plain hash. Each pruned speculative variant produced three different hashes. Reject these variants even where the median improved.

### Whole-prompt prefill

Three uncached turbo summary requests per backend gave the following median prompt rates. All returned Cedar, 730 euros and July 19. Both backends kept the full router. Neither maintained identical output wording across backends.

| Model | Input tokens | Normal tok/s | W4A8 MoE tok/s |
|---|---:|---:|---:|
| MiniCPM5 | 4,415 | 480.0 | 511.1 |
| Qwen4 | 4,703 | 271.4 | 162.8 |

For these rows use `cold_prefill` plus Qwen4's `w4_turbo` rows. The initial MiniCPM5 W4A8 series reused the prompt after the first request and is excluded. Backend runs used separate processes. Qwen4's normal control shared the isolated server with SAM and hybrid drafting disabled. Expert residency also differed. The rates describe these configurations and cannot isolate the kernel effect.

## Quality

Each cell reports strict / fast / turbo. The four Rust prompts cover squaring, safe first-element access, in-place deduplication and parsing a pair. We compiled the first Rust block or bare answer as a library with `rustc +1.100.1 --edition 2021 --crate-type lib`. Passing compilation alone does not establish functional correctness. The addition and multiplication edits were also checked for the requested operator and unchanged signature.

| Model | Rust compiled out of 4 | Raw JSON and tool object out of 2 | Native tool out of 1 | Correct edits out of 2 | Mercury out of 1 | Pencil answer |
|---|---|---|---|---|---|---|
| MiniCPM5 | 4 / 4 / 4 | 2 / 2 / 2 | 1 / 1 / 1 | 2 / 2 / 2 | 1 / 1 / 1 | 14 / 14 / 14 |
| Qwen4 | 4 / 4 / 4 | 0 / 0 / 0 | 1 / 1 / 1 | 2 / 2 / 2 | 1 / 1 / 1 | 17 / 17 / 17 |
| Nanbeige | 2 / 2 / 1 | 0 / 0 / 0 | 1 / 1 / 1 | 2 / 2 / 2 | 1 / 1 / 1 | 20 / 20 / 20 |

The raw tests require exactly the requested JSON values and nesting, with no duplicate keys or Markdown. Both Qwen4 and Nanbeige added fences. Native calls required one weather function with only the Paris city argument and a tool-call finish. The pencil task gives (36 − 7 − 1) / 2 = 14. The longer 384-token repeat let Nanbeige finish. Its first 160-token response was truncated. Nanbeige returned references or optional integers where the two Rust signatures required integers. Turbo also failed to compile the deduplication loop.

MiniCPM5 top-6 put the city outside the arguments object. Top-5 ran out of tokens on reasoning. Top-4 failed Rust and structured output checks. Top-3 produced incoherent prose and malformed code. Summary checks only test the three facts, and prose checks only test topic words. Qwen4 and Nanbeige prose and Nanbeige summaries reached their output limits. No general fluency or loop-free guarantee follows from those checks. The extra prompts ran on the three existing modes and plain controls. Experimental variants used the smaller main set.

## Resource and timing limits

Benchmark scopes used `MemorySwapMax=0` and a 26 GiB memory ceiling. Every recorded server VmSwap was zero. Peak observed process VmHWM was 11.06 GiB on MiniCPM5, 18.89 GiB on Qwen4 and 6.67 GiB on Nanbeige. These exclude external accelerator allocations. Host swap was already 6.3 GiB and rose to about 8.4 GiB during Qwen4. The host-wide zero-swap condition failed. The resident service stayed active and unloaded. Its health endpoint returned HTTP 200 with service swap at zero.

Qwen4 prewarm reported 214/256 expert slots per layer for plain, 217 for the main sweep, 212 for the isolated test and 169 for W4A8. No Qwen4 process had every expert resident. Median wall time minus reported prompt and decode time was 1.06 ms on MiniCPM5, 1.26 ms on Nanbeige and 17.02 ms on Qwen4 across the main and W4A8 rows. This residual includes other server work and cannot be attributed solely to HTTP.

An external build interrupted Nanbeige. We discarded its third main pass and restarted that pass with the same executable. Subsequent runs checked for competing compilers and servers and retried a Qwen4 summary after contention. The process restarts and changing cache residency limit small-difference comparisons.

## Reproduction limits

The receipts contain prompts, decoded content, hashes, token counts, cache counts, timing and process memory. Message hashes use sorted Python JSON with default escaping and spacing. Matching HTTP output cannot prove 0-ULP logits or sampled distribution parity. The lab patch is intentionally absent from the production branch, so the experimental rows require reimplementing the settings above. The scorecard describes this device, model selection and prompt set only.
