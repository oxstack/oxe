# Apple M4 Pro resident prefill, Wave 5A

On this M4 Pro, oxe had lower median HTTP wall time on **16/16** requests and higher whole-prompt prefill throughput on **4/4** long summaries. Across all requests, oxe led on 7/13 measurable prefill rates and 14/16 decode rates. The biggest wall-time speedup was 4.05×. The results do not establish a general 2× prefill advantage.

The two previous wall-time losses were the MiniCPM5 short summary (2,982 / 3,106 ms) and Nanbeige code (4,167 / 4,617 ms). MiniCPM5 decoded the shorter summary at 75.0 tok/s, below the 95 tok/s goal. Its five passes accepted 0 proposals in total on that request.

[Raw measurements and hashes](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.json) · [Wave 4A comparison](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md)

## Live HTTP comparison

Apple M4 Pro, 8 performance and 4 efficiency cores, 48 GiB, macOS 27.2.1 arm64. MiniCPM5-15B Q4_K_M used DSpark, Qwen4-35B-A3B UD-Q4_K_S and Nanbeige4.3-3B Q6_K used DFlash2. The server ran the Flash release build with prewarmed Qwen4 experts, 16,384 context positions, temperature zero and a requested maximum of seven draft tokens. Each pair is **oxe strict / llama.cpp Metal**. Prefill covers the entire uncached prompt, including any CPU tail. The warm edit immediately repeats the cold edit with caching enabled. Engines reuse different amounts of the input, so warm prefill is omitted.

The [server source](https://github.com/oxstack/oxe/tree/731e998002b06f7262c87798c8b10ad8da048255) ran five passes with fresh processes per model and rotating order. Each metric is a separate median. The baseline is Wave 4A's single llama.cpp Metal run at `a4b2f3b199bf8aef260b04c13ddddad32225a0ea` with the same weights and request hashes. Timed passes ran separately from tests, profiling and compilation. The baseline was recorded earlier, and background work can affect small margins. Wall-time wins per pass were 16, 16, 16, 15, 16 out of 16. The fourth MiniCPM5 short summary took 3,311 ms. No passes were removed. Plain, logit, restart and opt-out checks overlapped workspace tests and are excluded from timing comparisons.

| Model and request | Input → output | Prefill tok/s | Decode tok/s | HTTP wall ms |
|---|---:|---:|---:|---:|
| MiniCPM5 summary | 2,129 → 64 | 998.2 / 894.9 | 75.0 / 87.5 | 2,982 / 3,106 |
| MiniCPM5 prose | 32 → 128 | 222.6 / 325.8 | 118.3 / 96.5 | 1,227 / 1,415 |
| MiniCPM5 code | 44 → 160 | 251.2 / 381.0 | 120.0 / 97.5 | 1,505 / 1,748 |
| MiniCPM5 cold edit | 983 → 192 | 918.3 / 934.0 | 120.4 / 93.6 | 2,671 / 3,095 |
| MiniCPM5 warm edit | 983 → 192 | — | 219.4 / 92.3 | 877 / 2,084 |
| MiniCPM5 summary | 3,942 → 64 | 984.1 / 836.5 | 80.8 / 84.1 | 4,787 / 5,467 |
| Qwen4 summary | 5,548 → 64 | 645.9 / 561.8 | 61.2 / 42.0 | 9,593 / 11,383 |
| Qwen4 prose | 44 → 128 | 145.4 / 134.8 | 56.2 / 42.6 | 2,583 / 3,310 |
| Qwen4 code | 53 → 160 | 172.2 / 169.7 | 65.0 / 43.0 | 2,786 / 4,012 |
| Qwen4 cold edit | 985 → 192 | 567.4 / 576.0 | 146.6 / 42.7 | 3,031 / 6,189 |
| Qwen4 warm edit | 985 → 192 | — | 175.0 / 43.4 | 1,099 / 4,454 |
| Nanbeige summary | 2,414 → 64 | 375.5 / 349.6 | 35.2 / 33.4 | 8,232 / 8,799 |
| Nanbeige prose | 54 → 128 | 186.9 / 309.5 | 42.4 / 36.2 | 3,311 / 3,682 |
| Nanbeige code | 65 → 160 | 207.2 / 256.8 | 41.5 / 36.4 | 4,167 / 4,617 |
| Nanbeige cold edit | 1,066 → 192 | 376.6 / 371.1 | 56.2 / 35.0 | 6,246 / 8,331 |
| Nanbeige warm edit | 1,066 → 192 | — | 90.4 / 35.1 | 2,125 / 5,481 |

## What changed

**MiniCPM5.** The last attention block still writes every KV row. The final feed-forward network now computes only the row used by the vocabulary head. DSpark consumes layer 25 and earlier. The last residual stays in place and the final normalized row moves to the start of scratch. CPU gate projections still cover the original prompt.

The trace for the 2,129-token summary showed the first neural proposal accepted 0 of 2 candidates. Draft and verify took 7.2 and 26.4 ms. Across the response a further 15 copy candidates yielded no tokens. Disabling SAM in a diagnostic run lifted decode from 70.0 to 74.2 tok/s. Pre-faulting the weight mapping in another trial yielded 73.4 versus 70.1 without it. These single observations cannot attribute the whole gap to page faults. The DSpark projection already starts during the last two GPU layers. The strict controller now enters a 64-step cooldown on the first measured loss and probes unproven copies with at most three guesses during cooldown. High-confidence copies retain their existing budget. The 32- and 44-row resident trials reached only 113.5 and 174.2 tok/s, so MiniCPM5 retains its 128-row minimum.

**Nanbeige.** Dense Metal prefill starts at 32 rows. A 65-row prompt previously required two 64-row tiles for every projection. A split-command diagnostic measured 298.8 ms in the 264 packed Q6_K projections alone. For short segments the CPU now handles one to four excess rows using the same KV, including at quiet checkpoints. In the first trial the 65-token prompt rose from 153.5 to 209.6 tok/s. The final FFN needs only one tile after the last KV write. Below 512 context positions the standard greedy tree uses at most six lanes including the anchor. A short-code depth sweep measured 37.0, 40.3 and 37.3 tok/s for seven, five and three guesses. These tuning runs are separate from the table.

**Qwen4.** The target retains all prompt rows. The initial draft still uses up to 512 rows. A measured 13.1 ms projection was only part of the gap. Deferred work enters the first draft cost estimate and affects tree selection. One instrumented run spent 79.3 ms verifying nine lanes for one committed token. It also verified eight lanes with only three output tokens left. The resident path now projects directly from a full draft tail during prefill, charges that work to prefill and limits ordinary single-block neural verification to the draft block width. Exact copy bursts retain their wider budget. On macOS, greedy Qwen4 verification accounts for the remaining requested output, including the token supplied by prefill.

Three paired Qwen4 summary trials on the candidate before changing the default gave CPU decode rates of 60.5, 56.9, 52.1 (median 56.9) tok/s with both offloads disabled. With resident Metal prefill the rates were 64.4, 61.8, 64.8 (median 64.4) tok/s. CPU ran first in each pair. The two backends produced different continuations. In aggregate, CPU accepted 118 of 257 draft tokens. After Metal prefill the corresponding result was 128 of 178. The five-pass default reached 61.2 tok/s. Wave 4A measured 69.5 tok/s in one CPU run. The new summary median also trails Wave 4A’s 61.8 tok/s after Metal prefill. These data support the default for this workload but cannot guarantee a decode win on every prompt.

Apple Silicon macOS enables all three eligible resident graphs by default. Qwen4 needs warm experts, compact Q8 KV and sufficient memory for its full chain. Set `OXE_METAL_QWEN_PREFILL=0` for Qwen4 alone or `OXE_METAL_RESIDENT=0` for all three. The Qwen4-specific override reproduced the CPU summary response.

## GPU experiments

Stage profiling separates command buffers and disables overlap. On the development build grouped gate/up and down projections took 730.4 and 369.6 ms on the shorter MiniCPM5 summary. Expanded dense panels took 638.8 ms and attention 197.0 ms. For Nanbeige the expanded panels took 4,815.8 ms and attention 589.0 ms. Qwen4's diagnostic path recorded 3,513.3 ms in dense submissions, 2,499.4 ms grouped and 515.0 ms in sparse attention. These sums exclude host work and cannot establish register pressure or hardware occupancy.

On the 2,414-token Nanbeige input the isolated eight-lane `metal_graph` probe reached 5.35 tok/s with matrix verification and 5.25 with integer verification after GPU prefill. The 65-ID hashes differed. Neither qualifies as a production verifier. CPU verification remains active. No new ISA requirement or runtime library was added.

## Strictness and isolation

All 16 greedy speculative responses matched plain oxe on the same backend. All five passes repeated the request SHA-256, nonempty response text SHA-256, finish reason and usage on all 16 requests. These checks do not cover sampling.

For each summary, the fresh plain HTTP audit reproduced the SHA-256 of all 64 full-vocabulary logit rows from [Wave 4A](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#independent-references). We reuse that audit's finite FP32 and llama.cpp Metal comparisons on the same forced trajectory. The references were not regenerated. Mean KL(reference ‖ candidate) was lower for Metal than CPU in all eight comparisons.

| Summary | FP32 to CPU | FP32 to Metal | llama.cpp to CPU | llama.cpp to Metal |
|---|---:|---:|---:|---:|
| MiniCPM5 2,129 | 0.020875 | 0.009228 | 0.020151 | 0.011826 |
| MiniCPM5 3,942 | 0.032229 | 0.015713 | 0.033005 | 0.017831 |
| Qwen4 5,548 | 0.004223 | 0.004112 | 0.003702 | 0.003510 |
| Nanbeige 2,414 | 0.001903 | 0.001041 | 0.001891 | 0.001058 |

The MiniCPM5 and Nanbeige disk identity advances to resident v4 for the new schedule. Qwen4 retains its separate v8 Metal layout identity. For each store, a fresh process replayed a system prompt followed by a short user request. Each cold run and each subsequent CPU control reused zero tokens. The Metal restart reproduced the original response hash.

| Model | Input | State reuse | Prefix reuse |
|---|---:|---:|---:|
| MiniCPM5 | 2,139 | 2,132 | 2,122 |
| Qwen4 | 2,191 | 2,186 | 2,176 |
| Nanbeige | 2,403 | 2,394 | 2,384 |

## Process measurements

Peak process RSS is the largest macOS wait4 value across five server processes per model, including mapped weights. Idle CPU uses the change in process CPU time over five seconds after pass one. The final two columns report medians over each model's timed requests. The HTTP remainder subtracts prompt and predicted time from client wall time. It includes scheduling, cache work and other server costs. These nonstreaming loopback requests do not measure SSE, a proxy, Linux cgroup limits or device-wide unified memory.

| Model | Peak GiB | Idle CPU | Tokenization ms | HTTP remainder ms |
|---|---:|---:|---:|---:|
| MiniCPM5 | 10.25 | 0.0% | 0.18 | 1.53 |
| Qwen4 | 21.51 | 0.0% | 0.03 | 1.32 |
| Nanbeige | 5.47 | 0.0% | 0.07 | 1.36 |

## Reproduction

Build with `cargo build --locked --release -p server --features flash --bin oxe-server`. Use the environment settings below in place of the earlier overrides. Follow the [HTTP protocol](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE3.md#reproduce) and the [manifest](V070-APPLE-M4-PRO-VS-LLAMACPP.json) for each model's spec and plain arguments. Set `OXE_METAL=auto` and `OXE_BATCH_MAX_SEQS=1`, leave the resident, Qwen4 and projection overrides unset and use `OXE_PREWARM=1` for Qwen4. Wait for all 40 layers to finish prewarming. Send the strict requests in table order within each model. For the longer MiniCPM5 summary substitute 14,000 source characters into the shorter summary template. Rotate the model order across passes. Repeat with plain decoding and then use `OXE_TRIPLE_AUDIT=1` on the plain summaries. See [reference instructions](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) for independent scoring. Use `OXE_METAL_RESIDENT_PROFILE=1` only for separate diagnostic runs.
