# Wave 8 on Apple M4 Pro

[Raw measurements](V072-M4-WAVE8-METAL-AND-TIERS.json) · [Starting engine](https://github.com/oxstack/oxe/tree/46c21821eb555bf28bae14c506d53ef0a753dd85)

**Keep the Wave 6B defaults.** The checked Metal kernels missed the 200 GB/s entry gate. Neither model delivered strictly increasing decode rates across all five workloads in all three passes. No experimental code, runtime switches or cache changes ship.

## Metal bandwidth screen

Median effective weight bandwidth in decimal GB/s on a 12-core M4 Pro with 48 GiB. Each column counts the number of input vectors sharing the weights.

| Packed format | M=1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 198.6 | 106.4 | 77.1 | 70.2 | 56.5 | 48.1 | 36.8 | 33.7 |
| Q6_K | 179.4 | 157.2 | 121.0 | 103.8 | 78.8 | 66.8 | 51.6 | 51.4 |

The standalone Objective-C++ harness allocated three shared buffers before timing. One command buffer and one compute encoder issued six serial dispatches of the same projection per sample. The host read the output after completion. Divide six times the packed matrix size by the command buffer's GPU duration. This measures useful weight bytes per second. It omits activation traffic, CPU encoding, repacking and synchronization costs and does not measure physical DRAM traffic.

The synthetic matrix had 131,072 rows and 2,048 columns, with separate planes for packed codes and scales at 144 or 210 bytes per 256 weights. This layout needs a conversion from GGUF. Eight SIMD groups per threadgroup owned one row each. Each lane loaded 32 weights using a uint4 for low bits and an additional uint2 for Q6 high bits. The shader staged two successive 1,024-column activation tiles in threadgroup memory, reused each weight across M, accumulated FP32 dot products and reduced with simd_sum.

The JSON keeps pass zero as warmup. Passes 1–3 alternate formats and rotate M. The first two exploratory runs used random codes during the server build. Changing the activation tile from lane-major to vector-major raised Q4 M=1 from 151.5 to 210.1 GB/s. The final run used deterministic codes and checked four rows per vector against scalar double accumulation. All sampled values matched on these synthetic inputs. Q4 M=1 measured 201.605, 198.581 and 197.848 GB/s. No M above one cleared 200 in any series. The exploratory peak did not justify a full-model integration.

There is no resident decode backend from this experiment. Full-graph allocation counts, attention, speculative GPU verification, long-prefix GPU token hashes and full-vocabulary numerical comparisons remain untested. The existing Metal **prefill** backend was used in the HTTP runs below.

## Tier experiment

One release build of oxe-server with the flash feature served all HTTP arms. The temporary OXE_M4_MOE_REAL_TIERS switch set the relaxed acceptance margin to zero, disabled singleton pruning and draft vocabulary truncation, and disabled Qwen low-rank decode. The GGUF headers report 16 active experts for MiniCPM5 and eight for Qwen4. The fast cap was three quarters of that count (12 and 6) with an additional cutoff below 5% of the strongest weight. Turbo kept half (8 and 4). Both reused the router's surviving-weight normalization. Fast protected the first three and last two layers, turbo the first two and last one. Prompt prefill stayed strict.

The existing copy safeguards can switch the target back to strict during SAM verification and extended prompt copies. Consequently the caps describe eligible routing steps only. No hardware counters or per-layer traces establish the number of skipped reads. Compare each speculative arm with its own no-draft run before interpreting any apparent gain as exact verification of a pruned target.

### End-to-end results

Medians in strict / fast / turbo order. The last column counts passes in which both decode steps improved. Each pass rotated the starting tier. Each tier ran summary, prose, code, a cold edit, its cached repeat and three quality probes in sequence.

| Model and case | Decode tok/s | HTTP ms | Fast / strict | Turbo / strict | Ordered passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mini summary | 96.7 / 106.6 / 106.8 | 2804 / 2763 / 2725 | 1.102× | 1.105× | 2/3 |
| Mini prose | 115.3 / 130.1 / 134.4 | 1258 / 1127 / 1100 | 1.129× | 1.166× | 2/3 |
| Mini code | 117.9 / 126.1 / 127.0 | 1539 / 1449 / 1441 | 1.070× | 1.078× | 3/3 |
| Mini cold edit | 140.3 / 122.9 / 121.3 | 2470 / 2696 / 2673 | 0.876× | 0.865× | 0/3 |
| Mini warm edit | 217.2 / 216.6 / 216.2 | 886 / 889 / 890 | 0.998× | 0.995× | 0/3 |
| Qwen summary | 73.9 / 82.5 / 80.2 | 8831 / 8665 / 8696 | 1.115× | 1.085× | 0/3 |
| Qwen prose | 70.2 / 108.2 / 108.3 | 2324 / 1475 / 1476 | 1.540× | 1.542× | 0/3 |
| Qwen code | 97.6 / 107.5 / 79.7 | 1978 / 1792 / 2305 | 1.102× | 0.817× | 0/3 |
| Qwen cold edit | 150.4 / 147.7 / 153.1 | 3076 / 3112 / 3041 | 0.983× | 1.018× | 0/3 |
| Qwen warm edit | 174.8 / 172.6 / 173.1 | 1101 / 1115 / 1112 | 0.987× | 0.990× | 0/3 |

Only 7 of 30 comparisons met the ordering within a pass. Qwen prose illustrates the risk of reading ratios alone. Strict ran at 58.3, 109.3 and 70.2 tok/s. Fast ran at 107.3, 108.2 and 110.0. The 1.54× median ratio hides a reversal in the second pass. Turbo lost 18% on Qwen code. Only Mini code improved twice in every pass, with a turbo median gain of 7.8% and changing output hashes.

### Protocol

The [Wave 6 templates](V070-APPLE-M4-PRO-VS-LLAMACPP.json) and [request builder](../../tools/lab/macos/tiers.py) define the five performance cases. The JSON records filenames, arguments and the source text hash. MiniCPM5-15B-A2.5B Q4_K_M used DSpark and Qwen4-35B-A3B UD-Q4_K_S used DFlash2 with a resident R4 expert cache. Both ran depth seven at temperature zero and context 16,384. The summary inputs contained 2,129 and 5,548 tokens respectively. Output limits were 64 for summaries, 128 for prose, 160 for code and 192 for edits.

Each model used a single resident localhost server, one sequence at a time, with automatic Metal prefill. Wait for health and Qwen expert prewarm before starting the timer. The wall clock covers the nonstreaming request through JSON parsing. The session key combines the pass index, mode and case stem. Only the warm edit requested prompt caching. Every warm edit reused the full prompt (983 Mini or 985 Qwen tokens). Every other performance request reported zero cached tokens. Peak process RSS across the three passes was 10.09 GiB for Mini and 21.89 GiB for Qwen.

### Quality probes

Three additional prompts per tier and pass used a 96-token limit. The JSON includes the exact prompts and responses. All 18 square functions compiled as Rust 2021 libraries with a function signature check using rustc 1.100.1. The bounded LRU performance prompt ends at a token limit and was excluded from compilation. All 18 arithmetic responses ended with the correct answer, 76. Only Qwen returned the integer alone. Mini produced nine valid weather objects with the expected city, Oslo. Qwen enclosed all nine objects in Markdown fences, including strict. Direct JSON parsing therefore failed. This checks an explicitly requested object, without grammar constraints or a tool execution round trip.

No speculative response contained an identical span of 24 or more characters repeated three times consecutively. These probes cannot establish general reasoning, freedom from repetition or production tool reliability.

### Greedy response checks

Compare SHA-256 over the UTF-8 assistant content to a single no-draft reference per model, mode and case. Each cell covers eight requests repeated three times. The plain references served as hash controls only. Some ran concurrently with validation builds, so their timing is excluded from the performance table.

| Model | Strict | Fast | Turbo | Strict against CPU-only prefill |
| --- | ---: | ---: | ---: | ---: |
| Mini | 24/24 | 7/24 | 9/24 | 15/24 |
| Qwen | 24/24 | 21/24 | 18/24 | 21/24 |

In the JSON, compare `spec` with `same_plain` for the first three columns. Both used `OXE_METAL=auto`. The `cpu_plain` controls used `OXE_METAL=off`. Changing prefill affected Mini summary and both edits, plus Qwen summary. The 48 same-backend strict matches cover visible text only. They cannot establish zero-ULP logits, cross-backend accuracy, sampled parity or cache isolation.

The pruned modes failed their own plain references. Even within one mode, Mini fast prose and code, Mini turbo code and Qwen turbo code changed hashes between passes. Existing copy protection is one reason that disabling relaxed acceptance alone cannot guarantee a single fixed target. These measurements do not isolate the first divergent operation.

### Sparse attention

A separate turbo ablation alternated fresh servers in on/off, off/on and on/off pairs. The temporary OXE_M4_NO_SPARSE override zeroed the attention limits while leaving expert caps unchanged. The enabled configuration requested one middle chunk on Mini and a 256-token QSA limit on Qwen. Mini used the 2K template with 16,000 source characters to reach 4,432 input tokens. Qwen reused the 5,548-token summary. Both generated 64 tokens.

| Model | Pair 1 on / off | Pair 2 on / off | Pair 3 on / off | Matching hashes |
| --- | ---: | ---: | ---: | ---: |
| Mini | 46.2 / 50.0 | 102.3 / 39.6 | 78.8 / 52.2 | 1/3 |
| Qwen | 65.1 / 59.3 | 66.7 / 66.4 | 65.1 / 66.2 | 2/3 |

Rates are decode tok/s. Neither model won all three pairs. Even Mini's off arm varied from two drafted tokens to 86. These are end-to-end measurements of the switch, with different speculation work and sometimes different responses. They cannot isolate the cost of KV reads.

## Verification

Workspace Clippy on Rust 1.100.1 with all targets and warnings denied, formatting and both environment documentation checks passed. The release lab binary linked only system libraries and frameworks according to otool. No new runtime options survived cleanup.

The 21 workspace library test executables ran serially after clearing build artifacts to make room for stream fixtures. Results were **1,430 passed, 100 ignored and one failed**. The oxn suite passed when rerun from its crate directory so the relative Python fixture resolved. Qwen's `graph::s1_tests::fuse_gdn_and_attn_selftest` failed at one thread and reproduced in isolation from its crate directory. This [previously reported failure](V072-M4-SME2-PRODUCTION.md) remains open on the unchanged engine. The staged tree scan found zero issues in 1,339 tracked files.
