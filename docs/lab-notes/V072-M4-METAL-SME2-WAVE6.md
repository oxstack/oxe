# Wave 6 on Apple M4 Pro — resident verification and SME2

**Decision.** Keep the existing strict server dispatch. The M16 SMOPA inner loop was 2.24× faster than its single-core SDOT control. That gain covers twelve integer block sums for 16 output channels. The two resident target variants produced different greedy continuations on the long summary. No new backend demonstrated the blueprint’s ≥10% live decode improvement. Both prototypes remain lab-only.

[Raw observations and hashes](V072-M4-METAL-SME2-WAVE6.json) · [Measured implementation](https://github.com/oxstack/oxe/tree/c6ee474788c6cfc22b7e3b19a496c69a245d1a8e) · [Control](https://github.com/oxstack/oxe/tree/bbdb118e738453710ca265f187de19c00cb30c8d) · [Blueprint §5](https://github.com/oxstack/oxe/blob/4daa6cf55da67d87dd3ee4dcc98d02b3aff832b2/docs/lab-notes/V072-CHIEF-ARCHITECT-BLUEPRINT.md)

## HTTP comparison

The branch had shorter wall time on **16/16** requests, higher decode on **14/16**, and higher prefill on **6/13** measurable prompts against llama.cpp Metal, including all four long summaries. Three warm edits exceeded 2× on wall time. The 2,129-token MiniCPM5 summary was close at 2,996 versus 3,058 ms, with zero of five proposals accepted. Both MiniCPM5 summaries lost on decode.

Against main the counts were 14/16 wall, 14/16 decode and 10/13 prefill. These are single-run observations with unchanged server decode dispatch. For example, the branch was slower on MiniCPM5 cold edit and Qwen4 summary wall time. Neither direction isolates a kernel effect.

Each triple reads **branch / main / llama.cpp Metal**. Speedup divides llama.cpp wall time by branch wall time. Whole-prompt prefill excludes warm edits from the count. Their cache hits differ by engine. Decode uses each server’s reported rate. Wall time includes the complete localhost JSON request and response. See the JSON for individual cache counts, usage, accepted drafts and timings.

| Request | In → out | Prefill tok/s | Decode tok/s | HTTP ms | Wall vs llama |
| --- | ---: | ---: | ---: | ---: | ---: |
| mini prefill2k | 2129 → 64 | 995.2 / 724.1 / 898.0 | 75.0 / 70.4 / 92.3 | 2996 / 3854 / 3058 | 1.02× |
| mini prose | 32 → 128 | 221.2 / 220.9 / 333.4 | 119.0 / 117.7 / 101.4 | 1222 / 1233 / 1350 | 1.10× |
| mini code | 44 → 160 | 249.5 / 248.4 / 383.0 | 120.4 / 115.0 / 101.4 | 1507 / 1570 / 1685 | 1.12× |
| mini edit_cold | 983 → 192 | 907.5 / 849.8 / 925.5 | 115.4 / 132.0 / 97.2 | 2748 / 2612 / 3029 | 1.10× |
| mini edit_warm | 983 → 192 | — | 217.5 / 200.4 / 96.4 | 884 / 959 / 1996 | 2.26× |
| mini prefill4k | 3942 → 64 | 980.7 / 938.7 / 801.6 | 80.0 / 63.2 / 86.2 | 4821 / 5214 / 5654 | 1.17× |
| qwen prefill6k | 5548 → 64 | 616.4 / 634.7 / 564.1 | 58.4 / 57.5 / 42.9 | 10098 / 9859 / 11314 | 1.12× |
| qwen prose | 44 → 128 | 143.8 / 133.9 / 136.8 | 53.5 / 53.8 / 44.4 | 2700 / 2709 / 3185 | 1.18× |
| qwen code | 53 → 160 | 173.2 / 165.9 / 173.3 | 68.1 / 64.3 / 44.1 | 2656 / 2807 / 3910 | 1.47× |
| qwen edit_cold | 985 → 192 | 544.2 / 558.9 / 577.8 | 143.6 / 109.2 / 43.8 | 3148 / 3523 / 6064 | 1.93× |
| qwen edit_warm | 985 → 192 | — | 174.8 / 141.1 / 44.4 | 1101 / 1363 / 4348 | 3.95× |
| nano prefill2k | 2414 → 64 | 374.2 / 367.1 / 326.1 | 37.8 / 32.3 / 34.2 | 8158 / 8560 / 9251 | 1.13× |
| nano prose | 54 → 128 | 186.6 / 185.8 / 297.1 | 45.3 / 39.7 / 36.9 | 3115 / 3518 / 3626 | 1.16× |
| nano code | 65 → 160 | 191.6 / 202.3 / 243.9 | 42.0 / 36.7 / 36.5 | 4148 / 4685 / 4619 | 1.11× |
| nano edit_cold | 1066 → 192 | 377.8 / 377.1 / 335.1 | 61.4 / 54.8 / 34.7 | 5949 / 6334 / 8692 | 1.46× |
| nano edit_warm | 1066 → 192 | — | 98.0 / 86.2 / 33.7 | 1960 / 2228 / 5701 | 2.91× |

Apple M4 Pro, 48 GiB, macOS 27.2.1, 15 December 2026. MiniCPM5-15B Q4_K_M with DSpark, Qwen4-35B-A3B UD-Q4_K_S with BF16 DFlash2, Nanbeige4.3-3B Q6_K with Q4_K_M DFlash2. Temperature zero, thinking disabled, one sequence, context 16,384, up to seven draft tokens. Qwen4 reached 40/40 layers and 256/256 experts before requests. The warm edit immediately repeats the cold request with caching. The [llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) is identified by the retained CMake build directory and Wave 5 provenance. Its executable reports an unknown commit. The JSON pins the executable and libraries by digest.

One fresh process per engine and model, one sample per case. Main and llama.cpp ran in alternating order by model, then plain oxe, then the branch. Plain was used for correctness only and overlapped builds and file hashing. A preliminary graph timing under load was stopped and excluded. The timed HTTP runs and final graph runs were separate from builds. Startup, system load, shader caches and thermals can affect the differences. No repeated-block confidence or release claim.

Branch and main both matched fresh plain oxe on all 16 SHA-256 digests of UTF-8 message content, finish reasons and usage objects. Request hashes agreed across all four runs. These are HTTP content hashes. They do not certify hidden token IDs or an experimental verifier. The server still uses CPU decode and verification. Neither new lab path is selected for these runs.

Darwin wait4 peak RSS in GiB (branch / main) was 10.23 / 10.23 for MiniCPM5, 21.07 / 21.37 for Qwen4 and 5.47 / 5.48 for Nanbeige. MiniCPM5 used 0.0% process CPU over 60 seconds after the sweep at centisecond resolution. Median queue, render and tokenize times were 0.010, 0.070 and 0.071 ms. Maximum tokenization was 6.98 ms. This did not test SSE, a proxy, Linux swap limits or device-wide peak memory.

## Nanbeige target passes

The standalone graph keeps the packed weight arena, KV, normalization, rotary embedding, attention, SwiGLU, head and argmax on the GPU for a single command per submission. CPU supplies the initial KV for the matched target test. The last 16 rendered input tokens are teacher-forced after 49 or 2,398 tokens. Every submission starts at that same prefix. Timings include command completion and ID readback. They exclude prefill, drafting, audit copies and sampling. Median of seven passes after warmup. Each pass times the eight-worker CPU first, then rotates GPU cases.

| Prompt | M | CPU ms | Metal integer ms | Metal 8-row tile ms | Metal 16-row tile ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | 1 | 29.42 | 54.21 | — | — |
| code | 4 | 42.44 | 98.41 | — | — |
| code | 8 | 62.32 | 156.51 | 119.50 | — |
| code | 16 | 107.64 | 295.42 | 193.27 | 152.63 |
| prefill2k | 1 | 33.96 | 169.34 | — | — |
| prefill2k | 4 | 53.95 | 335.19 | — | — |
| prefill2k | 8 | 91.12 | 583.61 | 550.70 | — |
| prefill2k | 16 | 167.35 | 497.56 | 394.68 | 354.15 |

The integer path packs two groups of eight at M16. Widths between native sizes pad up to 4, 8 or 16. The replay checks the causal prefix at each width and rewinds the valid KV frontier. Matrix tiles use FP16 inputs and FP32 accumulation. At M16 two SIMD groups can unpack independently, or one group can reuse each weight fragment across two activation tiles. Both variants retain the integer vocabulary head. The audit compares all 166,144 logits and 44 hidden layers per row. The CPU KL direction is KL(CPU ‖ GPU).

The shared M16 tile improved on two M8 groups by 1.27× on code and 1.11× on the summary. The corresponding CPU times were still lower at 107.64 and 167.35 ms. The long-prefix M16 schedule uses four attention SIMD groups per head while M8 uses one. Compare the two M16 variants to isolate tile sharing.

Integer Metal M16 matched serial integer Metal bitwise for logits and taps on both prompts. The padded replay matched serial winners at all widths. The two matrix tilings also matched one another bitwise. All paths agreed on 16/16 teacher-forced winners in each test. At 49 prefix tokens, integer logits matched CPU exactly and matrix mean KL was 0.001780. At 2,398 prefix tokens, **2,658,302 of 2,658,304 integer Metal logits differed from CPU**. Mean KL was 0.002565 for integer and 0.000784 for matrix. The cause is unresolved. This comparison cannot establish which backend is closer to independent FP32 or llama.cpp logits.

The DFlash2 replay uses the full rendered prompt with resident prefill, a CPU draft and one resident eight-row target per round. The hashes cover the initial prediction and 64 more greedy IDs as little-endian u32. For the 65-token code request, integer and matrix targets produced the same 65 IDs in 15 rounds at 24.80 and 31.45 tok/s respectively. On the 2,414-token summary, integer reached 5.24 tok/s over 20 rounds and matrix reached 5.30 over 21. **Their greedy hashes diverged.** The matrix path fails the strict promotion gate. The server runs have different generation budgets and speculative schedules.

## Projection experiments

| Slice | M | NEON µs | SME2 µs | Metal µs | NEON / SME2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mini | 1 | 16.70 | 9.38 | 263.96 | 1.78× |
| mini | 2 | 33.27 | 9.80 | 262.38 | 3.39× |
| mini | 4 | 65.84 | 9.20 | 260.50 | 7.16× |
| mini | 7 | 115.53 | 10.29 | 254.21 | 11.22× |
| mini | 8 | 131.52 | 10.52 | 253.46 | 12.50× |
| mini | 16 | 266.30 | 17.96 | 261.71 | 14.83× |
| qwen | 1 | 26.43 | 11.74 | 287.96 | 2.25× |
| qwen | 2 | 52.37 | 12.12 | 273.79 | 4.32× |
| qwen | 4 | 105.30 | 12.47 | 286.67 | 8.44× |
| qwen | 7 | 184.36 | 13.82 | 286.46 | 13.34× |
| qwen | 8 | 211.22 | 14.20 | 287.33 | 14.87× |
| qwen | 16 | 421.98 | 22.26 | 291.29 | 18.96× |
| nano | 1 | 0.84 | 5.01 | — | 0.17× |
| nano | 2 | 1.57 | 5.02 | — | 0.31× |
| nano | 4 | 3.37 | 5.06 | — | 0.67× |
| nano | 7 | 5.96 | 6.37 | — | 0.94× |
| nano | 8 | 6.85 | 6.30 | — | 1.09× |
| nano | 16 | 13.75 | 6.15 | — | 2.24× |

MiniCPM5 and Qwen4 use the first FP32 MoE router in each GGUF, K=2,048 and N=160 or 256. The exact FMOPA variant uses four ZA tiles and the 16-lane NEON fold from the existing router reference. The standalone Metal control uses one thread per output and the same fold, including a synchronous command boundary. The JSON also retains a sequential FMA control with a different reduction order. Each comparison requires finite, bit-identical results against its corresponding NEON loop.

Nanbeige uses the first 16 rows of layer zero’s Q6_K gate projection. SMOPA consumes four groups of four signed codes, multiplies each 16-code result by its signed subgroup scale and keeps the running sums in Z16–Z31. It compares all twelve integer block sums per output against NEON SDOT. Final floating block scaling and the rest of the FFN are outside this test. The GPU graph above measures the full target. BFMOPA has a signed two-word arithmetic check only.

At M16 the ordered FMOPA panel took 17.96 µs for MiniCPM5 and 22.26 µs for Qwen4. The corresponding single-thread NEON loops took 266.30 and 421.98 µs. On Nanbeige the signed partials took 6.15 versus 13.75 µs at M16, but 5.01 versus 0.84 µs at M1. This favors a width-specific follow-up. A deployed router would need either persistent repacked weights or a measured conversion cost. The current engine shares work with other expert projections at the router barrier.

Deterministic synthetic activations, real weights, hot prepacked weight panels. CPU and SME2 each use one thread, with activation packing and streaming entry/exit included. Each sample averages 32 router or 64 Q6_K calls, alternating order. Metal times one command per sample with resident buffers. Seven samples after one warmup. These controls do not include persistent weight conversion, engine worker synchronization or routing and expert selection. The engine already divides output rows among workers. A single-core ratio cannot predict service throughput.

## Reproduction and gates

Build with Rust 1.100.1, the pinned Flash libraries including the M1 fallback, and release debug info disabled. Use the JSON controls and [chat request builder](../../tools/lab/macos/tiers.py) with the pinned source text. Render Nanbeige inputs via `/apply-template` with `return_tokens=true` and save space-separated decimal IDs. For each raw projection slice, seek to the absolute byte offset in `raw_slices` in the corresponding hashed GGUF (first shard for Qwen4), read the stated byte count and verify the digest.

```sh
export CARGO_PROFILE_RELEASE_DEBUG=0
cargo +1.100.1 build --release --locked -p server --features flash
cargo +1.100.1 build --release --locked -p oxe-metal --example metal_graph
target/release/examples/metal_graph "$NANO" wide "$IDS"
target/release/examples/metal_graph "$NANO" "$DRAFT" gpu-prefill "$IDS"
target/release/examples/metal_graph "$NANO" "$DRAFT" gpu-matrix "$IDS"
clang -march=armv9.2-a+sme2 -c tools/lab/macos/wave6.S -o wave6.o
clang++ -std=c++17 -O3 -Wall -Wextra -Werror -mcpu=apple-m1 -fobjc-arc \
  -framework Foundation -framework Metal tools/lab/macos/wave6.mm wave6.o -o wave6
./wave6 "$SLICE"
```

Only the standalone probe links the new assembly. It checks FEAT_SME2 and F32F32, I8I32 and B16F32 before any streaming instruction. Each leaf checks for 512-bit streaming vectors before loading panels. Earlier Macs were not physically tested. No environment switches were added.

Rust 1.100.1 passed workspace Clippy across all targets with warnings denied, workspace formatting, all oxe-metal tests and the GGUF environment documentation tests. The repository scan found zero issues. The oxe server, graph example and assembly harness linked only system libraries and frameworks. The build emitted existing Vulkan shader fallback warnings. Full workspace tests, independent FP32 and llama.cpp logit quality gates, and full cross-backend cache qualification remain outside these results.
