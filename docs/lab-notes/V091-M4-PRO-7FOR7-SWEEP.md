# M4 Pro preview for v0.9.1

The opt-in build led [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) on all seven workloads. It led oxe v0.9.0 on five. Prose and code fell by 0.18 and 0.24 tok/s. These three passes cannot establish the cause of such small differences. The long chain was opt-in for this sweep. The [subsequent agent-turn run](V091-M4-PRO-AGENT-TTFT.md) used the new automatic default on eligible Macs. Neither short prompt reaches the 6,145-row threshold for the extended path.

## Three-pass medians

All rates are tokens per second. The first two rows cover whole-prompt prefill and the last five measure sustained decode. See [timings, hashes and audit records](V091-M4-PRO-7FOR7-SWEEP.json).

| Workload | Candidate | llama.cpp v1.2.0 | oxe v0.9.0 |
|---|---:|---:|---:|
| 4,096 input | 633.65 | 520.23 | 627.65 |
| 16,320 input | 641.95 | 503.90 | 445.47 |
| Prose | 68.35 | 43.87 | 68.53 |
| Code | 73.16 | 43.89 | 73.40 |
| Cold edit | 117.15 | 43.44 | 116.61 |
| Warm edit | 146.13 | 43.72 | 144.98 |
| Sampled prose | 81.42 | 44.92 | 79.44 |

All three 16K requests used one 40-layer chain. Whole-prompt speed rose 27.4% over llama.cpp and 44.1% over v0.9.0. The warm edit reused 985 of 985 prompt IDs on oxe and 981 on llama.cpp.

## Strict checks and head cost

All 21 candidate token sequences matched a separate `--spec-type none` process on the same Metal backend, prompt schedule and KV layout. This includes three 48-token sampled sequences with seed 42. The new 16K schedule produced a different continuation from the older hybrid schedule. Its teacher-forced trace reproduced the candidate HTTP output hash.

| Width | v0.9.0 calls | Median head ms | Median head share of GPU | Audit calls with counters | Full head ms in audit | Screen including reduction ms |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 38 | 2.448 | 7.79% | 35 | 2.447 | 14.357 |
| 25 | 13 | 19.252 | 11.90% | 10 | 19.283 | 80.237 |

The screen saved no time. It remains a shadow diagnostic. All 587 live winning IDs and logit bit patterns matched in 86 checks. The subsequent sampled control used the ordinary full head. Stage timestamps can overlap. One invalid timestamp sample in each profile was excluded from timing. The bitwise comparisons still ran.

The model-free tests covered 248,320 outputs, 2,048 input channels and every width from 1 through 25 for Q5_K, Q6_K and Q8_0. All 975 winning IDs and FP32 scores matched. Every exhaustive score was inside its interval and every recomputed survivor was bit-identical. The test includes a zero row for ties and a zero suffix to force pruning. The selector test checked tied pools and partial tails across both band boundaries through 16,384 rows.

## Full-vocabulary quality

On the same 16,320 IDs and 64 teacher-forced predictions, all 248,320 logits per row were finite. Mean KL is measured in nats from the reference to the engine. Top-1 agreement counts rows. The independent FP32 reference uses dequantized projections, FP32 K/V and CPU attention.

| Reference | Engine | Mean KL | Top-1 | Max absolute error |
|---|---|---:|---:|---:|
| FP32 | Candidate | 0.00250327 | 62/64 | 2.6152 |
| FP32 | v0.9.0 | 0.00281123 | 61/64 | 3.3263 |
| FP32 | llama.cpp Metal | 0.00363621 | 63/64 | 3.0232 |
| llama.cpp Metal | Candidate | 0.00326222 | 63/64 | 2.1485 |
| llama.cpp Metal | v0.9.0 | 0.00372695 | 62/64 | 2.9791 |

The candidate cleared 0.0032 against FP32. Its KL against llama.cpp Metal improved over v0.9.0 but exceeded 0.0032. These comparisons measure cross-backend rounding and schedule differences. The lossless speculation check uses the same backend for both runs.

For this local run, adapt [qwen_metal_reference.rs](../../crates/server/examples/qwen_metal_reference.rs) to accept 16,320 prompt IDs and 16,384 IDs including the continuation. Allow 256 KiB of ID text and replace the summary-specific boundary check with the benchmark prompt hash. Generate the continuation in one candidate prefill. Force the same sequence through v0.9.0 with quiet passes of 4,096 rows three times and a final 4,032-row prefill. Save its logits in the comparison tool's `cpu` slot. This slot contains the hybrid control, including Metal steps. Use [qwen_fp32.py](../../tools/lab/macos/qwen_fp32.py) with the same llama.cpp checkout. In both copies of [metal_reference.cpp](../../tools/lab/macos/metal_reference.cpp) raise the ID limit to 16,384 and set batch to 16,384 and microbatch to 2,048. The Metal reference offloaded 42/42 layers. Keep the prompt IDs, weights and raw logits local.

With `OXE_METAL_QWEN_PREFILL=0`, `OXE_METAL_QWEN_LONG=1`, `OXE_METAL_WY_AUDIT=1` and `OXE_METAL_GROUPED_AUDIT=1`, the CPU comparison used one 16,320-row prefill. Across 30 WY layers, the maximum absolute errors were 0.0000673533 in state and 0.00000491738 in output. The minimum pre-combine cosine was 0.999601615 over 117 expert bands (6,144 + 6,144 + 4,032 rows in layers 0–38). The reference crops layer 39 to one row. Singleton checks are excluded from the band statistic.

## How to reproduce the comparison

Use a 48 GiB Apple M4 Pro on macOS 27.3. The model is Qwen4-35B-A3B UD-Q4_K_S with the local second GGUF shard and an existing R4 expert sidecar. All three engines read the same model files. Build both oxe binaries with Rust 1.100.1, the pinned production ggml sources and `OpenMP_ROOT` unset. Use `cargo build --release --locked -p server --features flash --bin oxe-server`. Build [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) with Metal, OpenMP off and the server target. The oxe control is [v0.9.0](https://github.com/oxstack/oxe/commit/b1cfb3e8).

Start a fresh process per pass with a fresh XDG cache. Use loopback, model and port on oxe, plus `OXE_METAL_QWEN_LONG=1` only on the candidate. For llama.cpp add `-np 1 -c 16384 -ngl 999 --no-warmup`. Wait six seconds after health and use nonstreaming `/completion`. The first pass in the JSON's preliminary section overlapped builds and preceded the diagnostic head integration. It is excluded from the medians. The measured order was llama.cpp, control, candidate, control, candidate, llama.cpp, candidate, llama.cpp, control. The final change to restrict the optional diagnostic to strict greedy requests and the streamed-model admission guard do not affect these timed requests. Filesystem cache and clocks were uncontrolled.

Prepare the token arrays once with [live.py](../../tools/lab/m4-night/live.py) using the v0.5.18 source and thinking off. Keep the first 16,288 and final 32 IDs of its long prompt. Use 64 outputs per prefill, 128 prose, 160 code, 192 per edit and 48 sampled prose. All requests are greedy except the last at temperature 0.6 and seed 42. Only the repeated edit enables prompt caching and reuses the session. Each engine reports its own decode rate. The JSON records the actual cache hit, output count, wall time and SHA-256 of little-endian uint32 IDs. At 16,320 + 64 both servers flagged the context limit and returned all 64 IDs.

## Memory and replay

The long path requires resident admission and a recommended Metal working set of at least 32 GiB. The selector uses a 4,096-word slice of the idle query buffer per row. A 6,144-row band yields at most 1,024 allocated tiles, keeping the projection buffer within 512 MiB. Expert ranks are local to a band. Shared expert results, QSA history and recurrent state span the entire prompt. Long Q5_K and Q6_K projections expand into the existing packed panel. The v11 identity distinguishes the extended schedule, KV layout, residency and step backend.

The screen computes a 1,792-element partial dot and bounds the remaining 256 terms by the product of their L2 norms. It keeps ties, recomputes survivors in the original lane order and compares the ID and winning FP32 bits against the exhaustive head. The audit preserves full rows because a later rewind can request any logit. Run `bash crates/qwen4exp/tests/metal_step.sh --full-head` for the deterministic packed-weight test. The live audit uses `OXE_METAL_HEAD_AUDIT=1` with `OXE_METAL_STEP_PROFILE=1`. These diagnostic passes are excluded from throughput.

## Independent shader check

[PR #313](https://github.com/oxstack/oxe/pull/313) at [85273f7a](https://github.com/oxstack/oxe/commit/85273f7aefd5690b2c609afd3e6e0e10bcd15cce) passed both Metal scripts in a separate worktree on this M4 Pro. Q3_K, Q4_K and Q4_0 step and panel widths 1–25 matched raw double dots. Steps also matched singleton execution. The initial window build lacked ggml headers. After the production build the script passed without a shader compilation error.
