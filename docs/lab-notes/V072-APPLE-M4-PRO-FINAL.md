# oxe v0.7.2 release benchmark on Apple M4 Pro

[Raw receipts](V072-APPLE-M4-PRO-FINAL.json) · [Measured source](https://github.com/oxstack/oxe/tree/8f3a8b62027a07cf38b3f7e1625b935b73117cbd) · [Wave 6B protocol](V072-M4-SME2-PRODUCTION.md)

On this 48 GiB Mac, strict oxe finished **16/16** requests sooner by median HTTP wall time and decoded faster on **14/16** than a fresh run of llama.cpp Metal `a4b2f3b`. Whole-prompt prefill was faster on **7/13**. Each count compares unrounded three-pass medians. Small differences can reverse across runs.

**48/48 strict greedy comparisons matched fresh plain oxe.** Each comparison required identical request SHA-256, UTF-8 response content SHA-256, finish reason and full usage object. This checks visible output at the default strict setting. It cannot establish hidden token-ID equality or zero ULP error in logits. Metal serves as a speed comparison only.

## Medians by request

Each pair reads **oxe / llama.cpp Metal**. Higher rates and lower wall times are better. The token column gives oxe prompt and completion counts.

| Request | Tokens in / out | Prefill tok/s | Decode tok/s | HTTP ms |
| --- | ---: | ---: | ---: | ---: |
| Mini prefill2k | 2129 / 64 | 990.7 / 899.4 | 98.2 / 89.4 | 2805 / 3079 |
| Mini prose | 32 / 128 | 235.3 / 303.6 | 119.3 / 96.8 | 1220 / 1418 |
| Mini code | 44 / 160 | 258.9 / 344.9 | 121.1 / 97.8 | 1499 / 1754 |
| Mini edit cold | 983 / 192 | 914.9 / 922.9 | 131.4 / 93.0 | 2564 / 3119 |
| Mini edit warm | 983 / 192 | — | 219.0 / 93.4 | 882 / 2073 |
| Mini prefill4k | 3942 / 64 | 979.2 / 834.1 | 80.3 / 82.5 | 4826 / 5499 |
| Qwen prefill6k | 5548 / 64 | 615.8 / 564.9 | 57.4 / 42.0 | 10138 / 11332 |
| Qwen prose | 44 / 128 | 144.0 / 131.4 | 56.4 / 42.8 | 2581 / 3305 |
| Qwen code | 53 / 160 | 177.2 / 165.3 | 63.5 / 43.3 | 2815 / 3994 |
| Qwen edit cold | 985 / 192 | 547.3 / 573.9 | 131.5 / 42.8 | 3341 / 6181 |
| Qwen edit warm | 985 / 192 | — | 167.7 / 42.5 | 1154 / 4558 |
| Nano prefill2k | 2414 / 64 | 375.3 / 350.4 | 30.4 / 33.3 | 8533 / 8783 |
| Nano prose | 54 / 128 | 183.0 / 292.9 | 40.0 / 36.2 | 3512 / 3689 |
| Nano code | 65 / 160 | 204.3 / 248.2 | 38.6 / 36.3 | 4492 / 4648 |
| Nano edit cold | 1066 / 192 | 375.4 / 362.0 | 53.7 / 34.9 | 6437 / 8413 |
| Nano edit warm | 1066 / 192 | — | 85.5 / 34.9 | 2256 / 5513 |

## Strict oxe resource use

| Model | Max process RSS GiB | Max idle CPU % | Accepted / proposed |
| --- | ---: | ---: | ---: |
| Mini | 10.23 | 0.0 | 1,212 / 1,512 |
| Qwen | 20.94 | 0.0 | 1,677 / 2,397 |
| Nano | 5.48 | 0.0 | 1,678 / 2,628 |

Across the 48 speculative requests, tokenization took a median 0.157 ms and peaked at 3.431 ms. The HTTP remainder was 7.925 ms at the median and 14.19 ms at maximum. It exceeded 3 ms on 46/48 requests. Defender was present on 48/48 with measurable CPU time on 48/48. These observations do not isolate its effect on performance.

Qwen loaded the BF16 draft file and reported `quant=q4_k` under automatic dispatch in all three passes. No BF16 override was applied.

## Reproduction

On 16 December 2026 the Mac ran macOS 27.2.1 arm64 with 48 GiB unified memory, eight performance cores and four efficiency cores. Build [8f3a8b6](https://github.com/oxstack/oxe/tree/8f3a8b62027a07cf38b3f7e1625b935b73117cbd) with Rust 1.100.1, `CARGO_PROFILE_RELEASE_DEBUG=0` and the release stamp `OX_BUILD_VERSION=0.7.2`. The checkout's Cargo package version is 0.7.1. These are local release builds. Both reported 0.7.2. The production ggml archives including M1 matched [Wave 6B](V072-M4-SME2-PRODUCTION.json) by SHA-256. With `OXF_GGML_PROD` pointing to those archives and `OpenMP_ROOT` unset, run

```sh
cargo +1.100.1 build --release --locked -p server --features flash --bin oxe-server
cargo +1.100.1 build --release --locked -p oxe-cli --bin oxe
```

The server reported `Compiled flash: yes`. Both binaries linked only system libraries and frameworks. The local [llama.cpp Metal build](https://github.com/ggml-org/llama.cpp/tree/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) matched the Wave 6B executable and nine library hashes. All Metal measurements here are fresh.

Use the JSON `controls` argument lists with local files substituted by basename. Only HOME, PATH, TMPDIR and LANG were inherited where present. No OpenMP or KMP overrides were supplied. On eight P-cores the [Darwin defaults](../../crates/server/src/defaults.rs) select eight OpenMP threads and zero block time. These values follow from startup code and topology. They were not separately instrumented. Engine CPU pools are independent.

- Mini is MiniCPM5-15B-A2.5B Q4_K_M with DSpark. Qwen is Qwen4-35B-A3B UD-Q4_K_S with the DFlash2 BF16 file. Nano is Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M.
- Generate strict `lab` bodies with [tiers.py](../../tools/lab/macos/tiers.py) `request_body`, the [prompt manifest](V070-APPLE-M4-PRO-VS-LLAMACPP.json) and `git show v0.5.18:crates/server/src/workspace_sam.rs`. Use the table order. Set `X-Oxe-Session` to plain, strict or metal followed by a hyphen and the case stem before any underscore. All request digests matched Wave 6B.
- Use 16,384 context, one sequence, greedy temperature zero, thinking disabled, automatic Metal for oxe and a draft cap of seven for speculation. Summary, prose, code and edit limits were 64, 128, 160 and 192 tokens. Only the immediate repeat of the edit enabled prompt caching.
- First run one plain oxe control per model with `--spec-type none`. Then run Mini, Qwen, Nano in each of three passes. Retaining the Wave 6B rotation with its old main arm removed gives oxe first in passes one and two, Metal first in pass three. Each model and arm started a fresh process every pass. Wait for health and for Qwen oxe to finish prewarming all 40 layers at 256/256 experts before timing. No build or competing benchmark ran during measurement. Send SIGTERM after the idle sample and wait for exit before starting the next process.

## Reading the receipts

Wall time covers the localhost non-streaming chat POST through JSON parsing. The servers report prompt and decode rates. Warm edit reuses different amounts of KV, so the table omits its prefill rate. The JSON preserves the reported values. `http_remainder_ms` subtracts server prompt and predicted milliseconds from HTTP wall time. It includes other request work and timing boundary differences. It does not isolate network, SSE or proxy latency. Null timing fields indicate unavailable counters.

Each row inherits its server's lifetime peak RSS from Darwin `wait4` and `idle_cpu` in percent of one core. Idle CPU uses the change in process CPU time at centisecond resolution over five seconds after a one-second settling period following the last response. RSS includes startup and excludes separate processes. Neither metric measures an individual request in isolation.

Process snapshots immediately outside each timed interval record Defender presence and CPU seconds for Defender and other background processes, excluding the server. Deltas cover processes visible in both snapshots and can miss short-lived work. Three observations per cell leave uncertainty from background activity, cache state, scheduling, thermals and adaptive drafting.
