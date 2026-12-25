# Round 8 Snapdragon X Elite device qualification

**Open performance gate.** Both models passed the strict, shadow and contract checks. Only MiniCPM5 prose met the three-mode speed ordering in the fresh-process comparison.

[Measured code](https://github.com/oxstack/oxe/tree/d25b8ca440845d8e7d3f41c10603b478fbaf77a0) includes Round 7 and main through `44a1088e`. [All 334 final request and probe receipts](V011-ROUND8-SNAPDRAGON-X-ELITE-MEGA-1.csv) cover 22 processes on Linux aarch64, Snapdragon X Elite, 12 Oryon cores, 32 GiB, Hexagon v73. The offline locked Rust 1.100.1 release build used `flash-npu-device`. Server SHA-256 was `434a67e14faca33a5aa972a2c33150c18b773b50725bff636883cbcae538ff19`.

## Protocol

Run [snapdragon_visit.py](../../tools/bench/snapdragon_visit.py) via [snapdragon_scope.sh](../../tools/bench/snapdragon_scope.sh) with no CPU list, thread, cache-maintenance, SAM or HMX share overrides. MiniCPM5 Q4_K_M used DSpark depth seven. Qwen4 UD-Q4_K_S used native MTP depth three. The runner selected device prefill, 8192 context, 2048 microbatch, strict NPU errors, prewarm, a 15360 MiB Qwen4 expert ceiling and `OXE_FORBID_FALLBACK=1`. These are controlled device runs with automatic team selection and cache policy. Every scope used `OXN_ATTENDED=1`, `MemoryMax=26G` and `MemorySwapMax=0`.

## Strict pairs

Each of ten cycles ran prose, code, cold edit, warm edit and 4096 tokens first plain and then speculative. Each comparison covers 32 greedy IDs and a digest of all 32 full-vocabulary logit rows. All 100 speculative requests drafted. Rates average the 20 whole-prompt 4K visits per model, including repeat cycles.

| Model | Exact pairs | IDs | Distinct 4K ID / logit hashes | 4K tok/s |
| --- | ---: | ---: | ---: | ---: |
| MiniCPM5 | 50/50 | 1600/1600 | 1 / 1 | 814.34 |
| Qwen4 | 50/50 | 1600/1600 | 1 / 1 | 323.04 |

## First requests in fresh processes

The first sweep used strict, fast and turbo with three cycles per process. The reverse sweep used turbo, fast and strict with one cycle each. Each cell averages cycle zero of two processes. Subsequent cycles can copy earlier outputs through SAM and remain separate in the CSV. Only warm edits reused prompt KV. All rates are tok/s. Prefill covers all 4096 input tokens. Decode covers 32 output tokens. Fast and turbo use approximate decoding.

| Model | Mode | 4K prefill | Prose | Cold edit | Warm edit |
| --- | --- | ---: | ---: | ---: | ---: |
| MiniCPM5 | strict | 744.88 | 60.73 | 65.60 | 59.15 |
| MiniCPM5 | fast | 791.51 | 62.08 | 64.03 | 48.16 |
| MiniCPM5 | turbo | 773.62 | 66.64 | 45.42 | 80.88 |
| Qwen4 | strict | 330.85 | 21.32 | 31.41 | 39.98 |
| Qwen4 | fast | 339.51 | 23.42 | 24.84 | 38.59 |
| Qwen4 | turbo | 333.65 | 21.10 | 27.66 | 28.90 |

The MiniCPM5 turbo cold edit drafted 26 and 38 tokens for the same output, yielding 65.23 and 25.61 tok/s. Both Qwen4 turbo warm edits drafted 19 and returned identical IDs but ran at 20.27 and 37.52 tok/s. Proposal work alone does not explain the spread. The router changes did not resolve edit inversions. Two fresh observations per mode cannot establish a sustained advantage.

## Diagnostics and remaining limits

* Cached Qwen4 MoE descriptors, gather indices and completed outputs now use the existing cache maintenance by default. `OXE_QWEN4_SYNC_BANKS=0` opts out. The strict sample cannot prove stale cache lines caused every earlier discrepancy.
* A pilot holding native MTP timing estimates fixed still produced two turbo 4K hashes across three requests. The singleton pruning pass uses expert frequency across neighboring lanes, which varies with proposal history. The final build keeps adaptive timing and per-token pruning and skips that extra pass on native eight-worker X Elite device MTP. Four turbo 4K outputs across two processes shared SHA-256 `64dc5d3c23a2145b49ea7c4b9a1c46c0b204b394babf6460e06297aa7813364d`. This is a short stability sample.
* The 15-expert MiniCPM5 fast pilot tripped shadow strict after two matching IDs with mean KL 0.006253. The limit is per row. Keeping all 16 experts in fast mode preserved the 0.01 limit. Turbo retains at least 13. Both final fast probes matched 4/4 rows at zero mean KL and zero fallbacks.
* All six schema and arithmetic JSON checks and six Python AST contracts passed in their requested modes. No backend fallback was reported. The MiniCPM5 strict pair process reported reduced hot-slab allocation. Every final scope recorded 506640 reserved CMA pages before and after, zero allocation and release deltas, zero failures and zero peak swap bytes.
* An earlier MiniCPM5 pilot concurrent with compilation stopped after ten exact pairs when the original NPU prefill backend could not be restored. Its scope balanced. The final suite ran after compilation and excludes that incomplete pilot.

Formatting, workspace all-target Clippy excluding qwen4exp with warnings denied, CLI environment scrubbing, 36 focused server checks including startup key uniqueness, ten placement tests, eight barrier tests, both environment documentation checks and the SDK and secrets scan passed.
