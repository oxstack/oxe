# Track 3A · Exact constrained output projection

Base revision `62292f7` (v0.6.0). These are development measurements on
`n0rpan`, an x86_64 host running QEMU 11.1.2 with `-cpu max` for AArch64.
The results measure emulated CPU kernel latency only. Snapdragon throughput,
whole-request latency, cache residency and physical DRAM counters remain unmeasured.

## Q6_K projection microbenchmark

Synthetic repacked weights, width 2,048, one prequantized activation, one
thread, one warmup and the median of five calls per case. Both paths use
`kernels_sys::gemv`. The restricted path includes panel selection. The timer
excludes allocation, repacking, token filtering, normalization, sampling,
transformer execution and KV handling. Each case checks the selected FP32
values against the exhaustive output with `to_bits()`.

The fixtures use the MiniCPM5 output shape in the engine's Q6_K dispatch
(130,560 rows, 219,340,800 bytes) and the Qwen4 shape (248,320 rows,
417,177,600 bytes). Each row takes 8 blocks × 210 bytes. Uniformly spaced
IDs include both endpoints. The packed kernel reads eight interleaved rows
per panel. Every ID here hits a distinct panel. Saved bytes equal
`(vocabulary - 8 × legal count) × 1680` and describe weight payload only.
Speedup is full time divided by restricted time.

| Rows | Legal IDs | Full ns | Restricted ns | Speedup | Weight bytes saved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 130,560 | 2 | 441,042,069 | 47,772 | 9,232.23× | 219,313,920 |
| 130,560 | 16 | 441,042,069 | 393,806 | 1,119.95× | 219,125,760 |
| 130,560 | 64 | 441,042,069 | 1,661,289 | 265.48× | 218,480,640 |
| 130,560 | 256 | 441,042,069 | 6,783,262 | 65.02× | 215,900,160 |
| 130,560 | 1,024 | 441,042,069 | 27,866,052 | 15.83× | 205,578,240 |
| 248,320 | 2 | 826,952,296 | 49,089 | 16,845.98× | 417,150,720 |
| 248,320 | 16 | 826,952,296 | 399,745 | 2,068.70× | 416,962,560 |
| 248,320 | 64 | 826,952,296 | 1,590,030 | 520.09× | 416,317,440 |
| 248,320 | 256 | 826,952,296 | 6,660,600 | 124.16× | 413,736,960 |
| 248,320 | 1,024 | 826,952,296 | 27,038,148 | 30.58× | 403,415,040 |

Run on AArch64 or with an AArch64 Cargo linker and runner configured.

```sh
cargo test --locked --target aarch64-unknown-linux-gnu -p model --lib restricted_head -- --include-ignored --nocapture
cargo test --locked --target aarch64-unknown-linux-gnu -p qwen4exp --lib -- verify_relax compact_idx_and_scratch
cargo test --locked -p server --lib json_ff
OXE_CONSTRAINED_TREE=off cargo test --locked -p server --lib json_ff
```

The emulated run used Rust 1.100.0, test profile opt-level 1, GCC 14.3.1
and the production ggml archive for Qwen graph tests.

## Scope and correctness

- The prompt retains a reusable full output row. During strict schema decoding
  the server enumerates the same bitset used by the sampler. It preserves
  vocabulary order, nonfinite handling, penalties, ties, stopping rules, EOG,
  logprobs and RNG consumption. Only the live path samples. Unconstrained
  requests never get an implicit grammar.
- `OXE_CONSTRAINED_TREE=auto` and `on` allow the optimization with JSON
  fast-forward. Set `off` for full-head masking with the existing batching.
  `OXE_CONSTRAINED_ROWS` defaults to 2,048. Larger decisions and unrestricted
  string bodies retain the full head. A decision can have more legal IDs
  than fit in the tree. Missing branches resume normal execution.
- The compiler explores at most 16 input lanes, limited by available verify
  slots and remaining context. Forced spans occupy lanes with no requested
  scores. The runtime commits the consumed path before a miss, yield or exit.
  Core uses its pure-attention tree verifier. Qwen uses the recurrent graph
  verifier and returns compact scores. Draft engines that require full
  predictions or additional state updates retain their ordinary paths.
- Q4_K and Q6_K use eight-row panels, Q8_0 uses four. Adjacent panels
  coalesce. F16 uses ggml's per-row dot in the Qwen graph. The Core loader
  uses packed quantized output weights. Unsupported layouts can still run
  an exhaustive projection. Only legal scores reach the sampler.
- Tests cover synthetic MiniCPM5 and Nanbeige GGUFs, packed GEMVs and
  Qwen graph outputs. Server comparisons use a causal test engine and a
  byte-level tokenizer with multi-byte merges. They exercise nested schemas,
  booleans, optional keys, arrays, numbers, escaped enum literals, greedy and
  seeded sampling, and truncation. These fixtures do not establish end-to-end
  speed or accuracy on a deployed checkpoint.
