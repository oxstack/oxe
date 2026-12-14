# Wave 8 and HTTP batching on Snapdragon X Elite

Lenovo Yoga Slim 7x, X1E80100, 12 Oryon cores, Linux AArch64 7.3.6-47-omarchy,
14 December 2026. [Measured source](https://github.com/oxstack/oxe/tree/c11cca21b6f09d1f6d996491ab26e585fdf1190a)
and [measurements with per-request SHA-256](X-ELITE-HYPERDRIVE-WAVE8-BATCH.json).

**Strict parity failed on the shared system prompt.** MiniCPM batching on
matched the uncached serial reference 15/15 across all widths. Batching off
with prompt caching matched 5/15. Short prompts matched off vs on 15/15.
Qwen4 DFlash2 matched plain 6/6 in each build.

## Wave 8 on CPU 7

After both release builds finished, `bash tools/wave8/run.sh 7` (GCC 16.1.1)
passed the off and on checks. The harness compares buffers byte for byte
(**0 ULP on tested vectors**), including GDN state, readout and journal
and the routed MoE callback. It compares attention and GDN against
`fc2ee02` and down projection against one GGML GEMV per lane.
Each ratio is reference time divided by Wave 8 time using alternating
runs and seven-sample medians. The linked data includes all sweep times
in µs. M counts queries, recurrent steps or projection lanes.

V4 and V8 measure `qwen4_attn`, GDN measures `gdn_x4`, and Q4K and Q6K
measure `ffn_moe_down` with Q4_K and Q6_K weights respectively.
Attention uses Q8_0 keys. V4 and V8 denote Q4_0 and Q8_0 values.
Stream sweeps rotate 64 buffers at 512 positions and eight at 5,548.
M=1 retains the single-query block loop. GDN uses 128 × 128 states.
Down projections use 2,048 × 512 weights. See the
[harness description](ARM64-WAVE8-QWEN4-CORE.md) for shapes and dispatch.

| Kernel and positions or banks | M=1 | M=2 | M=4 | M=8 | M=16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GDN 8 | 0.946× | — | 1.004× | 1.007× | 1.006× |
| GDN 512 | 1.011× | — | 1.045× | 1.044× | 1.026× |
| Q4K 1 | 1.347× | 2.197× | 2.499× | 2.771× | 2.859× |
| Q6K 1 | 1.436× | 2.470× | 3.830× | 5.189× | 6.116× |
| Q4K 64 | 1.283× | 2.223× | 2.449× | 2.769× | 2.832× |
| Q6K 64 | 1.076× | 2.034× | 3.544× | 4.934× | 6.053× |
| V4 512 | 1.000× | — | 1.119× | 1.130× | 1.054× |
| V4-stream 512 | 0.998× | — | 1.115× | 1.117× | 1.044× |
| V8 512 | 1.002× | — | 1.126× | 1.128× | 1.054× |
| V8-stream 512 | 1.001× | — | 1.114× | 1.116× | 1.044× |
| V4 5548 | 1.001× | — | 1.115× | 1.121× | 1.046× |
| V4-stream 5548 | 1.002× | — | 1.112× | 1.116× | 1.044× |
| V8 5548 | 1.006× | — | 1.113× | 1.119× | 1.049× |
| V8-stream 5548 | 1.001× | — | 1.113× | 1.119× | 1.045× |

## Strict HTTP setup

The resident service was stopped. Each process ran in a user scope with
`MemorySwapMax=0`, `--oxe-npu-prefill none`, `OXE_VK_ATTN=0`, CPU lists
0–11, context 16,384, ubatch 2,048, `OXE_PREWARM=1` and idle reprefill
disabled. Builds used `cargo build --release --locked --features flash -p server --bin oxe-server`.
Off used a separate target directory with `OXE_ASM_KERNELS=off` at build
and runtime. On used the default build and explicit runtime `on`.

One pass per configuration on keyless loopback, JSON chat completions,
temperature zero and thinking disabled. Parity compares SHA-256 of UTF-8
assistant content. This checks these greedy outputs only. Timing varies
with scheduling, weight residency and filesystem caches, which were left intact.

## Qwen4-35B-A3B-UD-Q4_K_S

Plain disables speculation. Off, on and the installed v0.5.19 baseline
use DFlash2-BF16 with a seven-token draft limit. Each column starts a fresh
server with HTTP batching disabled. Runs follow the first six Qwen4
[showcase requests](V0519-X-ELITE-SHOWCASE.json) in order. Only follow-up
and warm edit allow cache reuse. The 6K label refers to 5,548 prompt tokens.
Rates here are server decode tok/s. Input includes cached tokens.

| Case | Input | Cached | Output | Plain | Off | On | v0.5.19 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6K summary | 5548 | 0 | 64 | 18.543 | 19.988 | 22.743 | 13.831 |
| 6K follow-up | 5639 | 5611 | 64 | 24.579 | 25.089 | 28.149 | 29.463 |
| prose | 44 | 0 | 128 | 22.534 | 30.232 | 34.127 | 34.592 |
| rust_lru | 53 | 0 | 160 | 19.011 | 33.874 | 29.483 | 44.710 |
| cold_edit | 985 | 0 | 192 | 25.476 | 37.612 | 40.821 | 52.462 |
| warm_edit | 985 | 985 | 192 | 30.557 | 75.769 | 95.308 | 127.266 |

| Process | Summary prefill tok/s | Matches vs plain | Peak KiB | Idle ticks in 3 s |
| --- | ---: | ---: | ---: | ---: |
| Plain | 207.655 | Reference | 20705568 | 1 |
| Off | 194.941 | 6/6 | 22028956 | 3 |
| On | 197.697 | 6/6 | 22103812 | 2 |
| v0.5.19 | 191.813 | 6/6 | 22034944 | 0 |

With ASM on, the summary decoded at **22.743 tok/s** and the fully
cached edit at **95.308 tok/s**. ASM improved five of six decode rates
against the ASM-off build. Against v0.5.19, only summary decode improved.
Rust LRU fell from 33.874 to 29.483 tok/s. The four runs had different
expert quotas (222, 229, 232 and 233 of 256 in column order), with zero
fully warm layers. The server loaded the BF16 draft as Q4_K.
The startup environment checker warned about `OXE_ASM_KERNELS`.
`nm` confirmed that only the default build contained `fg_w8_qk`,
`fg_w8_pv` and `fg_w8_gdn`.

The baseline is the installed `oxe-server --version` 0.5.19 binary
(SHA-256 `e95cb1e67365476771109be83a3032af688d82a0d0b6285fada78fe15f4b18a3`).
The off/on comparison changes all ASM waves. Both include the same
plane-head, tail and cache changes. These runs cannot isolate their
individual effects.

## MiniCPM5-15B-A2.5B-Q4_K_M

Each B and mode starts a fresh process with ASM on, `--spec-type none`,
`OXE_BATCH_MAX_SEQS=8` and `OXE_HTTP_BATCH_US=250`. Only
`OXE_HTTP_BATCH` changes between off and on. Each process takes one short
burst (128-token limit), then one shared-system burst (64-token limit).
Caching is enabled with no session header. B clients start at a barrier.
Aggregate tok/s divides total returned completion tokens by wall seconds
from barrier release through the last parsed response, including queueing
and prefill. Speedup is on/off. Cache counts follow client index order.
B describes offered concurrency. Cache counts alone cannot prove kernel
width or shared attention scans.

| Prompt | B | Off | On | Ratio | Off cache_n | On cache_n | SHA matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 1 | 58.382 | 49.995 | 0.856× | 0 | 0 | 1/1 |
| Short | 2 | 53.625 | 74.214 | 1.384× | 0, 1 | 0, 1 | 2/2 |
| Short | 4 | 55.428 | 93.699 | 1.690× | 1, 1, 0, 1 | 1, 1, 1, 0 | 4/4 |
| Short | 8 | 40.499 | 117.167 | 2.893× | 1, 1, 1, 1, 1, 1, 0, 1 | 1, 1, 1, 1, 1, 1, 1, 0 | 8/8 |
| Shared | 1 | 18.213 | 18.282 | 1.004× | 1 | 0 | 1/1 |
| Shared | 2 | 22.636 | 29.863 | 1.319× | 1, 897 | 0, 892 | 1/2 |
| Shared | 4 | 33.058 | 44.632 | 1.350× | 897, 897, 1, 897 | 892, 892, 892, 0 | 1/4 |
| Shared | 8 | 38.545 | 61.803 | 1.603× | 1, 897, 897, 897, 897, 897, 897, 897 | 892, 892, 892, 892, 0, 892, 892, 892 | 2/8 |

### Shared-prompt parity failure

The table compares identical request hashes between off and on. To check
the disagreement, a separate fresh server with batching off ran all eight
shared requests serially in index order with `cache_prompt=false`. Every
reference reported zero cached tokens. Comparing full content digests
by index gave the following results.

| B | Off vs cold | On vs cold | Off indices differing from cold (zero-based) |
| ---: | ---: | ---: | --- |
| 1 | 1/1 | 1/1 | — |
| 2 | 1/2 | 2/2 | 1 |
| 4 | 1/4 | 4/4 | 0, 1, 3 |
| 8 | 2/8 | 8/8 | 1, 3, 4, 5, 6, 7 |

All ten differences occurred with `resume_src=ram` and `cache_n=897`.
One other 897-token reuse matched cold. Every 892-token fork matched
cold. The difference appeared at three widths. It does not establish the cause. Treat the shared B>1
throughput ratios as diagnostic only.

### Prompt construction

User messages follow `Task {j}: Write a comprehensive tutorial with code examples on {topic}.`
using the first B topics in order, starting at j=0. Topics are suffix
automata, LRU caches, Rust iterators, prefix trees, memory mapping,
unit testing, hash tables and dynamic programming. The shared system
message starts with `Use the following Rust source as background.`
and a newline, then the first 3,000 characters of the pinned showcase
source. Remove 100 trailing characters at a time while over 886 tokens,
then append ` x` once per missing token. The final content alone measures
886 tokens via `/tokenize`. Rendered prompts were 28–29 tokens short and
919–920 shared. All responses reached their requested length.

MiniCPM peak VmHWM ranged from 9,753,472 to 10,209,060 KiB. Idle samples count process user and system ticks over three seconds before requests (100 ticks/s).
