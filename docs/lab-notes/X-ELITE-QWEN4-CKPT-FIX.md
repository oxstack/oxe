# Qwen4 checkpoints on Yoga X Elite

14 December 2026, X1E80100, 12 cores. [Request data and SHA-256](X-ELITE-QWEN4-CKPT-FIX.csv).
**Two costs showed up separately.** A verify cache admission change in
`f276669` caused extra storage reads during repeated edits. First-touch
page faults made the serial zero-fill in each new checkpoint expensive.
Removing the serial zero-fill cut the isolated 4 KiB page case from
14.86 to 5.60 ms. Reusing an evicted buffer took 2.07 ms. Neither
change guarantees the historical 127 tok/s warm edit on a live desktop.
Both final runs matched all six greedy hashes. Warm edits reached
112.77 and 119.48 tok/s with 2.74 and 2.88 ms checkpoints.

The runs below use A for installed v0.5.19, B for unmodified main
(`6171b0a`), C for the checkpoint change alone and **D for both fixes**.

## Repeated expert reads

[Commit f276669](https://github.com/oxstack/oxe/commit/f2766696cde04127d8c7b2531ce25a1ed8573b55)
added `(verify && self.cnt[e] <= 1)` to the bypass branch of
`LayerPool::lookup_into` in `qwen4_experts.rs`. It forced first-use
experts into a small window even when unused prewarmed experts occupied
the main cache. At 230 slots the window has only 24 slots. Later waves
can evict those experts before the next edit.

D removes that condition. A demand miss competes against the least
frequent unprotected main entry as in the release. A hot entry still
beats a singleton. The verify union remains pinned, and explicit bypass,
vault hits, quotas and the default auto vault stay intact. Setting
`OXE_QWEN4_COLD_VAULT=off` alone would leave the old condition active.

That condition was the only production code difference between C and D.
The `read_bytes` counter in `/proc/PID/io` includes all storage reads by
the server during each request. Each row used a fresh process.

| Run | Quota | First warm bytes | Second warm bytes | Third warm bytes |
| --- | ---: | ---: | ---: | ---: |
| DY1 | 214 | 37,748,736 | 0 | 0 |
| CY2 | 230 | 255,000,576 | 88,801,280 | 35,913,728 |
| DY2 | 231 | 24,608,768 | 0 | 0 |

Both D runs recovered the release pattern, including the lower-quota run.
All four A controls also reached zero on repeats two and three. The
deterministic cache test protects eight residents and checks that the
first miss replaces an unused main entry in a prewarmed 232-slot pool.
Restoring the old condition failed that assertion. The Zipf replay measured 421 reads without protection, 355 with
pinning and zero with compressible test slabs in the vault. All replay
outputs matched bitwise.

## What changed between runs

The [Wave 8 measurements](X-ELITE-HYPERDRIVE-WAVE8-BATCH.json) compare
57.61 with 127.50 ms on the first summary and 14.91 with 119.53 ms on its
follow-up. The [Adreno diagnostic](https://github.com/oxstack/oxe/blob/d8170a9c2847925789a853139382cad76c205f55/docs/lab-notes/X-ELITE-ASYNC-ADRENO-PREFILL.md)
also saw a slow checkpoint with plane-head conversion off.

The **same main executable** gave both fast and slow checkpoints. B1 and B2
took 15.24 and 106.69 ms on the follow-up, then 3.80 and 26.96 ms on warm
edit. The server incurred 348 and 16,236 minor faults respectively during
the warm requests. B3 reproduced the archived 36.9 ms with 16,854 faults.
The host scanned 0, 2,593 and 2,535 pages in direct reclaim during those
three warm requests. These are request-wide counters. A host scan can come
from another process. The historical trace lacks these counters.

In both revisions, `generate.rs` accumulates prompt checkpoints and the final
checkpoint into `ckpt_ms`. Only the final one is inside `predicted_ms`.
Even counting the entire archived warm checkpoint difference, it accounts
for 33.4 ms of about 506 ms extra wall time in decode. All warm edits
accepted 204 of 204 drafts. Identical acceptance does not fix time per
verification. On A1 and A2 the same installed binary delivered 98.79 and
123.62 tok/s with checkpoints within half a millisecond of each other.

Expert quota depends on available memory. Below 230 experts per layer
`Qwen4Engine` schedules the shared expert first. The archived on and release
runs were both above that cutoff. A fully cached prompt still permits
storage reads during decode. C1 and B3 read 327,516,160 and 225,480,704
bytes during warm edit, measured through process I/O counters. Other
desktop activity overlapped C1. Expert residency and clocks were not
held constant.

## Copy path

In both builds, `GraphCtx::save_recurrent_into` used `dst.resize(need, 0)`
on a new vector before `fg_ctx_save_recurrent`. Disassembly showed a serial
`memset` followed by a six-worker copy. The old default
`Engine::snapshot_reuse` also dropped the evicted allocation.

The patch reserves capacity and calls unsafe `Vec::set_len` only after
the synchronous copy. The byte count and the copy use the same ordered recurrent slices.
Every byte is overwritten before exposure. Qwen4 now passes the evicted
vector back to that writer when the cache offers one. Position, MTP data
and token history are captured afresh. No extra pool survives a reset.
A rewind that discards future checkpoints can still require fresh pages.
Verification, cache keys, taint handling and timing boundaries are unchanged.

## Alternating HTTP results

Each row is one fresh process in run order. Rates are server decode tokens/s.
Ticks measure process CPU over three idle seconds. The first two requests
contained 5,548 and 5,639 input tokens including cache hits. The edit
contained 985.

| Run | Quota / 256 | Summary ckpt ms | Follow-up ckpt ms | Warm ckpt ms | Summary | Rust LRU | Cold edit | Warm edit | VmHWM KiB | Ticks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 217 | 56.92 | 16.11 | 3.82 | 9.20 | 19.00 | 23.31 | 98.79 | 21284024 | 0 |
| B1 | 229 | 46.84 | 15.24 | 3.80 | 15.34 | 22.47 | 43.98 | 97.77 | 22012112 | 1 |
| A2 | 234 | 95.59 | 46.23 | 4.28 | 12.47 | 26.57 | 55.43 | 123.62 | 22202112 | 1 |
| B2 | 234 | 122.88 | 106.69 | 26.96 | 10.28 | 22.54 | 55.56 | 86.84 | 22235576 | 1 |
| C1 | 213 | 86.45 | 75.80 | 2.74 | 12.81 | 18.42 | 28.25 | 60.01 | 20950444 | 0 |
| B3 | 227 | 368.71 | 105.90 | 36.92 | 9.57 | 16.87 | 35.37 | 58.90 | 21592592 | 1 |
| C2 | 232 | 22.51 | 18.92 | 16.75 | 16.96 | 25.06 | 42.55 | 92.48 | 22186220 | 2 |
| D1 | 230 | 29.42 | 13.14 | 2.74 | 14.14 | 22.41 | 46.90 | 112.77 | 21769412 | 1 |
| B4 | 233 | 195.46 | 114.91 | 24.20 | 12.29 | 22.33 | 34.09 | 29.48 | 22074816 | 0 |
| D2 | 233 | 30.55 | 11.60 | 2.88 | 16.49 | 23.15 | 52.30 | 119.48 | 22077264 | 0 |

In the final D/B/D sequence the warm edit read 28,442,624 /
133,009,408 / 17,039,360 bytes. The host scanned 35,511 pages in
direct reclaim during B4's warm edit. Treat its 29.48 tok/s as an
outlier. Both fixed runs beat each unmodified main run on warm edit,
but fell short of 127 tok/s, 52.46 cold edit, 44.71 Rust LRU and
22.7 summary. Warm and follow-up checkpoints cleared 15 ms. The
summary and cold edit did not. The data do not support a guaranteed
speedup or a single-cause explanation of the archived throughput gap.

The client residual on warm edits was 0.90–5.76 ms. The first summary
had outliers as high as 1.83 s, so this does not establish a general
latency bound.

## Isolated page allocation experiment

A temporary model-backed test took repeated snapshots after the same
four-token prefill. The 66,240,512-byte payload spans 16,172 4 KiB pages.
The test alternated process-local transparent huge page (THP) eligibility
on and off six times after loading the model. Each round compared the
original explicit zero-fill (one memset), direct copy to a fresh vector
and reuse of the same vector, reversing order every two rounds. All 36
payloads matched byte for byte. Medians below use a dev Rust driver with
the native optimized copy. This isolates memory costs outside HTTP.

| THP | Zero then copy ms | Direct copy ms | Reuse ms | Fresh minor faults | Reuse minor faults |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eligible | 3.904 | 2.966 | 2.097 | 843 | 0 |
| Disabled | 14.858 | 5.602 | 2.068 | 16,173 | 0 |

The mapping gained 60 MiB of AnonHugePages on the eligible fresh path and
zero with THP disabled. The minor fault difference is exactly 30 × 511,
as expected when 30 huge pages each replace 512 ordinary pages.
A separate live regression test poisoned an evicted buffer, checked its
address and bytes against a fresh snapshot, then verified next-token
logits bitwise after restore.

## HTTP page policy control

[Edit-only measurements](X-ELITE-QWEN4-CKPT-PAGES.csv) use a fresh
process each time. Y kept normal THP eligibility. N set
`PR_SET_THP_DISABLE` for that process before exec. No system setting
changed. Wait for prewarm completion, then run one uncached edit and
three cached repeats. These skip the long prompt, so their rates should
be compared within this experiment only. AnonHugePages is the final
process-wide value from smaps_rollup. Faults and checkpoint times are
medians over the three repeats.

| Run | Quota | AnonHugePages KiB | Minor faults | Warm ckpt ms | Warm tok/s in order |
| --- | ---: | ---: | ---: | ---: | ---: |
| AY1 | 217 | 17745920 | 363 | 7.13 | 120.8 / 114.7 / 144.4 |
| AN1 | 232 | 0 | 16184 | 17.72 | 129.3 / 134.4 / 124.0 |
| AY2 | 231 | 18524160 | 3406 | 11.64 | 117.3 / 120.5 / 87.6 |
| AN2 | 232 | 0 | 16287 | 16.91 | 118.4 / 107.1 / 134.0 |
| CY1 | 229 | 18554880 | 16181 | 24.36 | 64.3 / 54.7 / 73.1 |
| BY1 | 230 | 18708480 | 16181 | 33.61 | 61.8 / 74.4 / 112.2 |
| CN1 | 233 | 0 | 16185 | 7.72 | 68.2 / 96.9 / 103.1 |
| BN1 | 230 | 0 | 16184 | 15.83 | 66.6 / 96.6 / 88.1 |
| DY1 | 214 | 17186816 | 340 | 3.94 | 100.0 / 143.5 / 134.1 |
| CY2 | 230 | 17670144 | 15159 | 22.02 | 76.4 / 82.0 / 109.0 |
| DY2 | 231 | 18313216 | 16183 | 20.15 | 116.4 / 134.7 / 110.7 |

Eligibility does not guarantee huge pages for a new allocation. DY2 had
over 17 GiB of huge pages in the process while still taking about 16,000
faults per warm request. Disabling THP affects the whole process. Only
the isolated experiment above holds the rest of the model fixed.
No change to host or service policy is required.

## Reproduction

A is the installed v0.5.19 server (SHA-256 matches Wave 8).
B, C and D used
`cargo build --release --locked --features flash -p server --bin oxe-server`,
the default production ggml archive and the same workspace profile.

* A `e95cb1e67365476771109be83a3032af688d82a0d0b6285fada78fe15f4b18a3`
* B `2ad8304818433ad628cb33e7928580bbdb222199f828048f8cf2c9b0fbaa8bcf`
* C `9165de94cf23417b76fe9ab5948dc67c7213bdf562ec4af816eed45bed74e630`
* D `94173c025d93e1bb88889b0ffb1c4c84e34a7658fd597f7fae9ad42d5e6c27cd`

With the resident service stopped, each benchmark server ran in a user
scope with `MemorySwapMax=0`. Qwen4-35B-A3B-UD-Q4_K_S, DFlash2-BF16 loaded as
Q4_K, seven drafts, CPU list 0–11, 12 Flash threads for both phases,
context 16384, ubatch 2048, NPU prefill none, idle reprefill disabled,
`OXE_VK_ATTN=0 OXE_BATCH_MAX_SEQS=1 OXE_PREWARM=1`. Full-sequence requests started
at listen, so prewarming could overlap the first request. Filesystem caches
were left intact. No simultaneous compilation during the measured sequences.

Rebuild the [showcase](V0519-X-ELITE-SHOWCASE.json) prompts from its pinned
source and Unicode slice lengths. Check the prompt digests, then send
nonstreaming strict chat at temperature zero with thinking disabled in
Wave 8 order. Carry the full assistant message into the follow-up.
Only that request and the repeated edit set cache_prompt true. Compare
UTF-8 assistant content to the Wave 8 plain digests. All ten processes
matched all six greedy outputs. This check does not cover arbitrary logits
or sampled decoding. CSV `prompt_n` excludes cached tokens. The client timing residual includes loopback, scheduling
and rendering. Blank I/O cells indicate no sample.
