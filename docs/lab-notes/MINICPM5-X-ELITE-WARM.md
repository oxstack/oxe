# MiniCPM5 warm edits on Snapdragon X Elite

Preview of [086ffd58](https://github.com/oxstack/oxe/commit/086ffd58637fca9cb140609bf5f8b0c5a704e448)
on Linux, Snapdragon X Elite, 32 GiB, Hexagon v73 HMX. The comparison
uses the installed v0.11.0 server, MiniCPM5-15B-A2.5B Q4_K_M and DSpark
with seven draft tokens. The diagnostic main build is 35235abe. All
three servers used the same installed device runtime.

See the [follow-up qualification](MINICPM5-X-ELITE-REPLAY.md) for the
updated native session limit, repeated short tests, matched-layout parity
and 256-token strict generation.

**Initial preview results.** The preview completed 214 of
214 requests across 8K, 32K and 64K contexts. Both strict replays
matched the plain control. Typical warm edits were faster in both
modes, but the slowest fast edits regressed and long decode still
varied with CPU contention. The zero-regression gate remains open.

## Why the next request failed

A fresh 64K fast replay on main admitted four sessions and 161 hot slots
per layer with an 8,702 MiB DMA budget. After 4K prefill the decode pressure
check released the mirrors. The next edit had a 6,867 MiB budget and
restored two sessions with 112 slots. The device initialization succeeded
with a different layout. The model includes the session and hot slot
counts in `attn_identity` because they affect the CPU and device split.
With `OXE_NPU_STRICT=1`, `restore_prompt` rejected that layout
and the server returned HTTP 500, `server_error`,
`cannot restore original NPU prefill backend`. The same error occurred
on the installed release. Starting at 18K in fresh 64K contexts isolated
the append failure on both modes.

| v0.11.0 at 64K | 18K prefill ms | Decode tok/s | DMA budget MiB before → restore | Sessions × minimum hot slots | 20.1K |
| --- | ---: | ---: | ---: | --- | --- |
| Strict | 61386.85 | 24.34 | 8004 → 5667 | 2 × 96 → 1 × 46 | HTTP 500 |
| Fast | 62295.03 | 8.56 | 8291 → 5761 | 3 × 108 → 2 × 89 | HTTP 500 |

The server reached `release_prefill_under_pressure` after the prompt,
then `enter_prompt` on the next request. In each failed visit the final
device initialization logged success and zero backend errors. Transient
mapping refusals during session probing were recoverable. It was the
identity check in `restore_prompt` that returned the error.

At 32K the installed strict server also failed on the append. Its DMA
budget went from 11,369 to 8,041 MiB and the layout changed from
three sessions with 161 slots to two with 96.

The main build reapplied its 3 GiB admission reserve at decode. It could
discard large scratch only above 16,384 context, and restoration charged
the full KV capacity even for a live prefix. The X Elite candidate drops
idle prefill buffers of at least 1,024 rows at handoff. It budgets the
unfilled KV suffix consistently, preserving padding. Native admission
keeps 3 GiB and decode keeps 2 GiB. W4A8 uses the existing 2 GiB admission
and 1 GiB decode reserves with extra space for partial long mirrors.
The host and cgroup checks, slot headroom, explicit backing controls and
device identity check remain in force. Genuine memory exhaustion can
still evict a mirror and an incompatible restore still fails closed.

## Method

Build main and the preview with the [Snapdragon replay build](MINICPM5-SNAPDRAGON-LONG.md#replay)
settings (release, LTO off, eight codegen units). Run the bundled replay
with the same local runtime for all servers. Leave prefill grouping,
V paging and CPU placement at their automatic settings. Each visit runs one fresh loopback server, one
sequence, a 2,048-token microbatch and FP16 KV. Idle re-prefill and parked
session RAM are disabled. Strict uses native expert weights. Fast enables
W4A8 and relaxed generation. Both prefill in strict prompt mode.

```sh
visit() {
    server=$1
    mode=$2
    shift 2
    bash tools/bench/snapdragon_scope.sh python3 tools/bench/minicpm_long.py \
        --server "$server" --mode "$mode" --model "$MODEL" --draft "$DRAFT" "$@"
}
visit "$SERVER" strict --short --context 8192 --warm-runs 7
visit "$SERVER" fast --short --context 8192 --warm-runs 7
visit "$SERVER" strict --context 32768 --require-long-attention
visit "$SERVER" fast --context 32768 --require-long-attention
visit "$SERVER" pair --require-long-attention
visit "$SERVER" fast --require-long-attention
visit "$SERVER" strict --warm-runs 0
visit "$SERVER" fast --warm-runs 0
```

The last two commands start at 18K. Omit the long attention assertion
when diagnosing the release, whose 16 MiB staging buffer runs out at
16,384 keys. The 64K parity check used separate plain and strict visits
with the same settings as pair mode. The replay uses frozen public source
and fixed extensions. The 20,100 and 21,000 input lengths include cached
tokens. The last turn can reuse one additional generated token.

## Repeated edits at 8K

Each visit starts with a 4,096-token prompt and four generated tokens.
An edit pair alternates the original 417-token prompt with the revised
421-token prompt, generating 80 tokens each. The revised request always
reuses 412 tokens. Times below sum server prompt and generation times for
the revised request. The 4K rate divides all input tokens by total prompt
time. The [per-request data](MINICPM5-X-ELITE-WARM.csv) include the original
edits as well. A visit stops on the first HTTP error.

The first uninterrupted comparison ran the installed release then the
candidate for each mode. The second reversed both orders. Each cell
includes both visits, seven revisions apiece.

| Mode | Build | 4K tok/s | Median warm ms | Mean ms | Max ms | Median prompt ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Strict | v0.11.0 | 755.60 | 530.65 | 656.46 | 2147.52 | 166.57 |
| Strict | Preview | 743.38 | 446.79 | 520.24 | 1079.38 | 66.99 |
| Fast | v0.11.0 | 941.07 | 617.10 | 853.82 | 1677.68 | 167.28 |
| Fast | Preview | 966.45 | 541.59 | 887.96 | 2297.94 | 70.79 |

The fast mean and maximum regressed under variable background load, as
did the pooled strict 4K rate. Earlier diagnostic runs are also in the
CSV. In those, v0.11.0 strict at 8K returned the restore error on the
first edit, while main fast at 8K completed five revisions. The main fast
failure reproduced at 64K. The v0.11.0 strict 8K restore changed from
three sessions with 161 slots to two with 96. Both v0.11.0 modes also failed there on the
first edit following 4K.

In an additional comparison the client waited for a half-second sample
of global CPU activity below one core before issuing each request.
This uses the change in busy CPU seconds across all cores, excluding idle
and I/O wait, divided by elapsed wall time. No requests were discarded
if other work arrived later. Timing excludes the deliberate client pauses.

| Mode | Build | 4K tok/s | Median warm ms | Mean ms | Max ms | Median prompt ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Strict | v0.11.0 | 772.17 | 543.53 | 560.78 | 662.64 | 189.25 |
| Strict | Preview | 770.42 | 462.08 | 555.27 | 1035.61 | 83.68 |
| Fast | v0.11.0 | 932.72 | 622.35 | 651.45 | 823.50 | 187.51 |
| Fast | Preview | 971.78 | 509.42 | 609.56 | 1413.46 | 83.81 |

The preview won 10 of 14 strict and 12 of 14 fast revisions at matching
indices. The slowest fast revision accumulated 2,201 ms of runnable wait.
Combining the two comparisons gives 28 revisions per arm. Median strict
latency fell from 536.88 to 451.33 ms and fast from 619.97 to 516.67 ms.
Both modes took longer on their slowest revision in the second comparison.

## Long coding turns

Each duration is server prefill time in ms. Each decode rate is in tok/s
over 64 output tokens. Attention calls are cumulative for the visit. On
the preview every append and follow-up advanced the device counter.
A dash marks an unavailable measurement.

The first series started at 18K. It includes the two 64K failures above.

| Visit | Context | Build | Mode | 18K ms | Decode | 20.1K ms | Decode | 21K ms | Decode | Attention calls |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| longa32s | 32K | v0.11.0 | Strict | 62326.08 | 12.46 | HTTP 500 | — | — | — | 196 |
| longb32s | 32K | Preview | Strict | 58442.58 | 13.38 | 13175.52 | 32.29 | 6297.80 | 28.35 | 252 → 336 → 392 |
| longa32f | 32K | v0.11.0 | Fast | 59875.70 | 26.08 | 17542.84 | 10.17 | 8141.84 | 38.01 | 224 → 224 → 224 |
| longb32f | 32K | Preview | Fast | 57490.89 | 23.31 | 13027.53 | 21.30 | 6195.36 | 30.76 | 280 → 364 → 420 |
| longbs | 64K | v0.11.0 | Strict | 61386.85 | 24.34 | HTTP 500 | — | — | — | 196 |
| b64s | 64K | Preview | Strict | 58599.63 | 28.67 | 13462.87 | 30.79 | 6250.40 | 20.77 | 252 → 336 → 392 |
| longb64s | 64K | Preview | Strict | 58591.61 | 33.32 | 13178.10 | 29.51 | 6299.10 | 25.46 | 252 → 336 → 392 |
| longbf | 64K | v0.11.0 | Fast | 62295.03 | 8.56 | HTTP 500 | — | — | — | 224 |
| b64f | 64K | Preview | Fast | 58082.75 | 33.56 | 13018.84 | 14.71 | 6433.87 | 26.20 | 280 → 364 → 420 |
| longb64f | 64K | Preview | Fast | 57326.76 | 24.09 | 12966.77 | 24.77 | 6176.68 | 31.84 | 280 → 364 → 420 |

The second series ran the 4K prompt and one edit pair before 18K.

| Visit | Context | Build | Mode | 18K ms | Decode | 20.1K ms | Decode | 21K ms | Decode | Attention calls |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ms1 | 32K | Main | Strict | 57712.74 | 21.06 | 13092.17 | 20.60 | 6200.14 | 31.02 | 308 → 392 → 448 |
| b32s | 32K | Preview | Strict | 57826.23 | 33.59 | 13135.23 | 30.33 | 6196.84 | 30.37 | 308 → 392 → 448 |
| b32f | 32K | Preview | Fast | 57388.12 | 33.33 | 13701.10 | 5.44 | 6226.56 | 22.83 | 364 → 448 → 504 |
| ret32f | 32K | Preview | Fast | 57722.39 | 33.31 | 13153.50 | 14.25 | 6207.43 | 31.48 | 364 → 448 → 504 |
| n64s | 64K | Preview | Strict | 58869.01 | 23.61 | 13908.35 | 11.68 | 6217.34 | 31.27 | 308 → 392 → 448 |
| ret64s | 64K | Preview | Strict | 57864.42 | 33.00 | 13150.43 | 29.55 | 6176.94 | 20.30 | 308 → 392 → 448 |
| n64p | 64K | Preview | Plain | 58096.79 | 33.50 | 13199.05 | 33.32 | 6185.74 | 30.86 | 308 → 392 → 448 |
| n64f | 64K | Preview | Fast | 57395.60 | 17.29 | 12980.21 | 21.66 | 6170.11 | 31.79 | 364 → 448 → 504 |
| ret64f | 64K | Preview | Fast | 57615.87 | 9.79 | 13087.87 | 17.49 | 6179.51 | 31.41 | 364 → 448 → 504 |

The complete 32K fast comparison starting at 18K took 95.99 s on
v0.11.0 and 84.54 s on the preview, summing prefill and decode over
three requests. The 21K request fell from 9.83 to 8.28 s even though
decode fell from 38.01 to 30.76 tok/s. The release accepted 59 of 73
drafts and reused 20,100 tokens. The preview accepted 0 of 3 and reused
20,101 tokens. Generated hashes differ, so this comparison does not
isolate a single change to the draft controller.

## Timing diagnostics

At 21K one more FP16 KV scan across 28 layers reads about 574 MiB.
The preview probes an exact live or workspace suffix with at most four
lanes initially, including the anchor. It can double the previous
adjacent commit count up to the existing copy limit. A one-row commit
leaves a two-lane probe. This changes the amount of verification work.
Token acceptance, prompt mode and KV isolation rules are unchanged.
At 32K strict, main proposed 18 / 18 / 0 drafts for the three long
requests, accepting 3 / 4 / 0. The preview in visit b32s proposed
6 / 11 / 0 and accepted 3 / 3 / 0. The last request had no speculative
work in either case.

Scheduling traces were unavailable for the original 8.02 tok/s and
1,340 ms observations. In this replay the clearest source of large swings was CPU
contention. During the 5.44 tok/s fast append a concurrent Git pack
operation was consuming several cores. Other visits sampled scheduler
counters per server thread. For example, these pairs match within mode
on proposed and accepted drafts, prefix length and output length.

| Visit and turn | Proposed / accepted | Decode tok/s | Sample ms | Thread wait ms | Major faults | Read KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| n8f warm3 | 89 / 74 | 185.19 | 426 | 5 | 0 | 0 |
| n8f warm4 | 89 / 74 | 48.16 | 1656 | 3766 | 0 | 0 |
| n64s follow | 0 / 0 | 31.27 | 2055 | 85 | 1 | 32 |
| ret64s follow | 0 / 0 | 20.30 | 3175 | 2251 | 0 | 0 |

The sampled interval runs from observation of the final prefill log
line to response collection. It approximates decode. Runnable wait sums
scheduler delays across threads and can exceed wall time. The CSV leaves
these fields empty for visits without instrumentation. Cold reads can
also contribute. In the first n8f revision there were 20 major faults and
11,228 KiB read in that interval.

## Residency at 21K

| Build and visit | Context | Mode | Anonymous MiB | File MiB | RSS MiB | Reserved DMA MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| v0.11.0 longa32f | 32K | Fast | 3274.9 | 8710.9 | 11985.8 | 7902.4 |
| Preview longb32f | 32K | Fast | 2207.9 | 8993.7 | 11201.5 | 7966.4 |
| Main ms1 | 32K | Strict | 3767.7 | 8989.0 | 12756.7 | 6880.0 |
| Preview b32s | 32K | Strict | 2476.3 | 8990.9 | 11467.3 | 6880.0 |
| Preview b32f | 32K | Fast | 2298.2 | 8993.7 | 11291.9 | 7966.4 |
| Preview n64s | 64K | Strict | 2587.2 | 8956.1 | 11543.3 | 6880.0 |
| Preview n64f | 64K | Fast | 2459.8 | 8960.7 | 11420.5 | 8094.4 |

The server warmed 9,323,937,792 bytes of mapped target weights. The main
mapping alone showed 8,992,220 KiB resident in a 9,105,408 KiB read-only
file mapping. These clean pages can be reclaimed. There was no second
anonymous target-sized pack. At equal native DMA reservation the 32K
strict replay shed 1,291.4 MiB of anonymous RSS. The file cache remains
useful for CPU decode. DMA here is the last reported reservation, separate
from process RSS. These samples are taken after each response.

## Exactness and resource checks

Two independent strict 64K visits (n64s and ret64s) matched plain
(n64p) for all 356 token IDs and all six `pos_token_top1_f32` receipts.
They used the same two-session layout, 94 minimum hot slots, FP16 KV
and prompt schedule. The plain pass proposed zero drafts. The six
output lengths were 4, 80, 80, 64, 64 and 64. The CSV contains the
SHA-256 of each JSON token array and each strict or plain receipt.
Fast is approximate and carries no exactness claim.

Each visit used a temporary loopback port and a separate user systemd
scope with `MemoryMax=26G` and `MemorySwapMax=0`. In all 39 visits,
including those that hit HTTP 500, the cgroup peak swap was 0 B.
The reserved CMA pool had 506,640 available pages before launch and
506,640 after SIGTERM and process exit. Allocation, release and failure
counter deltas were all zero. The first CSV row of each visit records
these scope measurements. The preview had no device error or MoE CPU
retry, and no HTTP 500 across 214 completion requests in 22 visits,
including the six plain controls.

### Reading the CSV

- The `build`, `context` and `mode` columns identify each arm. The
  uninterrupted short comparison uses a8s, b8s, a8f, b8f and then revf,
  revbf, revs, revbs. The additional short comparison uses qa8f, qb8f,
  qb8s, qa8s. Other 8K visits are diagnostic. A failed request has
  status 500 and empty timings. The client made no automatic retries.
- The instrumented client used the same prompts and request parameters
  as the bundled replay. A populated `prior_cores` means the client also
  checked idle CPU time as above. This applies to the four additional
  short visits, the 32K visits starting at 18K, and longb64s and longb64f.
  The uninterrupted and instrumented runs share the same server settings.
- Timings and rates come from each HTTP response. Cached input counts
  toward the context length. Prompt rates use only newly processed tokens.
  Samples after completion record process RSS by type and the device's
  most recent reservation and counters. The timing diagnostics describe
  the optional scheduler and I/O columns.
