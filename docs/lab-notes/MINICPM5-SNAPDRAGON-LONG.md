# MiniCPM5 coding turns on Snapdragon X Plus

Preview measurements on Linux, Snapdragon X Plus (8 cores, 32 GiB, Hexagon
v73 HMX), MiniCPM5-15B-A2.5B Q4_K_M with DSpark. The baseline is
`029fb575168f4523364d32f405356701a43947d7`. The measured implementation is
[6b42cdb6](https://github.com/oxstack/oxe/commit/6b42cdb6ee0537f6a4f3191692bde1626477e06a).
Snapdragon X Elite has a separate device schedule and was not measured.

In the fast replay with automatic grouping and paging, the 18K coding
prompt took **40.48 s** to prefill, down from **113.03 s**. At 21K the
next 900 prompt tokens took **4.31 s** and decode reached **31.23 tok/s**.
The biggest memory saving was in native strict mode, where using one
device session reduced the 21K RSS plus DMA estimate by **3.65 GiB**.
Short warm-edit results were mixed.

## What changed

* Each layer stages two 128-element KV heads. FP16 K and V together need
  1,024 bytes per token, so the previous 16 MiB buffer ran out at 16,384.
  Each session now budgets the actual head layout, context and cache format
  before allocating expert slabs. It preserves the command slot and MoE
  staging space, observes per-PD and live host limits, and retries smaller
  buffers on refusal. On X Plus the staging calculation leaves 96 MiB for
  MoE under an 850 MiB window. Hot slabs have separate admission limits,
  so total device mappings per session can exceed that staging window.
  Cache identities include realized capacities.
* The command carries a 16-bit key count. A 64 MiB FP16 buffer covers
  65,535 keys. A pass crossing that limit splits there when staging fits.
  The last query uses the host path with all 65,536 keys. No clipped
  lengths, position rebasing or sliding window on the target.
* On X Plus, automatic GQA-16 prefill above 4,096 keys prefers HMX when
  both halves fit. Explicit hybrid routing and X Elite scheduling remain
  available. Native long-context weights default to one session on X Plus.
  In exploratory runs one and two sessions delivered 305 and 304 tok/s
  at 18K with 2,304 and 5,856 MiB reserved respectively. W4A8 keeps its
  separate admission policy because a complete expert mirror can fit.
* The 28 layers read about 574 MiB of FP16 KV per token at 21,000 positions.
  A seven-worker replay of the score and value kernels at this shape took
  about 16 ms for one lane and 60 ms for four, excluding softmax and MoE.
  This diagnostic used the `dec_pb_kbench` sweep with head dimension 128,
  two KV heads, group 16, FP32 score accumulation, four rotating cache copies,
  16 repetitions and 28 layers. The blocked value kernels gave mixed results
  at 21K, so the default value kernel stays unchanged.
  Long score rows use the existing NEON scale/max and normalize/convert
  implementation with the same exponent groups and ordered sum. Attention
  peak collection still uses the original kernel.
* On Snapdragon, greedy DSpark can take a plain target step on a weak match
  with at least 512 deferred rows at long context. This avoids projecting a
  prompt window for a likely rejection. A 512-row draft **window** alone
  gave mixed results, so the existing 2,048-row default remains. Low-confidence
  probes use up to four lanes, rising to eight after three committed rows.
  After an adjacent step commits fewer than three rows, weak matches use
  plain decode until the next multiple of 32 positions. This also covers
  checkpoints that have already projected the queued features. Strong
  suffix copies retain wide verification. Sampling and acceptance rules
  are unchanged.
* The CPU still needs native weights for decode. Automatic long-context
  device loads use the verified, reclaimable file mapping and warm it after
  allocating the mirror when the budget permits. DSpark captures only
  the tap suffix it can use. The server avoids eagerly backing the entire
  transposed V arena with huge pages. At turn boundaries it reserves
  unfilled KV capacity and can drop idle prefill scratch before evicting
  the NPU. Explicit weight backing and V huge-page choices take precedence.

## Replay

Build the base and candidate in separate clean checkouts with the same
toolchain and locally configured device runtime. Set `BASE_SERVER` and
`NEW_SERVER` to the resulting executables and `MODEL` and `DRAFT` to the
target and DSpark GGUF files. Run the replay from the candidate checkout.

```sh
systemd-run --user --scope -p MemorySwapMax=0 -- env \
  CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 \
  cargo build --release --locked -p server --bin oxe-server --features npu-device
```

```sh
visit() {
    OXE_PF_GROUP=1 OXE_KV_V_THP=0 bash tools/bench/snapdragon_scope.sh \
        python3 tools/bench/minicpm_long.py --model "$MODEL" --draft "$DRAFT" \
        --server "$1" --mode "$2"
}
visit "$BASE_SERVER" strict
visit "$BASE_SERVER" fast
visit "$NEW_SERVER" strict
visit "$NEW_SERVER" strict
visit "$NEW_SERVER" fast
visit "$NEW_SERVER" fast
visit "$BASE_SERVER" fast
visit "$BASE_SERVER" strict
visit "$NEW_SERVER" plain
bash tools/bench/snapdragon_scope.sh python3 tools/bench/minicpm_long.py \
    --server "$NEW_SERVER" --model "$MODEL" --draft "$DRAFT" --mode strict --boundary
```

The paired runs start a fresh loopback server per visit with 65,536 context,
2,048 microbatch, device prefill, seven draft tokens and one active sequence.
Idle re-prefill and parked-session RAM are off. Both arms use one microbatch
per pass and the same V paging policy. In preliminary automatic-group runs
the baseline evicted its mirrors and sometimes returned HTTP 500 when the
next turn could not restore the same session geometry. The controls make a
complete baseline measurable. Each visit ends with SIGTERM and a wait.

The replay uses public Rust source frozen at the baseline, a rendered coding
chat with tool definitions, and fixed source extensions independent of the
generated answer. It measures a fresh 4,096-token input, a rename task and a
warm edit reusing 412 tokens, then a distinct 18,000-token input and two
requests growing that prefix to 20,100 and 21,000. The long requests each
generate 64 tokens at temperature zero. Warm prefill counts only new prompt
tokens. An extra matching generated token can increase the next cache hit by
one. The workload is a deterministic local replay with no private client data.

Strict and plain use the native MoE prefill path. Fast enables W4A8 and the
fast alias. All paired runs use FP16 target KV and strict prompt mode. For
an opt-in Q8_0 diagnostic use `--mode fast --q8`. With attention v2 the
aligned Q8_0 staging requirement at the wire limit is 34 MiB per session.
This changes the target KV precision and remains an explicit choice.

For the short checks add `--short` to replay just the first three requests.
Omit both environment overrides to test automatic grouping and V paging.
For an in-process parity replay use `--mode pair`. Plain mode leaves the
same draft model loaded and disables speculation per request. Compare both
the SHA-256 of the output token array and the server's exactness receipt
over positions, token IDs and FP32 winning scores.

## Measurements

Two visits per arm and mode in A, B, B, A order, with A the baseline.
Rates are pooled token counts divided by summed phase durations. The 4K
row measures whole-prompt prefill. The warm edit uses 80 generated tokens.
The first run of each mode includes a cold prompt cache, as do subsequent
fresh processes. Filesystem cache state was left to Linux.

| Mode | Input | Prefill tok/s A → B | Mean prefill s A → B | Decode tok/s A → B |
| --- | --- | ---: | ---: | ---: |
| Strict | 18,000 cold | 158.34 → 304.20 | 113.68 → 59.17 | 11.34 → 16.40 |
| Strict | 20,100 warm | 56.59 → 207.49 | 37.11 → 10.12 | 21.34 → 23.37 |
| Strict | 21,000 warm | 46.54 → 189.07 | 19.32 → 4.75 | 23.70 → 27.78 |
| Fast | 18,000 cold | 162.49 → 345.23 | 110.78 → 52.14 | 22.28 → 30.40 |
| Fast | 20,100 warm | 56.54 → 228.69 | 37.14 → 9.18 | 22.26 → 29.82 |
| Fast | 21,000 warm | 51.47 → 209.20 | 17.47 → 4.30 | 20.93 → 32.06 |

The 20,100 turn adds 2,100 tokens. The final turn adds 899 or 900. Timings
are server phase durations. Cumulative attention calls on the three long
turns stayed at 532 on A strict and 588 on A fast. B advanced through
588, 672, 728 on strict and 644, 728, 784 on fast. Neither baseline nor
candidate reported a device error or a MoE CPU retry in the paired series.

Cold strict decode varied considerably across visits (8.21 and 18.33 tok/s
on A, 11.85 and 26.62 on B). The single B plain control reached 31.03,
29.11 and 28.65 tok/s on these three turns. Greedy speculation still has
a cost on weak copies. The fast results also depend on the generated text,
which can change the draft hit rate. The 4K run generates only four tokens
and should not be used to estimate sustained decode.

### Short requests

| Mode | 4,096 prefill tok/s A → B | Warm edit prefill ms A → B | Warm edit decode tok/s A → B |
| --- | ---: | ---: | ---: |
| Strict | 507.08 → 518.52 | 209.91 → 181.49 | 143.62 → 181.31 |
| Fast | 866.75 → 861.54 | 269.76 → 234.57 | 200.12 → 209.68 |

The separate 417-token rename primer took 2.40 → 2.45 s in strict mode
(prefill 482.20 → 408.98 tok/s) and 1.14 → 1.12 s in fast mode, summing
prefill and decode. The warm edit reuses 412 tokens and adds nine.

Fast 4K was 0.60% slower in the first block. Including two more ABBA
blocks with the same controls (six visits per arm), 4K averaged
864.54 → 866.95 tok/s. Warm-edit decode averaged 205.46 → 203.00 tok/s
and total warm prefill plus decode took 609 → 629 ms. This is a small
regression in the pooled warm measurement. With automatic grouping
and paging, the first short-only ABBA gave 848.56 → 886.65 tok/s at
4K and 211.02 → 204.46 tok/s for warm decode. A zero-regression
claim across all settings is unsupported.

### Fast with automatic grouping and V paging

For a second full fast ABBA (`fast_auto`), run the same four fast visits
without setting `OXE_PF_GROUP` or `OXE_KV_V_THP`. Keep the same server
arguments. These numbers reflect the server's choice of group size and
the new V paging policy. Do not pool them with the fixed-setting runs.

| Input | Prefill tok/s A → B | Mean prefill s A → B | Decode tok/s A → B |
| --- | ---: | ---: | ---: |
| 18,000 cold | 159.25 → 444.63 | 113.03 → 40.48 | 20.71 → 30.87 |
| 20,100 warm | 48.83 → 228.51 | 43.01 → 9.19 | 23.18 → 26.48 |
| 21,000 warm | 47.30 → 208.90 | 19.03 → 4.31 | 16.02 → 31.23 |

Device attention calls stayed at 308 on A and advanced from 364 to
448 to 504 on B. The two 21K decode rates were 12.69 and 21.72 tok/s
on A and 32.25 and 30.28 on B. Input and output lengths were fixed.
4K prefill rose from 857.30 to 896.35 tok/s. Warm edit decode went
from 206.71 to 204.25 tok/s. Mean warm prefill plus decode was
577 → 582 ms.

### Separate short-context check

To exercise a server with an actual 8,192-token limit, run the existing
short benchmark in A, B, B, A order twice. Use the runner's default team
selection and prefill settings. This is a separate workload from the
65,536-context rename replay.

```sh
for server in "$BASE_SERVER" "$NEW_SERVER" "$NEW_SERVER" "$BASE_SERVER"; do
    bash tools/bench/snapdragon_scope.sh python3 tools/bench/snapdragon_visit.py \
        --server "$server" --model "$MODEL" --draft "$DRAFT" --mode fast --cycles 4
done
```

Each cycle includes prose, code, cold and warm edits, and a 4K prompt.
The warm edit reuses 330 tokens, processes 14 new ones and generates 32.
The second block also logged the server's prompt token count and phase
durations. Use harmonic means of each same-length rate. The final column
sums prefill and generation times, excluding transport and checkpointing.
Repeated prompts allow cross-turn copies. The first warm edit and later
cycles have different draft counts.

| Block and arm | 4K prefill tok/s | Warm prefill tok/s | Warm decode tok/s | Warm total ms |
| --- | ---: | ---: | ---: | ---: |
| 1 A | 526.45 | 56.86 | 165.43 | 439.65 |
| 1 B | 531.39 | 63.85 | 151.22 | 430.88 |
| 2 A | 520.04 | 66.10 | 155.56 | 417.49 |
| 2 B | 529.29 | 62.45 | 157.72 | 427.08 |
| Both A | 523.22 | 61.14 | 160.35 | 428.57 |
| Both B | 530.34 | 63.14 | 154.40 | 428.98 |

Over 16 cycles per arm the warm prefill saved 7.27 ms on average and
decode cost 7.68 ms more. The difference in total time changed sign
between blocks. The first warm edit in each process proposed 32–48
drafts on A and 46–50 on B. Small timings and variable draft selection
limit causal attribution. The new long-context controller is inactive
at these positions.

### Memory

Mean snapshots after 21,000 input tokens and 64 generated tokens. The
last column adds process RSS and `reserved_dma_bytes` as a planning
estimate. File-backed pages are reclaimable. This sum does not measure
unique physical memory or the maximum over a visit.

| Mode | Anonymous MiB | File MiB | RSS MiB | DMA MiB | RSS + DMA GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict A | 3,061 | 8,937 | 12,006 | 5,848 | 17.44 |
| Strict B | 2,867 | 8,940 | 11,820 | 2,304 | 13.79 |
| Fast A | 2,784 | 8,677 | 11,469 | 7,902 | 18.92 |
| Fast B | 2,651 | 8,883 | 11,547 | 8,094 | 19.18 |
| Fast auto A | 3,481 | 8,758 | 12,246 | 7,902 | 19.68 |
| Fast auto B | 2,738 | 8,931 | 11,682 | 8,094 | 19.31 |

The native schedule went from two sessions to one. The fast schedule
retained four sessions with all 161 experts per layer. Each session now
reserves another 48 MiB for attention. With V huge pages disabled in
both arms the fast sum increased by 0.26 GiB despite lower anonymous RSS.
With automatic grouping and paging, anonymous RSS fell by 742 MiB
and the sum fell by 0.36 GiB using unrounded measurements. Mean process
storage reads after load in this series were 17.82 → 17.47 MiB.

The baseline selected mapped weights in the paired visits. In the
additional `memory` visit its automatic policy selected an anonymous
repack with 10,050 MiB anonymous at load. Candidate strict averaged
1,196 MiB anonymous and 8,925 MiB file-backed at load. The difference
in anonymous footprint measures reclaimability. Both load RSS figures
are around 10 GiB. Page faults still occurred. Mean process storage
reads from load to the last turn were 22.24 → 26.66 MiB in strict
and 19.13 → 17.57 MiB in fast, including reads unrelated to weights.

### Greedy exactness

Both B strict visits matched B plain for all six requests and 356 generated
tokens. The two strict visits proposed 15, 33 and 0 drafts and 15, 30 and 0
drafts on the long turns. The last turn used plain steps. For each visit,
concatenate the raw bytes of each token digest followed by its exactness
receipt in request order and hash with SHA-256. All three visits gave
`0a819c19adf23a5de653eb44fd36c8dae2833a1a158be3c1504628cdc95504bf`.

This verifies strict speculation against plain on the same build, FP16 KV,
prefill backend and prompt schedule. The long output hashes changed across
builds as the prefill moved from CPU fallback to HMX. The short token
hashes matched across builds within each mode.

### Wire limit

With automatic grouping, B strict processed 65,536 fresh FP16 input tokens
in 435.57 s (150.46 tok/s) in 16 prefill chunks and generated one token.
The server requires room for generation, so this test adds a page, setting
context to 65,792. The first chunk issued 28 attention calls and the other
15 added 56 each, for 868 total. The last host query preserves the full
causal prefix. The attention counter, the 65,535 split unit test and the
server token count cover different parts of this check. The single output
only tests completion at the boundary. RSS was 13,728 MiB and device
reservations were 2,288 MiB at the end.

### Explicit Q8_0

A single fast visit with automatic grouping and `--oxe-kv-quant q8_0`
reported 364, 448 and 504 cumulative Q8 attention calls, accounting
for every device attention call. At 18,000, 20,100 and 21,000 the
prefill rates were 393.77, 166.79 and 154.03 tok/s and decode rates
were 29.09, 20.30 and 26.75 tok/s. The final RSS plus DMA estimate
was 18.95 GiB. Warm-edit decode reached 137.85 tok/s. Different output
hashes and draft acceptance make this a precision and workload trade-off.
The server keeps FP16 as the default in both modes.

### Evidence and checks

The [64K replay measurements](MINICPM5-SNAPDRAGON-LONG.csv) number each
fresh process within its series. `paired` ends with the B plain control.
`short_fixed` repeats the fast checks twice in ABBA order with fixed
grouping and paging. `short_auto` covers a separate ABBA with those two
overrides removed. `boundary` and `kv8` are standalone checks. Memory
and I/O counters are snapshots, with reads and major faults cumulative
since process start. The earlier `memory` visit lacks the major fault
counter. Empty receipts indicate fast mode or a load snapshot. The
separate 8K benchmark is summarized in the table above.

The scope wrapper sets a 26 GiB memory limit and `MemorySwapMax=0`.
Each load row also records the whole visit's allocator and swap checks.
Every recorded visit had zero peak swap bytes and 490,336 available
pages in the reserved CMA pool before launch and after SIGTERM and exit.
The allocation, release and failure counters were unchanged. This tests
allocator ownership. The instantaneous free-page count in a memory
summary can also reflect movable cache pages.

Formatting, workspace Clippy across all targets with warnings denied,
device-feature Clippy, the tree scan and 24 targeted tests passed.
The tests cover command bounds, staging budgets, split and Q8 paths,
masked softmax, tap suffixes, deferred KV, strict greedy verification,
cache taint, exactness receipts and environment documentation.
