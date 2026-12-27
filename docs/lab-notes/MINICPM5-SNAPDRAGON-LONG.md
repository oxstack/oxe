# MiniCPM5 coding turns on Snapdragon X Plus

Preview measurements on Linux, Snapdragon X Plus (8 cores, 32 GiB, Hexagon
v73 HMX), MiniCPM5-15B-A2.5B Q4_K_M with DSpark. The baseline is
`029fb575168f4523364d32f405356701a43947d7`. The measured server revision is
[7c2fa4b4](https://github.com/oxstack/oxe/commit/7c2fa4b4955c09800969a82920c29ce1ba8d80c4).
Snapdragon X Elite has a separate device schedule and was not measured.

In the automatic fast replay the 18K coding prompt took **40.34 s** to
prefill, down from **112.99 s**. Across the three long requests, including
64 generated tokens per request, prefill plus decode fell from **176.38
to 61.91 s**. Both 4K prefill and total warm-edit time improved. Strict
RSS plus reserved DMA fell by 3.46 GiB at 21K. Fast memory savings were
smaller. Warm decode by itself regressed in the automatic 64-token test.

With 256 generated tokens per turn and V huge pages disabled on both arms,
sustained 21K decode improved from **19.26 to 22.50 tok/s**. With
automatic paging both baselines failed on that request and both
candidates finished. See [sustained generation](#sustained-generation-and-mirror-eviction).

The [first preview](https://github.com/oxstack/oxe/blob/d053ae5f53f9272c8b77613483548305a391d947/docs/lab-notes/MINICPM5-SNAPDRAGON-LONG.md)
had mixed short results. The measurements below include the follow-up
pressure check, shared expert window and CPU scheduling changes.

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
* On the full eight-core X Plus mask, automatic device prefill uses
  seven workers for large prompts. CPU decode, verification and small
  CPU prompts can also use the remaining core. Restricted masks, thread
  limits, explicit placement and X Elite keep their existing policies.
  Only greedy argmax and compact top-1 may skip the server's eager draft
  projection. Full logits can be used by the sampling fallback.
* On a partial long-context X Plus W4A8 mirror below the 95% admission
  target the loader reserves another 512 MiB for scratch and cold experts.
  A layer can share temporary expert slots with other layers in its session.
  Previously a window of up to 128 slots could occupy a whole 512 MiB
  mapping despite needing only 195 MiB. Uniform W4A8 windows now take
  only the tail they need. For example, 1,270 slots across ten layers
  fit 123 permanent slots per layer and a shared 38-slot window. Two
  slots are left over. A synthetic test checks the slot ranges and
  exercises 483 layer-count and capacity combinations.
* The pressure check previously read Linux smaps at every turn to count
  resident mapped weights. With all 161 experts resident, three diagnostic
  reads of the process memory map after the warm edit took 163, 107 and
  105 ms. The check now tries charging the entire mapping to the host and
  each cgroup first. If that fits, measuring the resident fraction cannot
  change the decision. The old RSS check remains for tighter limits.
  In a single diagnostic before and after this change the nine-token
  warm prompt phase fell from 187 to 91 ms.

## Replay

Build the base and candidate in separate clean checkouts with the same
toolchain and locally configured device runtime. Set `BASE_SERVER` and
`NEW_SERVER` to the resulting executables and `MODEL` and `DRAFT` to the
target and DSpark GGUF files. Use the replay script
from the checkout containing this note, which adds the 256-token option.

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
for server in "$BASE_SERVER" "$NEW_SERVER" "$NEW_SERVER" "$BASE_SERVER"; do
    bash tools/bench/snapdragon_scope.sh python3 tools/bench/minicpm_long.py \
        --server "$server" --model "$MODEL" --draft "$DRAFT" --mode fast
done
bash tools/bench/snapdragon_scope.sh python3 tools/bench/minicpm_long.py \
    --server "$NEW_SERVER" --model "$MODEL" --draft "$DRAFT" --mode strict --boundary
```

Each visit starts a fresh loopback server with 65,536 context, 2,048
microbatch, device prefill, seven draft tokens and one active sequence.
Idle re-prefill and parked-session RAM are off. The fixed block sets one
microbatch per pass and disables V huge pages in both arms. The fast loop
uses automatic grouping and V paging. Start with both overrides unset.
Run the automatic fast loop three times for the 64-token series. Repeat
it once with `--long-output 256` for the sustained comparison, then
again with that option and `OXE_KV_V_THP=0` for the paging control.

In preliminary automatic-group runs the baseline evicted its mirrors and
sometimes returned HTTP 500 when the next turn could not restore the
same session geometry. Each visit ends with SIGTERM and a wait.

The replay uses public Rust source frozen at the baseline, a rendered coding
chat with tool definitions, and fixed source extensions independent of the
generated answer. It measures a fresh 4,096-token input, a rename task and a
warm edit reusing 412 tokens, then a distinct 18,000-token input and two
requests growing that prefix to 20,100 and 21,000. The long requests use
temperature zero and generate 64 tokens each unless stated otherwise.
Warm prefill counts only new prompt tokens. An extra matching generated
token can increase the next cache hit by one. The replay uses fixed
inputs and contains no private client data.

Strict and plain use the native MoE prefill path. Fast enables W4A8 and the
fast alias. All paired runs use FP16 target KV and strict prompt mode. For
an opt-in Q8_0 diagnostic use `--mode fast --q8`. With attention v2 the
aligned Q8_0 staging requirement at the wire limit is 34 MiB per session.
This changes the target KV precision and remains an explicit choice.

For the automatic fast short-only ABBA add `--short` to the fast loop
to replay only the first three requests.
For a parity replay use `--mode pair`. The runner starts a fresh loopback
server for each arm and waits for plain to shut down before starting strict.
This preserves warm edits within each arm and keeps prompt caches separate.
Plain loads the same draft model and disables speculation per request.
The runner compares both the SHA-256 of the output token array and the
server's exactness receipt over positions, token IDs and FP32 winning scores.
Use `--mode pair --boundary` to check two cold passes at the wire limit.

## Measurements

Each ABBA block runs the baseline, the candidate twice, then the
baseline again. Each visit starts a fresh process. A denotes baseline
and B denotes candidate. Rates use total tokens divided by total phase
time. Warm edit time sums the server prompt and decode phases.
It excludes transport and checkpointing. Prompt caches start cold on
each new process. Linux managed the filesystem cache throughout.

### Fixed grouping and paging

| Mode | Input | Prefill tok/s A → B | Mean prefill s A → B | Decode tok/s A → B |
| --- | --- | ---: | ---: | ---: |
| Strict | 18,000 cold | 158.53 → 303.87 | 113.54 → 59.24 | 20.20 → 27.30 |
| Strict | 20,100 warm | 56.43 → 213.72 | 37.21 → 9.83 | 21.02 → 23.70 |
| Strict | 21,000 warm | 51.78 → 194.22 | 17.36 → 4.63 | 27.39 → 27.65 |
| Fast | 18,000 cold | 162.89 → 347.01 | 110.50 → 51.87 | 22.30 → 32.57 |
| Fast | 20,100 warm | 56.63 → 229.85 | 37.08 → 9.14 | 21.06 → 30.59 |
| Fast | 21,000 warm | 51.50 → 213.97 | 17.46 → 4.21 | 23.96 → 24.03 |

Cumulative attention calls stayed at 532 on A strict and 588 on A fast
across the three long requests. B advanced through 588, 672, 728 in
strict and 644, 728, 784 in fast. The 20,100 turn adds 2,100 tokens.
The final turn adds 899 or 900.

The biggest decode gains here came at 18K and 20,100. At 21K the
difference in pooled decode was small. The two B fast visits at 21K
ran at 18.52 and 34.19 tok/s with matching output hashes. Plain B strict
ran at 32.27, 30.25 and 29.91 tok/s across the three long requests.
Speculation can still cost time on weak copies. Across builds the
generated answers and the draft hit rate can also change.

### Automatic fast settings

The first fast ABBA showed wide variation in decode, so we ran another
two blocks with the same inputs and configuration. All six visits per
arm are included. On each long turn the server generated 64 tokens.

| Input | Prefill tok/s A → B | Mean prefill s A → B | Decode tok/s A → B | Mean prompt + decode s A → B |
| --- | ---: | ---: | ---: | ---: |
| 18,000 cold | 159.31 → 446.21 | 112.99 → 40.34 | 17.37 → 30.99 | 116.67 → 42.41 |
| 20,100 warm | 56.32 → 229.99 | 37.28 → 9.13 | 22.64 → 20.63 | 40.11 → 12.23 |
| 21,000 warm | 51.40 → 214.31 | 17.51 → 4.20 | 30.69 → 20.83 | 19.60 → 7.27 |

Device attention stayed at 308 calls on A and advanced through 364,
448 and 504 on B. Over the three long requests combined, prefill plus
decode took **176.38 → 61.91 s** and decode averaged 22.33 → 23.30 tok/s.
Pooled decode on the two warm turns **regressed from 26.06 to 20.73 tok/s**.
The candidate ranged from 10.13 to 28.67 tok/s at 20,100 and 8.91 to 33.15
at 21,000. The median 21K visit ran at 33.48 tok/s on A and 26.31 on B.
A accepted 259 draft tokens across the six 21K requests and B accepted
16. Four A visits accepted 46 out of 46 drafts on that turn. Both output
content and proposal counts differed, so these turns measure the user
experience with this replay, including the change in copy opportunities.

A separate ABBA on B tested whether adding the eighth decode worker
explained the slow turns. Set `OXE_CPU_AVOID_IRQ0=on` for visits 1 and 4,
leaving it unset for visits 2 and 3. Both schedules use seven workers for
large prompts. At 21K the seven-worker decode runs reached 32.07 and 16.20
tok/s and eight workers reached 32.97 and 34.18. This small test does not
isolate a single cause for the slow visits. It is excluded from the main
A versus B comparison.

### Sustained generation and mirror eviction

For a separate fast ABBA we kept the same prompts and automatic settings
and generated **256 tokens per long request**. Both baselines completed
the first two long turns and returned HTTP 500 on the 21K request. Both
candidates finished. There is no paired 21K speedup for this series.

| Input | Prefill tok/s A → B | Mean prefill s A → B | Decode tok/s A → B | Mean prompt + decode s A → B |
| --- | ---: | ---: | ---: | ---: |
| 18,000 cold | 158.83 → 446.80 | 113.33 → 40.29 | 21.18 → 35.82 | 125.42 → 47.43 |
| 20,100 warm | 56.59 → 231.58 | 37.11 → 9.07 | 6.95 → 26.26 | 73.92 → 18.82 |
| 21,000 warm | failed → 216.46 | failed → 4.16 | failed → 25.30 | failed → 14.28 |

At 20,100 the A decode visits reached 6.50 and 7.47 tok/s and B reached
25.88 and 26.65 tok/s. On the second A visit the server logged a pressure
release of the device and host mirrors, then failed to restore the same
layout for the next prompt. Its DMA budget dropped from 9,330 to 6,719 MiB.
Device prefill was required. The first failure returned the same HTTP
status but lacks the server log needed to confirm its cause. Device stats
are the last prefill report and can precede an eviction.


We repeated the 256-token ABBA with `OXE_KV_V_THP=0` on both arms and
automatic grouping. All four visits completed. This removes the paging
difference and lets us compare sustained generation through 21K.

| Input | Prefill tok/s A → B | Mean prefill s A → B | Decode tok/s A → B | Mean prompt + decode s A → B |
| --- | ---: | ---: | ---: | ---: |
| 18,000 cold | 159.31 → 445.00 | 112.99 → 40.45 | 23.08 → 36.81 | 124.08 → 47.40 |
| 20,100 warm | 46.85 → 231.21 | 44.82 → 9.08 | 19.21 → 23.74 | 58.15 → 19.87 |
| 21,000 warm | 45.31 → 215.35 | 19.86 → 4.18 | 19.26 → 22.50 | 33.16 → 15.56 |

The three requests combined took 215.38 → 82.83 s in server phases,
including 768 generated tokens per visit. Pooled decode went from
20.37 to 26.38 tok/s. This control used different output lengths from
the 64-token runs and has only two visits per arm. It cannot predict
the hit rate on another coding session.

### Short prompts with a 65,536-token context

The warm edit reuses 412 tokens, processes nine and generates 80.
The 4K request generates only four tokens, so its decode rate is a poor
measure of sustained generation. The fourth row repeats just the three
short prompts in a separate ABBA using automatic fast settings.

| Series | 4K prefill tok/s A → B | Warm prefill ms A → B | Warm decode tok/s A → B | Warm total ms A → B |
| --- | ---: | ---: | ---: | ---: |
| Strict fixed | 516.88 → 529.18 | 191.12 → 108.78 | 175.70 → 187.58 | 646.44 → 535.26 |
| Fast fixed | 850.30 → 902.62 | 267.96 → 84.04 | 209.65 → 197.51 | 649.56 → 489.07 |
| Fast auto | 834.45 → 904.23 | 239.06 → 82.58 | 206.12 → 189.79 | 627.19 → 504.10 |
| Fast auto short-only | 850.57 → 918.31 | 206.01 → 81.31 | 197.79 → 212.37 | 610.48 → 458.00 |

Both 4K prompt throughput and combined warm-edit latency improved in
every series above. The warm decode phase alone slowed in the fixed
and automatic full fast replays.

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
For the raw table the runner additionally logged `prompt_n`, `prompt_ms`
and `predicted_ms` from each server timings object. For the same-length
prompts one can equivalently take the harmonic mean of the per-request
rates from the unmodified runner. The first warm edit and later cycles
have different draft counts as repeated prompts allow cross-turn copies.

| Block | 4K prefill tok/s A → B | Warm prefill ms A → B | Warm decode tok/s A → B | Warm total ms A → B |
| --- | ---: | ---: | ---: | ---: |
| 1 | 523.44 → 534.63 | 238.98 → 99.76 | 158.19 → 151.56 | 441.27 → 310.90 |
| 2 | 529.00 → 538.35 | 239.98 → 98.66 | 164.18 → 161.89 | 434.89 → 296.33 |
| Both | 526.21 → 536.48 | 239.48 → 99.21 | 161.13 → 156.55 | 438.08 → 303.61 |

Over 16 cycles per arm, warm prefill saved 140.27 ms and decode cost
5.80 ms more. The first warm edit per process proposed 32–46 drafts on
A and 53 on B. The remaining cycles alone averaged 239.43 → 241.13
tok/s in decode. The long-context draft controller is inactive here.

### Memory and I/O

Mean snapshots after 21,000 input tokens and 64 generated tokens.
RSS plus `reserved_dma_bytes` is a planning estimate. Clean file-backed
pages are reclaimable. The sum cannot establish unique physical bytes
or peak use over a visit.

| Mode | Anonymous MiB | File MiB | RSS MiB | DMA MiB | RSS + DMA GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict A | 2,991 | 8,948 | 11,946 | 5,728 | 17.26 |
| Strict B | 2,908 | 8,948 | 11,868 | 2,264 | 13.80 |
| Fast fixed A | 2,683 | 8,770 | 11,461 | 7,902 | 18.91 |
| Fast fixed B | 2,615 | 8,939 | 11,567 | 8,094 | 19.20 |
| Fast auto A | 3,470 | 8,761 | 12,239 | 7,902 | 19.67 |
| Fast auto B | 2,775 | 8,936 | 11,724 | 8,094 | 19.35 |

Native strict went from two sessions to one. In fast both arms kept all
161 experts per layer across four sessions. Each session needs an extra
48 MiB for attention. With V huge pages disabled in both arms, fast RSS
plus DMA **increased by 0.29 GiB**. Automatic paging saved 694 MiB
of anonymous memory and 0.32 GiB on the sum, using unrounded values.

The paired visits already used file-backed CPU weights on both arms.
An [earlier load under different memory pressure](https://github.com/oxstack/oxe/blob/d053ae5f53f9272c8b77613483548305a391d947/docs/lab-notes/MINICPM5-SNAPDRAGON-LONG.csv)
selected anonymous backing on A, with 10,050 MiB anonymous at load
(`memory` series). B fast automatic loads averaged 1,237 MiB anonymous
and 8,927 MiB file-backed. The change makes the CPU weights reclaimable.
A full warm mapping still consumes about 9 GiB and the CPU needs it for
decode. The separate W4A8 representation serves device prefill.

Page faults still occurred. From load to the final turn, mean process
storage reads were 17.56 → 17.61 MiB in strict, 17.56 → 17.57 MiB in fixed
fast and 18.30 → 17.58 MiB in automatic fast. Mean major fault deltas in
the same order were 1,078 → 1,082, 1,076 → 1,078 and 1,091 → 1,082.
These process counters include activity unrelated to the CPU weights.

### Greedy exactness

Both B strict visits matched B plain on all six requests and 356 generated
tokens. They proposed 15, 31 and 0 drafts and 17, 33 and 0 drafts on the
three long turns. The last turn used plain steps. For each visit concatenate
the raw bytes of each token-array SHA-256 followed by its exactness receipt
in request order and hash the result with SHA-256. All three visits gave
`0a819c19adf23a5de653eb44fd36c8dae2833a1a158be3c1504628cdc95504bf`.

This checks greedy strict speculation against plain on the same build with
FP16 KV, matching prefill backend and prompt schedule. The long outputs
changed across builds when device attention replaced CPU fallback. The
short token hashes matched across builds within each mode and schedule.

### Wire limit

With automatic grouping, B strict processed 65,536 fresh FP16 input tokens
in 433.76 s (151.09 tok/s) and generated one token. The server requires
room for generation, so the boundary test adds one page and sets context
to 65,792. The observed 868 attention calls are consistent with 28 on
the first group and 56 on each of the next 15 groups. The split unit test
checks that the 65,536th query keeps its full prefix on the host. A single
output tests completion at the boundary. RSS was 13,762 MiB and device
reservations were 2,304 MiB at the end.

A separate `--mode pair --boundary` check outside the CSV ran plain and
strict in fresh servers under one scope. Both processed all 65,536 tokens
with zero cache hits, 25 hot slots per layer and 868 device attention calls.
Plain took 436.35 s and strict took 433.97 s. Both returned token-array SHA-256
`c16497c97729755a8fd1e05aa5049dd9b6e38abb24c0627a660d72aa1f180b5e`
and FP32 receipt
`0429dde5a30e6a0ccf2d2179d4b0e2beda2cb1db8b5fb3d2a170b3e2dd689d11`.
Peak swap was zero and available CMA pages returned to 490,336 after exit.

An earlier diagnostic disabled prompt caching and reused one server for
both passes. Both had zero cache hits and returned the same token, but
the FP32 receipts differed and the comparison failed. The device reported
79,493 and 79,485 expert evaluations respectively. The cause remains open.
One output token exercises prefill only. The six-request comparison above
checks speculative decoding.

### Explicit Q8_0

One automatic fast visit with `--oxe-kv-quant q8_0` reported 364, 448 and
504 cumulative Q8 attention calls, accounting for every device attention
call. At 18,000, 20,100 and 21,000 the prefill rates were 395.23, 158.26
and 157.34 tok/s and decode rates were 34.62, 12.75 and 28.97 tok/s.
RSS plus DMA at the end was 19.18 GiB. Warm-edit decode reached 154.92
tok/s. Output hashes differed and warm prefill was slower than automatic
FP16. Q8 remains an explicit choice.

### Evidence and checks

The [long replay CSV](MINICPM5-SNAPDRAGON-LONG.csv) numbers fresh
processes within each series. `paired` ends with the B plain control.
`short_auto` runs the first three prompts only. `fast_auto` contains
three ABBA blocks. `sustained` and `sustained_v` contain the 256-token
runs with automatic paging and V huge pages disabled respectively.
`http_500` marks failed requests with absent timings. The `cpu_team`
series compares worker counts on B alone. `boundary` and `kv8`
are standalone checks. The [8K CSV](MINICPM5-SNAPDRAGON-SHORT.csv)
includes each cycle of both short-context ABBA blocks. Empty receipts
indicate fast mode, load or a failed request. Storage reads and major
faults are cumulative from process startup in the CSV.

Each scope has a 26 GiB limit and `MemorySwapMax=0`. The first row of
each visit records allocator and swap checks. All 47 recorded visits
had zero peak swap bytes and 490,336 available pages in the reserved
CMA pool before launch and after SIGTERM and exit. Allocation, release
and failure counter deltas were zero. This checks allocator ownership.
The instantaneous free-page count in a memory summary can also reflect
movable cache pages. No recorded long replay reported a device error
or a MoE CPU retry in the device counters.

During development an 8K run concurrent with a build released its
prefill mirror under pressure and failed to restore the original
geometry. The server had required device prefill. That incomplete
diagnostic recovered CMA and used zero swap. It is excluded from the
paired measurements. With insufficient headroom the server can still
release mirrors and refuse an incompatible restore.

Formatting, workspace Clippy across all targets with warnings denied,
device-feature Clippy, the tree scan and 33 targeted tests passed.
Coverage includes command limits, staging and cgroup budgets, window
offsets, Q8 paths, masked softmax, tap suffixes, deferred KV, greedy
parity, sampled rewind, cache taint, pressure restore, exactness receipts
and environment documentation.
