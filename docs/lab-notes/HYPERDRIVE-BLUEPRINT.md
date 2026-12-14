# Project Hyperdrive — Road to 2× Beyond v0.5.19

Engineering experiments for v0.6.0 from [fb27b13](https://github.com/oxstack/oxe/commit/fb27b13).
Only the bounded FFN and Qwen4 scheduling experiments below ship as code on this branch.
The rates in the target columns are hypotheses. Keep the installed Wave 15 path
until paired silicon trials establish a strict win.

## Define the finish line

Use the [Elite 12c](V0519-X-ELITE-SHOWCASE.md) and [Plus 8c](V0519-X-PLUS-SHOWCASE.md)
Linux 32 GiB runs. MiniCPM5-15B-A2.5B Q4_K_M + DSpark uses 2,129 input
tokens, ubatch 4096. Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16 uses 5,548
input tokens, ubatch 2048, partial R4 residency (238 vs 231 of 256).
Each generates 64 tokens. Match cache state including the Plus Qwen template
prefix (13 reused). Use processed tokens over prompt time. The Elite peaks
804.9 and 261.3 came from turbo requests with strict prefill. The 172.1
strict and 202.6 fast MiniCPM5 edit rates measure warm decode.

| Whole prompt W8 | Strict tok/s | Literal 2× | Target tok/s | Critical time to remove per input | Minimum removable fraction |
|---|---:|---:|---:|---:|---:|
| Mini Elite | 773.8 | 1547.6 | 1100 / 1400 | 383 / 578 µs | 29.65 / 44.73% |
| Mini Plus | 636.7 | 1273.4 | 1100 / 1400 | 662 / 856 µs | 42.12 / 54.52% |
| Qwen Elite | 239.4 | 478.8 | 450 | 1955 µs | 46.80% |
| Qwen Plus | 224.1 | 448.2 | 450 | 2240 µs | 50.20% |

For baseline b and goal g, remove 1/b − 1/g seconds. If a stage speeds up
by s, it must own at least (1 − b/g)/(1 − 1/s) of baseline exposed time.
A 2× FFN kernel alone needs 93.6% share for Qwen Elite and over 100% on
Plus. First measure the longest dependency chain. Count simultaneous CPU
and DSP work once.

## Shared roofline

Use the requested 135 GB/s decimal peak on both chips. Model a sensitivity
case at 64% (86.4 GB/s) and normalize CPU clocks to 3.0 GHz on both
for planning. Replace these assumptions with measured concurrent bandwidth,
active cores and frequencies. For R tokens/s, memory traffic D bytes/token,
CPU cost C aggregate cycles/token and DSP work F operations/token,

    R ≤ min(B/D, active_cores × Hz/C, sustained_DSP_ops_per_s/F)
    seconds ≥ max(D/B, C/(active_cores × Hz), F/sustained_DSP_ops_per_s, serial_path)

The serial path includes exposed waits. B is one pool for CPU, DMA and
GPU reads and writes. Count weight rereads, staging and write allocation.
A core reserved for HTTP removes 3000/R million cycles per token.

| R | µs/token | MB/token peak / 64% | Million core cycles/token Elite / Plus |
|---:|---:|---:|---:|
| 1100 | 909.09 | 122.73 / 78.55 | 32.73 / 21.82 |
| 1400 | 714.29 | 96.43 / 61.71 | 25.71 / 17.14 |
| 450 | 2222.22 | 300 / 192 | 80 / 53.33 |
| 150 aggregate | 6666.67 | 900 / 576 | 240 / 160 |
| 300 aggregate | 3333.33 | 450 / 288 | 120 / 80 |

## 1. Wave 18 — keep the intermediate local and launch ready work

### Account for the loss

[Wave 16](WAVE16-DSP-1RPC.md) collapsed 256 tiny dependent projections
from 16.331143 ms to 0.835104 ms. That ratio includes compute. The net
saving per eliminated call was 60.769 µs. [Wave 17](WAVE17-DSP-ENGINE-WIRE.md)
already retained short batches in the off arm. The [live CSV](X-ELITE-WAVE5-6-17-LIVE-HTTP.csv)
and [test protocol](X-ELITE-WAVE5-6-17-LIVE.md) give two distinct series for
5,504 uncached tokens and 65 outputs.

| Ubatch | Release prompt ms off → on | Extra ms | Min experts off → on | Audit calls off → on | Audit ops both | Optimistic saving at micro rate |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 19460.122 → 19967.162 | 507.040 | 242 → 232 | 1290 → 1020 | 1290 | 16.41 ms |
| 4096 | 16441.527 → 16869.635 | 428.108 | 243 → 242 | 1014 → 860 | 1014 | 9.36 ms |

Even crediting every audit call saved across the **entire completion** to
prefill yields about 0.084% / 0.057% at that rate. The audited rate changes
were −0.28% / −1.71%. Release throughput fell 2.54% in each single sample.
The runs used separate processes, on first, with variable residency and
overlapping prewarm. The CSV lacks stage timestamps, cache misses and clocks.
It cannot identify a unique cause or assign the 507/428 ms to a barrier.

Two specific dependencies changed in code.

* In `qwen4_experts.rs::launch_moe_wave`, pairing defers bank A until B
  finishes staging. If A takes a and B staging takes b, an idle DSP loses
  up to min(a,b) of overlap. A paired completion can also delay A unpack
  until B completes. Compare that cost with one saved invoke. The existing
  worker barrier remains. The command count alone says nothing about this loss.
* In `npu_prefill.rs`, QSA can run KV/index and Q together. The KV waiter
  now sees the end of Q too. Measure the work formerly available between
  waits. W8 HC already fuses shared-expert SwiGLU/down in `oxn_hc_chain.c`.
  The recorded server set `OXN_W8A8=off`. Missing W8A8 activation reuse
  or a newly removed HVX SiLU cannot explain that W8 delta.

### Implemented experiments

1. Set `OXN_WAVE16_PASS=on OXN_WAVE18_READY=1` on a capable skeleton.
   Oryon queues A immediately and stages B while the RPC worker runs.
   Merge only an unclaimed A with its ready same-session partner under
   the queue mutex. A claimed before B arrives keeps its own invoke.
   Preserve FIFO results per bank, charge one physical call on a merge,
   and invalidate both on merged failure. No wait window or polling.
2. Independently set `OXN_WAVE18_FFN=1` on an **existing W8A8** run.
   INFO bit 17 and batch flag 2 select exactly two commands. Both pass
   ordinary span validation, then host and DSP check the connecting slot,
   offset, row count, widths, tile order and budget. Keep an aligned
   2TF-byte private FP16 tail for T padded rows and hidden width F.
   Both K dimensions ≤8192, edge ≤2 MiB, remaining strip workspace ≥2 MiB.
   The mapped scratch still reserves capacity. Generic lists retain observable
   intermediate writes. Split blobs, extra HC commands, unsupported firmware
   and oversize edges keep the old submission before launch. Never replay a
   failed submission.
3. Both HMX loop orders use the existing HVX gate/up epilogue, including
   its FP16 rounding. Store each hidden tile at row × (F/32) + column.
   Down prep advances by the same full stride across K blocks. Remove raw
   X and output DMA buffers on the local side. Retain the worker join,
   quantizer, FWHT, readout and accumulation order. The existing asynchronous
   `DenseJob::SwigluDown` consumes each eligible DualPipe chunk in one RPC.
   No new split, weight format, host slot or speculative acceptance rule.

At T=512, K=2048, F=2048, the edge occupies 2 MiB. A single store and
reload avoided saves 4 MiB, 31.07 µs of peak bus time. Three products
cost 6TKF = 12,884,901,888 operations, or 715.83 µs at a hypothetical
18 TOPS. At block 2048, packed weights cost 3KF(1+8/2048) = 12,632,064
bytes. **One extra weight scan costs three times the saved traffic.**
Reject plans that shrink row strips enough to force this reread. The
1,024 × 8,192 fixture needs 16 MiB for its edge and falls back.
At 1400 Mini and 450 Qwen, a rough two operations per active parameter
implies 7 and 2.7 TOPS respectively before attention, packing and routing.

### Next whole-layer experiment

Compile the layer into ready intervals tagged by session, bank, tile order,
last consumer and precision. Fuse QKV siblings sharing one packed input,
then attention and O only where RoPE, masks, KV publication and residual
order have exact device equivalents. End the interval at a host-dependent
route. Start cold expert DMA as soon as IDs exist. Compare an HVX RMSNorm
candidate against the original square and reduction rounding before
admission. Never force an entire layer through an RPC if that extends a
host dependency. For wider FFNs try two alternating row strips only when
the weight reuse equation above stays positive. The current branch covers
a sub-block, with whole-layer fusion still open.

Run randomized paired blocks on each machine with fixed expert **membership**
and completed prewarm, identical skeleton, ubatch, power and input. Compare
off, Wave 17, ready-only, and a QSA-only ablation disabling MoE pairing.
Separately compare mapped/private edges with W8A8 fixed. Trace sampled
pack start/end, queue, dequeue, invoke, DSP wait/HMX/HVX cycles, completion,
unpack, barrier arrival/release, cold bytes and memory-controller traffic.
Use per-thread bounded buffers and correlate by request/layer/bank. Repeat
without tracing for throughput. A recovered A-start gap with unchanged
traffic implicates scheduling. A rate change tracking cold bytes at fixed
schedule implicates residency. Reject both hypotheses if neither reproduces.

## 2. Continuous HTTP batching — spend one scan across agents

Start with identical strict system prefixes and B=2,4,8 active requests.
Connect the engine owner in `crates/server/src/service.rs` to
`Engine::fork_prefill`, `verify_multi_slot`, `commit_multi_slot` and
`engine/cohort.rs`. The current automatic cohort gate is narrow. Explicitly
qualify each backend, layout and chip. Keep serial execution for unsupported
models and a single ready lane. Admit on token boundaries, cap a proposed
coalescing window at 250 µs, expire by oldest deadline, and sleep on the
queue when idle. Budget KV, COW tail pages and scratch **before** admission.
Use bounded per-stream SSE queues. A slow client releases its lane at a
safe boundary. Cancellation cannot free pages in use by a verifier.

For Mini's 28-layer, two-KV-head, D=128 F16 example, one token costs
2 × 28 × 2 × 128 × 2 = 28,672 bytes. A shared 8192-token prefix
is 224 MiB. Eight independent scans cost 1792 MiB per step. A perfect
cohort reads 224 MiB once, saving 1568 MiB or 12.18 ms at peak.
At 300 aggregate tok/s, B=8 allows 26.67 ms/step, 2.304 GB at 64%,
960M Elite / 640M Plus cycles. A hypothetical 1.6 GB union of touched
weights plus 234.881 MB prefix leaves 469.119 MB for all else.
At B=4 and 150 aggregate the same step budget applies. At B=2 and 150
only 1.152 GB fits. Measure the union of routed experts, since divergent
agents can consume that budget even when their KV is identical.

Key forks by tenant, model and adapter hashes, tokenizer/template, exact
token IDs, positions, cache format and precision. Give each lane its own
RNG, sampling history, stop state and output cursor. Preserve lane-local
reduction order. Compare every logit bit, committed KV and streamed ID
against isolated replays, including uneven suffixes, cancellation, eviction
and reseeding. Report aggregate throughput, per-lane p95 inter-token gap,
queue wait and TTFT at each B. Reject a win that starves a lane.

## 3. Real-weight compilation — buy bytes with spare cycles

Run the [GGUF census](OXE2-SILENT-ROWS.md) on every shard of each
showcase model. Weight savings by actual layer/expert visit traces. Emit
an optional versioned index over v2 chunks, keyed by source hash, quant
type, shape, byte order and kernel ABI. Test 64-row restart groups with
raw, dense packed, silent-pair bitmap, transposed bit planes and four
interleaved rANS streams. Charge index, frequency tables, alignment and
cold page faults. Reject expanding records. Check offsets, symbol counts,
stream ends and output bounds before dispatch. Verify decoded bytes and
ordered dot results against the same quantized input.

Keep the hottest experts in measured fastest resident layout using a capped
frequency × saved-time per byte ranking. Account for pinned slabs, command
headroom and cache replacement. Decode cold streams directly into register
panels for SDOT, merging scales and minima in original order. A full extra
scratch write/read can erase all savings. Skip a pair only after proving
both decoded rows zero, including minima, signed-zero consequences and
finite down operands. Fall back on any uncertainty. The [Wave 6 timings](X-ELITE-WAVE5-6-17-LIVE.md)
are synthetic, and the general reader lost on several patterns.

Example per verification step, with no batching credit, compress 1.60 GB
to 1.20 GB **including metadata**. At 86.4 GB/s the available time is
4.630 ms, or 166.67M / 111.11M aggregate cycles. At most 0.104 / 0.069
extra cycles per original byte can be spent serially across the two CPUs
respectively. Peak bandwidth tightens this to 0.067 / 0.044. A slow
decoder belongs on the asynchronous cold path only if its work fits under
other compute. At 100 steps/s even the compressed case needs 120 GB/s
before KV. Require lower measured DRAM bytes per committed token and
lower wall time together.

## 4. Verification horizon 2.0 — optimize committed tokens per second

Keep drafting on Oryon. Extend `crates/model/src/dflash.rs` and the
DSpark path with a bounded shared-prefix tree. Start with ≤16 nodes,
depth 1/3/5/7 and optional second children only at ambiguous draft steps.
Use entropy and rolling conditional acceptance to allocate **draft work**.
Every strict greedy position still takes the verified target argmax,
including ties, EOS and tool boundaries. On a miss commit the target
winner and discard sibling KV. Keep target attention order and masks
identical to the serial reference. Switch off a shape on any bit mismatch.

For sampled requests initially keep one proposed path. Use the actual
post-filter q and p at each history, accept with min(1,p/q) on q-positive
draws, and on rejection sample normalized max(p−q,0). Use the target for
the bonus token. Never pick a winning sibling after seeing target logits.
Test tiny enumerated distributions including disjoint support and stochastic
traces. Distributional correctness is separate from greedy 0-ULP checks.

With conditional hit rates a_i, expected commits including the correction
or bonus are 1 + Σ from i=1..h of Π from j=1..i of a_j, before stop
truncation. At constant 0.8, h=3 gives 2.952 and h=7 gives 4.1611392.
The longer round can cost only 40.96% more to break even. At 150 tok/s
it has 27.74 ms, 2.397 GB at 64%, 999M / 666M cycles. Charge all
branches, rejected KV and host work. Keep exponentially weighted costs
by model, prompt class and context bucket. Choose the lowest predicted
round time per commit with hysteresis and a serial escape. Compare fresh
prose, fresh code and warm edits separately.

## 5. Bridge-KV — bound the resident working set

For the same Mini geometry, F16 KV alone is 3.5 / 7 GiB at 128 / 256 Ki
tokens. Four-bit payload plus one FP16 scale per 32 values is 4.5 bits
per scalar, or 0.984375 / 1.96875 GiB, excluding indexes and padding.
A full 256 Ki scan costs at least 87.0 ms F16 or 24.5 ms packed at
86.4 GB/s. For 20 scans/s the latter consumes 42.28 GB/s and leaves
25.5 ms per step for exposed work, about 919M / 613M CPU cycles.
These are dense examples. Qwen4's existing [paged QSA results](../website-showcase.md)
use a different access pattern. Its 868.7 MiB cache at 1M-token context
is only part of process RAM.

Design a 256-token page directory with immutable source format, exact
position, layer, owner, checksum, taint boundary and generation. Bridge
a hot exact RAM window to an SSD-backed exact archive. Use bounded
asynchronous read-ahead in canonical scan order. Pin live pages through
commit. A 7 GiB exact cold scan at 20 Hz demands 140 GiB/s of storage,
so disk paging alone cannot deliver that dense target. Measure faults,
read amplification, bytes written and tail latency. For strict mode,
sub-byte codes can guide prefetch or proposals. Restore exact bits from
lossless residuals or the original page before target use. Bill residual
storage and decode cycles. Lossy KV needs an explicitly different model
configuration and separate quality evidence.

Example 32 GiB admission envelope for a dense model, in GiB, is 14
weights and draft + 7 exact KV + 3 scratch and DMA + 1 indexes and
queues + 5 OS reserve = 30. Keep 2 free. Recompute with actual charged
pages, driver heaps, temporary double residency and page cache. Refuse
or reduce concurrency before exceeding the envelope. Validate at 131072
and 262144 configured tokens with room for generation, including eviction
and restart. Existing Mini KV8 fits already appear in the showcase.
The research goal is lower traffic and bounded latency at equal semantics.

## 6. Driver and compiler experiments — move only measured bottlenecks

* **FastRPC.** Prototype a 64-entry, 128-byte descriptor ring (8 KiB)
  with one registered command mapping, sequence numbers, producer release
  and consumer acquire, explicit DMA ownership and a blocking doorbell.
  Require driver and firmware support, bounded backpressure and a drain
  before unmap. A timeout invalidates in-flight outputs. Keep ordinary
  invokes as the compatibility path. Even 1000 fully exposed calls cut
  from 60 to 10 µs save 50 ms per request, 0.26% of the 19.46 s control.
  That equals 150M cycles on one 3 GHz core only if it was spinning.
* **Turnip.** Extend the [verified suffix experiment](ADRENO-DP4ACC-TRIPLE-PROD.md)
  only where packed mixed acceleration is reported. For signed x and w
  use dot(u8(x xor 128),i8(w)) − 128Σw. Bound intermediate i32
  accumulation, test masked tails and inspect generated
  `dp4acc.mixed.low`. For 256 × 2048 signed bytes, one scan is 512 KiB,
  131072 packed dots and 6.07 µs at 64%. Include launch, synchronization
  and concurrent bandwidth pressure on the six-SP Elite and two-SP Plus.
  Keep the shared allocation immutable and the target verifier authoritative.
* **LLVM.** [Upstream HVX probes](HEXAGON-CLEANROOM-LLVM.md) establish
  the starting point. Treat `-mhmx` support as a toolchain project.
  Generate bounded tile schedules from a clean-room operation description
  and a scalar oracle. Reject candidates on spills, changed reductions,
  or HVX in a driver thread when pool workers own all units. At a planning
  DSP clock of 1.1 GHz, 100 µs buys 110000 cycles. Compare linked packets,
  actual cycles and whole requests. Keep all SDK inputs and binaries outside
  the repository.

## Validation and promotion

~~~sh
cargo fmt --check
cargo test --locked -p oxn
cargo test --locked -p gguf --test env_documented
python3 -I crates/oxn/lab/wave16_audit.py
python3 -I crates/oxn/lab/wave18_plan.py
python3 -I tools/ci/scan_tree.py
OXN_WAVE18_READY=1 OXN_WAVE18_FFN=1 OXN_WAVE16_PASS=on \
  cargo test --locked -p model -p qwen4exp --features npu-prefill --lib -- wave17 wave18
# AArch64 engine with CPU emulation
OXN_WAVE18_FFN=1 cargo test --locked -p model --features npu-prefill --lib \
  v0515_wave11b_w8a8_swiglu_down_dualpipe_parity
# Attended silicon only, after the scratch build and loader setup in the live notes
OXN_ATTENDED=1 cargo test --locked -p oxn --features device --lib \
  wave18_live_differential -- --ignored --nocapture
~~~

The host strip probe ran 684 plans with 2, 4 and 8 MiB of scratch. It
executes the C planner and DMA branches with synchronous tile visitors
in place of hardware arithmetic. It checks single producer coverage,
uniform consumer coverage, scratch limits and DMA start addresses.
The CPU fixtures compare 8192 two-pass FWHT and 12288 three-pass FP16
outputs against the same backend, with poisoned mapped intermediates.
The latter exercises five down K blocks and a 32-row tail. Both passed
on x86-64. An AArch64 QEMU run of the 96-token synthetic Nanbeige
DualPipe test counted private submissions in the Wave 18 arm and zero
in the capability-masked arm. The returned token and all 64 final f32
logit bit patterns matched. These are CPU emulator results. This host
had no Hexagon SDK compiler or FastRPC device. The linked skeleton,
device arithmetic, overlap and end-to-end win remain unverified.

Compare device
outputs to standalone device calls and count raw invokes. Require zero
differing bits. Check linked T0 disassembly before loading. Use the
[live reproduction](X-ELITE-WAVE5-6-17-LIVE.md) on both systems with
private skeleton directories, no replacement of installed files and
SIGTERM plus a clean wait for DMA release.

Proposed gate per workload is at least ten randomized pairs, a positive
lower 95% paired bootstrap bound for throughput gain and no material
regression on short prompts. Record raw IDs and full ordered logits at
fixed ubatch, including Qwen token 52. Require strict prefill for every
alias, clamp reuse and both disk stores at fast_taint_pos, and replay
fast and turbo to strict transitions. Measure whole-prompt tok/s, sustained
decode, TTFT, HTTP/SSE/proxy/chat/tokenizer overhead (aim below 1–3 ms),
VmHWM, cgroup peak with MemorySwapMax=0, CMA recovery and settled idle
CPU near zero. Enable verified lossless winners by default on proven
shapes. Publish only with pinned evidence and matching model, format,
cache state, workload and hardware.
