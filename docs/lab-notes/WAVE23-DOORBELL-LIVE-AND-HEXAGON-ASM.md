# Wave 23 on Snapdragon X Plus · production commands over a CDSP doorbell

14 December 2026 · preview from `b5d0cbd`, X1P42100, Linux AArch64, 32 GiB,
Hexagon v73, 8 MiB VTCM. This is an attended experiment.

**Keep the doorbell opt-in.** Set `OXN_DOORBELL=on` with the matching
open skeleton to try it. Default `auto`, explicit `off` and older skeletons
use ordinary FastRPC. Both Nanbeige W8 and Qwen4 lost throughput on the
final build. Neither hand-scheduled kernel qualified for retention.

## Transport

The [Wave 21 echo](WAVE21-EXACT-Q4K-HMX-AND-DOORBELL.md) took 0.573 µs.
That measured an acknowledgement with no model work. The production path
uses the existing checked host command boundary shared by both model engines.
Each capable PD has a separate 16 KiB delayed mapping charged against the
window. All 32 model slots remain available, including the batch reserve.
Only one of the 64 records can be outstanding. Each direction has a 64-byte
payload and a separate sequence line. ARM uses `dc civac` and `dsb sy`.
The DSP uses `dccleaninva` and `syncht`. It copies the command locally,
runs the existing op checks and kernels under the session mutex, drains DMA
and publishes the complete reply before acknowledging.

One helper blocks in FastRPC per active burst. The producer sleeps briefly
after each 4096 unsuccessful polls. After 50 ms without a request the DSP
unmaps the ring and returns the last sequence. A clean timeout racing a
submission can restart only when the last completed sequence proves the
new command was never consumed. A failed RPC is never replayed. Management
calls and close stop and join the stream before changing mappings. SIGTERM
uses the existing graceful server teardown. The signal handler in the
standalone regression only sets a flag.

## Hand scheduling and linked audit

Native open LLVM v73 disassembly of the Wave 21 objects showed 16
`vmem(r29+...)` accesses each in `gemm_deq_lut4_loop` and
`moe_deq_lut4_loop`, four each in their Q6_K counterparts and none in
`oxn_hmx_w8a8.o`. These are direct stack-relative accesses. The measured
dense W8 path uses different code. The W8 loop in `gemm_deq_worker`
at object offsets 0x6c20–0x6c4c used six packets per pair, including a
standalone load and a standalone conversion.

The experimental `oxn_wave23_vliw.S` used nested hardware loops and a
current-packet load plus signed unpack to reduce that body to five packets.
It retained the qf32 scale boost, qf16 products and fp16 rounding. A second
HMX-only leaf processed 1–32 K tiles per row of three-pass W8A8, pairing
activation and weight and advancing four pointers in the loop-end packet.
Both leaves had zero vector spills. The HMX leaf read two incoming scalar
arguments from the stack. HVX shift and cross-lane conflicts prevent filling
all four slots in every packet. Both build scripts were wired for the
trial. Only the native open toolchain was exercised.

The linked audit checked 100 T0 symbols on the transport image and 101
with assembly, zero stray HVX in both. The extra symbol was the HMX leaf.
The assembly image had 8 clears, 14 activation/weight pairs, 9 retained
and 7 final byte stores, 1 halfword and 2 FP16 stores. Image SHA-256 values

* Transport `83e7c8f7c2f5dd5ad82990a414c99df04f1ab81d99d92c01ddb8b22a3c5e1e7f`
* Assembly trial `2ff6af8615a37f15bfd9f494178acfc465dd46e1da100af7ed5dd2f39390694a`

## Isolated projection

Zero-filled 512×2048×512, W8 or three-pass FWHT W8A8 with K block 512.
Five warmups and 51 samples per mode per process. Order A, S, S, A, D.
A and S used ordinary FastRPC. S included both assembly leaves. D used
the doorbell with C kernels. Medians pool the two A and two S processes.
A host compilation was active. The gap is host command wall time minus
the DSP-reported integer microseconds, including scheduling and rounding.

| Mode | Total pcycles | Dequant or prep pcycles | HMX pcycles | Gap µs |
|---|---:|---:|---:|---:|
| W8 A | 204279 | 19821 | 126429 | 60.275 |
| W8 S | 204324.5 | 18499 | 126434.5 | 60.770 |
| W8 D | 203174 | 19641 | 126430 | 2.500 |
| W8A8 A | 565368.5 | 428364.5 | 96982 | 60.905 |
| W8A8 S | 566603.5 | 428896.5 | 97657.5 | 61.100 |
| W8A8 D | 564525 | 429086 | 96839 | 2.620 |

## End-to-end protocol

Used the [Wave 20 protocol](X-PLUS-WAVE20-DSP-PINGPONG.md) with the
[reference SHA-256 values](ZERO-SDK-OPEN-LLVM-HEXAGON.json). The prompt
source was `git show c11cca2:crates/server/src/service.rs` (file SHA-256
`773c461a31fefccfd1c2fd493b40455908631042f0e969157caddf70d5bd0024`).
Used the [v0.6.0 launch arguments](V060-X-PLUS-SHOWCASE.json) for
`nano-dflash2`, `mini-dspark`, and `qwen-dflash2`. Set context 8192,
ubatch 4096 (2048 on Qwen4), checkpoints zero, strict greedy depth seven,
one sequence, nine predictions ignoring EOS, no prompt cache or prewarm,
triple off with full audit, Wave 16 passes off and NPU strict. W8A8 auto
only on Nanbeige W8A8, W4A8 MoE enabled on MiniCPM5. Ran one server at
a time under `MemorySwapMax=0`. Each MiniCPM5 process ran short then long.

The three-arm test used a temporary host build with per-session counters
and shutdown logging (server SHA-256
`5a340f4c2c4d9ee079737654f292d8c6465da342ec0289e8aa88fc8e23bb1f38`).
A and D used the same transport image with the ordinary and persistent
paths respectively. S used ordinary FastRPC plus both assembly candidates.
Order was ADS for W8, SDA for W8A8, DAS for MiniCPM5 and SAD for Qwen4.
Throughput includes full audit overhead. One sample per cell in this pass
limits attribution, particularly when wall time changes without a matching
change in DSP cycles.

| Workload | Input | A tok/s | D tok/s | D vs A | S tok/s | S vs A |
|---|---:|---:|---:|---:|---:|---:|
| Nanbeige W8 | 2414 | 445.321 | 462.016 | +3.75% | 449.469 | +0.93% |
| Nanbeige W8A8 | 2414 | 347.804 | 360.865 | +3.76% | 339.541 | -2.38% |
| MiniCPM5 W4A8 | 2129 | 650.327 | 522.741 | -19.62% | 752.212 | +15.67% |
| MiniCPM5 W4A8 | 4064 | 495.984 | 454.348 | -8.39% | 496.134 | +0.03% |
| Qwen4 W8 | 5548 | 193.993 | 207.490 | +6.96% | 202.612 | +4.44% |

Sum of device pcycles and mean gap in µs across eligible wire commands.
MiniCPM5 totals cover both prompts together. A batch counts once. The gap
includes clock rounding, queue wakeup, resource transitions outside the
DSP timer and host scheduling. It does not isolate ioctl latency.

| Workload | A cycles | D cycles | D vs A | S cycles | S vs A | A gap | D gap | S gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nanbeige W8 | 4,644,138,416 | 4,638,558,251 | -0.12% | 4,644,379,127 | +0.01% | 113.854 | 203.150 | 159.321 |
| Nanbeige W8A8 | 6,447,223,870 | 6,443,810,342 | -0.05% | 6,482,737,050 | +0.55% | 152.896 | 72.026 | 154.360 |
| MiniCPM5 | 5,016,783,289 | 5,012,648,930 | -0.08% | 5,013,991,728 | -0.06% | 289.312 | 364.314 | 331.598 |
| Qwen4 | 10,446,093,650 | 10,423,581,456 | -0.22% | 10,434,760,763 | -0.11% | 420.016 | 332.751 | 487.285 |

Operation counts were identical across the three arms. RPC totals are
the host invocation counter at first session teardown, including setup
and management. The reduction is measured before closing any session.

| Workload | GEMM | W8A8 | MoE | HC | Batch | Attention | A RPCs | D RPCs | D minus A gap µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nanbeige W8 | 0 | 0 | 0 | 0 | 262 | 0 | 328 | 72 | +89.296 |
| Nanbeige W8A8 | 0 | 88 | 0 | 0 | 174 | 44 | 383 | 88 | −80.870 |
| MiniCPM5 | 224 | 0 | 727 | 0 | 4 | 56 | 1112 | 166 | +75.002 |
| Qwen4 | 543 | 0 | 671 | 684 | 0 | 20 | 1953 | 126 | −87.265 |

The initial Qwen4 S request matched both hashes at 210.847 tok/s.
The harness then looked for a profile printed only at shutdown, so that
process missed the idle interval. I repeated the whole Qwen4 group with
the corrected harness. The tables use that complete group.

**Neither assembly candidate passed the speed gate.** W8 improved the
isolated expansion interval but did not reduce total projection cycles
or Nanbeige W8 cycles. The W8A8 HMX leaf increased Nanbeige cycles and
reduced throughput. Both experimental leaves and their build hooks were
removed. The assembly image is identified above for the measurements only.

## Final image and shutdown regression

After the timing trial I removed the diagnostic counters, bounded each
helper stack at 256 KiB and tightened stop and expiry checks. The audit
now also rejects HVX outside classified worker code. The old native
projection prototype had inlined expansion in its driver. Expansion now
runs in a separate function with the pool parked and an explicit HVX
lock for standalone and nested calls. Both Q3 and Q4 completed standalone
and in a streamed batch on a 32×512×32 zero-input smoke test. This only
checks execution. The model suite does not exercise this prototype.

The final open skeleton SHA-256 is
`bce6b743e57d75f063c1c13c03ca596d7fa022cd63d15d1393ea6125022b4edc`.
The linked audit reported 100 T0 symbols and zero stray HVX. It also
rejected synthetic vector loads under `op_stream`, `oxn_native_batch`
and an unclassified driver name. The number of emitted symbols varies
with inlining. Both named drivers are mandatory.

The [attended regression](../../crates/oxn/lab/wave23_dispatch.c)
alternated two output offsets and checked all 262,144 fp16 values
across 256 GEMMs of all ones. It slept 100 ms after the first 128.
Two command RPCs covered the two bursts. SIGTERM after GEMM 256 led to
stop acknowledgement 257, join, successful close and full CMA return.

```bash
set -eu
npu/oxn/dsp/build-open-llvm.sh --out /tmp/oxn-w23
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
export DSP_LIBRARY_PATH='/tmp/oxn-w23;/usr/share/qcom/hexagon/v73'
export OXN_ATTENDED=1 OXN_DOORBELL=on
cc -O2 -Wall -Wextra -I"$FASTRPC_INC" -Inpu/oxn/host -Inpu/oxn/common \
  crates/oxn/lab/wave23_dispatch.c -ldl -pthread -o /tmp/oxn-w23/dispatch
trap 'systemctl --user start oxe.service' EXIT
systemctl --user stop oxe.service
/tmp/oxn-w23/dispatch
```

## Reverse-order confirmation

The final server SHA-256 was
`09c0fd3dd1da109ae69bebcfcb882968c5573df91641d0feaa40934155d83e15`.
One run per cell, in the reverse A/D order within each workload compared
with the diagnostic pass. Each pair uses the same final host and image.

| Workload | Input | FastRPC tok/s | Doorbell tok/s | Change |
|---|---:|---:|---:|---:|
| Nanbeige W8 | 2414 | 443.595 | 433.086 | -2.37% |
| Nanbeige W8A8 | 2414 | 346.037 | 350.660 | +1.34% |
| MiniCPM5 W4A8 | 2129 | 761.326 | 784.920 | +3.10% |
| MiniCPM5 W4A8 | 4064 | 496.562 | 518.569 | +4.43% |
| Qwen4 W8 | 5548 | 216.158 | 208.754 | -3.43% |

All 25 requests in the two tables matched both reference digests, covering
all nine full prediction rows in little-endian f32 and all nine token IDs
in little-endian u32. This gives 0-ULP parity on those rows. The tests
do not compare unobserved prefill positions. Qwen4 expert residency can
vary with free memory. Throughput changed direction on four of five
workloads between passes, so no general model speedup is established.

All 20 processes in the two comparisons exited zero after SIGTERM. Each
returned to the initial 490,336 available pages in
`/sys/kernel/mm/cma/reserved/available_pages` (100% recovery). The separate
system-wide `CmaFree` reading varied from 1,961,344 KiB at the start to
1,959,268 KiB after the final pair. Only the allocator page count returned
exactly to baseline.

After 350 ms settling time, 17 of 20 loaded server processes recorded
0.000% CPU at 100 Hz over two seconds. Qwen4 A in the diagnostic pass
and both final Qwen4 processes recorded one tick (0.500% each).
A separate final Qwen4 doorbell run matched both hashes. After two
seconds settling, ten seconds idle consumed two process ticks (0.200%).
Among threads present at both endpoints, only `oxf-io` through `oxf-io3`
advanced in schedstat, by 26,048,247 ns combined. Thread count fell
from 40 to 32. This fails the loaded whole-process zero-CPU gate even
though the command stream parks. After restoration the installed service
with no loaded model returned HTTP 200 on port 8090 and used zero
additional CPUUsageNSec in five seconds (0.000%). Its installed skeleton
remained `d260ad9b53043d0c0d41c4bd3bd2d608ca6f6860463b608b6505c5ae13c5c99a`.
