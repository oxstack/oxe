# Wave 16 · One FastRPC submission for a resident pass

Use `NpuCtx::run_full_pass(session, &commands)` for 1–256 ordered
`BatchCmd` records on one session. Place operands in mapped slots and feed
each result to its consumer by slot and byte offset. Keep routing descriptors
and weights stable during execution. Only the submitted operations run on
CDSP. A model that needs host routing or an unsupported operator must split
there.

## Submission and memory

* INFO bit 16 enables `BATCH_F_FULL_PASS` on `OXN_OP_BATCH`. The explicit
  API refuses unsupported or oversized passes. Unflagged lists retain the
  64-command limit. Successful INFO queries are cached for the handle.
* Reserve the existing command slot before filling hot-expert slabs.
  A capable session maps 16 KiB once. After mapping and HOLD setup, submission
  copies the caller's slice and issues one batch invoke, with no command
  allocation or per-layer INFO. The host checks each record. DSP snapshots
  up to 16 KiB through VTCM into 16 KiB of static storage under the command
  mutex, then releases the entire staging area to kernels. The final 128-byte
  DMA line must fit. Outputs cannot use the command mapping.
* DSP checks command headers and operand spans before execution. Kernel
  faults, including data-dependent expert descriptor failures, can leave
  earlier writes visible. Discard results on failure.
* Adjacent single-strip W8A8 siblings share packed values and scales when X,
  T, K, block size, tile layout and rotation match. Readout and output flags
  may differ. The first weight strip can transfer during final double-buffered
  X preparation when the overlays are disjoint. Four dedicated workers share
  leftover combine tiles without an extra join. W4A8 skips eight empty quad
  claims for odd row-tile counts and unpacks a full K tile per iteration.

## Host evidence

`cargo test --locked -p oxn wave16` compared all 262,144 FP16 values across
256 dependent projections with separate emulator calls, bit for bit. A
second fixture replayed five commands twice, including three sibling
projections with two packing hits, fused SwiGLU, down and two W4A8 experts.
Every intermediate matched at 0 ULP. Tests also cover unsupported firmware,
oversized lists, overflow, output aliasing and a bad final descriptor before
any output write. The emulator is functional. Its arithmetic uses CPU
scratch and its timings cannot establish cycle accuracy or device parity.

`python3 -I crates/oxn/lab/wave16_audit.py` checks the C wire bounds and
worker coverage. With `FASTRPC_INC` pointing to the public ABI headers it
also drives the real host validator through a local counting callback.
A 256-command pass reached the callback once. Aliasing the command fd in
the final output slot was rejected before another call. The callback
does no DSP work.

The audit compiles isolated functions with Clang 23.1.5,
`-O3 -ffreestanding --target=hexagon -mv73 -mhvx -mhvx-length=128b`.
LLVM objdump decoded all words with v73 HVX enabled.

| Isolated function | Encoded 32-bit words | VLIW packets | vrmpy | Packets pairing vrmpy and load |
| --- | ---: | ---: | ---: | ---: |
| moe_w4a8_unpack_col_hvx | 96 | 35 | 0 | 0 |
| accum_4bit_32x1 | 63 | 28 | 8 | 3 |

The unpack steady loop covers four packed vectors in nine packets, versus
two in five before the change. The larger prologue and drain need timing on
short experts. K1 dropped from 65 words and 29 packets. These counts cover
standalone probes only. K1 is a separate HVX dot path.

## Reproduce the differential

The larger synthetic pass uses 1,024 rows, K = 2,048, W8A8 block size
2,048, dense FFN width 8,192 and 16 distinct W4A8 experts of width 512.
Each expert receives 64 consecutive rows. Two sibling projections read
the same weight prefix with different output modes. Gate/up, down and
routed outputs have separate slots. This measures resident compute with
fixed routing and excludes weight packing, token selection and host routing.

```sh
cargo test --locked -p oxn wave16_full_size_cpu_differential -- --ignored
# On an attended v73 with the Wave 16 skeleton and FastRPC environment configured
OXN_ATTENDED=1 cargo test --locked -p oxn --features device wave16_live_differential -- --ignored --nocapture
```

On this x86-64 host the full-size CPU test passed in 334.43 seconds.
All 16,777,216 FP16 values matched the standalone reference on each of
two replays. Replaying the dense pair and routed stage separately also
matched. This duration includes setup and verification.

Both backends compare against their own per-op outputs. The device test
counts raw CMD attempts around every submission, checks peak kernel VTCM
from response word 8 and prints cycle counters. It times the dense pair
and routed command separately after warmup. Each rate uses six operations
per row, input channel and hidden channel for the three matrix products.
The five-sample medians use DSP elapsed time and host invoke time separately.
Kernel counters can overlap and do not directly measure unit utilization.

## Pending on the X Plus mini PC and Yoga

Local Clang rejects `-mhmx` and the BYO SDK required by
`npu/oxn/dsp/build.sh` was unavailable. No Wave 16 skeleton was produced.
Build outside the checkout, retain a local `liboxn_skel_v73_wave16.so` copy,
and audit linked T0 paths for zero HVX instructions with all units assigned
to workers. Compare identical warm per-op and full-pass inputs and every
output byte. Count actual invokes, measure wall time and read peak kernel
VTCM from batch response word 8. Record clocks, HMX/HVX utilization and
cycle counters separately. Targets remain >18 TOPS dense FFN, >15 TOPS
short-expert MoE and >40 TOPS peak. No live Wave 16 result is claimed.
