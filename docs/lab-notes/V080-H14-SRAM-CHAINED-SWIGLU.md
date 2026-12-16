# Track 2 preview · Linux M2 H14 SRAM-chained SwiGLU

**Keep CPU as the default.** On an Apple M2 T8112 with 16 GiB and
`ane_t6021`, QKV ran in one EXEC. A complete SwiGLU tile also ran in one
EXEC with only the input and final output crossing the activation boundary.
Full-width FFNs required multiple tiles. Dense outputs differed from the
reference. This experiment changes no model routing, verification or KV state.

## Live dense measurements

Eight rows, synthetic FP16 operands, resident weights. Times are medians
of 11 calls after one warm-up. CPU is a single-thread Rust FP32 reference
with pre-widened weights, vectorized across rows (confirmed NEON
`fmla v*.4s` in the release binary). It includes input transposition and
computes mathematical SiLU. These times cannot predict the production
multithreaded draft step.

| Workload | EXECs/call | H14 ms | CPU ms | Max abs vs FP32 | Relative L2 | Mapped BO bytes |
|---|---:|---:|---:|---:|---:|---:|
| QKV 2048 → 4608 | 1 | 0.633 | 13.835 | 0.001726 | 0.000291 | 21,203,872 |
| DSpark 2048 → 8192 → 2048 | 8 | 4.016 | 69.146 | 0.033267 | 0.008156 | 102,522,944 |
| DFlash2 3072 → 10752 → 3072 | 21 | 11.235 | 137.831 | 0.038442 | 0.008277 | 269,466,792 |

The sidecar tensor dimensions came from MiniCPM5 DSpark and Nanbeige4.3
DFlash2 GGUF headers. The test uses deterministic dense matrices (seed
739), without loading model weights. H14 times include surface copies,
synchronous EXEC and output collection. QKV also converts FP32 inputs
to FP16 and widens the result. FFNs start with FP16 inputs and sum FP16
partial down outputs in FP32 on CPU. Packing and loading are excluded.
Relative L2 is the norm of the difference divided by the reference norm.
The 1% test threshold detects routing errors only.

The device job count rose from 279,704 to 280,064, matching
12 × (1 + 8 + 21). Process VmHWM was 874,672 KiB including CPU references,
with final VmSwap 0 B. System swap was in use. The largest sum of live
userspace mappings was 269,466,792 bytes, including guards and sections.
Across 63 firmware-memory samples the driver reported high_water 17,
at most 2,572,288 bytes and one resident program. Before and after,
it reported 475,136 bytes. Firmware generation stayed at 1, restarts
and quarantine stayed at zero. These counters do not measure individual
program reloads or all pooled BO memory.

## QKV binding experiment

The old 4096-element scratch was only one limit. A single 18,972,672-byte
dynamic allocation failed with ENOMEM. Moving the last panel into a
static kernel section also failed at LOAD after padding the BO to a
pooled size. The successful layout uses one stage and three 1536-wide
dot tasks. Two 6 MiB panels follow a 49,152-byte input prefix in BAR5.
The third starts at byte 81,920 of BAR4, beyond the 73,728-byte output.
The tasks write disjoint columns at a 9216-byte row pitch.

Two alternating permutation matrices matched every expected value
across 22 normal and 20 direct calls. Mean latency was 0.615 ms including
transfers and 0.597 ms for EXEC alone. On dense data only 21,172 of
36,864 values equaled the FP16-rounded CPU result. Exact dense parity
failed. Applying one submission per layer to the historical Phase 6
schedule gives 14 × 5 / 13 = 5.38 EXECs per reported step. This is
an estimate. No DSpark end-to-end timing or strict greedy SHA-256
comparison was run because the experimental graphs are outside dflash.rs.

## Graph and register probes

The bounded planner validates dependencies, tracks last use and live
64 KiB SRAM pages, and allows the multiply to overwrite Up at its last
read. H13 and unmeasured geometries are rejected. The five tasks are
input transpose, gate with SiLU, up, multiply, and down. Intermediate
tasks have no output BAR store. The compiler uses register observations
from the [H14 oracle corpus](https://github.com/joshuaswarren/mil-hwx-compiler/tree/145478ff6d5fd3e41dbc87e8595fcd496cbf045d/research/oracles/h14)
including chain_pair_mm_silu, chain_branch, chain_pair_mm_mm and
sched_branch3. The 128-byte table reconstructed from unary_silu_c512
has SHA-256 `0d48f9b9a9a791fcef312a765cd621e43acb2b56306b9bf491ee0957c5842897`.

- NE byte offset 0xd04 changed from 0x101c00 to 0x121c00. Each of
  sixteen KDMA lanes gains a 128-byte SiLU table before the weights.
- With word register 0x14c set to 0x140, gate and up stay in SRAM.
  The terminal product probe uses row-major planes. For down, the dots
  instead emit channel-major data at stride 16. Multiply uses 0x80004
  at word 0x240 and the in-place mode 0x800031 at word 0xe.
- The initial down probe with 0x104 at word 0x141 and a separate
  product region returned relative L2 78.79 despite successful EXEC.
  Changing strides and layout alone still gave 0.661. In-place multiply
  with down reading through 0x120 returned some unchanged Up values
  (0.480). Changing that read to 0x400120 brought error to 0.000466.
  This observation does not establish the general semantics of bit 22.

Live permutation probes against the graph emulator used eight distinct
rows, identity or truncated identity gate/up and repeated identity down.
Emu accumulates in FP32 and rounds between tasks. Each cell gives max
absolute error and relative L2.

| Input × hidden | Gate + SiLU | Product | Down |
|---|---|---|---|
| 256 × 256 | 0.014893 / 0.001997 | 0.007813 / 0.000466 | 0.007813 / 0.000466 |
| 2048 × 1024 | 0.014893 / 0.002006 | 0.007813 / 0.000468 | 0.007813 / 0.000468 |
| 3072 × 512 | 0.014893 / 0.002009 | 0.007813 / 0.000469 | 0.007813 / 0.000469 |

Full-layer BAR5 allocation probes failed with ENOMEM at 100,714,496
and 198,248,448 bytes respectively, before LOAD. These probes include
one LUT per lane, input and guard. They do not establish a chip limit.
The measured fallback partitions hidden channels into 1024 or 512
columns, retaining every input channel and producing all down channels
in each graph. Only the partial down outputs return for host reduction.

## Reproduce

Base `8f3a8b6`, Rust 1.100.1, Linux aarch64, repository CPU flags,
release LTO disabled. Run the capacity probe separately on a lab device.

```sh
export CARGO_PROFILE_RELEASE_LTO=false
cargo test --locked --release -p oxe-ane --lib fused_qkv -- --ignored --nocapture
cargo test --locked --release -p oxe-ane --lib live_chain -- --ignored --nocapture
cargo test --locked --release -p oxe-ane --lib full_graph_capacity -- --ignored --nocapture
cargo test --locked --release -p oxe-ane --test h14_track2 -- --ignored --nocapture
```
