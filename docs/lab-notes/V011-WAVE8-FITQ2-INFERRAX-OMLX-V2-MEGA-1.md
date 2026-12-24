# Wave 8 · FITQ 2.0, draft projections, expert caching and Mesh prefill

Preview measurements on Linux x86_64, with ARM64 functional checks under QEMU.
All fixtures below are synthetic. Timings describe individual loopback runs.
These results exclude device performance, whole-model quality and production memory claims.

## W8A · Packing

Run `oxe pack-fitq2 MODEL [--hessian H.oxh] --out DIR` with a new directory.
Supply one immutable safetensors file or a supported GGUF. Safetensors accepts a
shared little-endian FP32 diagonal in the rotated input basis. Use a common
input width with this option. For MiniCPM5 MoE GGUF, OXH1 samples are bound
to the checkpoint digest and calibrate routed gate and up inputs. Other
matrices use uniform weights. Keep the model configuration and tokenizer separately.

The width-four beam scores coarse and fine codes with diagonal curvature and
checks the cyclic seam. Each input-major Fq3p5 tile stores 256 weights in 112
bytes (3.500 bpw before scales and metadata). FWHT and dynamic A8 use 128
channels. The writer groups core and expert tensors, records hashes in
`fitq_manifest.json` and reopens the result. Eligible matrices have rows
divisible by 16, width divisible by 128 up to 131072 and at most 2^26 elements.
Norms, routers, MTP and embeddings retain their source values. Block-quantized
GGUF rows expand to decoded FP32, so original GGUF bytes are not preserved.

| Fq3p5, 16 × 128 | Raw SQNR (dB) | Weighted SQNR (dB) | Weighted KL |
|---|---:|---:|---:|
| Uniform search | 18.459224 | 19.072114 | 0.0018072645738938813 |
| Calibrated search | 16.387192 | 25.320260 | 0.0005003206429776474 |

The diagonal weights every fourth rotated input by 100 and the others by 1.
KL averages the softmax divergence across 128 one-hot inputs, each with 16
logits, using the same diagonal. Both runs produced finite results. Calibration
improved the weighted metrics at the expense of raw SQNR. The writer enforces
22 dB on **raw** decoded SQNR per eligible matrix. Uniform search on this
fixture gave 18.4592, 21.0827 and 32.3380 dB in sequence, selecting Fq6.
If all three fail, it retains the original values. A separate fixture brought
near the codebook by repeated quantization stayed Fq3p5 at 22.3746 dB.

ARM64 QEMU with `-cpu max` passed 29 tests with two ignored. The native
round trip compares SDOT and i8mm bit for bit and checks the scalar reference
within 1e-4. Native x86_64 passed 15 FITQ tests.

## W8B · Draft and bounded expert reads

`OXE_DRAFT_QUANT=fq3p5` opts aligned supported DFlash2 and DSpark CPU draft
projections into load-time packing on ARM64 with dot product support. The
default is off. The strict tree test feeds quantized proposals through the
verification walk for 128 inputs and checks the first emitted target winner
and repeated FP32 target logits. This isolates proposal rejection. End-to-end
strict replay and the proposed 30–50% latency reduction need device measurements.

`OXE_EXPERT_SLRU=1` selects segmented recency. Flash queues known first-wave
routes before dispatch, capped by 64, one quarter of quota and wave capacity.
Streamed FITQ uses half the existing hot budget for demand slabs. The arena
has one mutable owner and no internal lock. I/O runs through the existing
worker queue. The test mixes four hot accesses among eight IDs with one
scan access across 248 IDs in each five requests.

| Requests | Hits | Misses | Hit rate | Slots | Fixed payload |
|---:|---:|---:|---:|---:|---:|
| 100000 | 79992 | 20008 | 79.992% | 16 × 4096 B | 65536 B |

The arena address stays fixed through churn and failed fills remain unpublished.
Payload excludes bookkeeping, model buffers and I/O scratch. Direct Metal
dispatch and swap-free operation on 95B–120B models remain unverified.

## W8C · Layer ranges and logical recency

Use `oxe mesh-pipeline --precision a8 --chunk 16` with matching A8 workers
and the usual authenticated peer configuration. Chunk sizes are 1–16 tokens.
The CLI uses TCP. QUIC is exposed through the library and tested with a
pinned endpoint and exporter-bound authentication. Depth-one queues overlap
local stages and one exchange per remote layer range. Cancellation is
cooperative between deadline-bounded exchanges. CLI fallback replays locally.

| TCP workload | Nodes including coordinator | FP32 payload B | OXF2 framed B | Ratio | Elapsed ms |
|---|---:|---:|---:|---:|---:|
| Decoder, width 32 | 2 | 32768 | 10512 | 3.117× | 5.925990 |
| Decoder, width 32 | 3 | 65536 | 21024 | 3.117× | 5.209995 |
| Identity, width 256 | 2 | 262144 | 69648 | 3.764× | 1.621359 |
| Identity, width 256 | 3 | 524288 | 139296 | 3.764× | 2.279832 |

Each run sends eight chunks of 16 tokens. Counts cover both directions and
all remote hops, including authentication and framing for OXF2, excluding
network headers. The six-layer decoder checks all 64 finite logits bitwise
against local execution with identical A8 boundaries. A8 is lossy and stays
outside strict transport. The wide transfer isolates wire cost. Timings include
local work and comparisons. The QUIC test exchanges two chunks separately.

The prefix restart test touches an older entry, backdates its filesystem
timestamp and reopens under a one-entry budget. The state restart test reads
the older of two entries and persists coalesced accesses at maintenance.
Both evict the cold entry after reopening. Prefix expiry still uses time.
State hits since the last flush can be lost on abrupt exit.

## Reproduction

```sh
cargo test --locked -p fitq -- --nocapture
cargo test --locked --target aarch64-unknown-linux-musl -p fitq
cargo test --locked -p oxe-cli --bin oxe gguf_oxh_roundtrip
cargo test --locked -p model --lib fq3p5_strict_walk
cargo test --locked -p qwen4exp --lib slru -- --nocapture
cargo test --locked -p oxe-mesh -- --nocapture
cargo test --locked -p server --lib logical_lru
```

The cross run requires the ARM64 musl target, a cross assembler and a configured QEMU runner.
