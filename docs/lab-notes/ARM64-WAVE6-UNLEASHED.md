# ARM64 Wave 6 on air

On the Apple M2 in `air`, direct reads of four-row OXE2 v2 panels beat
resident GEMV on both dense formats at K=2048. At 32,768 rows, one sweep
took 1.041 ms for Q4_K and 1.758 ms for Q6_K. Q6_K paid a 30.5% increase
in raw bytes per block. The large single-lane Q8_0 case stayed near parity.

Linux AArch64, 2026-12-13, Avalanche performance core 7, GCC 16.1.1,
Rust 1.99.1, release builds with repository target flags. The base was
`010d1d056c5fa17c58e2d08b36e9d5cbf9b3edc6`, two documentation commits
after `ee586ba`. Live validation on Snapdragon X Elite 12c and X Plus 8c
is next. These are synthetic single-core measurements. They do not
establish end-to-end throughput, power or DRAM traffic.

## Method

Each pair alternates which arm runs first. Times are independent medians
in ns per call. The ratio is baseline time divided by candidate time.
Numbers below are the first of two consecutive pinned sweeps, with a
workspace build running on the machine. The benchmark checks output bits
before timing. The baseline uses the prior optimized kernels except that
the dense comparison uses the selected resident path, including the new
Q4_K decode leaf where enabled. Assembly-off builds supply independent
reference bytes. The benchmarks explicitly call candidates even where
automatic dispatch keeps the prior kernel.

## Streaming dense weights

Use `oxe compile --strict --dense model.gguf --out model.oxe2`.
The [format notes](../OXE2.md) describe version compatibility and disk
cost. The existing GGUF loader stays resident. A validated archive visitor
can call `wave5::gemv` with a resident fallback or `wave5::stream_gemv`
to force direct reads. The selective path takes dense panels at K=2048
for 64- and 1024-row chunks. The two large matrices are sequences of
1024-row chunks. Existing sparse v1 dispatch stays available.

Each indexed SDOT broadcasts four activation bytes across four rows.
Q4_K keeps packed nibbles, expands scale metadata offline, applies the
eight floating-point group updates in order, then subtracts the separately
rounded minimum correction. Q6_K centers the signed codes offline and
combines integer group dots before the scale multiply and add. The
multiply and correction must round separately in the native build.
The dispatch checks the compiler's multiply-add behavior.

Nine pairs, 500 calls per sample at 64 rows and three full matrix sweeps
otherwise. Both matrices and the activation were prepared before timing.
The timer includes mapped chunk dispatch. It excludes compilation,
certificate verification, resident repacking, activation construction and
cold disk access. The dense fixture checks every dequantized weight for
a finite nonzero value. The random fixture allows zero groups.

| Format | Rows | All nonzero, resident → stream ns | Gain | Random, resident → stream ns | Gain |
|---|---:|---:|---:|---:|---:|
| Q4_K | 64 | 2336.4 → 1832.9 | 1.275× | 2307.1 → 1810.2 | 1.275× |
| Q4_K | 8,192 | 290556.3 → 247042.7 | 1.176× | 289750.7 → 242528.3 | 1.195× |
| Q4_K | 32,768 | 1178739.7 → 1040669.7 | 1.133× | 1173961.7 → 1010391.7 | 1.162× |
| Q6_K | 64 | 3519.9 → 1972.2 | 1.785× | 3519.7 → 1879.9 | 1.872× |
| Q6_K | 8,192 | 464848.7 → 348626.0 | 1.333× | 467168.0 → 373029.0 | 1.252× |
| Q6_K | 32,768 | 1892436.0 → 1758199.3 | 1.076× | 1887533.0 → 1747380.0 | 1.080× |

## Decode and verify GEMV

Eleven pairs, `max(3, floor(100000000 / (rows * K)))` calls per sample.
The timer includes activation preparation from already quantized inputs.
The native leaves unroll two blocks, reuse activation loads across
output rows and preserve each row's floating-point sequence. They use
no stack. C++ packs bounded activation tiles outside the leaves. Four
lanes use SMMLA. Single-lane Q8_0 shares activation loads between two
panels on small shapes. That schedule lost about 9% at 8192 rows in
an earlier trial, so the large candidate scans one panel at a time.

| Format | K | Rows | Lanes | Previous → candidate ns | Gain | Default |
|---|---:|---:|---:|---:|---:|---|
| Q8_0 | 512 | 256 | 1 | 2202.4 → 1965.2 | 1.121× | Wave 6 |
| Q4_K | 512 | 256 | 1 | 2423.3 → 2392.1 | 1.013× | Previous |
| Q8_0 | 512 | 256 | 4 | 4195.0 → 4243.7 | 0.989× | Previous |
| Q4_K | 512 | 256 | 4 | 5847.6 → 5921.9 | 0.987× | Previous |
| Q8_0 | 2048 | 64 | 1 | 2241.1 → 1986.0 | 1.128× | Wave 6 |
| Q4_K | 2048 | 64 | 1 | 2319.1 → 2308.2 | 1.005× | Previous |
| Q8_0 | 2048 | 64 | 4 | 4127.3 → 4081.8 | 1.011× | Previous |
| Q4_K | 2048 | 64 | 4 | 5803.3 → 5786.5 | 1.003× | Previous |
| Q8_0 | 2048 | 8,192 | 1 | 324084.2 → 328867.6 | 0.985× | Previous |
| Q4_K | 2048 | 8,192 | 1 | 303259.2 → 294384.2 | 1.030× | Wave 6 |
| Q8_0 | 2048 | 8,192 | 4 | 543018.2 → 532893.2 | 1.019× | Previous |
| Q4_K | 2048 | 8,192 | 4 | 733293.6 → 723852.0 | 1.013× | Previous |
| Q8_0 | 2048 | 32,768 | 1 | 1971811.3 → 1963561.3 | 1.004× | Previous |
| Q4_K | 2048 | 32,768 | 1 | 1257587.0 → 1226809.0 | 1.025× | Wave 6 |
| Q8_0 | 2048 | 32,768 | 4 | 2250451.0 → 2206311.7 | 1.020× | Previous |
| Q4_K | 2048 | 32,768 | 4 | 3049786.7 → 3032995.0 | 1.006× | Previous |

The second sweep measured 1.003× for type 80, one lane, 8192 rows,
K=2048. Four-lane gains were small or inconsistent. Both cases retain
the existing dispatch. The 16-lane Q4_K, Q6_K and Q8_0 paths were
included in the cross-build checks. They retain their previous loops.
Expert SwiGLU and Q8_K staging retain the [Wave 5 tile](ARM64-WAVE5-MEGAKERNEL.md).

## Chunk softmax, PV and online rescaling

Eleven pairs of 250 calls. The input is a matrix of scores and one
cached V head. Timing includes weight calculation, the half-round trip,
the sum, and PV. QK and the final inter-chunk merge are separate.
At 32 positions all scores of a head stay in registers through the
maximum and exponential. For F16, four probability rows remain in
registers across channels. At 256 positions the original two-pass
maximum and weight loop preserves the full-chunk rounding boundary.
Two channels share a pair of probability vectors in the F16 dot loop.
The Q8_0 kernel folds the probability times block scale into PV and
removes a float scratch pass. A position with no mass in any head
returns to the sparse PV loop.

| Cells | Head width | GQA | F16 previous → candidate ns | Gain | Q8_0 previous → candidate ns | Gain |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 128 | 4 | 649.2 → 539.5 | 1.203× | 668.8 → 643.7 | 1.039× |
| 32 | 128 | 8 | 1297.2 → 1081.0 | 1.200× | 1084.7 → 1089.7 | 0.995× |
| 32 | 128 | 16 | 2574.8 → 2154.2 | 1.195× | 2156.3 → 2183.8 | 0.987× |
| 256 | 128 | 4 | 2802.0 → 2344.3 | 1.195× | 5110.2 → 4932.0 | 1.036× |
| 256 | 128 | 8 | 5616.0 → 4692.0 | 1.197× | 8115.4 → 8363.0 | 0.970× |
| 256 | 128 | 16 | 10878.0 → 9366.7 | 1.161× | 16012.9 → 16749.2 | 0.956× |
| 32 | 256 | 4 | 1227.0 → 1003.2 | 1.223× | 1239.5 → 1198.5 | 1.034× |
| 32 | 256 | 8 | 2380.0 → 2007.3 | 1.186× | 1988.8 → 2015.0 | 0.987× |
| 32 | 256 | 16 | 4875.3 → 4067.5 | 1.199× | 3966.2 → 4084.2 | 0.971× |
| 256 | 256 | 4 | 5679.2 → 5065.7 | 1.121× | 9669.4 → 9399.5 | 1.029× |
| 256 | 256 | 8 | 11350.4 → 9912.7 | 1.145× | 15064.0 → 15607.0 | 0.965× |
| 256 | 256 | 16 | 22299.2 → 19338.2 | 1.153× | 31002.6 → 32411.1 | 0.957× |

Only the full measured F16 shapes and the full, all-cached FP32
Q8_0 PV shapes with four columns switch automatically. Masked
prefixes, tails, local rows and integer PV keep their original paths.
Chunk merging still computes the global maximum and rescale factors in
the original order. A 64-channel register tile now consumes the factors
for 128- and 256-channel spans. The separate merge timer measures that
leaf only, with 5000 calls per sample.

| Head width | Chunks | Previous → candidate ns | Gain |
|---:|---:|---:|---:|
| 128 | 1 | 13.1 → 10.0 | 1.317× |
| 128 | 4 | 31.9 → 16.1 | 1.975× |
| 128 | 17 | 91.5 → 57.3 | 1.598× |
| 128 | 64 | 330.6 → 182.5 | 1.812× |
| 256 | 1 | 26.9 → 19.9 | 1.353× |
| 256 | 4 | 65.6 → 33.5 | 1.961× |
| 256 | 17 | 185.2 → 104.2 | 1.778× |
| 256 | 64 | 675.2 → 381.3 | 1.771× |

## Qwen graph

The eight-head kernel evaluates the graph's existing polynomial, keeps
the four sum chains per head and stores the weights directly in PV order.
The separate mode 1 online step widens V in registers, rescales the old
accumulator when the maximum increases and applies the ordered FMA.
Its scalar `expf` remains unchanged for exactness. The harness includes
the same C++ reference and candidate used by the graph. It links the
production ggml-base archive. Eleven pairs of 3000 softmax calls include
the same score copy in both arms. Each of 300 online calls resets the
state and updates it 256 times using a hot V row. The online speedup
covers just those updates, excluding KQ, masking and graph scheduling.

| Operation | Previous → candidate ns | Gain |
|---|---:|---:|
| GQA8 n=31 | 175.3 → 175.7 | 0.998× |
| GQA8 n=32 | 145.1 → 132.6 | 1.095× |
| GQA8 n=128 | 546.2 → 533.1 | 1.025× |
| GQA8 n=256 | 1118.0 → 1064.0 | 1.051× |
| online d=128 | 28867.6 → 4243.3 | 6.803× |
| online d=256 | 54208.6 → 7584.2 | 7.148× |

The 31-cell case exercises the tail fallback. The graph self-test
reported the same two compact-selector mismatches for 512 KV positions
and 64 rows on the untouched Wave 5 base and on Wave 6. Every
`fg_selftest_attn` diagnostic line matched across those two runs.
With `OXE_QSA_UNION=0` the graph uses the four-token reference path
for that prefill case and the attention checks pass. The default union
prefill path remains unchanged.

## Reproduction and validation

Run on Linux AArch64 with dotprod, i8mm, FP16 and the production
ggml archive installed for the Qwen harness.

```sh
CPU=7 bash crates/kernels-sys/tests/asm_wave6.sh
OXE_QSA_UNION=0 cargo run --locked --release -p qwen4exp --bin flash-m3 -- selftest
cargo fmt --all -- --check
python3 -I tools/ci/scan_tree.py
cargo test --locked -p gguf --test env_documented
cargo test --locked --workspace --exclude qwen4exp
```

The release harness rebuilt with `OXE_ASM_KERNELS=off` and `on`.
Candidate comparisons and both cross-build byte comparisons passed
at 0 ULP. The SHA-256 digests of the matching snapshots were

- Wave 5 including dense streaming (3,958,144 bytes)
  `0c5a9c3b0592d2c88f68ae46c49ca021f210dc5a9ee8f7519e2694a806cb353b`
- Wave 6 GEMV and attention
  `084b558420f5f1bed828a4547f19fd06cc420b15a05d08957634366b55f6fa8d`

Coverage includes aligned and offset buffers, signed maximum ties,
odd block counts, width cutoffs, output guards, signed zero, underflow
and masked scores. The suite also checked the unchanged 16-lane
Q4_K, Q6_K and Q8_0 verify paths. The Wave 5 MoE staging schedule
remains in place. Disassembly of all 15 Wave 6 leaves showed no stack
access or calls. With `OXE_QSA_UNION=0`, the production graph self-test
passed with assembly enabled and disabled. Both runs produced identical
attention diagnostics.

The Qwen harness also compared all accumulator elements, maximum
and mass after each of 256 updates with aligned and offset V. Both
`-ffp-contract=fast` and `-ffp-contract=off` passed. A final contraction
probe keeps the reference loop when the compiler rounds the multiply
separately. After adding the probe, the pinned fast-contract rerun
measured 6.996× and 7.317× for the 128- and 256-channel updates.

A final clean release sweep on core 7 reproduced both snapshot digests.
For the all-nonzero 32,768-row matrices, Q4_K took 1,091,017 ns versus
1,263,906 ns resident (1.158×) and Q6_K took 1,834,186 ns versus
2,001,700 ns (1.091×). Type 80 with one lane, 8192 rows and K=2048
took 351,818 ns versus 351,526 ns (0.999×).

The rebuilt locked workspace excluding `qwen4exp` finished with 1,318
passed, 85 ignored and zero failed. An earlier run compiled the C
wrapper before its Rust test signature changed and failed the parity
test. The rebuilt workspace and both clean release checks passed.
Formatting passed, the tree scan reported zero findings and both
environment documentation tests passed.
