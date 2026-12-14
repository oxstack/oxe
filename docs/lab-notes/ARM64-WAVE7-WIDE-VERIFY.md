# ARM64 Wave 7 on air

Linux AArch64, Apple M2, 2026-12-14. Base `fb27b13499c06f006adf9d4e6dedaf1824aaf1bf`
(v0.5.19). GCC 16.1.1, Rust 1.99.1 and the repository release flags.
These are synthetic CPU measurements. The Snapdragon X Plus report of
17.13 → 14.59 tok/s and 1.51 → 40.03 s boot with the earlier Nanbeige
sidecar motivated the compact layout. That system still needs a real
model rerun with a freshly compiled image. No end-to-end speed or
Snapdragon performance is inferred here.

## What changed

Wave 6 streamed four rows against one Q8_K activation. Wider runs released
the sidecar and used native packed weights. The resident path already had
wide integer kernels, so repeating the single-token stream would give a
misleading baseline. Wave 5 already fused SwiGLU and Q8_K in routed experts,
and staged up to eight normalization rows in groups of four.

The [current v2 layout](../OXE2.md) keeps the Q6_K panel at **210 bytes
per 256 weights**. The old 274-byte layout remains readable. Each quartet
of groups keeps three signed six-bit codes in the upper bits of three
bytes. The other six bits hold the fourth code. The assembly sign-extends
the first three with SSHR, collects the low bits with SLI and sign-extends
the last group. Q4_K stays at 148 bytes, versus 144 in GGUF.

* The same mapped four-row panel serves all active lanes in one traversal.
  Even widths have dedicated leaves. An odd width repeats its last lane
  into the same destination with identical operands. No padded row can
  read an inactive token. The largest leaf uses a fixed 400-byte frame,
  including saved registers and the 16 × 4 partial sums.
* Four indexed SDOTs handle 16 coordinates. Compact Q6_K combines integer
  group products before conversion. Q4_K preserves the eight ordered FMLAs
  and the separate minimum multiply and subtraction. The mixed variant
  uses signed high bytes and unsigned low bytes of paired Q8 sums for
  SMMLA and USMMLA, combining them in integer space before scaling.
  Paired scratch is bounded at 32 KiB per worker.
* The direct SMMLA candidates for smaller tiles include activation packing.
  On this M2 the server selects SDOT for Q6_K and for Q4_K through four
  lanes. At five or more Q4_K lanes it uses the mixed path where supported.
  The SDOT leaves can be tested independently. The repository-wide CPU
  build still targets Oryon, so this test does not certify the full server
  on a dotprod-only processor.
* The model loader binds each compiled projection to a numeric index.
  Row division selects its chunk, including gaps, without name lookup,
  binary search or reparsing. An unsupported chunk requests a complete
  native retry. This covers the common engine's lane projections, including
  tokens routed to one expert. The separate Qwen4 experimental graph
  retains its own dispatch. The Qwen4 measurements use its expert geometry.
* RMSNorm now folds eight rows together with four independent two-lane
  FP64 chains in input order. Sixteen rows use two such batches. Residual
  addition, scaling, signed-extremum tie handling and Q8_K packing share
  one 256-float scratch tile. Dense gate/up uses the existing Wave 5
  fused SwiGLU pack per token, as the expert path already did.

## Verified image open

Both SHA-256 certificates, actual source identity, decoded bytes and row
flags are checked. RustCrypto now uses runtime-detected AArch64 SHA-256.
Source hashing overlaps archive opening. Up to four workers restore
independent dense chunks, with hashing and output in the original file
order. No trust is placed in an environment-supplied digest or a persistent
verification cache.

An early concurrent reader discarded pages still in use by workers.
Refaults pushed peak RSS to 763,984 KiB on the large fixture. Keeping
four chunk boundaries behind the reader before advising away completed
windows reduced peak RSS to 28,960 KiB in a repeat run (3,512.475 ms
median). The reader keeps a bounded tail mapped. MADV_DONTNEED on a
read-only file mapping releases process mappings and does not guarantee
eviction from the filesystem cache.

The source is a 3,715,891,296-byte synthetic Q6_K GGUF. Each revision
compiled its own dense archive. Five consecutive opens on CPUs 4–7 gave
the following results in seconds. Wave 7 peaked at 35,424 KiB RSS.

| Revision | Image bytes | Runs in order (s) | Median (s) |
|---|---:|---|---:|
| fb27b13 | 4,867,383,296 | 60.812458, 68.540302, 48.273532, 41.111347, 38.198131 | 48.273532 |
| Wave 7 | 3,739,361,280 | 5.207494, 3.582092, 3.430009, 3.455159, 3.462444 | 3.462444 |

The open timer starts after opening the GGUF header and includes image
mapping, validation and indexing. Compilation, tokenizer, native cache
loading and server initialization are excluded. Warm repeated opens
can still fault pages. The 3.72 GB fixture was disk-backed and the
machine also ran builds and tests. Times vary with storage and CPU load.

## Projection timings

CPU 7, one Avalanche performance core with a shared 16 MiB L2. The 512-row
matrices fit L2. The sweeps marked DRAM span 45–69 MiB per weight
layout. These are working-set classifications. No
hardware counter or cold-disk measurement is implied. The Qwen4 and
MiniCPM5 inputs both have K=2048 and share the large sweep.

The baseline is the native packed Q4_K or Q6_K lane GEMV on the same
weights and Q8_K bytes. Candidate time includes iterating archive chunks,
preparing pointer tables, any paired activation scratch and the kernel.
The fixtures precompute both weight layouts and quantize the inputs
before timing. M=1 compares resident with direct decode. Single-lane
Q4_K uses the previous Wave 6 leaf. M=4, 8 and 16 exercise wide verify.
Each pair alternates which implementation runs first, with nine pairs
and `max(2, floor(32000000 / (K × rows × M)))` calls per sample.
Each cell shows resident → direct in microseconds, followed by their
ratio. The reported values are medians of three sweeps of independent
nine-sample medians. Workspace tests were running in the background.

| Shape | M=1 | M=4 | M=8 | M=16 |
|---|---:|---:|---:|---:|
| Qwen4 expert L2 2048×512 Q4 | 19.162 → 15.378 (1.246×) | 49.958 → 47.666 (1.048×) | 83.082 → 78.082 (1.064×) | 147.977 → 146.623 (1.009×) |
| Qwen4 expert L2 2048×512 Q6 | 29.469 → 18.934 (1.556×) | 52.386 → 39.672 (1.320×) | 79.749 → 68.860 (1.158×) | 135.624 → 124.290 (1.091×) |
| Nanbeige slice L2 3072×512 Q4 | 28.733 → 23.056 (1.246×) | 70.558 → 66.141 (1.067×) | 120.832 → 114.728 (1.053×) | 222.476 → 221.810 (1.003×) |
| Nanbeige slice L2 3072×512 Q6 | 44.010 → 29.081 (1.513×) | 78.466 → 59.616 (1.316×) | 122.082 → 105.415 (1.158×) | 202.810 → 186.248 (1.089×) |
| MiniCPM5 gate 2048×8192 Q4 | 299.809 → 253.351 (1.183×) | 760.096 → 707.825 (1.074×) | 1253.882 → 1165.174 (1.076×) | 2369.995 → 2265.788 (1.046×) |
| MiniCPM5 gate 2048×8192 Q6 | 481.515 → 329.538 (1.461×) | 841.678 → 653.389 (1.288×) | 1283.839 → 1126.403 (1.140×) | 2215.932 → 2013.851 (1.100×) |
| Nanbeige gate 3072×10752 Q4 | 624.972 → 539.182 (1.159×) | 1491.963 → 1396.547 (1.068×) | 2529.014 → 2373.579 (1.065×) | 4660.886 → 4541.846 (1.026×) |
| Nanbeige gate 3072×10752 Q6 | 956.073 → 703.679 (1.359×) | 1666.503 → 1269.674 (1.313×) | 2536.472 → 2184.247 (1.161×) | 4270.245 → 3926.624 (1.088×) |
| MiniCPM5 / Qwen4 DRAM 2048×40960 Q4 | 1597.691 → 1399.860 (1.141×) | 3915.523 → 3646.734 (1.074×) | 6526.680 → 6067.226 (1.076×) | 12348.097 → 11673.063 (1.058×) |
| MiniCPM5 / Qwen4 DRAM 2048×40960 Q6 | 2473.347 → 1976.499 (1.251×) | 4237.645 → 3218.677 (1.317×) | 6451.806 → 5550.503 (1.162×) | 10695.275 → 9684.037 (1.104×) |
| Nanbeige DRAM 3072×28672 Q4 | 1688.211 → 1506.984 (1.120×) | 3808.519 → 3567.402 (1.068×) | 6545.843 → 6115.056 (1.070×) | 12283.697 → 11747.078 (1.046×) |
| Nanbeige DRAM 3072×28672 Q6 | 2440.160 → 1868.417 (1.306×) | 4290.583 → 3261.885 (1.315×) | 6499.582 → 5759.110 (1.129×) | 11156.294 → 10136.055 (1.101×) |

Across both DRAM sweeps and every M from 2 through 16, the selected
direct leaves measured 1.045–1.220× for Q4_K and 1.095–1.496× for Q6_K.
Both minima occurred at K=3072 and M=15. For that same K at M=4 the
full SMMLA candidates took 4086.642 µs for Q4_K and 3954.644 µs for Q6_K.
Activation packing and the different dot schedule together cost more
than the SDOT implementation, so the server leaves these variants off.

The benchmark forces the direct candidate even for the small Q4_K tiles
where it can lose. At 13–16 lanes and at most 512 rows per expert the
engine keeps the resident wide kernel when available. This uses the full
projection geometry so worker subdivision of a large matrix does not
trigger the exception.

## Staging

RMSNorm and Q8_K, K=2048, in microseconds. The comparison is against
Wave 4 quartets with individual tails and optional separate residual add.
The Wave 5 path was already present at M=1 and 4. Its M=8 reduction
previously used two quartets. These ratios measure the complete path
against Wave 4, not the incremental change to Wave 5.

| Shape | M=1 | M=4 | M=8 | M=16 |
|---|---:|---:|---:|---:|
| Norm | 2.385 → 2.202 (1.083×) | 3.899 → 3.096 (1.259×) | 7.825 → 4.351 (1.799×) | 15.796 → 8.777 (1.800×) |
| Residual + norm | 2.495 → 2.205 (1.131×) | 4.344 → 3.120 (1.392×) | 9.650 → 4.895 (1.971×) | 19.364 → 10.039 (1.929×) |

At K=2048 the per-token SwiGLU pack took 1.155 → 1.117 (1.033×)
microseconds against Wave 4 and 1.325 → 1.118 (1.186×) against
separate operations. The dense engine invokes this leaf once per lane.

## Correctness and reproduction

The panel tests compare every output bit against the native GEMV at
M=2…16. They include random packed blocks, zero activations, opposite-sign
ties, unaligned weights and activations, output guards, malformed lengths,
K=256, 768, 2048, 3072 and 4352, and a multi-chunk matrix. Both instruction
selections are exercised on the M2. The CLI test restores the original
GGUF, compares logits through prefill, decode and verify at 2, 3, 4, 8,
15 and 16 lanes, and checks two 16-lane routed projections across the
680-row chunk boundary. The cross-build snapshot contains 4,998,016
bytes including the reference values checked by the assembly tests.
Its SHA-256 with assembly enabled and disabled was
`2291a57cb191776ec950489443d4816a9a1a20a8ba7665f508585493bcb3bf7f`.

```sh
cargo test --locked --release -p kernels-sys --test wave5
cargo test --locked -p oxe-cli --test compile
for mode in on off; do
  OXE_ASM_KERNELS=$mode WAVE5_SNAPSHOT="$PWD/target/w7-$mode" \
    cargo test --locked --release -p kernels-sys --test wave5 cross_build -- --ignored
done
cmp target/w7-on target/w7-off
for run in 1 2 3; do
  for bench in wide7_speed wide7_dram staging_speed; do
    taskset -c 7 cargo test --release --locked -p kernels-sys --test wave5 "$bench" -- --ignored --nocapture
  done
done
oxe compile --strict --dense model.gguf --out model.oxe2
taskset -c 4-7 cargo run --locked --release -p gguf --example oxe2_open -- model.gguf model.oxe2
```

To generate the open benchmark fixture with Python 3, use an empty directory.
For the old revision copy the same example into its gguf examples directory
and recompile the image there before running it.

```python
import random
import struct

rng = random.Random(42)
with open("model.gguf", "xb") as f:
    f.write(struct.pack("<4sIQQQ13sIQQIQ", b"GGUF", 3, 1, 0, 13,
                        b"output.weight", 2, 3072, 1474560, 14, 0).ljust(96, b"\0"))
    for i in range(1440):
        if i % 64 == 0:
            rng.seed(42)
        a = bytearray(rng.randbytes(1024 * 12 * 210))
        a[209::210] = bytes([32]) * 12288
        f.write(a)
```
