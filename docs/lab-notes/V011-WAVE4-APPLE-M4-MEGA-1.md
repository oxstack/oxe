# V011-WAVE4-APPLE-M4-MEGA-1 on Apple M4 Pro

For the opt-in router and resident VAE results, see the [follow-up](#follow-up-on-d21e5f0c--apple-m4-pro).

Development probes on macOS against `d3a8d521`. No inference default changed.
All Rust release runs used `CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_LTO=off
CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`. Later language builds also disabled
debug info for disk space. Compilation overlapped some runs. Each timing
table gives chronological samples. Changes compare the two arm means.
These short tests can reject poor candidates but do not resolve small wins.

## Streaming census

Run `cargo run --release --locked -p oxez --bin oxez-census -- "$GGUF" 8`
once per file. H0 is the empirical zero-order entropy of raw bytes, computed
separately per tensor and weighted by bytes. It describes a different model
from the codec's split bit planes. Packed bytes include the page headers.
IQ4 and Q5_K are entropy-only scans and remain raw on disk. The tool checks
the exact decoded bytes of each coded page. File totals include metadata.

| File and format | Raw B | Packed B | H0 bits/byte | Packed bpw |
|---|---:|---:|---:|---:|
| MiniCPM5 15B A2.5B Q4_K_M · Q4_K | 7035420672 | 6821139566 | 7.7974 | 4.362941 |
| MiniCPM5 · Q6_K | 2039439360 | 1993670749 | 7.9328 | 6.415226 |
| Qwen4 35B A3B UD-Q4_K_S shard 1 · Q4_K | 9663676416 | 9366509014 | 7.7826 | 4.361621 |
| Qwen4 1 · Q5_K | 7970992128 | 7970992128 | 7.9761 | 5.500000 |
| Qwen4 1 · Q6_K | 417177600 | 407541493 | 7.9305 | 6.410917 |
| Qwen4 1 · IQ4_NL | 286064640 | 286064640 | 7.7855 | 4.500000 |
| Qwen4 1 · IQ4_XS | 2281701376 | 2281701376 | 7.8020 | 4.250000 |
| Qwen4 1 · Q8_0 | 1860845568 | 1798672663 | 7.5061 | 8.216006 |
| Qwen4 1 · BF16 | 70778880 | 47577415 | 6.3093 | 10.755167 |
| Qwen4 2 · IQ4_NL | 11520258048 | 11520258048 | 7.8113 | 4.500000 |

MiniCPM5 saved 2.8527% of 9,115,883,936 bytes. Qwen4 saved
392,177,879 bytes across the two shards. The second shard is entirely
a per-layer embedding plus 192 bytes of metadata.

## Q6_K head experiment

The standalone Metal probe uses a new experimental layout, distinct from
the production CPU page format. For each group of 32 rows, one SIMD lane
per row decodes 512 high-plane bytes with a private rANS state. The lanes
share a 16 KiB threadgroup inverse CDF and a byte stream. Low nibbles and
scales stay raw. Both arms perform the same FP32 dot in the same order
with deterministic activations. This measures a matched microkernel,
without claiming the raw arm represents the optimized engine.

From `crates/oxez/bench`, build and run against the exact MiniCPM5 file
above. Verify the tensor location before reusing this command for another
file. The offset is specific to this GGUF.

```sh
clang++ -O3 -std=c++17 -fobjc-arc -framework Foundation -framework Metal q6.mm -o /tmp/q6
python3 -c 'import sys
with open(sys.argv[1], "rb") as f:
    f.seek(5150240)
    for _ in range(255):
        sys.stdout.buffer.write(f.read(4096 * 210))' "$GGUF" | /tmp/q6
```

| 130560 × 2048 head | Raw A1 | rANS B1 | rANS B2 | Raw A2 |
|---|---:|---:|---:|---:|
| Wall ms per dispatch | 4.887526 | 12.086659 | 12.072560 | 4.894854 |
| Raw-equivalent GB/s | 44.878 | 18.147 | 18.169 | 44.810 |

One warmed process, 16 dispatches per command buffer, wall time through
completion. The allocation delta over 64 dispatches was zero. Compression
reduced 219,340,800 bytes to 215,503,431 including offsets and the table.
At 273 GB/s that saves at most 14.06 µs of transfer time. Exceeding
273 GB/s requires under 0.80345 ms. Breaking even against this control
requires under 4.89119 ms. The observed mean was 12.07961 ms. Reject
for live use. Neither arm was close to saturating DRAM.

An untimed kernel reconstructed every byte, followed by a full byte
comparison. Every timed arm matched all 130,560 finite reference logits
bit for bit. SHA-256 values follow in weight and FP32 logit order.

```text
24e1b0c07b4da8e407f83ee8c8d09a3b4c923802c9dc48caee6cc538b8627606
785e33eb9d923c4a71fd4035b7f85df3efc4b4529286e6b37e293220d1662dbd
```

## Synthetic 1024² image replay

The baseline uses a 32 × 32 SIMD tile in `klein_gemm`. B tested a 64 × 128
threadgroup with eight SIMD groups, alternating 16-channel half banks.
VAE B grouped 16 Winograd planes within each 32-tile strip. It kept
the chunk size, dispatch count and divisibility guards unchanged.
Each process ran the full synthetic fixture once to warm and once to
time, with bitwise replay and zero allocation growth on that repeat.

| Seconds | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Klein | 7.232005 | 7.238183 | 7.299223 | 7.673569 |
| VAE | 1.520894 | 1.499010 | 1.502389 | 1.563765 |
| Klein repeat | 7.238857 | 7.246528 | 7.235832 | 7.583669 |
| VAE repeat | 1.515622 | 1.511441 | 1.515532 | 1.532750 |

The last baseline was consistently slower. The second VAE trial was
within 0.3% of the first baseline. Neither change cleared a convincing
performance gate. Both were removed. SHA-256 for Klein then VAE across
all eight processes follows.

```text
8ab1428440df660a32cd9aa872688b864c0f1df6e01a55db066c244c07b544f8
091255b3b6cc511d298978bb8783d5fdc44bb6754fbb6d3a9f7e28674d77cc77
```

A diagnostic build isolated each dispatch in its own command buffer.
GPU start-to-end intervals on the warm baseline are summed in graph
order. Serialization and launch costs affect these numbers.

| Stage | Calls | ms |
|---|---:|---:|
| klein_gemm | 81 | 5843.743 |
| klein_flash | 25 | 1503.094 |
| klein_gate | 30 | 45.348 |
| klein_embed | 2 | 29.232 |
| klein_rope | 30 | 27.166 |
| klein_norm | 41 | 20.928 |
| klein_residual | 42 | 19.695 |
| CPU splitHalf for inputs | 2 | 0.326 |

## MiniCPM5 real-weight verification

`mini_decode` used the Q4_K_M file, resident Metal with flash attention,
FP16 KV, 4,352 context, 16 lanes and the default verify driver. B moved
Q6_K unpacking outside the token loop only for widths 2–4, one output
component at a time. For relaxed dense projections it also tested sharing
one weight fragment between two 8-row MMA accumulators at M=16. The
baseline already accepts 16 rows with separate MMA tiles. The native
session caps each submission at 16 and splits longer inputs.

Milliseconds per verification follow. Each strict cell times eight calls
except M=8 with 64. Relaxed M=6–8 time 64 calls and M=9,16 time 12.
Independent-slot decode uses eight calls. The warmed Metal allocation
counter was unchanged in every cell. These are fixed token batches,
without draft cost, acceptance or an end-to-end warm edit.

| Operation and M | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| verify 1 | 11.368 | 11.328 | 11.240 | 11.254 | -0.24% |
| verify 2 | 17.006 | 16.974 | 16.989 | 17.064 | -0.31% |
| verify 3 | 20.292 | 20.280 | 20.948 | 20.382 | +1.36% |
| verify 4 | 24.025 | 23.991 | 24.167 | 24.593 | -0.95% |
| verify 5 | 27.763 | 27.685 | 28.527 | 27.852 | +1.07% |
| verify 6 | 32.220 | 32.158 | 32.505 | 32.275 | +0.26% |
| verify 7 | 35.303 | 35.384 | 36.023 | 35.663 | +0.62% |
| verify 8 | 38.607 | 38.316 | 38.654 | 40.487 | -2.69% |
| verify 16 | 63.190 | 63.289 | 66.124 | 69.625 | -2.56% |
| decode 1 | 12.635 | 12.901 | 13.020 | 13.284 | +0.01% |
| decode 2 | 17.313 | 17.628 | 17.563 | 18.154 | -0.78% |
| decode 3 | 21.431 | 21.460 | 21.885 | 22.237 | -0.74% |
| decode 4 | 26.025 | 26.310 | 26.094 | 26.818 | -0.83% |
| decode 5 | 33.083 | 33.161 | 33.461 | 33.586 | -0.07% |
| decode 6 | 39.118 | 38.821 | 39.312 | 38.731 | +0.36% |
| decode 7 | 42.676 | 42.599 | 42.774 | 42.922 | -0.26% |
| decode 8 | 47.889 | 46.911 | 47.317 | 47.622 | -1.34% |
| decode 16 | 84.910 | 84.583 | 88.540 | 86.290 | +1.12% |
| fast 6 | 30.221 | 35.207 | 38.912 | 31.550 | +19.99% |
| fast 7 | 32.039 | 37.149 | 41.594 | 34.112 | +19.04% |
| fast 8 | 34.395 | 39.668 | 45.079 | 37.515 | +17.85% |
| fast 9 | 42.365 | 48.880 | 57.148 | 46.683 | +19.07% |
| fast 16 | 58.032 | 62.603 | 74.207 | 64.352 | +11.79% |
| turbo 6 | 32.229 | 35.418 | 42.646 | 32.244 | +21.08% |
| turbo 7 | 36.270 | 37.974 | 43.508 | 35.090 | +14.18% |
| turbo 8 | 36.639 | 40.937 | 43.115 | 37.676 | +13.10% |
| turbo 9 | 44.150 | 51.161 | 52.975 | 46.649 | +14.69% |
| turbo 16 | 60.222 | 65.251 | 67.450 | 64.328 | +6.54% |

All four runs passed replay, tree, partial commit, restore and prefix
continuation checks. Both relaxed modes matched 124/136 strict winners
with maximum KL 0.010245 on this example. Separate `--strict-widths`
runs compared five 64-token continuations per width against plain steps
on the same backend. A and B each passed 320/320 with bitwise finite
logits and KV at widths 1 through 8. The winner digest was
`95e628664c4b03bec600561d230c2013b8975d49b89d38ba69d32a6062c93381`.
The limited hoist had mixed results. Relaxed M=16 regressed in both
modes and the smaller widths also slowed. Both changes were dropped.
No hardware spill or occupancy counters were obtained, so the timings
cannot establish the cause of the regression.

### Chained command prototype

A temporary MiniCPM5 driver used the resident one-row path with flash
attention and greedy selection for 64 ticks starting at token 731.
Each tick consumed the prior GPU winner directly and advanced position
and KV. A waited after each tick. B encoded eight consecutive ticks
before waiting. Both wrote a preallocated trace and checked the winner
records on completion. One 64-tick warmup preceded the measured runs.

| 64 ticks | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Wall ms | 729.89500 | 719.43104 | 720.96300 | 730.58999 |
| Metal growth B | 0 | 0 | 0 | 0 |

All 64 IDs matched across runs. The SHA-256 over little-endian u32 IDs
was `5d84a8079dbae3d2360a1925d69bd2f3c3c62b71a9d54e309b4ff9ce302bf647`.
The mean reduction was 1.38%. This prototype bypassed intermediate
host callbacks and did not establish full-logit and KV parity. It was
removed. The separate 320-token checks above do not cover chaining.

## OXQ2H Metal packing

Use the MiniCPM5 file and first Qwen4 shard from the census.

```sh
cargo run --locked --release -p oxq2h --example metal_experts -- "$MINI" "$QWEN"
```

The probe reads experts 0–7 from MiniCPM5 block 3 and Qwen4 block 10.
Each expert has 2048 input channels and 512 neurons. MiniCPM5 uses
Q4_K throughout this slice. Qwen4 has Q4_K gate and up with Q5_K down.
The test expands these to FP32 and transposes down before packing.
It compares whole legacy records with CPU packing (sum ranking) and
tests ordered Metal inference against CPU FP32 for M=1 and M=8 with
deterministic inputs shared across the eight experts.

The original packer changed a low-rate code, fitted scale and CRC for
Qwen4 expert 6 in both control runs. The synthetic near-tie test
reproduced the failure without model data. Turning off contraction
inside the packer restored separate rounding. In a second change,
one scaled centroid now serves all four subvectors of a 16-value
block. Each search still visits codes 0–63 in order and only replaces
the winner on strict improvement.

Median wall ms per expert over eight inputs per cell after a warm
pack per input. The comparison driver recorded mismatches and continued
for the control. The checked-in example stops at the first mismatch.

| Trial | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| Rounding alone · Cpm25 | 8.73583 | 9.04685 | 8.97548 | 8.83563 | +2.57% |
| Rounding alone · Cpm31 | 8.90060 | 9.29019 | 9.16758 | 8.69629 | +4.89% |
| Rounding alone · Titan48 | 9.39040 | 9.52008 | 12.30923 | 9.14633 | +17.76% |
| Final · Cpm25 | 8.63638 | 7.80675 | 7.95323 | 8.66833 | −8.93% |
| Final · Cpm31 | 8.70323 | 8.34258 | 8.03821 | 8.75635 | −6.18% |
| Final · Titan48 | 9.48277 | 8.18977 | 8.10277 | 8.99371 | −11.82% |

Each B arm matched the CPU on 24/24 records. Record lengths were
856,124, 917,564 and 974,908 bytes respectively. The timings cover
packing, excluding GGUF reads and conversion. They do not establish
routed inference latency or model quality. The engine still uses its
existing expert weights and acceptance policy.

## Initial scope and verification limits

The only production shader change in the initial run was in the offline expert packer.
No new runtime mode is enabled. The physical image tests used synthetic
weights and short replay. They do not cover a trained-model generation,
64 image cycles, TaylorSeer, ROI edits, background drift, multigroup
VAE normalization or residency sets. No 32-row native tile, new pruning
or KL rule, routed OXQ2H model path, Qwen4 chaining or indirect command
buffer was qualified. No model-level OXQ2H versus Q4_K speedup follows
from the packing measurements. No release or website numbers changed.

## Qwen4 strict control and checks

The native `server` library test `native_metal_dflash2_edit_parity` with
the `flash` feature passed on the Qwen4 target and BF16 DFlash2 companion.
It compared five 64-ID sequences against plain decoding on Metal with
5,120 context and depth 5. The second edit restored a 512-token snapshot.
All 320 IDs matched, widths above one used Metal and 64 additional
speculative ticks measured 0 B allocation growth. This checks greedy
IDs, without claiming full-logit equality or a Qwen4 runtime speedup.

| Prompt tokens | DFlash2 generated after prefill | DFlash2 s | Plain generated after prefill | Plain s |
|---|---:|---:|---:|---:|
| 15 | 63 | 1.225671 | 63 | 1.246870 |
| 21 | 64 | 0.726425 | 63 | 1.210699 |
| 730 | 67 | 0.701510 | 63 | 1.228833 |
| 730 restored | 66 | 0.986886 | 63 | 1.254561 |
| 4096 | 66 | 0.523302 | 63 | 1.341340 |

The driver truncates the last speculative block to 64 IDs including
the prefill winner for comparison. Times exclude prefill. The control
ran speculative then plain once. Only the separate packing tests above
measure a retained Metal change.

Workspace formatting, Clippy with warnings denied for all targets in
`oxez` and `oxq2h`, eight `oxez` tests, eighteen `oxq2h` tests, both
environment documentation tests and the tracked tree scan passed.
Two opt-in CPU benchmarks stayed ignored. The full workspace suite
was not run. The main integration preserved the #738 Apple patch.

## Follow-up on d21e5f0c · Apple M4 Pro

These runs supersede the earlier scope for MiniCPM5 routing, VAE normalization
and the chaining probe. Same release settings with debug info disabled.
All times below are chronological wall milliseconds unless specified.
The image fixtures use synthetic weights. No release benchmark changed.

### Resident VAE 1024²

A diagnostic run closed and waited on a command buffer after each dispatch.
The table sums the GPU start-to-end intervals in the third measured cycle.
Command boundaries add overhead. The ordinary runner uses one command buffer.

| Kernel | Calls | GPU ms |
|---|---:|---:|
| win_product | 599 | 794.739 |
| image_norm | 30 | 289.375 |
| mid_flash | 1 | 159.616 |
| win_input | 599 | 100.819 |
| win_output | 599 | 75.181 |
| pointwise | 5 | 59.535 |
| image_branch | 17 | 24.714 |
| image_halo | 1 | 9.210 |

A is the original decoder. Each cell averages three timed decodes in a
fresh process after one warmup, using the VAE portion of
`resident_tile_replay`. Short trials overlapped some compilation.

| Candidate | A1 | B1 | B2 | A2 | Mean time change |
|---|---:|---:|---:|---:|---:|
| Interleave 16 Winograd planes by tile, up to 16384 tiles per stripe | 1520.50 | 1531.79 | 1525.73 | 1518.55 | +0.60% |
| Separate stats and vector application, all shapes | 1550.99 | 1474.45 | 1446.80 | 1532.13 | −5.25% |
| Final large compact VAE shapes only | 1511.67 | 1414.43 | 1416.70 | 1519.26 | −6.59% |

The Winograd candidate used the original two 64 MiB buffers and reduced
the 128-channel 1024² convolution from 192 to 48 dispatches. Removed for
regression. The retained normalization path keeps the mean and centered variance
passes in their original order and uses 256 bytes of plan-owned statistics.
At 1024² × 128 the output pass now uses 131072 groups of 256 threads with
four channels per thread. The reduction still uses 32 groups.

All arms matched the original VAE SHA-256
`091255b3b6cc511d298978bb8783d5fdc44bb6754fbb6d3a9f7e28674d77cc77`.
A separate uninterrupted 64-cycle synthetic decoder replay compared
every finite output bit with its warmup and measured zero Metal allocation
growth each cycle. Metal API validation passed the fused versus split
comparison for 128, 256 and 512 channels with and without SiLU.
The mean remains above one second.

### MiniCPM5 live Q4_K_M

Run the example against the same 15B A2.5B weights as above.

```sh
export OXE_MINI_METAL_DECODE=on OXE_MINI_METAL_PRUNE=on
cargo run --release --locked -p oxe-metal --example mini_decode -- "$MINI" --route-abba
cargo run --release --locked -p oxe-metal --example mini_decode -- "$MINI" --strict-widths
cargo run --release --locked -p oxe-metal --example mini_decode -- "$MINI"
```

The opt-in takes the router's bias-ranked prefix on layers 3 through 25.
It scales the original normalized probabilities by the square root of
total mass divided by retained mass. Both end regions keep 16 routes.
The experiment is off by default. Packed slots, strict execution, zero
relaxation and bursts over 16 rows retain all experts.

One session used FP16 KV, context 4352, flash attention and 16 lanes.
Each A arm selects strict. Each B arm selects the named engine preset
after strict prefill in chunks of at most 16. The warm edit restores
a 512-token strict RAM snapshot. The cold edit builds that prefix.
Timings include 64 greedy steps after the prefill winner, even past a
stop marker. The total adds strict prefill or snapshot restore and suffix.
It excludes model loading, tokenization, HTTP and draft generation.
The first cold arm includes capturing the snapshot. The first prose
arm includes startup effects. Every arm recorded zero Metal growth.
Each pair reproduced its IDs, including strict re-entry after relaxation.

| Case | B preset | Decode A1 | B1 | B2 | A2 | Total A1 | B1 | B2 | A2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prose | fast | 766.18 | 665.69 | 647.31 | 744.25 | 941.97 | 747.46 | 726.62 | 823.59 |
| prose | turbo | 761.98 | 633.91 | 641.61 | 734.45 | 842.88 | 714.80 | 722.57 | 813.74 |
| rust | fast | 761.16 | 667.46 | 663.47 | 761.15 | 887.32 | 793.51 | 789.31 | 889.33 |
| rust | turbo | 762.01 | 651.85 | 652.76 | 770.22 | 887.95 | 779.22 | 780.12 | 897.66 |
| cold | fast | 795.80 | 715.91 | 715.91 | 803.02 | 2948.06 | 2855.74 | 2862.21 | 2952.04 |
| cold | turbo | 802.55 | 682.63 | 680.95 | 799.46 | 2951.19 | 2830.69 | 2830.35 | 2948.63 |
| warm | fast | 803.22 | 716.92 | 716.14 | 804.18 | 842.67 | 754.78 | 754.03 | 842.03 |
| warm | turbo | 803.04 | 682.40 | 679.91 | 803.78 | 840.88 | 720.26 | 717.10 | 841.63 |
| json | fast | 765.28 | 678.35 | 677.84 | 765.18 | 824.08 | 736.75 | 736.58 | 823.95 |
| json | turbo | 758.25 | 637.87 | 626.69 | 764.46 | 816.22 | 696.67 | 684.52 | 822.41 |

The turbo decode rate on prose rose from 85.5 to 100.4 tokens/s. On the
warm edit it rose from 79.7 to 94.0 tokens/s. The cold edit spent most
of its time in strict prefill. These are engine calls with greedy decoding.

Turbo prose excerpt after the supplied opening clause

> a man stood on the shore, his hands clasped behind his back. He watched the boat until it disappeared behind the trees, then turned and walked toward the cabin.

Turbo Rust completion through the closing brace, with the supplied signature

```rust
pub fn first_duplicate(values: &[u32]) -> Option<usize> {
    let mut seen = std::collections::HashSet::new();
    for (i, &v) in values.iter().enumerate() {
        if seen.contains(&v) {
            return Some(i);
        }
        seen.insert(v);
    }
    None
}
```

The JSON prompt supplied `{"colors":`. The completed object through the
first end marker parsed as `{"colors": ["red", "green", "blue"]}`.
These samples do not establish general coherence. The cold edit added
an unsolicited second rewrite. On the fixed token verification probe,
K=10 matched 90/136 strict winners with worst KL 0.180289 and K=8
matched 66/136 with worst KL 0.518333. This is a material quality risk.

Strict widths 1–8 each matched 320/320 plain winners, finite full logits
bitwise and serialized KV on five sequences. The ID digest remained
`95e628664c4b03bec600561d230c2013b8975d49b89d38ba69d32a6062c93381`.
With Metal validation enabled, direct and grouped pruned logits and taps
matched at widths 1–5. The same session passed strict re-entry, tree,
restore, partial commit, packed slots and prefix continuation checks.

### RAM-only OXQ2H rejection

Temporary Metal kernels consumed 27 × 160 legacy records packed from
MiniCPM5 in memory with product ranking, one layer at a time. K=8 used
the same protected edges on both arms. B used the packed projections
on every routed layer. Both arms started from original strict weights
for prompt ingestion. Each cell times 64 single-token greedy steps
after prefill. Some compilation overlapped Cpm31. No packed file was
created. The temporary parallel reductions differ from the ordered
eight-expert qualification above.

| Workload | Profile | Q4_K A1 | Packed B1 | Packed B2 | Q4_K A2 |
|---|---|---:|---:|---:|---:|
| Prose | Cpm25 | 623.20 | 773.75 | 707.76 | 663.92 |
| Rust | Cpm25 | 666.47 | 759.54 | 718.76 | 649.15 |
| JSON | Cpm25 | 634.66 | 737.67 | 696.37 | 662.60 |
| Prose | Cpm31 | 624.20 | 722.06 | 683.44 | 630.89 |
| Rust | Cpm31 | 630.70 | 715.92 | 717.82 | 657.32 |
| JSON | Cpm31 | 660.80 | 755.37 | 712.88 | 647.88 |

Both profiles regressed and produced repetition. Cpm25 repeated the
same set declaration in Rust. Cpm31 repeated `.to_vec()` in an invalid
loop expression. Both temporary implementations were removed. This
does not isolate the effect of quantization from the new kernels.

### Eight-tick Metal qualification

A temporary MiniCPM5 probe fed each GPU winner to the next embedding
and retained 64 full rows of 130560 FP32 logits. It checked finiteness,
winner values and byte equality against single-tick execution for all
logits and the whole KV buffer after each sequence. Each seed had a
single-tick reference followed by ABBA. Every comparison passed with
zero Metal growth and the same 320-ID digest as strict widths above.

| Seed | One A1 | Eight B1 | Eight B2 | One A2 |
|---:|---:|---:|---:|---:|
| 1462 | 757.64 | 746.77 | 746.27 | 754.76 |
| 2193 | 759.96 | 749.06 | 744.34 | 758.57 |
| 2924 | 760.43 | 734.93 | 725.13 | 760.40 |
| 3655 | 759.55 | 748.80 | 743.24 | 760.44 |
| 4386 | 758.78 | 743.73 | 748.58 | 760.86 |

One tick averaged 759.14 ms per 64 steps. Eight averaged 743.09 ms
(−2.11%). This isolated probe bypassed streaming callbacks, stop checks
and cancellation. It did not qualify a server scheduler change.

A second ABBA compared the same probe with unretained references on
both arms. B added a residency set, untracked scratch and a concurrent
encoder with buffer barriers between dependent dispatches. Each cell
averages ten 64-step samples across the five seeds. Separate Metal API
validation passed. The combination regressed and was removed.

| Burst | Tracked A1 | B1 | B2 | Tracked A2 |
|---|---:|---:|---:|---:|
| One | 754.21 | 761.39 | 771.21 | 749.08 |
| Eight | 744.38 | 741.27 | 762.61 | 738.38 |

### Relaxed verify ABBA on Q4_K_M

Here A and B use the same preset. A disables the experimental router
and B enables it. Each process ran the fixed-token `mini_decode` suite.
Cells give milliseconds per call, 64 repetitions at widths 6–8 and 12
at 9 and 16. All measured allocation deltas were zero.

| Preset | Width | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|---:|
| fast | 6 | 30.139 | 25.720 | 26.071 | 30.585 |
| fast | 7 | 31.843 | 27.185 | 27.478 | 32.556 |
| fast | 8 | 34.861 | 28.960 | 29.220 | 34.741 |
| fast | 9 | 42.825 | 36.596 | 36.172 | 42.798 |
| fast | 16 | 57.676 | 48.155 | 47.438 | 57.757 |
| turbo | 6 | 30.810 | 24.361 | 24.387 | 30.546 |
| turbo | 7 | 32.564 | 25.047 | 25.615 | 32.351 |
| turbo | 8 | 34.769 | 26.678 | 27.338 | 34.881 |
| turbo | 9 | 42.932 | 34.590 | 34.567 | 42.086 |
| turbo | 16 | 57.692 | 44.690 | 44.763 | 56.957 |

With pruning disabled both relaxed presets matched 124/136 winners at
worst KL 0.010245. A speed gain on these verification widths need not
translate into faster speculative generation if acceptance falls.

### Klein 1024² synthetic trajectory

The full 5-double and 20-single block strict fixture produced the same
`8ab1428440df660a32cd9aa872688b864c0f1df6e01a55db066c244c07b544f8`
digest. Two single steps took 7.334583 and 7.240872 seconds with zero
Metal growth. The earlier approximately seven-second measurement covers
one step.

A separate four-step trial used the resident relaxed pipeline and the
4096-patch sigma schedule. B cached a first-block anchor and the
remaining hidden-state residual. It allowed up to two interior hits
below relative L2 drift 0.09 and always evaluated the final step.
Both arms started from identical fixture inputs. The diagnostic used
synchronous host checks at the block boundary. The last A arm may
overlap short Metal tests.

| Seconds, four DiT steps | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Full vs gated | 29.023408 | 28.984661 | 29.788550 | 29.791779 |

The two candidate drifts were 0.929029 and 0.981411 in both B runs.
Neither qualified. All trajectories matched with zero Metal growth.
Removed the trial. This measures no step reuse, ROI edit, RGB quality
or trained-weight generation. A chain length is a ceiling on hits.

### Additional checks and limits

The previous local server test executable reran the Qwen4 DFlash2
strict parity control with 320/320 IDs and zero growth over 64 ticks.
The relaxed tree score test passed for 1, 4, 8 and 16 rows. These
are baseline checks on the earlier executable. They do not qualify
a rebuilt server or an OXQ2H Qwen4 path.

No Qwen4 optimization, CPU router change, cumulative acceptance policy,
production chained scheduler, ROI execution or image step reuse is
enabled by this follow-up. No model defaults or persisted formats changed.
The live MiniCPM5 timings cover greedy decoding and separate verification.
A full server mode-switch and disk-cache isolation campaign is outstanding.

Workspace formatting and the tracked tree scan passed. Clippy on
the model, Metal and image GPU libraries and the MiniCPM5 example
reported the same 25 model warnings as the base revision. A warnings-
denied run fails on that baseline. Both environment documentation
checks passed. Targeted runs passed four model router and lock tests,
seven Metal tests, seven GPU unit tests and three physical image checks.
The full workspace suite was not run.
