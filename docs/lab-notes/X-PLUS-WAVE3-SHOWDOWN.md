# Wave 3 on Snapdragon X Plus 8c (X1P42100)

**Single-token head latency improved 1.28× on MiniCPM5 and 1.37× on
Qwen4.** All 14 Wave 3B kernel medians improved. End-to-end results
were mixed. For a single short request the first-use conversion cost
can outweigh the savings. All 90 timed completions matched their
strict token references.

13 December 2026 · Linux 7.3.6 aarch64 · 32 GiB · eight Oryon cores,
schedutil, boost disabled · GCC 16.1.1 and Rust 1.100.1. Preview build
based on `5e0f5cb` with the changes in this commit. CPU only. All runs used
`systemd-run --user --scope -p MemorySwapMax=0`. The installed service
stayed separate from the test servers.

## Wave 3A · Q6_K head

The original synthetic run took **2.450 ms** for planes versus **1.573 ms**
for the eight-row GEMV despite requesting 29.7% fewer weight bytes.
The new scan keeps signed nibbles shifted through SDOT, widens 16-bit
activation summaries, and prefetches only surviving low blocks in batches
of at most 16 rows. It preserves the order of floating-point operations.

The largest change on real inputs was sharing exact cutoffs. During tuning,
worker-local selection refined a median 28.28% of MiniCPM5 rows and 13.96%
of Qwen4 rows. Sharing the runner-up reduced those to 0.71% and 0.23%.
Only the merged top two are guaranteed by the shared API. The standalone
partition API retains local exactness.

| Head | GEMV median / p95 ms | Planes median / p95 ms | Median speedup | Mean bytes saved |
|---|---:|---:|---:|---:|
| Synthetic 152,064 × 1,024 | 1.530 / 2.331 | 1.189 / 1.904 | 1.29× | 29.70% |
| MiniCPM5 130,560 × 2,048 | 2.342 / 3.423 | 1.828 / 2.784 | 1.28× | 30.03% |
| Qwen4 248,320 × 2,048 | 4.120 / 4.335 | 3.006 / 3.342 | 1.37× | 30.37% |

Eight workers, one query per pass, 30 alternating-order pairs per shape.
Wall time includes worker creation and the plane top-two merge. GEMV
writes all logits. Packing, quantization and the separate all-row bound
check are outside both timers. The model replays use the first 30 Q8_K
inputs to the single-token head on the prose prompt, captured separately
from timing. Each pair compares both IDs and both FP32 scores bit for bit.
Requested bytes exclude prefetch and cache effects.

A separate nine-pass probe rotated the order of repeated standard GEMV,
the mapped plane API and wide GEMV for every lane count from 1 through 16.
The planes beat repeated GEMV by 1.10× to 1.49× across all 32 combinations.
Wide GEMV won every multi-lane comparison by sharing the unpack.
At seven lanes the three medians were 14.34 / 10.63 / 2.86 ms on MiniCPM5
and 27.25 / 19.78 / 5.31 ms on Qwen4. A 32-row tile experiment still took
10.97 and 19.19 ms. The engines therefore keep wide GEMV for multi-lane
verification when available. This probe grouped captured single-token
inputs. The HTTP comparison below used actual speculative trees.

## Wave 3B · native kernels

| Operation | Off ns | On ns | Speedup |
|---|---:|---:|---:|
| slab | 2952.26 | 2677.10 | 1.103× |
| stream | 2641.90 | 2495.32 | 1.059× |
| replay8 | 6403.81 | 6309.00 | 1.015× |
| squares | 12.21 | 11.84 | 1.031× |
| conv | 127.51 | 118.33 | 1.078× |
| l2 | 23.34 | 20.67 | 1.129× |
| upper | 253.18 | 42.61 | 5.941× |
| scores | 131.80 | 53.99 | 2.441× |
| packed | 178.85 | 57.79 | 3.095× |
| query_q8 | 76.58 | 39.79 | 1.924× |
| gate | 1603.78 | 1583.10 | 1.013× |
| neox | 172.61 | 133.55 | 1.292× |
| interleaved | 169.74 | 165.18 | 1.028× |
| mat4 | 2034.61 | 1896.16 | 1.073× |

Speedup is off divided by on. Each process reports the median of 11 batches
pinned to CPU 3. The table takes the median across three off/on/on/off
rounds for GDN and one for the Rust tests. The GDN slab and stream operations each
update a 128 × 128 head. Replay uses eight journal steps. Convolution,
squares and L2 use 128 values. QSA scores four rows against four
128-element heads. Packed includes widening, upper evaluates one envelope
and Q8 expands one four-head query. Draft gate uses 2,048 values.
Rotations include the same 128-value input copy on both sides. Mat4 packs
4 × 2,048. The slab recomputes rounded decay on the second pass and
saves 2 KiB of intermediate stores per four rows. Squares keeps the
eight FP64 chains with fixed offsets. Interleaved RoPE normalizes contiguous
pairs before unzipping. Small differences near 1× are sensitive to scheduling.

## Strict HTTP completions

Each workload cell gives **prefill / decode / HTTP output tokens per second**.
HTTP includes prefill and request overhead. Peak is in KiB.

| Model | Draft | Assembly | Planes | Prose | Fresh code | Warm edit | Peak KiB |
|---|---|---|---|---:|---:|---:|---:|
| MiniCPM5 | spec | off | off | 174.6 / 54.85 / 49.32 | 321.2 / 91.41 / 39.02 | 61.4 / 93.24 / 88.96 | 10,743,432 |
| MiniCPM5 | spec | on | off | 172.1 / 55.62 / 48.59 | 323.2 / 95.56 / 39.89 | 40.7 / 44.76 / 43.23 | 10,728,576 |
| MiniCPM5 | spec | on | auto | 178.3 / 29.95 / 28.24 | 323.7 / 62.18 / 32.62 | 61.5 / 79.01 / 75.81 | 10,731,636 |
| MiniCPM5 | direct | on | off | 175.4 / 61.17 / 54.40 | 331.2 / 52.78 / 30.18 | 37.1 / 37.77 / 36.27 | 9,375,300 |
| MiniCPM5 | direct | on | auto | 176.4 / 34.41 / 32.17 | 332.2 / 59.94 / 32.38 | 62.6 / 58.93 / 56.11 | 9,589,476 |
| Qwen4 | spec | off | off | 80.8 / 31.32 / 27.38 | 220.0 / 51.19 / 22.39 | 99.7 / 82.46 / 69.07 | 22,931,824 |
| Qwen4 | spec | on | off | 75.3 / 25.49 / 22.64 | 223.3 / 51.04 / 22.65 | 102.7 / 84.25 / 70.98 | 22,934,116 |
| Qwen4 | spec | on | auto | 65.6 / 15.67 / 14.54 | 221.8 / 49.85 / 22.33 | 101.4 / 82.37 / 69.21 | 23,228,608 |
| Qwen4 | direct | on | off | 75.9 / 23.87 / 21.54 | 200.1 / 27.26 / 15.60 | 82.4 / 29.98 / 27.63 | 21,852,868 |
| Qwen4 | direct | on | auto | 85.8 / 15.16 / 13.99 | 209.4 / 28.53 / 16.21 | 101.2 / 30.38 / 28.46 | 22,237,040 |

MiniCPM5-15B-A2.5B Q4_K_M uses DSpark. Qwen4-35B-A3B UD-Q4_K_S uses
DFlash2 BF16 with the runtime draft repack. Both use depth seven in
speculative runs. Direct runs disable drafting. Each run starts a separate
release server with a 1,024-token context, eight workers, one sequence,
triple lookahead off and no idle reprefill. Qwen4 waits for expert prewarm.
The first eligible auto request includes the cost of converting the head.
Each configuration ran three times in table order, reverse order and
then starting at the third row for each model. Rates are medians.
The OS page cache was left intact. All timed Qwen4 runs used a fully
resident 18.06 GiB expert cache. The separate assembly-off audit had
252 of 256 experts per layer resident at startup.

Direct fresh-code decode rose from 52.78 to 59.94 tok/s on MiniCPM5
and from 27.26 to 28.53 on Qwen4. Cold prose slowed on both. With drafting
enabled and planes off, switching assembly on cut MiniCPM5 warm-edit
decode from 93.24 to 44.76 tok/s. The three on runs ranged from 43.06
to 91.89 tok/s. Draft lengths varied, so these HTTP comparisons cannot
isolate an individual kernel.

The prompts come from `tools/lab/triple_prod.py`. Each generates 65 tokens
at temperature zero with EOS ignored. Prose and fresh code start with
zero cached tokens. The warm edit follows fresh code in the same process.
MiniCPM5 evaluated 23, 306 and 2 prompt tokens respectively, reusing 304
on the edit. Qwen4 evaluated 24, 356 and 15, reusing 356. Warm prefill
rates cover only the new suffix. Peak is the largest process VmHWM across all
three runs, excluding the installed service and separate audit runs.

## Exactness

SHA-256 of the 30 top-two results, each stored as two little-endian
FP32 score and i32 ID pairs, matched the independent exhaustive ranking.

```text
Synthetic 2192acc03bf8091fb7b42bd654bedbc662d4eb76e7002cadd3e09d34b0178899
MiniCPM5  862644bea07b687f425fe68f5d1f4094985dcdd1cd31f75aaead4fecb3303b9d
Qwen4     af871d1f71f592a36c380f0fc84d3fc3f98fbdc0defff145c9f92e026acbd536
```

The GDN traces matched byte for byte with assembly off and on.

```text
Depths 1–16   5,981,672 bytes  6e7981a60cbf50292f7a91467201f1b51180f436d0427a49ab776e7520dabd49
30 × 32      65,160,596 bytes  6b03582bf5ed22d714dae8e8dcdcf8088fd5de8411bf4429313939005b219b83
```

Each digest below hashes the three binary SHA-256 digests in prose,
fresh code, warm edit order. Token IDs use little-endian u32. Full-logit
hashes come from the server audit.

```text
MiniCPM5 logits     ae17955c40d9001da5d8e8237b543be05430406d9c4217a27aae05fde2adcbe7
MiniCPM5 spec IDs   627ad85d05cf4aa8495ce718ed52bbe5c182c32dbad983c95624e64437ad1e6f
MiniCPM5 direct IDs 627ad85d05cf4aa8495ce718ed52bbe5c182c32dbad983c95624e64437ad1e6f
Qwen4 logits     b8894c03f57ef5ee90d094a2ef41690981b5eba743422a07d03aa0d52ee4fe31
Qwen4 spec IDs   d8cc57deb212e8276e41819223175e794800b33fab8089039d8ce61f57484d6e
Qwen4 direct IDs d8cc57deb212e8276e41819223175e794800b33fab8089039d8ce61f57484d6e
```

Full-logit audits force exhaustive dispatch. They verify assembly off
versus on across the entire strict 65-row output per prompt. Plane
exactness is established separately for the selected scores, with token
hashes checking the live path. The mapping test covers both vocabulary
sizes, local top-1/2/32 and watched scores through 16 lanes, plus concurrent
full-vocabulary merges. The differential suite checked 112,496 bounds
across 10,048 cases with zero false prunes or ID/score-bit mismatches.

The final crate suite passed 519 tests with 25 ignored across
`kernels-sys`, `model` and `qwen4exp`. The ignored timing tests above
were run separately.

## Reproduction

Run the following inside a zero-swap scope from the repository root with
the production ggml archive configured and the models under `/mnt/data/models`.

```sh
cargo build --release --locked -p server --features flash
python3 tools/tsunami4/plane_survival.py --bench --workers 8 --count 30
python3 tools/tsunami4/plane_survival.py
python3 tools/tsunami4/plane_survival.py --production
taskset -c 3 python3 tools/tsunami4/wave3.py --bench
taskset -c 3 python3 tools/tsunami4/wave3.py --bench --full
cargo test --locked -p kernels-sys -p qwen4exp --lib --no-run
for m in mini qwen; do
    python3 tools/lab/wave3_showdown.py "$m" /tmp/wave3
    python3 tools/lab/wave3_showdown.py "$m" /tmp/wave3 --direct
done
```

Run each emitted Rust test executable with `wave3_bench --ignored --nocapture`
and `OXE_ASM_KERNELS=off` or `on` at process launch. Setting the switch
during compilation also changes earlier waves. For model replay add
`--q8 --width 2048 --model FILE --hidden INPUTS --rows ROWS --offset BYTES`
to the plane benchmark. Capture eight contiguous 292-byte activation
blocks per step from `acts[0]` at the partition starting at row zero.
The type-14 output tensors in these files began at 5,150,240 bytes
(MiniCPM5) and 21,952,266,336 bytes (Qwen4 first shard). Verify the
offsets against the GGUF directory before using other files.
