# Wave 9 ARM64 kernel measurements

On `air`, the fused 512 × 2048 resident Q6_K gate/up and SwiGLU took
53.54 µs for one route, down from 86.42 µs. With 32 expert pairs streamed
through memory the corresponding sweep fell from 2784.64 to 1753.92 µs.
These are single-core synthetic measurements. Snapdragon throughput and
end-to-end model performance remain unmeasured here.

## Linkage and dispatch

The [base revision](https://github.com/oxstack/oxe/tree/c11cca21b6f09d1f6d996491ab26e585fdf1190a)
already produced local text symbols for `fg_w8_qk`, `fg_w8_pv` and
`fg_w8_gdn` in a Linux ARM64 flash server on air. The assembly marks
them hidden. A globals-only symbol listing misses them. The default
server omits the optional graph dependency. A default **workspace**
build also builds qwen4exp independently. Building the server again
with different features can replace the unqualified executable.

The graph's relocatable link now requires all five Wave 8 and 9 graph
leaves before localizing ggml. `tools/wave9/link.sh` builds the server
in a separate directory, checks the branch targets with objdump and
checks the gate/up function-pointer targets with nm. Both flash feature sets
passed on air, including the GCC down-pair check. The down-pair
specialization belongs to kernels-sys. The script uses the open-source
FastRPC ABI solely for host linking. It never opens a DSP. The original
Yoga observation still needs a trace from the specific binary.

* Single-query decode keeps the single-query GQA loop. The paired-key
  leaf requires 2–16 lanes and two adjacent entries in one logical
  bucket with the same selection mask. Odd and unequal masks retain
  Wave 8. The Q8_0 key vectors are widened to FP16. Query normalization
  produces halves, and each dot rounds once after the multiply and each
  of three FMAs. An integer SDOT would require a new query quantization.
  The new loop reuses one query load for both keys and retains the FP32
  pairwise reduction order. Wave 8 softmax, value expansion including
  Q4_0 nibble unpack, weighted V and ascending bucket merge remain in use.
* Down batching still requires 512 inputs, 2048 outputs and at most
  16 tokens. Within each worker, equal panel addresses share a call.
  One route takes the existing dedicated one-lane kernel. The specialized
  GCC Q4_K down leaf requires exactly two routes. Other counts retain
  the [Wave 8 dispatch and measurements](ARM64-WAVE8-QWEN4-CORE.md).
  No GDN thresholds changed.
* Native 8×8 gate/up fusion uses a shared set of Q8_K code registers
  across two SDOT projections. The FP32 results stay in registers through
  the Wave 2 exponential, division and up multiply. Output is f32.
  The existing down quantizer still runs separately. Q4_K preserves
  low/high ordered FMAs and a separately rounded minimum correction.
  Q6_K preserves the integer block reduction and separate multiply/add.
  A compiler contraction probe guards these choices.
* The resident flash callback works route by route for batches up to
  16. The cached expert and Rust MoE paths fuse singletons and keep
  existing shared-panel kernels when multiple lanes hit one expert.
  Direct dense v2 fusion uses K=2048, compact Q6 at M=1 and Q4 at M=2
  on the dot-product path. X Elite keeps its paired i8mm dispatch.
  Missing, partial or incompatible mappings fall back to both original
  projections. A single-lane v2 Q4 trial near 0.98× in L2 and DRAM was
  removed. No sidecar format or precision mode changed.

## Method

Measured 2026-12-14 on Apple M2, Linux 7.3.0-11-1-ARCH, GCC 16.1.1,
CPU 7, 16 MiB shared L2. Competing builds were paused during this run.
Each cell reports **baseline → candidate µs per sweep (baseline / candidate)**.
Seven alternating samples per path follow a warmup and byte comparison.
Ratios use unrounded times. L2 and DRAM denote working-set sizes. Small
differences around 1× can be timing noise.

### Gate/up plus SwiGLU

Each panel has 512 rows and 2048 inputs. M counts independent routed
activations in a sweep. Resident compares with two ggml GEMVs, cached
with two dedicated one-lane kernels and v2 with two direct Wave 7
projections. Each baseline includes SwiGLU. A v2 Q4 sweep processes
M/2 pairs. Other rows process M singletons. The M=4, 8 and 16 columns
measure repeated calls of those widths. They do not measure a shared
matrix wide GEMM. Down quantization, routing, paging and I/O are excluded.
One pair occupies 1.125–1.641 MiB. DRAM rotates 32 pairs, 36–52.5 MiB.

| Sweep | M=1 | M=2 | M=4 | M=8 | M=16 |
|---|---:|---:|---:|---:|---:|
| Resident Q4_K · L2 | 41.88 → 34.46 (1.215×) | 83.88 → 68.88 (1.218×) | 167.54 → 137.54 (1.218×) | 335.08 → 274.96 (1.219×) | 670.96 → 549.92 (1.220×) |
| Resident Q6_K · L2 | 86.42 → 53.54 (1.614×) | 172.50 → 107.04 (1.612×) | 345.00 → 213.63 (1.615×) | 690.79 → 427.00 (1.618×) | 1402.34 → 855.67 (1.639×) |
| Cached Q4_K · L2 | 36.71 → 34.38 (1.068×) | 73.33 → 68.79 (1.066×) | 146.83 → 137.46 (1.068×) | 293.79 → 274.96 (1.068×) | 588.25 → 550.00 (1.070×) |
| Cached Q6_K · L2 | 55.46 → 53.58 (1.035×) | 110.92 → 106.96 (1.037×) | 224.00 → 212.83 (1.052×) | 443.67 → 426.46 (1.040×) | 889.79 → 853.46 (1.043×) |
| v2 Q4_K pairs · L2 | — | 48.75 → 44.29 (1.101×) | 97.29 → 88.54 (1.099×) | 194.63 → 177.13 (1.099×) | 388.96 → 354.17 (1.098×) |
| v2 Q6_K · L2 | 35.83 → 34.50 (1.039×) | 71.00 → 68.92 (1.030×) | 141.25 → 137.71 (1.026×) | 282.67 → 276.42 (1.023×) | 566.09 → 551.63 (1.026×) |

| Sweep | M=1 | M=2 | M=4 | M=8 | M=16 |
|---|---:|---:|---:|---:|---:|
| Resident Q4_K · DRAM | 1360.05 → 1127.71 (1.206×) | 2703.22 → 2262.93 (1.195×) | 5399.65 → 4472.60 (1.207×) | 10803.63 → 8921.78 (1.211×) | 21622.25 → 17870.99 (1.210×) |
| Resident Q6_K · DRAM | 2784.64 → 1753.92 (1.588×) | 5560.77 → 3488.18 (1.594×) | 11127.29 → 6934.65 (1.605×) | 22252.17 → 13853.89 (1.606×) | 44594.97 → 27670.49 (1.612×) |
| Cached Q4_K · DRAM | 1242.46 → 1181.34 (1.052×) | 2351.68 → 2233.34 (1.053×) | 4697.81 → 4462.48 (1.053×) | 9402.62 → 8915.99 (1.055×) | 18929.99 → 17850.03 (1.061×) |
| Cached Q6_K · DRAM | 1808.59 → 1748.22 (1.035×) | 3611.01 → 3457.97 (1.044×) | 7229.78 → 6942.82 (1.041×) | 14450.85 → 13838.51 (1.044×) | 28999.87 → 27646.07 (1.049×) |
| v2 Q4_K pairs · DRAM | — | 1573.01 → 1438.51 (1.094×) | 3165.97 → 2872.55 (1.102×) | 6273.02 → 5739.94 (1.093×) | 12615.67 → 11485.50 (1.098×) |
| v2 Q6_K · DRAM | 1224.17 → 1203.84 (1.017×) | 2432.84 → 2420.43 (1.005×) | 4822.48 → 4823.77 (1.000×) | 9648.37 → 9657.79 (0.999×) | 19183.74 → 19309.87 (0.993×) |

### Q8_0 K attention

The two KV heads serve 16 query heads of dimension 256, scale 1/16.
The L2 case uses 4096 positions and the DRAM case uses 65536. Each
sweep uses one dense buffer. At M=1 both sides time the unchanged block
loop including normalization and excluding final merge. Wider cases
time the full verify union against the base revision, including softmax
and merge. The paged gather itself is excluded. Separate untimed cases
shuffle the physical-to-logical mapping with sparse selectors.

| Sweep | M=1 | M=2 | M=4 | M=8 | M=16 |
|---|---:|---:|---:|---:|---:|
| 4-bit V · L2 | 940.75 → 943.71 (0.997×) | 1783.51 → 1730.46 (1.031×) | 3281.51 → 3235.60 (1.014×) | 6314.57 → 6276.32 (1.006×) | 14086.48 → 12479.19 (1.129×) |
| 4-bit V · DRAM | 16187.69 → 16078.15 (1.007×) | 29316.78 → 28869.66 (1.015×) | 53321.08 → 53022.37 (1.006×) | 102105.99 → 101431.87 (1.007×) | 224169.30 → 201238.88 (1.114×) |
| 8-bit V · L2 | 929.34 → 929.05 (1.000×) | 1774.30 → 1722.97 (1.030×) | 3318.99 → 3282.16 (1.011×) | 6307.36 → 6257.24 (1.008×) | 13898.94 → 12512.15 (1.111×) |
| 8-bit V · DRAM | 15969.73 → 16038.56 (0.996×) | 29551.28 → 29036.45 (1.018×) | 54161.16 → 53339.03 (1.015×) | 102022.20 → 101495.87 (1.005×) | 224946.35 → 202544.18 (1.111×) |

### Weighted MoE combine

Eight slots, 2048 floats per token, padded expert strides, shared expert
present. L2 runs one batch. DRAM visits 512 tokens across 512/M batches,
over 32 MiB of slot data. The unrolled loop checks for zero weights before
reading the slots. Pruned routes use the ordered loop, which skips both
signs of zero after the mandatory first slot. Workers keep the original
tail loop. Separate FMUL and FADD preserve the rounding before the final
shared-expert add. The M=1 DRAM gain fell below 1.25×. The same shape
exceeded 2× in L2.

| Sweep | M=1 | M=2 | M=4 | M=8 | M=16 |
|---|---:|---:|---:|---:|---:|
| L2 | 1.38 → 0.67 (2.061×) | 3.04 → 2.04 (1.490×) | 6.08 → 4.42 (1.377×) | 11.92 → 8.29 (1.437×) | 24.08 → 16.67 (1.445×) |
| DRAM | 1378.92 → 1171.34 (1.177×) | 1471.96 → 1172.17 (1.256×) | 1481.55 → 1136.17 (1.304×) | 1473.30 → 1175.80 (1.253×) | 1495.17 → 1180.30 (1.267×) |

## Reproduction

Use a Linux ARM64 checkout with the production ggml cache and the base
commit available locally. The link check can fetch the pinned FastRPC
headers in a temporary directory. Set `FASTRPC_INC` to reuse an existing
open-source checkout.

```sh
tools/wave9/link.sh
OXE_ASM_KERNELS=off cargo test --locked -p qwen4exp --test wave9
OXE_ASM_KERNELS=on cargo test --locked -p qwen4exp --test wave9
OXE_ASM_KERNELS=on cargo test --locked -p kernels-sys --test wave5 wide7_parity
WAVE9=1 tools/wave8/run.sh 7
```

Append `--check` to the last command for comparisons alone. The harness
uses a fixed seed, offset pointers, independent gate/up weights, zero
activations, large exponents, irregular worker splits, NaN-filled pruned
slots, M=1 through 16, partial stripes and bucket boundaries. It runs
with the graph switch off and on. The separate Cargo test compares
production ggml SwiGLU bits and packed down bytes across actual builds.
The v2 archive test exercises unaligned activations and rejects short
buffers. These checks cover the tested shapes and arithmetic paths.
