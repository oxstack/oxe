# Wave 4C shared KV attention, quantization and sampling

Little-endian Linux AArch64 builds enable these kernels by default. Rebuild
with `OXE_ASM_KERNELS=off` for the reference paths. Draft dispatch also
honors the variable at first use. No LM head or cache format changes.

## Native reproduction

From the repository root, pass a performance core number available on
the device or omit it to use the current affinity.

```sh
crates/kernels-sys/tests/asm_wave4_kv_quant.sh 6
cargo test --locked -p kernels-sys -p model
OXE_ASM_KERNELS=off cargo test --locked -p kernels-sys -p model
```

The script builds both configurations with GCC, checks the Wave 4C
object with `objdump -d`, compares full binary output with `cmp` and
removes its temporary directory on exit. The off build must emit no
Wave 4C symbols. The on build must have 16 leaf functions and no stack
references or calls. The assembly uses only caller-saved registers.
The surrounding code still uses the engine's existing query packing and
attention scratch. The top-16 selector uses two fixed 16-element arrays
for its scores and token IDs.

## Numerical contract

* F16 dots share each 32-value K row segment or transposed V segment
  across four queries. Preserve four half accumulator chains, reduce
  `(0+2)+(1+3)`, widen, then add low and high halves before the pairwise
  reduction. The no-QK-norm path uses four K rows by four queries and
  widening FMLAL/FMLAL2, retaining FP32 accumulation in low/high order.
  Masked negative-zero tail repair stays on the existing path.
* Q8_0 QK uses four positions by eight queries. Each K payload is read
  once per tile, paired in registers and multiplied with packed queries.
  SMMLA sums are exact integers. Each 32-element block contributes one
  FP32 FMA with the rounded product of the scales. Four-column decode
  retains the existing Wave 2 tile. Dense PV shares eight V bytes across
  eight heads or 16 bytes across four heads. Multiply probability by
  scale first and visit positions in order. Sparse and partial tiles
  retain their existing fallbacks.
* These are four or eight uses per KV load compared with independent
  single-head scans. The off implementation already shares some reads.
  Load reuse does not imply an equivalent reduction in DRAM traffic.
* Online softmax retains the engine's fixed chunk boundaries. Four full
  rows share a two-pass kernel with the pinned ggml exponential polynomial,
  half rounding before the FP32 sum, and four sum lanes per row. The
  kernel contracts `scale * score - max`. A one-time NEON probe retains
  the original loop on compilers that round the product first. Partial
  and masked prefixes use the original path. Merge skips empty chunks
  and preserves the ordered FMA chain, reciprocal multiply and final gate.
* Four-row Q8_K uses the first signed absolute maximum and rounds the
  product before nearest-even conversion. Its reference is the existing
  NEON packer. Generic ggml can contract its bias addition at halfway
  cases. Q8_0 uses two rounded divisions and nearest-even conversion.
  Q4_0 packs four half scales and two groups of 8 bytes per row, with
  low and high nibbles 16 elements apart. Its new scalar reference is
  the comparison baseline. The model currently consumes Q8_K and Q8_0
  activations. Q4_0 is available through `quantize_mat4_q4_0`.
* DFlash uses SIMD for the scaled maximum, normalization and top-k
  filtering. The top-16 path replaces the first minimum slot on a strict
  improvement. Sampling retains scalar Rust exponentials and the ordered
  FP64 sum. The point-proposal rejection path excludes exactly one token
  and compares four ordered FP32 CDF prefixes at once. RNG consumption,
  acceptance and the general Leviathan tree sampler are unchanged.

## Native measurements

The differential includes all lane counts 1 through 16 for GQA 16 × D128
(F16 with both QK accumulation modes and Q8_0), 8 × D256 (Q8_0),
4 × D128 (F16 and Q8_0) and 2 × D128 (Q8_0). Scaling by `1/sqrt(D)`
exercises the non-power-of-two multiplier at D128, including the
rounding boundary that broke the synthetic MiniCPM5 rollback test at
position 146 with an unfused multiply/subtract. It compares scores,
half probabilities, maxima, sums, partials and merged output for full
and masked chunks. Quantizer
tests include zero blocks, ties and guard bytes. Sampling checks cover
tails, CDF exclusions and two-range selection. Rust tests exercise the
actual model dispatch and compare token choices and top-k slots.

Timings are single-thread microbenchmarks on synthetic data. Each value
is the median of five runs alternating build order. Each run takes the
median per-call wall time over nine batches of at least 1.5 ms.
Batches descheduled for more than 5% of their duration are retried.
Attention measures QK plus one 128-position softmax/PV chunk for one KV
head. The merge is timed separately. Quantization uses four rows of 4096
floats. Sampling uses 131072 values and C++ equivalents of the Rust
reference loops. These measurements do not establish end-to-end model
speed or Snapdragon performance.

### Apple M2 Avalanche, native Linux AArch64, CPU 6, GCC 16.1.1

Run against the fallback at base `100c37a` with the new Q4_0 reference.
The two builds matched across 56,008,492 bytes. The off build also
disables prior assembly waves, so the ratio includes their contribution.
`F16w` means FP32 QK accumulation. M is the number of lanes. The ordered
residual CDF remained serial across additions and measured 1.7% slower.
The isolated two-head Q8_0 softmax/PV measurement was also slightly
slower. All measured combined attention cases improved on this host.

| Case | Off (ns) | On (ns) | Off / on |
| --- | ---: | ---: | ---: |
| `Q8_K` | 3713.0 | 3553.7 | 1.045x |
| `Q8_0` | 5113.8 | 2628.6 | 1.945x |
| `Q4_0` | 49164.4 | 8966.8 | 5.483x |
| `top16` | 53349.6 | 14381.5 | 3.710x |
| `scaled-max` | 194163.1 | 12065.8 | 16.092x |
| `topk-floor` | 48505.8 | 9132.1 | 5.312x |
| `residual-CDF` | 130181.6 | 132393.5 | 0.983x |
| `normalize` | 12893.3 | 11242.3 | 1.147x |
| `F16-G16-D128-M1` | 17959.0 | 12925.3 | 1.389x |
| `F16-G16-D128-M1-QK` | 8376.9 | 5890.7 | 1.422x |
| `F16-G16-D128-M1-softmaxPV` | 9561.4 | 7043.3 | 1.358x |
| `F16w-G16-D128-M1` | 19326.5 | 13399.3 | 1.442x |
| `F16w-G16-D128-M1-QK` | 9759.0 | 6369.2 | 1.532x |
| `F16w-G16-D128-M1-softmaxPV` | 9557.4 | 7098.3 | 1.346x |
| `Q8-G16-D128-M1` | 14993.5 | 13764.6 | 1.089x |
| `Q8-G16-D128-M1-QK` | 3937.5 | 3026.6 | 1.301x |
| `Q8-G16-D128-M1-softmaxPV` | 11109.8 | 10634.5 | 1.045x |
| `Q8-G8-D256-M1` | 13520.0 | 12884.4 | 1.049x |
| `Q8-G8-D256-M1-QK` | 3439.8 | 3028.3 | 1.136x |
| `Q8-G8-D256-M1-softmaxPV` | 10129.6 | 9970.3 | 1.016x |
| `merge-2x8x256` | 978.4 | 450.4 | 2.172x |
| `Q8-G4-D128-M1` | 4637.3 | 4339.6 | 1.069x |
| `Q8-G4-D128-M1-QK` | 1174.9 | 897.1 | 1.310x |
| `Q8-G4-D128-M1-softmaxPV` | 3453.8 | 3445.7 | 1.002x |
| `F16-G4-D128-M1` | 4824.3 | 3235.8 | 1.491x |
| `F16-G4-D128-M1-QK` | 2278.8 | 1484.5 | 1.535x |
| `F16-G4-D128-M1-softmaxPV` | 2546.1 | 1795.0 | 1.418x |
| `Q8-G2-D128-M1` | 4569.6 | 4116.1 | 1.110x |
| `Q8-G2-D128-M1-QK` | 1116.0 | 574.6 | 1.942x |
| `Q8-G2-D128-M1-softmaxPV` | 3467.7 | 3558.3 | 0.975x |
| `F16-G16-D128-M8` | 150297.0 | 104848.1 | 1.433x |
| `F16w-G16-D128-M8` | 158117.9 | 109173.5 | 1.448x |
| `Q8-G16-D128-M8` | 117045.8 | 108768.8 | 1.076x |
| `Q8-G8-D256-M8` | 104600.9 | 101414.7 | 1.031x |
| `Q8-G4-D128-M8` | 28883.2 | 26528.7 | 1.089x |
| `F16-G4-D128-M8` | 36422.9 | 25849.8 | 1.409x |
| `Q8-G2-D128-M8` | 14972.1 | 13628.9 | 1.099x |
| `F16-G16-D128-M16` | 299377.5 | 209022.5 | 1.432x |
| `F16w-G16-D128-M16` | 315544.4 | 217043.4 | 1.454x |
| `Q8-G16-D128-M16` | 237353.1 | 217043.4 | 1.094x |
| `Q8-G8-D256-M16` | 211902.8 | 199189.1 | 1.064x |
| `Q8-G4-D128-M16` | 58659.2 | 53091.0 | 1.105x |
| `F16-G4-D128-M16` | 74778.4 | 52840.9 | 1.415x |
| `Q8-G2-D128-M16` | 28922.5 | 26806.8 | 1.079x |
