# E13 Linux ARM64 kernel measurements

Run `tools/wave-e13/bench.sh 7 > pairs.txt` with GCC, binutils, LLVM objdump
and taskset. The columns are kernel, seed, pair number, reference ns/call
and assembly ns/call. The script checks 128-byte function alignment and
rejects any SP reference in the three assembly objects.

Measured on air (Apple M2, Asahi Linux, CPU 7) with GCC 16.1.1 and LLVM
23.1.5 against the loops from #417 (`535f5e1f`). Each cell is the median
of 153 paired reference/assembly time ratios after two warmups. Even pairs
run reference first, odd pairs run assembly first. The last column counts
faster assembly samples across all three seeds.

| Kernel | Shape | Seed 13 | Seed 37 | Seed 73 | Wins / 459 |
| --- | --- | ---: | ---: | ---: | ---: |
| MTP signed FWHT screen | 248,320 × 2,048 | 1.842× | 1.855× | 1.856× | 459 |
| Dense Q6_K unpack | 8 blocks, stride 4 | 1.461× | 1.461× | 1.461× | 459 |
| Dense Q8_0 | 8 × 4, K=2,048, separate multiply and add | 1.083× | 1.083× | 1.083× | 449 |
| Dense Q8_0 | 8 × 4, K=2,048, fused | 1.097× | 1.096× | 1.097× | 425 |
| PFG by element | 8 × 16, K=256, fold 16 | 1.786× | 1.787× | 1.788× | 459 |
| PFG by element | 8 × 16, K=256, fold 32 | 2.042× | 2.041× | 2.043× | 459 |

These are synthetic single-core kernel times. MTP times one scan of
prepacked blocks with an already prepared query, excluding FWHT preparation,
top-K selection and exact rescoring. Its per-seed median fell from
21.96–22.21 ms to 11.81–12.21 ms. No recall, end-to-end generation or
Snapdragon throughput claim follows from this run.

## Checks and selection

- GCC's MTP loop had no inner stack traffic. It decoded each plane for one
  row, subtracted the zero point per byte and reduced the residual separately.
  The leaf shares four query vectors across four rows, applies the bias once
  and preserves the FMADD block order. The harness compares every score bit
  after every pair. The ARM64 cargo test also checks scalar dots, extrema,
  BF16 edge scales, worker offsets and tails against a scalar FMA fold.
- Dense prefill checks all 65,536 FP16 scale encodings for Q6_K, including
  stride gaps. Q8_0 checks both rounding contracts, odd strides, short tiles,
  signed zeros, subnormals, overflow, infinities and NaNs. A separate run
  timing through the C dispatch gave median paired gains of 1.46×, 1.08×
  and 1.10× respectively.
- The PFG by-element templates spilled vectors in the unrolled K loops.
  The new leaf keeps 16 FP16 accumulator vectors live and saves d8/d9 in
  GPRs. The harness compares every output bit for both fold lengths at every
  multiple of 8 through 256, including partial final folds and FP16 extremes.
  LLVM disassembly showed zero stack accesses in all five leaves.
- All timed candidates passed. No losing assembly trial was retained.
  The active RMSNorm, RoPE, softmax exponential, PFA2X, Qwen attention,
  paired down tile and several LUT4/IQ4XS paths already dispatch to assembly.
  The remaining expert fallbacks including IQ3S were inspected but had no
  measured replacement in this run. Existing assembly and fallback paths
  remain available.
