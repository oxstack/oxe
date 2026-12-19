# Wave E15 expert prefill on Linux ARM64

On air (Apple M2, Asahi Linux, performance governor, CPU 7), the three
unpackers sped up an eight-token expert row call by **1.19–1.58×**.
These are warm kernel timings against GCC 16.1.1 on #420
(`43c58713a3c434e2d18f9e62e7d716b94442b66e`). They measure neither
whole-prompt throughput nor Snapdragon performance.

| Format | 32 rows | Seed 1 | Seed 2 | Seed 3 | Faster pairs / 459 |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ2_S R4 | K=2048, unpack | 1.486× | 1.486× | 1.486× | 456 |
| IQ2_S R4 | K=2048, unpack + 8 tokens | 1.188× | 1.189× | 1.188× | 448 |
| IQ4_XS | K=2048, unpack | 1.975× | 1.977× | 1.977× | 459 |
| IQ4_XS | K=2048, unpack + 8 tokens | 1.247× | 1.247× | 1.247× | 454 |
| IQ4_NL | K=640, unpack | 3.922× | 3.926× | 3.923× | 459 |
| IQ4_NL | K=640, unpack + 8 tokens | 1.575× | 1.574× | 1.575× | 459 |

## Reproduce

Run from the repo root with GCC, binutils, llvm-objdump, taskset and Python 3.

```sh
tools/wave-e15/bench.sh > pairs.txt
python3 tools/wave-e15/summary.py < pairs.txt
```

The harness builds the public rows functions twice, changing only
`PF_UNPACK_ASM` and renaming the reference symbols. Both use the same
existing multiply kernels. Zero groups isolates unpacking. One group
includes the multiply and output stores. The script checks 128-byte
alignment of all nine entry points and rejects stack references and calls
throughout the assembly object. LLVM 23.1.5 showed zero in all three leaves.

Each line gives format, groups, seed, pair index and elapsed nanoseconds
for 32 reference and 32 assembly calls. After ten warmup pairs, 153 pairs
alternate AB and BA per seed and case. The table shows median paired
reference/assembly ratios. Both orders won separately for every seed.

The harness compares all packed codes, subscales and FP32 scales byte for
byte, checks the scratch suffix and compares all eight output rows at
0 ULP. It cycles through signed zero, positive and negative subnormal,
minimum normal, both signs of maximum finite FP16 and 1.0 with random
codes and activations. Block counts run from 1 through 21. IQ4_NL requires
pairs for the multiply, so odd counts test only its unpacker.

## Selection and rejected trials

Disassembly covered pf_attn, pf_expert, pf_expert_down, pf_expert_iq4xs,
pf_expert_iq3s, pf_expert_iq3, pf_expert_lut4, pf_kernels, oxe_pfa2x,
oxe_ops and oxe_pfg. Whole-function stack counts include prologues,
fallbacks and scratch arrays. The selection used the loop bodies and
the work done per block. No model-level hotness ranking was measured.

* IQ2_S R4 used eight-byte sign expansion per grid value. The leaf
  gathers two rows together and handles 16 signs at once.
* IQ4_XS used scattered eight-byte stores. Transposing packed nibbles
  first permits paired 16-byte stores and a four-row scale transpose.
* IQ4_NL decoded a temporary row and called pf_interleave to read it
  back. The leaf writes the final layout directly.
* Dropped both two- and three-head pf_attn P.V segment leaves. In isolated
  255-cell groups with 0, 6 or 10 rescale events per head they measured
  1.94–2.51×. In the actual attn_core caller GCC already kept the
  accumulators live across cells. The leaf boundary required reloading
  and storing them at rescale breaks. Full unfused part timings on
  8 queries, 256 visible cells, head dimension 256 and one KV head
  gave the following median ratios over 153 alternating pairs per seed.
  Outputs matched bitwise throughout. Both candidates were removed.

| Query heads | Seed 1 | Seed 2 | Seed 3 |
| --- | ---: | ---: | ---: |
| 2 | 0.953× | 0.950× | 0.943× |
| 3 | 0.910× | 0.922× | 0.915× |
| 8 | 0.909× | 0.911× | 0.915× |
| 12 | 0.915× | 0.911× | 0.924× |
