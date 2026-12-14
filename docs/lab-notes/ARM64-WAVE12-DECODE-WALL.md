# Wave 12 single-token CPU decode on air

Base [v0.6.0](https://github.com/oxstack/oxe/tree/62292f7d4d97427df67f904b61823aa794938113)
on Linux AArch64. The measurements below use one Apple M2 performance core
(CPU 7, shared 16 MiB L2), GCC 16.1.1, and synthetic packed matrices.
They measure the public single-lane operation including activation setup.
The reported Snapdragon X Elite cycle shares motivated the selection of
kernels. These results cannot establish Snapdragon bandwidth, whole-model
tok/s, or the fraction of time the Oryon cores spend stalled.

## Decisions

* **Q4_K**. The release intentionally calls the function named
  `oxe_vl_q4k_1lane_fallback` at every K in assembly builds. It already
  uses inline SDOT and LD1R. The fallback skips the duplicated Q8_K tile.
  Wave 12 moves the panel loop, block loop, scale unpack and bias correction
  into one stack-free leaf. Four row pairs use eight independent dot chains.
  Each 256-byte sub-block hints one block ahead with PLDL1STRM. Low and high
  products retain their FMLA order. The minimum term rounds through FMUL
  before FSUB.
* **Q6_K**. XOR with 0xaa flips the sign bit in each two-bit field.
  Signed shifts and SLI/SRI reconstruct the signed six-bit codes directly.
  Four rows share each pair of activation broadcasts. This trades rereading
  high planes from L1 for fewer live registers. PLDL1KEEP hints the low
  plane 1,680 bytes ahead. Block accumulation uses separate FMUL and FADD.
  Both leaves use only caller-saved registers and allocate no stack space.
* **Q8_0**. Despite its name, `oxe_w4_decode8` walks four-row panels,
  unrolling two consecutive 136-byte records. Its two SDOT chains feed one
  pairwise add per block. Interleaving two panels shared activation loads
  and improved the hot case, but reduced streaming rates from 44.46–44.80
  to 41.36–41.56 GB/s. Four panels and longer prefetch distances also lost.
  The winning schedule keeps one sequential weight stream. It broadcasts
  both scales with LD2R, loads weights with non-temporal LDNP pairs, and
  retains LDP for reused activation codes. The four-record lookahead PRFM
  cost hot throughput in this schedule, so we dropped it. The two FMUL
  operands and block-by-block FMLA order stay unchanged. The existing
  odd-block, one-panel and large-K paths are unchanged.

## Measurement

Each cell shows release → Wave 12 in decimal GB/s and the ratio of median
rates. The numerator counts packed weight bytes including scales. These are
effective read rates without hardware bus counters. Hot passes repeat one
matrix for at least 32 MiB of work. Streaming passes traverse distinct
matrices totaling at least 128 MiB, populated before timing. Both reuse one
activation. The runner alternates execution order, discards the first pair,
then takes nine samples per implementation. K is input width and N is the
output row count.

| Format | K × N | L2 hot | DRAM streaming |
|---|---:|---:|---:|
| Q4_K | 512 × 2048 | 32.512 → 33.918 (1.0433×) | 32.177 → 33.538 (1.0423×) |
| Q4_K | 2048 × 256 | 32.837 → 34.024 (1.0361×) | 31.801 → 33.662 (1.0585×) |
| Q4_K | 2048 × 512 | 32.597 → 34.041 (1.0443×) | 31.794 → 33.623 (1.0575×) |
| Q4_K | 2048 × 1024 | 32.802 → 34.049 (1.0380×) | 31.839 → 33.670 (1.0575×) |
| Q4_K | 2048 × 2048 | 32.798 → 34.053 (1.0382×) | 31.853 → 33.661 (1.0568×) |
| Q4_K | 2048 × 4096 | 32.781 → 34.042 (1.0385×) | 31.905 → 33.627 (1.0540×) |
| Q4_K | 2048 × 4608 | 32.781 → 34.039 (1.0384×) | 31.870 → 33.659 (1.0561×) |
| Q4_K | 2048 × 8192 | 32.680 → 33.955 (1.0390×) | 31.777 → 33.584 (1.0569×) |
| Q4_K | 4096 × 2048 | 32.844 → 33.840 (1.0303×) | 32.335 → 33.464 (1.0349×) |
| Q6_K | 512 × 2048 | 31.028 → 32.428 (1.0451×) | 29.903 → 31.525 (1.0542×) |
| Q6_K | 2048 × 256 | 31.170 → 32.456 (1.0413×) | 30.692 → 32.082 (1.0453×) |
| Q6_K | 2048 × 512 | 31.169 → 32.367 (1.0385×) | 30.693 → 32.046 (1.0441×) |
| Q6_K | 2048 × 1024 | 31.251 → 32.367 (1.0357×) | 30.653 → 31.994 (1.0438×) |
| Q6_K | 2048 × 2048 | 31.250 → 32.362 (1.0356×) | 30.667 → 32.078 (1.0460×) |
| Q6_K | 2048 × 4096 | 30.856 → 32.110 (1.0406×) | 30.655 → 32.062 (1.0459×) |
| Q6_K | 2048 × 4608 | 31.258 → 32.501 (1.0397×) | 30.565 → 32.066 (1.0491×) |
| Q6_K | 2048 × 8192 | 31.106 → 32.265 (1.0373×) | 30.666 → 32.096 (1.0466×) |
| Q6_K | 4096 × 2048 | 31.328 → 32.503 (1.0375×) | 30.729 → 32.074 (1.0438×) |
| Q8_0 | 2048 × 512 | 62.309 → 66.642 (1.0695×) | 45.332 → 47.715 (1.0526×) |
| Q8_0 | 2048 × 2048 | 62.501 → 66.815 (1.0690×) | 44.914 → 47.328 (1.0537×) |
| Q8_0 | 2048 × 4096 | 62.057 → 66.210 (1.0669×) | 44.834 → 47.155 (1.0518×) |
| Q8_0 | 2048 × 6144 | 60.290 → 62.465 (1.0361×) | 44.434 → 47.227 (1.0628×) |

## Reproduction and exactness

Run from the repository root with the base commit available locally.
The test runner extracts the v0.6.0 shim and assembly from Git. Its
`WAVE12_REF_ASM` setting selects the reference only. Both settings exercise
the same new leaves. The engine continues to use `OXE_ASM_KERNELS=off`
for an intrinsics build.

```sh
WAVE12_REF_ASM=0 CPU=7 crates/kernels-sys/tests/wave12.sh
WAVE12_REF_ASM=1 CPU=7 crates/kernels-sys/tests/wave12.sh --bench
cargo test --locked -p kernels-sys --test wave12
OXE_ASM_KERNELS=off cargo test --locked -p kernels-sys --test wave12
```

Both release oracles matched every result via `f32::to_bits()`. The Cargo
test independently checks production dispatch against ggml. Tests cover
zero, partial and complete blocks through 129 blocks, odd row counts and
trailing canaries, all shapes above, signed byte extrema, subnormal scales,
signed zeros, infinities and NaNs. The standalone run also checks large
2048-wide matrices with 40,960, 73,448 and 128,256 rows for both K-quants.
The packed API writes complete groups of eight rows for K-quants and four
rows for Q8_0. Leftover rows must remain untouched.
