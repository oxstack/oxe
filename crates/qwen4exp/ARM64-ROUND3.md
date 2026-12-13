# Round 3 · Qwen4 LUT4 on AArch64

The Qwen4 expert path uses the same four-row layout for IQ4_XS, IQ3_S
and IQ3_XXS. With the existing Linux little-endian build switch
`OXE_ASM_KERNELS=on` (default), `pf_expert_lut4_vl` and its gate/up
counterpart use the following kernels.

* One token uses LD1R and SDOT directly on Q8_K. Two adjacent 32-weight
  groups share one signed scale load and expansion.
* Two through sixteen tokens use SMMLA. The packer reads each pair of
  pointers once and interleaves 64-bit slices with ST2. Gate and up share
  the packed data. The last odd lane pairs with itself and the final store
  skips the padded column, including the pointer load.
* Staging uses 512 bytes per pair per 256-weight block. The existing caps
  are eight blocks through eight lanes and sixteen blocks above that
  (16 and 64 KiB maximum). Larger paired shapes use the intrinsics.
  The integer sums stay in registers. Up to eight lanes also keep FP32
  sums in registers. Wider kernels save at most 256 bytes of FP state
  between blocks. Each block retains the original FMUL then FMLA order.

Use `OXE_ASM_KERNELS=off` at build time for the original intrinsics.
Raw IQ4_XS, prefill tiles and attention are unchanged.

## Disassembly and executed paths

GNU objdump 2.44, GCC 14.3.1 and Clang 23.1.5. The main target was the
wide loop. Clang's 447-instruction body includes 51 direct stack accesses
and branches around unused pairs. The table follows the actual branches
through the loop back edge, including nested iterations. Counts cover
64 weights per row, eight rows per call processed four at a time, and
16 TBL per four-row tile for those 64 weights. SP counts give stores +
loads, counting paired accesses once. They include deliberate scratch
and exclude accesses through other base registers, so they are a proxy
for spilling. Every new inner loop has zero stack accesses.

| Lanes | GCC instructions | GCC SP | Clang instructions | Clang SP | Assembly instructions | Assembly dots |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 86 | 0 + 0 | 90 | 0 + 0 | 74 | 16 SDOT |
| 8 | 200 | 8 + 10 | 200 | 0 + 0 | 162 | 64 SMMLA |
| 12 | 352 | 32 + 40 | 302 | 8 + 16 | 218 | 96 SMMLA |
| 16 | 385 | 5 + 10 | 390 | 14 + 28 | 274 | 128 SMMLA |

## Whole-call QEMU traces

QEMU 11.1.3 CPU max, IQ4_XS, K=2048, eight output rows, one VL call.
The trace includes dispatch, packing, helpers, prologues, FP folds and
stores within LUT4 symbols. Each cell gives off → on. SP counts combine
direct loads and stores. GCC's 15-lane trace executes 4,096 SDOT in the
odd tail alongside 7,168 SMMLA. The padded kernel executes 8,192 SMMLA
and no SDOT. Small GCC calls can have more stack accesses from register
saves even when they execute fewer instructions overall.

| Lanes | GCC instructions | Fewer | GCC SP | Clang instructions | Fewer | Clang SP |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,931 → 5,080 | 14.35% | 8 → 8 | 6,221 → 5,086 | 18.24% | 12 → 8 |
| 2 | 6,974 → 5,915 | 15.18% | 18 → 36 | 7,732 → 5,928 | 23.33% | 84 → 34 |
| 3 | 10,007 → 8,227 | 17.79% | 18 → 36 | 10,957 → 8,239 | 24.81% | 118 → 34 |
| 4 | 9,801 → 8,227 | 16.06% | 28 → 36 | 11,122 → 8,240 | 25.91% | 150 → 34 |
| 5 | 13,338 → 10,539 | 20.99% | 28 → 36 | 14,347 → 10,551 | 26.46% | 184 → 34 |
| 6 | 12,702 → 10,539 | 17.03% | 96 → 36 | 14,508 → 10,552 | 27.27% | 216 → 34 |
| 7 | 16,495 → 12,851 | 22.09% | 96 → 36 | 17,732 → 12,863 | 27.46% | 250 → 34 |
| 8 | 16,337 → 12,851 | 21.34% | 1,182 → 36 | 17,729 → 12,864 | 27.44% | 282 → 34 |
| 9 | 22,734 → 15,327 | 32.58% | 4,126 → 216 | 22,904 → 15,339 | 33.03% | 1,708 → 214 |
| 10 | 24,467 → 15,327 | 37.36% | 5,493 → 216 | 23,359 → 15,340 | 34.33% | 2,030 → 214 |
| 11 | 29,334 → 17,671 | 39.76% | 6,567 → 252 | 26,840 → 17,683 | 34.12% | 2,320 → 250 |
| 12 | 27,790 → 17,671 | 36.41% | 4,911 → 252 | 27,292 → 17,684 | 35.20% | 2,642 → 250 |
| 13 | 32,769 → 20,015 | 38.92% | 5,841 → 288 | 30,772 → 20,027 | 34.92% | 2,932 → 286 |
| 14 | 39,222 → 20,015 | 48.97% | 9,931 → 288 | 31,224 → 20,028 | 35.86% | 3,254 → 286 |
| 15 | 52,139 → 22,359 | 57.12% | 10,413 → 324 | 34,704 → 22,371 | 35.54% | 3,544 → 322 |
| 16 | 31,801 → 22,359 | 29.69% | 1,419 → 324 | 35,120 → 22,372 | 36.30% | 3,994 → 322 |

## Reproduce

Run from the repository root with the Arm GNU 14.3 Linux cross bundle
(`aarch64-none-linux-gnu-*`), Clang, Python 3 and `qemu-aarch64-static`
on PATH. The script builds the same C translation unit with and without
the assembly switch, compares binary results with cmp and joins QEMU
single-instruction traces to objdump. The standalone driver links only
the tested sections and needs neither model weights nor ggml-prod.

```bash
bash crates/qwen4exp/tests/lut4_ab.sh qemu
```

All four streams matched byte for byte, SHA-256
`ad6ed4a92386c0c348153ca16cf35923fae8e48f6bdd3b9f251ebe0a3f1413e3`.
Each contains 1,953,504 binary32 results from single and gate/up calls.
The test covers three tables, all 1–16 widths, 0–18 blocks including
both staging boundaries, 0/4/12/68 rows, output canaries, negative and
subnormal scales, signed zero, extreme codes and randomized data.
The public layout requires whole four-row groups and 256-weight blocks.

## Snapdragon A/B

Guest instruction counts do not measure hardware latency. On a quiet
Linux X Elite or X Plus host, pin to one available core, keep the
governor fixed and run the same compiler throughout.

```bash
CC=gcc taskset -c 0 bash crates/qwen4exp/tests/lut4_ab.sh native 100
```

The script checks parity before timing off/on/on/off. Compare microseconds
per call for the same lane count and shape across builds. This is a warm,
single-core synthetic IQ4_XS benchmark with K=2048 × 512 output rows
and K=512 × 2048 output rows. Model throughput needs a separate run.
