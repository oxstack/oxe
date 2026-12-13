# ARM64 lane GEMV for Q3_K, Q5_K and Q8_0

On Linux little-endian ARM64 the existing `KERNELS_SYS_Q4K_ASM` switch
selects these loops. `OXE_ASM_KERNELS=off` selects the original intrinsics.
This covers `oxe_vl_gemv` and the corresponding lane wrappers. Separate
ggml entry points are unchanged.

See the [native Oryon results](../../docs/lab-notes/ARM64-TSUNAMI-ORYON.md)
for the current eight-row Q3_K schedule at 1–2 lanes, paired Q5_K
schedule and timings at every width. The QEMU counts below describe
the original schedules.

## Original QEMU results

QEMU 7.2.22 user mode with `-cpu max` executed all SDOT and SMMLA paths.
For each compiler, all **541,824 float outputs** matched its own intrinsics
build byte for byte. The input corpus uses raw interleaved weights,
randomized activation codes, alternating extremes, positive and negative
scales, signed zeros and subnormal FP16 and FP32 inputs. It covers widths
1–16, one and three row groups, 1–65 blocks including tile boundaries,
and Q8_0 at 128, 129, 384 and 385 blocks. The driver checks both guard
words and unused lanes. Odd widths duplicate the last activation and
discard the second result. Q5_K and Q8_0 have dedicated one-lane SDOT paths.

GCC 14.3.1 emits FMUL then FSUB for Q5_K's minimum correction. Clang
23.1.5 emits FMLS by default. The two Q5_K references differ. A
constant-folded test selects the matching instruction sequence and
preserves low FMLA, high FMLA, then minimum correction at every step.
An additional Clang Q5_K comparison with `-ffp-contract=off` also matched.
Q3_K updates each float once per block after the full signed integer sum.
Its absolute sum is bounded by 256 × 128 × 4 × 32. Q8_0 keeps the original
per-block scale product and FMLA order.

For both compilers the disabled shim's extracted `.text` matched the
unmodified `668cadf` build byte for byte. The enabled shim's `.text`
also matched between the requested ARMv8.4-A flags and the production
architecture flags from `build.rs`.

## Reading the measurements

The trace driver joins single-instruction QEMU PCs to GNU
`aarch64-linux-gnu-objdump` 2.40 disassembly. Each run computes 8 rows at
K=2048 for one lane width. **Trace** counts instructions in all
`oxe_vl_` symbols, including setup, packing, stores and dispatch.
**Loop** counts executed instructions in the union of the shortest
executed backward branch intervals enclosing each dot, including the
back edges. Unrolling can move work across these boundaries. Some loop
counts rise while total traces fall. These are guest instruction counts.
Hardware timing still requires the native run below.

**SP** gives direct SP-relative stores + loads in those intervals, each
paired operation counted once. This observable measure includes explicit
scratch and misses addressing through other base registers. The new
assembly keeps all partial sums in registers across each tile's K loop.
It has zero compiler spills inside those loops. Activation packing,
tile boundaries, output rearrangement and ABI saves still use memory.
The largest Q8_0 activation tile is 40 KiB. Q5_K uses at most 35 KiB and
Q3_K at most 33.25 KiB, a larger input buffer for Q3_K than before.
For long K, the next tile reloads the previous FP32 outputs in order.

For P = ceil(lanes / 2), the enabled back edges have these lengths.

| Path | Instructions per iteration | Dot instructions |
|---|---:|---:|
| Q3_K, P ≤ 3, four triples unrolled | 132 + 85P | 32P SMMLA |
| Q3_K, P ≥ 4, one triple | 40 + 20P | 8P SMMLA |
| Q5_K, one lane | 216 GCC, 214 Clang | 32 SDOT |
| Q5_K, paired, rows 0–3 / 4–7 | 53 / 57 + 31P GCC or 30P Clang | 8P SMMLA |
| Q8_0, one lane | 31 | 8 SDOT |
| Q8_0, paired | 14 + 19P | 8P SMMLA |

Each table row shows off → on. Paired widths with identical loop counts
share a row. Trace entries follow lane order. Dot count is the same in
both builds. Density divides that count by the executed loop instructions.

### GCC Q3_K

| Lanes | Loop | SP | Dots | Density % | Trace | Change % |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 5344→6944 | 96+32→0 | 1024 SMMLA | 19.16→14.75 | 8537→7917 | -7.26 |
| 2 | 5344→6944 | 96+32→0 | 1024 SMMLA | 19.16→14.75 | 8539→7924 | -7.20 |
| 3, 4 | 9600→9664 | 480+672→0 | 2048 SMMLA | 21.33→21.19 | 13079→11402, 13082→11428 | -12.82, -12.64 |
| 5, 6 | 11136→12384 | 0+896→0 | 3072 SMMLA | 27.59→24.81 | 17075→15120, 17079→15146 | -11.45, -11.32 |
| 7, 8 | 14464→15360 | 0+1920→0 | 4096 SMMLA | 28.32→26.67 | 21878→20341, 21883→20367 | -7.03, -6.93 |
| 9, 10 | 17792→17920 | 0+2944→0 | 5120 SMMLA | 28.78→28.57 | 27563→23916, 27569→23942 | -13.23, -13.16 |
| 11, 12 | 21248→20480 | 0+4096→0 | 6144 SMMLA | 28.92→30.00 | 33732→27513, 33741→27539 | -18.44, -18.38 |
| 13, 14 | 25344→23040 | 0+5760→0 | 7168 SMMLA | 28.28→31.11 | 43782→31096, 43791→31122 | -28.98, -28.93 |
| 15, 16 | 28032→25600 | 0+6272→0 | 8192 SMMLA | 29.22→32.00 | 48854→34915, 48863→34941 | -28.53, -28.49 |

### GCC Q5_K

| Lanes | Loop | SP | Dots | Density % | Trace | Change % |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 11856→6912 | 1072+2080→0 | 1024 SDOT | 8.64→14.81 | 12641→7168 | -43.30 |
| 2 | 9344→11008 | 0+0→0 | 1024 SMMLA | 10.96→9.30 | 14301→12721 | -11.05 |
| 3, 4 | 12928→14976 | 0+0→0 | 2048 SMMLA | 15.84→13.68 | 19461→17712, 19468→17738 | -8.99, -8.89 |
| 5, 6 | 17024→18944 | 0+384→0 | 3072 SMMLA | 18.05→16.22 | 25047→22694, 25050→22720 | -9.39, -9.30 |
| 7, 8 | 22016→22912 | 512+1280→0 | 4096 SMMLA | 18.60→17.88 | 32186→27781, 32190→27807 | -13.69, -13.62 |
| 9, 10 | 27136→26880 | 512+2432→0 | 5120 SMMLA | 18.87→19.05 | 38879→32747, 38883→32773 | -15.77, -15.71 |
| 11, 12 | 31744→30848 | 512+3072→0 | 6144 SMMLA | 19.35→19.92 | 45154→37715, 45158→37741 | -16.47, -16.42 |
| 13, 14 | 36736→34816 | 768+3968→0 | 7168 SMMLA | 19.51→20.59 | 51752→42681, 51756→42707 | -17.53, -17.48 |
| 15, 16 | 42368→38784 | 1024+5120→0 | 8192 SMMLA | 19.34→21.12 | 59196→47902, 59200→47928 | -19.08, -19.04 |

### GCC Q8_0

| Lanes | Loop | SP | Dots | Density % | Trace | Change % |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 4480→3968 | 0+0→0 | 1024 SDOT | 22.86→25.81 | 6125→4034 | -34.14 |
| 2 | 4992→4224 | 0+0→0 | 1024 SMMLA | 20.51→24.24 | 7044→5835 | -17.16 |
| 3, 4 | 7296→6656 | 0+0→0 | 2048 SMMLA | 28.07→30.77 | 10595→9513, 10598→9521 | -10.21, -10.16 |
| 5, 6 | 9856→9088 | 0+0→0 | 3072 SMMLA | 31.17→33.80 | 14516→13203, 14519→13211 | -9.05, -9.01 |
| 7, 8 | 12160→11520 | 0+0→0 | 4096 SMMLA | 33.68→35.56 | 18125→16885, 18128→16893 | -6.84, -6.81 |
| 9, 10 | 17792→13952 | 0+0→0 | 5120 SMMLA | 28.78→36.70 | 25026→20573, 25028→20581 | -17.79, -17.77 |
| 11, 12 | 20864→16384 | 0+0→0 | 6144 SMMLA | 29.45→37.50 | 29407→24253, 29409→24261 | -17.53, -17.50 |
| 13, 14 | 23168→18816 | 0+0→0 | 7168 SMMLA | 30.94→38.10 | 33024→27939, 33026→27947 | -15.40, -15.38 |
| 15, 16 | 26240→21248 | 0+0→0 | 8192 SMMLA | 31.22→38.55 | 37411→31620, 37413→31628 | -15.48, -15.46 |

### Clang Q3_K

| Lanes | Loop | SP | Dots | Density % | Trace | Change % |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 5312→6944 | 96+96→0 | 1024 SMMLA | 19.28→14.75 | 8797→7909 | -10.09 |
| 2 | 5312→6944 | 96+96→0 | 1024 SMMLA | 19.28→14.75 | 8802→7919 | -10.03 |
| 3, 4 | 9824→9664 | 576+704→0 | 2048 SMMLA | 20.85→21.19 | 13571→11397, 13575→11406 | -16.02, -15.98 |
| 5, 6 | 13312→12384 | 1216+1280→0 | 3072 SMMLA | 23.08→24.81 | 17457→15196, 17461→15205 | -12.95, -12.92 |
| 7, 8 | 14720→15360 | 0+2176→0 | 4096 SMMLA | 27.83→26.67 | 22208→20422, 22212→20431 | -8.04, -8.02 |
| 9, 10 | 18048→17920 | 0+3200→0 | 5120 SMMLA | 28.37→28.57 | 26689→24028, 26693→24037 | -9.97, -9.95 |
| 11, 12 | 22144→20480 | 0+4992→0 | 6144 SMMLA | 27.75→30.00 | 32272→27634, 32278→27643 | -14.37, -14.36 |
| 13, 14 | 25856→23040 | 0+6400→0 | 7168 SMMLA | 27.72→31.11 | 37452→31240, 37458→31249 | -16.59, -16.58 |
| 15, 16 | 29184→25600 | 0+7424→0 | 8192 SMMLA | 28.07→32.00 | 42014→35102, 42020→35111 | -16.45, -16.44 |

### Clang Q5_K

| Lanes | Loop | SP | Dots | Density % | Trace | Change % |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 9344→6848 | 481+837→0 | 1024 SDOT | 10.96→14.95 | 10195→7112 | -30.24 |
| 2 | 8960→10880 | 0+0→0 | 1024 SMMLA | 11.43→9.41 | 13893→12601 | -9.30 |
| 3, 4 | 12544→14720 | 0+0→0 | 2048 SMMLA | 16.33→13.91 | 19093→17340, 19097→17350 | -9.18, -9.15 |
| 5, 6 | 17408→18560 | 128+640→0 | 3072 SMMLA | 17.65→16.55 | 25611→22441, 25615→22450 | -12.38, -12.36 |
| 7, 8 | 21888→22400 | 512+1280→0 | 4096 SMMLA | 18.71→18.29 | 31442→27462, 31447→27471 | -12.66, -12.64 |
| 9, 10 | 24448→26240 | 0+1152→0 | 5120 SMMLA | 20.94→19.51 | 35487→32274, 35492→32283 | -9.05, -9.04 |
| 11, 12 | 28416→30080 | 0+1152→0 | 6144 SMMLA | 21.62→20.43 | 40857→37146, 40862→37155 | -9.08, -9.07 |
| 13, 14 | 35072→33920 | 1024+3328→0 | 7168 SMMLA | 20.44→21.13 | 49011→42018, 49016→42027 | -14.27, -14.26 |
| 15, 16 | 37120→37760 | 384+2304→0 | 8192 SMMLA | 22.07→21.69 | 52387→47271, 52392→47280 | -9.77, -9.76 |

### Clang Q8_0

| Lanes | Loop | SP | Dots | Density % | Trace | Change % |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 4096→3968 | 0+0→0 | 1024 SDOT | 25.00→25.81 | 5655→4024 | -28.84 |
| 2 | 4736→4224 | 0+0→0 | 1024 SMMLA | 21.62→24.24 | 6820→5893 | -13.59 |
| 3, 4 | 7296→6656 | 0+0→0 | 2048 SMMLA | 28.07→30.77 | 10941→9633, 10947→9643 | -11.96, -11.91 |
| 5, 6 | 9728→9088 | 0+0→0 | 3072 SMMLA | 31.58→33.80 | 14739→13372, 14745→13382 | -9.27, -9.24 |
| 7, 8 | 11904→11520 | 0+0→0 | 4096 SMMLA | 34.41→35.56 | 18283→17111, 18289→17121 | -6.41, -6.39 |
| 9, 10 | 15872→13952 | 640+640→0 | 5120 SMMLA | 32.26→36.70 | 23764→20911, 23770→20921 | -12.01, -11.99 |
| 11, 12 | 18304→16384 | 768+768→0 | 6144 SMMLA | 33.57→37.50 | 28319→24648, 28325→24658 | -12.96, -12.95 |
| 13, 14 | 21120→18816 | 896+1024→0 | 7168 SMMLA | 33.94→38.10 | 32695→28388, 32702→28398 | -13.17, -13.16 |
| 15, 16 | 23680→21248 | 1152+1024→0 | 8192 SMMLA | 34.59→38.55 | 36748→32126, 36755→32136 | -12.58, -12.57 |

## Reproduce on a cross host

From the repository root, put the Arm GNU toolchain's bin directory,
Clang, GNU aarch64-linux-gnu-objdump and QEMU user mode on PATH.
The driver builds the generator once and links that object against all
four shims. The default target is armv8.4-a+i8mm+dotprod+fp16.

```bash
export ARM=/opt/arm-gnu-toolchain
export PATH="$ARM/bin:$PATH"
export QEMU=qemu-aarch64-static
OUT=$(mktemp -d) crates/kernels-sys/tests/asm_tsunami_a.sh cross
```

Set TRIPLE and SYSROOT for a different cross toolchain layout. Each
.metrics file gives type, lanes, total trace, loop count, SP stores,
SP loads, SDOT and SMMLA. The .dis files contain full object disassembly.
For the production comparison set
`ARCH=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme`.

## Live Snapdragon A/B

Run on a quiet Linux Snapdragon X host with a fixed governor. Choose a
CPU in the intended cluster and keep it fixed. The native driver checks
parity first and then runs off/on/on/off on the same deterministic
8192 × 2048 weights for every width and format. Each process warms the
matrix with one untimed call and reports mean microseconds per GEMV.
Compare like widths and watch for drift between the two off runs.

```bash
CPU=0 REPS=20 crates/kernels-sys/tests/asm_tsunami_a.sh native 2>&1 | tee /tmp/tsunami-a.log
```
