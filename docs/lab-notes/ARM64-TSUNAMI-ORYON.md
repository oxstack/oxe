# Oryon QK and lane GEMV measurements

On 13 December 2026, the fused 4×4 QK tile took **50.25 ns** at DK 256
against 57.90 ns for intrinsics (1.1522×). Q3_K and Q5_K were faster
than intrinsics at all 16 widths each.

These are single-core kernel measurements on the Lenovo Yoga Slim 7x
(Snapdragon X Elite X1E80100, 12 Oryon cores), Linux aarch64, GCC 16.1.1.
Both builds used CPU 4 and the Tsunami scripts' ARMv8.4-A flags. The
changes are based on `5231f27`. Speedup divides the median off time by
the median on time. Three off/on/on/off sweeps per case yielded six
observations per setting. Each QK observation ran 20,000 tiles. Each
lane observation averaged 20 calls on 8,192 rows with K = 2,048.

## Paired lane timings

All times are µs per call. Odd widths duplicate the last activation
and discard the extra result, except for the dedicated Q5_K one-lane path.

| Lanes | Q3_K off | Q3_K on | Speedup | Q5_K off | Q5_K on | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 455.4565 | 386.6210 | 1.1780× | 716.5620 | 507.5095 | 1.4119× |
| 2 | 452.7040 | 386.7005 | 1.1707× | 704.0370 | 649.4680 | 1.0840× |
| 3 | 750.2210 | 679.8650 | 1.1035× | 928.6895 | 825.9085 | 1.1244× |
| 4 | 749.4995 | 687.1180 | 1.0908× | 932.5680 | 827.1570 | 1.1274× |
| 5 | 871.2290 | 818.0240 | 1.0650× | 1230.1745 | 1108.5795 | 1.1097× |
| 6 | 877.5925 | 819.0030 | 1.0715× | 1247.8100 | 1107.1640 | 1.1270× |
| 7 | 1184.3610 | 1015.3545 | 1.1665× | 1486.7315 | 1383.7595 | 1.0744× |
| 8 | 1182.3950 | 1018.5615 | 1.1608× | 1500.6170 | 1383.4935 | 1.0847× |
| 9 | 1497.6875 | 1251.9325 | 1.1963× | 1830.9800 | 1712.4955 | 1.0692× |
| 10 | 1517.2735 | 1269.9260 | 1.1948× | 1839.4485 | 1724.3485 | 1.0667× |
| 11 | 1810.9090 | 1489.9255 | 1.2154× | 2270.0960 | 1967.0480 | 1.1541× |
| 12 | 1825.4170 | 1506.2565 | 1.2119× | 2281.1525 | 1986.3240 | 1.1484× |
| 13 | 2437.7325 | 1716.3195 | 1.4203× | 2539.4080 | 2251.8395 | 1.1277× |
| 14 | 2454.1425 | 1730.8985 | 1.4178× | 2557.4640 | 2271.2525 | 1.1260× |
| 15 | 2821.6425 | 1960.6270 | 1.4392× | 3031.3815 | 2532.1185 | 1.1972× |
| 16 | 2850.7340 | 1970.3135 | 1.4468× | 3045.3820 | 2552.0255 | 1.1933× |

A second check used the production ISA flags from the two build scripts.
QK measured 56.40 → 50.20 ns. All 32 lane comparisons also favored assembly
over two off/on/on/off sweeps, with a minimum speedup of 1.0579×.

## What changed

The previous Yoga report at `167edaa` measured 58.15 → 70.00 ns for QK.
The four 2×2 quadrants loaded each input twice. The new tile loads eight
vectors for 16 FP16 FMAs per step. It computes stripes in order 0, 2,
1, 3, combining (0 + 2) + (1 + 3) in FP16. A 512-byte thread-local tile
holds completed stripes between passes. The K loop keeps all 16 running
sums in v16–v31. Both FP32 pairwise additions follow the reference order.

At one and two lanes Q3_K previously measured 533.8100 and 526.7930 µs
with assembly. A single activation pair now stays in registers across
all eight rows. Each signed 16-code dot has magnitude at most
16 × 4 × 128 = 8,192, so the halfword packing before the widening
multiply-add is exact. The FP32 update still occurs once per block.

Q5_K previously took 789.8345, 1,019.4190 and 1,020.5345 µs at two,
three and four lanes. These widths now process row pairs q and q+2
within the same block, sharing scale indices and removing the branch
on the row pair in the inner loop. Up to six lanes hoist scale products
over the four steps. Every width retains the low, high and minimum
update order, including the compiler-specific minimum contraction.

## Verification and reproduction

Run each native driver three times for the same number of observations.
The drivers build the same harness against separate off and on objects.
The production build uses `OXE_ASM_KERNELS=off` to select intrinsics.

```sh
CPU=4 REPS=20 OUT=$(mktemp -d) bash crates/kernels-sys/tests/asm_tsunami_a.sh native
taskset -c 4 bash crates/qwen4exp/tests/tsunami_c_ab.sh native 20000
```

Both GCC variants matched byte for byte. Each GEMV corpus covers 208,896
floats across widths 1–16, one and three row groups, and 16 block counts
from 1 to 65. All timed GEMV outputs also matched. The C corpus includes
1,024 QK tiles with repeated tail rows and columns, DK 0, 32, 64, 96,
128, 192, 256 and 512, plus the expert tile cases.

| GCC parity corpus | Bytes | SHA-256 for both builds |
|---|---:|---|
| Q3_K | 835,584 | `6c26b16e314fa5ad15e4e2dc2c13a74ea8743ab5725d4f6d08133f4a66a4791f` |
| Q5_K | 835,584 | `3db354ed00539ed9854f919e6d94db29581a222af767461c83a53487510ed036` |
| Tsunami C | 493,568 | `b04a79a66f10be752b631d379ad22e7f5eeedf8bc9014347cd156f3fbf5a91e5` |

The driver’s separate QK stress check compared 10,320 QK tiles across every multiple
of 32 from 0 through 4,096, all 16 row and column tail combinations,
varying input alignment, signed zeros, subnormals and finite FP16 values.
All 165,120 output floats and both guards per tile matched. The output
SHA-256 was `39582f961b598ef1edbf4c3b3ef5675ea39e35270f44c1eba13663bb94a56ada`.

In `objdump -dC` the full `score` function and the dot loops for all 16
widths of both GEMVs had zero SP-relative loads and stores. For GEMV
the count covers the shortest backward branch interval around each
SMMLA or SDOT, as in the Tsunami A trace. ABI saves, packing and output
rearrangement are outside those loops. Each of the four QK loops had
eight vector loads and 16 FP16 FMAs, or 256 input loads and 512 FMAs
for the DK 256 tile.
