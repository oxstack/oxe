# Synthetic Nano DSA on Apple M4 Pro (16 GPU cores, 48 GiB)

These macOS measurements cover sparse attention for one layer with prepacked
synthetic rows. The eight-layer column multiplies the measured wall median
by eight. A full Turn-2 request also needs the rest of the model, including
projections, recurrent layers, experts, sampling and any prompt processing.
No model was downloaded or run. These measurements cannot establish an
end-to-end speedup.

Run on a Metal host with macOS 15 or later.

```sh
cargo test --release --locked -p nemoexp --lib metal_dsa_tests -- --include-ignored --nocapture --test-threads=1
```

The indexer uses four 128-wide heads. Each query selects 2,048 positions
from its visible prefix, in ascending position order. Sixteen attention
heads share a single 256-wide key and 256-wide value. M is the number of
consecutive queries ending at the last row.

The benchmark checks IDs against CPU ranking and output against FP32
attention over the same decoded cache. TQ4 reference attention decodes
into the original space. Separate selector cases exercise cutoff ties,
signed zeros, NaNs and future positions. NaNs rank last and signed zeros
tie, with earlier IDs winning. The separate CPU graph uses total ordering
for non-finite values and signed zero.

| Format | IDs matched | Maximum absolute error | 8 layers at 524,288 (MiB) | 9 with MTP (MiB) | Engine KV budget (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| TQ4 | 51,200/51,200 | 9.536743e-07 | 1,360 | 1,530 | 1,786 |
| FP8 | 51,200/51,200 | 1.3411045e-06 | 2,864 | 3,222 | 3,478 |
| FP16 | 51,200/51,200 | 8.940697e-07 | 5,120 | 5,760 | 6,016 |

The payload includes K, V and index rows. TQ4 uses 272 + 68 bytes per
position per layer. The repository's FP8 mode uses scaled signed bytes
and a 12-bit index (520 + 196 bytes). FP16 uses 1,024 + 256 bytes.
The budget adds 512 bytes per position to the nine-layer payload.
These are exact layout calculations, excluding weights, command buffers,
temporary allocations and allocator overhead. Process RSS was not measured.

## Latency in milliseconds

Each row shows medians of 11 samples after two warmups and the correctness
run. Stage columns use GPU command timestamps from three separate
submissions. Wall time measures a separate single submission including
query preparation, cache registration, scratch allocation, synchronization,
readback and TQ4 inverse transforms. It excludes CPU validation. Stage
medians need not sum to wall time.

The table uses a standalone run after the test suite completed. Timings
varied between runs. In another run overlapping the test suite, TQ4 at
131,072 positions took 3.4650 ms for M=1 and 3.7760 ms for M=4 per layer.
The first rows can also reflect GPU clock changes. Avoid extrapolating
from a single context size.

| Format | Positions | M | Index | Radix | MQA | Wall per layer | 8 × wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TQ4 | 16,384 | 1 | 0.4180 | 0.1170 | 0.1877 | 0.9969 | 7.9753 |
| TQ4 | 16,384 | 4 | 0.3641 | 0.0382 | 0.1856 | 0.9368 | 7.4947 |
| TQ4 | 65,536 | 1 | 0.2991 | 0.0561 | 0.0454 | 0.8045 | 6.4363 |
| TQ4 | 65,536 | 4 | 0.9036 | 0.0714 | 0.1473 | 1.6594 | 13.2750 |
| TQ4 | 131,072 | 1 | 0.5723 | 0.1014 | 0.0473 | 1.3640 | 10.9120 |
| TQ4 | 131,072 | 4 | 1.7471 | 0.1321 | 0.1499 | 2.8083 | 22.4660 |
| TQ4 | 262,144 | 1 | 1.1350 | 0.1632 | 0.0488 | 2.3728 | 18.9827 |
| TQ4 | 262,144 | 4 | 3.4614 | 0.2428 | 0.1533 | 4.9969 | 39.9750 |
| TQ4 | 524,288 | 1 | 2.2628 | 0.2910 | 0.0498 | 4.3009 | 34.4073 |
| TQ4 | 524,288 | 4 | 6.8887 | 0.4382 | 0.1539 | 9.4073 | 75.2587 |
| FP8 | 16,384 | 1 | 0.1005 | 0.0302 | 0.0466 | 0.4390 | 3.5123 |
| FP8 | 16,384 | 4 | 0.2477 | 0.0361 | 0.1508 | 0.9310 | 7.4477 |
| FP8 | 65,536 | 1 | 0.3158 | 0.0559 | 0.0475 | 1.0292 | 8.2337 |
| FP8 | 65,536 | 4 | 0.9083 | 0.0722 | 0.1568 | 1.9245 | 15.3957 |
| FP8 | 131,072 | 1 | 0.6323 | 0.1012 | 0.0490 | 1.8910 | 15.1277 |
| FP8 | 131,072 | 4 | 2.6459 | 0.1827 | 0.2224 | 4.4809 | 35.8473 |
| FP8 | 262,144 | 1 | 1.3240 | 0.1677 | 0.0539 | 3.6941 | 29.5527 |
| FP8 | 262,144 | 4 | 4.9231 | 0.2925 | 0.2236 | 7.2306 | 57.8447 |
| FP8 | 524,288 | 1 | 2.4835 | 0.2908 | 0.0537 | 6.3657 | 50.9257 |
| FP8 | 524,288 | 4 | 7.0141 | 0.4366 | 0.1657 | 11.1539 | 89.2310 |
| FP16 | 16,384 | 1 | 0.1055 | 0.0342 | 0.0458 | 0.5527 | 4.4213 |
| FP16 | 16,384 | 4 | 0.2864 | 0.0363 | 0.1529 | 1.0108 | 8.0860 |
| FP16 | 65,536 | 1 | 0.3325 | 0.0560 | 0.0498 | 1.4665 | 11.7317 |
| FP16 | 65,536 | 4 | 0.9421 | 0.0721 | 0.1586 | 2.2915 | 18.3317 |
| FP16 | 131,072 | 1 | 0.6640 | 0.1019 | 0.0499 | 2.4990 | 19.9923 |
| FP16 | 131,072 | 4 | 1.8470 | 0.1320 | 0.1601 | 3.9405 | 31.5240 |
| FP16 | 262,144 | 1 | 1.3281 | 0.1631 | 0.0534 | 4.6876 | 37.5007 |
| FP16 | 262,144 | 4 | 3.6385 | 0.2421 | 0.1649 | 7.3495 | 58.7960 |
| FP16 | 524,288 | 1 | 2.6040 | 0.2917 | 0.0545 | 8.8734 | 70.9870 |
| FP16 | 524,288 | 4 | 7.2267 | 0.4370 | 0.1713 | 13.6517 | 109.2137 |

## Inference gate

With `OXE_NEMO_METAL=on` and `OXE_NEMO_METAL_DSA=verify`, eligible
contiguous decode batches run both paths. CPU output is retained on any
bit mismatch or dispatch failure. The first mismatch is logged. Shared
prefixes, independent sessions in a batch, and wide prefill retain their
existing path. This verification mode adds work. Default inference is
unchanged pending model-level exactness, cache isolation and latency tests.
