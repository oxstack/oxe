# v0.9.0 lab · Apple M2 Linux routed Q2 verification

The comparison starts at [e779b69d](https://github.com/oxstack/oxe/commit/e779b69d35138e3e431325263f4b5e966229d8b7), which includes the Q2_K singleton (#252) and Q2_0 TBL assembly (#258). [Run medians and greedy IDs](V090-M2-Q2K-MULTILANE.json) accompany these kernel measurements. T counts tokens routed to the same expert. An entire verifier batch can distribute tokens over several experts.

**Q2_K speedup and reference GB/s use main**, including its existing singleton. **Q2_0 uses grouped C++** as the reference because both release objects already dispatch to #258. Each call processes 256 rows of width 2,048. GB/s counts logical bytes per block including activation reuse, (84 + 292T) per 256 weights or (18 + 68T) per 64 weights. These rates include cache hits.

## Q2_K

| T | Grouped µs | Main µs | Branch µs | Speedup | Reference GB/s | Branch GB/s |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 32.084 | 16.834 | 16.833 | 1.000× | 45.74 | 45.75 |
| 2 | 38.083 | 38.083 | 20.750 | 1.835× | 35.92 | 65.93 |
| 3 | 44.166 | 44.166 | 25.208 | 1.752× | 44.52 | 77.99 |
| 4 | 50.459 | 50.500 | 29.208 | 1.729× | 50.77 | 87.79 |
| 5 | 56.833 | 56.792 | 33.750 | 1.683× | 55.68 | 93.69 |
| 6 | 62.916 | 62.916 | 38.334 | 1.641× | 59.76 | 98.09 |
| 7 | 69.500 | 69.459 | 44.459 | 1.562× | 62.74 | 98.03 |
| 8 | 73.334 | 73.375 | 48.875 | 1.501× | 67.55 | 101.40 |

## Q2_0

| T | Grouped µs | Main µs | Branch µs | Speedup | Reference GB/s | Branch GB/s |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 30.542 | 19.875 | 19.917 | 1.533× | 23.07 | 35.37 |
| 2 | 39.792 | 28.833 | 28.833 | 1.380× | 31.70 | 43.75 |
| 3 | 49.417 | 37.875 | 37.875 | 1.305× | 36.80 | 48.02 |
| 4 | 58.458 | 46.958 | 46.917 | 1.246× | 40.64 | 50.64 |
| 5 | 67.833 | 55.834 | 55.834 | 1.215× | 43.23 | 52.53 |
| 6 | 77.292 | 64.916 | 64.875 | 1.191× | 45.15 | 53.79 |
| 7 | 86.500 | 73.834 | 73.833 | 1.172× | 46.78 | 54.81 |
| 8 | 96.375 | 82.875 | 82.875 | 1.163× | 47.77 | 55.55 |

## Exactness and dispatch

The first constant-lane build barely moved T=2 and failed T=8 on both fixture families. The first random failure occurred at width 256, lane 0, zero-based row 56. A two-group unroll with signed SDOT also failed. Fully unrolling 16 groups made shifts and load offsets constant. The selected version keeps the existing USDOT on i8mm, exposes paired loads and explicitly rounds the minimum product before fusing the dot product and then the accumulation. Changing which product contracts in the subtraction can change the output bits.

The new dispatch covers Linux AArch64 GCC T=2–8. The singleton retains its previous fold. Larger batches still use grouped tiles. The release entry point grew from 872 to 12,356 bytes. The experiment does not establish the contraction order or speed of Apple Clang. macOS retains its existing code path pending native bitwise and timing measurements.

The harness compared both release entry points with main's grouped function at T=1–9, including the multi-tile fallback. Each width used 4,096 rows from each of two sources. One used uniform random floats (MT19937 seed 904). The other used the first 4,096 Q8_0 embedding rows of cached Nanbeige4.3-3B Q6_K. Production ggml routines dequantized and requantized the embeddings, with shorter widths viewing consecutive blocks as shorter rows. Activations were quantized random floats. These are real model weights requantized for the test, without a native Q2 checkpoint.

Widths were 256, 768, 2,048 and 3,072 for Q2_K and 64, 768, 2,048 and 3,072 for Q2_0. Per type and build, all 1,179,648 lane outputs at T=1–8 matched byte for byte (0 ULP), plus 294,912 at T=9. Nonfinite references fail the test.

## Reproduction

On a 16 GiB Apple M2 running Linux, build each revision with GCC 16.1.1 and the production ggml archives. Use a fresh temporary target for each build and retain the two graph objects until the comparison completes.

```sh
cargo build --release --locked -p server --features flash --bin oxe-server
# Save the *-flash_graph.o from release/build/qwen4exp-*/out for each revision.
tools/lab/m2/multilane.sh "$model" "$main_object" "$branch_object"
```

The script links the actual graph code with the unchanged assembly and pins the harness to CPU 7. Output columns give type (10 or 42), run, T and the grouped, main and branch medians in µs. Each of three runs rotates the three implementations over one warmup and 15 timed calls on successive 256-row slices. Tables use the median of the three run medians. All benchmarks ran under MemorySwapMax=0.

## Live strict control

Nanbeige4.3-3B Q6_K ran on CPU cores 4–7 with context 2,048 and ubatch 256. Each process used a private home and loopback port, sharing only the packed target weights. The cold 22-token prompt was `Write a Python function that returns the first n Fibonacci numbers.\n\ndef fibonacci(n):\n`. Each request used temperature zero and returned 64 IDs. The two speculative runs used DFlash2 Q4_K_M at depth four and each accepted 44 of 69 draft tokens.

| Build | Greedy match vs plain | Prefill tok/s | Decode tok/s | Peak RSS KiB | Swap B | Idle CPU |
|---|---:|---:|---:|---:|---:|---:|
| Main, plain | reference | 34.28 | 7.49 | 3,744,256 | 0 | 0.00% |
| Main, strict | 64/64 | 33.66 | 14.11 | 4,384,656 | 0 | 0.00% |
| Branch, strict | 64/64 | 33.71 | 14.09 | 4,384,272 | 0 | 0.00% |

Each process accrued zero user and system ticks over five seconds after five seconds of settling. The 7 GiB scope recorded zero peak swap. JSON process memory counters are in KiB. These single requests check strict server behavior on a cached dense model. They do not exercise Qwen4 routed Q2 weights or measure an end-to-end MTP or WorkspaceSam speedup.
