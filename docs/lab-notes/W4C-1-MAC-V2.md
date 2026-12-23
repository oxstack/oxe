# Nano expert screening and Qwen4 scheduling on Apple M4 Pro

The measurements below use an Apple M4 Pro with 48 GiB of unified memory and
a build based on `faeca147`. Both Nano experiments are off by default.

## Nano-95B expert microbenchmarks

These are synthetic Metal dispatches at the model's dimensions. No Nano
checkpoint was available. The measurements cover one token, ten routes,
768 latent channels and 4096 hidden units per expert. They include host
preparation, submission, GPU completion and output copy. Basis construction,
first-use sketch packing and compressed record creation precede timing.
They do not measure end-to-end generation or model quality.

### W1 screening

`OXE_NEMO_METAL_SPECTRAL_W1=8` or `16` selects the rank for resident raw
MXFP4 routes. The server enables it only during single-token `:fast` decode.
Prefill, strict, turbo, STQ, mixed compressed batches and multirow verification
keep their existing W1 paths. The request's normal fast KV boundary still
applies. No sketch depends on a prompt or a KV entry.

The host estimates the leading left singular vectors of the 768 × 3072
latent-down matrix with oversampled subspace iteration and a Jacobi solve.
It retains layers 4 through 36 with captured energy at least 0.58. It
reserves 80 MiB and caches at most 1024 immutable expert sketches per model.
A cache miss after saturation uses dense W1. A row occupies 12 or 16 bytes.

The first projection coefficient stays in FP32. The remaining signed
nibbles use a shared scale rounded upward to FP16. For finite inputs the
screen uses the following upper bound with c = 1.

```text
p0*z[0] + scale*dot(codes[1..R], z[1..R])
        + 0.5*scale*sum(abs(z[1..R])) + c*alpha*norm(x_perp)
```

The half-step term covers quantization and alpha rounds the residual weight
norm upward. Floating-point projection and reduction still incur rounding.
A nonpositive bound bypasses W1 reads and writes a zero activation. Four
lanes evaluate each surviving row in the original FP32 reduction order.
The screened raw down kernel uses a SIMD live-row mask to skip zero activations. Nonfinite input or
projection disables screening. Infinite c disables even the all-zero sentinel.

The fixture uses orthogonal sign patterns with full-rank noise, ten row
rotations and 16 projected noisy input vectors. Each rank checks 655,360
hidden values and all combined outputs. Diagnostic runs mark skipped rows
with negative zero to count actual shader exits. Timing runs disable the
marker and activation readback. KL compares FP64 softmax distributions
over each expert's squared activations.

### Compressed W2

`OXE_NEMO_METAL_SPARSE_W2=1` skips all four stream cursors for a zero
activation in an indexed OXMX4Z record. A SIMD mask visits the surviving
rows in ascending order. If any compressed route has an exponent above 252,
the dispatch retains dense evaluation to preserve possible overflow times
zero. Raw members of a mixed dispatch check individual exponents.

The codec fixture uses quantized sums of uniform variates. The second case
zeros the first 3072 W1 rows to exercise long runs of empty W2 tiles. This
stress case does not estimate typical model sparsity.

### Measured wall time

Three independent ABBA blocks used eight alternating warmups each and
48 calls per arm. Times are means of the six arm medians in microseconds.
The last column gives A/B for each block. Raw A uses the existing MXFP4
path with dense W1 and zero-aware W2. Raw B combines the four-lane W1
kernel, screening and masked down projection. The infinite-c controls
use the same new kernels in both arms, disabling only screening in A.
Compressed A and B differ only in sparse W2.

| Comparison | A µs | B µs | A/B | Block ratios |
|---|---:|---:|---:|---|
| Raw R=8 | 1278.4 | 987.5 | 1.295× | 1.278 / 1.291 / 1.316 |
| R=8 vs infinite c | 991.2 | 958.7 | 1.034× | 1.036 / 1.035 / 1.030 |
| Raw R=16 | 1298.6 | 1008.9 | 1.287× | 1.283 / 1.298 / 1.280 |
| R=16 vs infinite c | 1028.4 | 1010.6 | 1.018× | 1.026 / 1.027 / 0.999 |
| OXMX4Z | 7801.9 | 6949.3 | 1.123× | 1.128 / 1.124 / 1.117 |
| OXMX4Z forced zeros | 7606.9 | 2732.7 | 2.784× | 2.757 / 2.819 / 2.776 |

| Rank | Captured | W1 skipped | Max activation error | Activation KL | Output ULP |
|---|---:|---:|---:|---:|---:|
| 8 | 84.07% | 44.011% | 0 | 0 | 0 |
| 16 | 99.99% | 40.344% | 0 | 0 | 0 |

Both infinite-c controls matched dense hidden bits and outputs. Both
compressed cases matched dense output at 0 ULP. A separate overflow case
rejected nonfinite output with either setting.

Most of the raw speedup comes from the changed execution layout. The
incremental benefit of screening was small and one R=16 block was flat.
Cold preparation matters. Median basis construction took 18.8 ms at R=8
and 31.9 ms at R=16. Packing the first ten sketches took 74.7 and 120.2 ms
respectively, much more than the savings on one warm dispatch. A workload
with little expert reuse can regress substantially.

### Reproduction

```sh
CARGO_INCREMENTAL=0 OXE_NEMO_METAL=on OXE_NEMO_METAL_OXMX4Z=1 \
  OXE_NEMO_METAL_SPARSE_W2=1 cargo test --locked -p nemoexp --lib w4c_ \
  -- --ignored --nocapture --test-threads=1
```

## Qwen4 single concurrent encoder

The trial failed the no-regression gate at M=4. No Qwen4 code ships with
this change. The trial also missed the 180-barrier target.

Qwen4-35B-A3B UD-Q4_K_S, 18.06 GiB R4 sidecar, 256 resident slots per
layer, 512-token context, strict mode. Each arm started a fresh process,
waited for residency and prefilled IDs 42 through 195. Each width restored
the same checkpoint and verified 48 contiguous windows beginning at token
ID 196, committing every row. Each cell is the median wall time in ms for
verify plus commit over the last 41 windows. The change compares the means
of the two process medians per arm. Lower is better.

| Rows | A1 | B1 | B2 | A2 | Wall change |
|---|---:|---:|---:|---:|---:|
| 1 | 20.3296 | 20.2648 | 19.1809 | 20.2140 | −2.71% |
| 4 | 28.4297 | 30.7592 | 27.9782 | 28.9988 | +2.28% |

All four arms produced matching SHA-256 digests of finite FP32 logits and
hidden states for every window, including warmup. The digest prefixes were
`53b52688ff20c6a5` at M=1 and `168d1a1edffa1684` at M=4. These fixed
token windows test bitwise replay. They do not measure generated tok/s.

A used the default two-buffer schedule. B used the single-buffer path from
#681 with its router and shared-scale fusion enabled in the single concurrent
encoder. Attention tiling and aligned panels were off. B kept that encoder
through the head, with zero intermediate encoder transitions. The only
endEncoding closed the step. Host timing left the GPU profiling passes off.
The M=4 trial also combined expert postprocessing with the next norm at 39
layer boundaries. The first boundary retains the PLE update.

| Rows | Arm | Command buffers | Median dispatches | Median buffer barriers |
|---|---|---:|---:|---:|
| 1 | A | 2 | 875 | 621 |
| 1 | B | 1 | 835 | 621 |
| 4 | A | 2 | 945 | 691 |
| 4 | B | 1 | 866 | 652 |

The 120 explicit barriers in the hybrid experiment excluded the ordering
provided by its serial passes. In a concurrent encoder even the two
hyperconnection projections at each of two sites per layer require 80
down-to-raise joins. Router scores, route selection, gate/up and routed
down require another three per layer. Those dependencies alone require
200 joins with these kernels, before recurrence, attention and residual
dependencies. Reaching 180 would require further kernel fusion or a
different execution graph. Dropping producer-consumer barriers would race.
