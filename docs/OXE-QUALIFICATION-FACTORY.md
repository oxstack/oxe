# Qualification factory and FQSV2562+ calibration

These standalone Python 3 tools use only the standard library. They change no
engine defaults. Use locally trusted foreground commands and keep the two arms'
work, correctness checks, cache state and CPU placement identical when making
a performance decision. The fixture below deliberately varies work to exercise
the gate.

## Paired elapsed time

From tools/oxe-qualify run

```sh
systemd-run --user --scope -p MemorySwapMax=0 -p MemoryMax=512M python3 abba_hil.py 'python3 workload.py 5000' 'python3 workload.py 2500' --cooldown .1 --max-delta-mc 8000 --out /tmp/next4a
python3 chaos_soak.py 'python3 -S workload.py' --scope 512M --rss-tolerance-kib 2048
```

Each random two-pair block runs ABBA or BAAB. A final odd pair has random
order. Each arm cools down separately. With --max-delta-mc both starts must
have identical nonempty thermal sensor sets and every zone must match within
the limit. Without it, balancing and cooldown are the only thermal controls.
JSON stores pre/post millidegrees, kHz and KiB with numeric sensor IDs.
Markdown lists every attempted arm. Neither format accepts free-form command,
prompt, child output, environment or machine identity fields. Avoid secrets
in command arguments because the OS can expose process arguments.

The statistic is mean paired elapsed A/B, including process startup. The
percentile interval uses 5,000 paired resamples with replacement and seed
2562. Only successful matched pairs enter estimates. All planned pairs enter
the decision. A missing, failed, timed out or unmatched pair rejects the run.
Promotion also requires a lower endpoint strictly above one and candidate
nearest-rank p95 no higher than baseline. Use enough independent blocks to
cover thermal cycles. A short smoke run cannot qualify a production default.

## Drain checks

The soak allows 100 ms for startup then polls Linux procfs every 10 ms for
a seeded uniform 300–800 ms by default. Use a continuously busy command
with an installed SIGTERM handler. Active means a live resident process,
so verify workload readiness separately for servers. SIGTERM goes to the
process group. A drain beyond --grace (15 seconds by default) stops the
run for operator inspection. No forced kill is issued. Require exit zero,
no surviving group, zero sampled VmSwap and no increase above first-cycle
peak open descriptors, dma_buf-like descriptor links or post-drain runner
descriptor count. Peak child RSS may increase only within the explicit
KiB tolerance (default zero). Peak comparisons detect growth above baseline,
not kernel allocations retained after exit. Sampling covers the foreground
PID and can miss transient or vendor-specific buffers. For hardware release
qualification also inspect driver counters and CMA after drain.

## Calibration reference

From the repository root run

```sh
systemd-run --user --scope -p MemorySwapMax=0 -p MemoryMax=512M python3 tools/oxe-calibrate-fitq/fqsv_calibrate.py
```

Use --input with a small local JSON object containing rectangular weights
(vocabulary rows) and hidden (calibration rows) of equal width. Keep training
and evaluation prompts separate. The dense Jacobi solver is a small-matrix
reference with cubic work per sweep. It loads the entire file into memory.
Use fit and Head.greedy in Python to evaluate held-out activations. No
training weights are modified. The independent 53-byte test header contains
nine magic bytes, three little-endian u32 fields (width, exact, rank) and
SHA-256 of those 21 bytes. It is not an engine sidecar.

The first 8–16 uncentered right singular directions are stored separately
in FP32. Project centered weights and activations into their complement.
With C the uncentered activation second moment there, diagonalize
C^(1/2) W_centered^T W_centered C^(1/2), map modes back through C^(1/2)
and reorthogonalize. Complete deficient spans with unweighted modes. Fit
256–384 residual directions. Preserve the common offset by projecting the
original rows. Orthogonal Walsh-Hadamard blocks rotate residual coefficients
before simulated per-row symmetric int8 rounding. The synthetic fixture has
337 times normal column energy at index 255. The legacy shared-scale stress
test loses a 0.05 feature beside sqrt(337), while splitting off the spike
recovers the feature. This isolates a quantization failure mechanism without
claiming reproduction on real model weights.

### Greedy certificate

Write B with basis vectors as rows, z = Bh, and a for the reconstructed
coefficients after inverse rotation. Define e = w − Bᵀa and t = h − Bᵀz.
Then

    wᵀh = aᵀz + eᵀt + (Be)ᵀz
         ≤ aᵀz + ||e|| ||t|| + ||Be|| ||z||.

This follows by Cauchy–Schwarz twice. The last term covers leakage from
quantization and rounded basis vectors. Store both residual norms per row.
Orthogonal rotation preserves the coefficient dot product. Seed with the
highest approximate row and evaluate every upper bound at or above the
running exact maximum. The maximum can only increase, so an omitted row
cannot win. Equality is evaluated to preserve lowest-index ties.

The oracle uses finite FP32 inputs bounded by 10¹², width at most 4096,
binary64 projection and fsum dots rounded once to FP32 for exact scores.
For unit roundoff u = 2⁻²⁴ the usual FP32 dot error factor
2du/(1−2du) is below 3du over this range. The implementation allows
8du ||h|| ||w|| plus d × 10⁻³⁵ for underflow, leaving headroom for
binary64 projection and transform error on the fitted orthonormal basis.
This is a conservative engineering margin. The algebraic bound is exact
in real arithmetic. The tests do not certify other accumulation orders,
backend kernels or sampled decoding.

## Live checks on Snapdragon X Elite

12 cores, 30 GiB RAM, Linux, CPU only, 512 MiB scopes with swap disabled,
seed 2562. The commands above produced the following results.

| Check | Observation | Decision |
|---|---|---|
| Paired CPU SHA-256 fixture, 64 KiB per iteration | 20/20 exit zero, 59 zones, 12 frequencies. Pair 6 differed by 9,000 m°C. 9/10 matched, mean 1.794217×, CI [1.782567, 1.805780], p95 A/B 153.483142/85.797069 ms | Reject at 8,000 m°C |
| Same fixture without temperature cutoff, initial run | 10/10 pairs, 1.811832×, CI [1.801715, 1.821593], p95 152.997721/85.199720 ms | Timing gate passed |
| Continuous CPU fixture | 10/10 active drains exit zero, peak RSS 15,428–17,200 KiB, swap 0 KiB, child/runner descriptors 3/4, DMA links 0 | Passed with 2,048 KiB RSS tolerance |
| Synthetic width 272, vocabulary 544, exact 8, rank 256 | 1.419075 s. Equal-width unweighted vs weighted calibration energy 96.969927% → 99.992425%. Exact rows on 32 Gaussian queries 64/17,408 (0.368%) → 32/17,408 (0.184%). Both matched exhaustive winners | Passed |

An earlier soak failed 4/10 cycles with exit −15 during startup. The corrected
runner separates startup and ignores descriptors that vanish during enumeration.
The fixture exercises no accelerator or real model. The Gaussian shortlist
comparison and calibration energy use different distributions.

Run the independent suites with

```sh
python3 -m unittest discover -s tools/oxe-qualify -v
python3 -m unittest discover -s tools/oxe-calibrate-fitq -v
python3 -I tools/ci/scan_tree.py
```
